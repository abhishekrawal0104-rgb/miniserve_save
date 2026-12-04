"""scripts/profile_attention.py's measurement on a tiny CPU engine (the GPU run is on Kaggle)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

from miniserve.config import EngineConfig, SchedulerConfig
from miniserve.engine import LLMEngine
from miniserve.models.loader import load_model

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import profile_attention as pa  # noqa: E402


@pytest.mark.parametrize(("backend", "executed"), [("reference", "paged_reference"),
                                                   ("paged_batched", "paged_batched")])
def test_profile_one_measures_decode_steps(tiny_qwen2_dir: Path, backend: str,
                                           executed: str) -> None:
    cfg = EngineConfig(model=str(tiny_qwen2_dir), dtype="float32", device="cpu", block_size=4,
                       attention_backend=backend,
                       scheduler=SchedulerConfig(max_num_seqs=8, max_num_batched_tokens=32))
    engine = LLMEngine(load_model(tiny_qwen2_dir, dtype=torch.float32, device="cpu").eval(),
                       cfg, num_blocks=256)
    row, table = pa.profile_one(engine, batch=4, steps=3, warmup=1, prompt_len=10)
    assert (row["backend_requested"], row["backend_executed"]) == (backend, executed)
    assert len(row["step_ms"]) == 3 and row["step_ms_median"] > 0
    lo, hi = row["context_start"]  # 10 prompt tokens, first token, 1 warm-up decode; prompts
    assert 11 <= lo <= hi <= 12  # finish prefill in different steps under a 32-token budget
    assert sum(row["sdpa_ops"].values()) > 0  # the SDPA implementation that ran is recorded
    assert row["kv_bytes_in_use_peak"] > 0 and row["peak_temporary_bytes"] is None
    assert "aten::" in table
    assert isinstance(row["by_phase_per_step"], dict)  # empty on CPU: no CUDA runtime calls


def test_counts_by_phase_attributes_cuda_calls_to_the_nearest_phase() -> None:
    from types import SimpleNamespace as NS

    sample = NS(name="phase:sample", cpu_parent=None)
    model = NS(name="phase:model", cpu_parent=None)
    item = NS(name="aten::item", cpu_parent=sample)
    events = [
        NS(name="cudaStreamSynchronize", cpu_parent=item),  # sampler .item(): sync + copy
        NS(name="cudaMemcpyAsync", cpu_parent=item),
        NS(name="cudaStreamSynchronize", cpu_parent=item),
        NS(name="cudaLaunchKernel", cpu_parent=NS(name="aten::mm", cpu_parent=model)),
        NS(name="cudaDeviceSynchronize", cpu_parent=None),  # outside any phase
        NS(name="aten::add", cpu_parent=model),  # not a CUDA runtime call: ignored
    ]
    got = pa.counts_by_phase(NS(events=lambda: events), steps=2)
    assert got["sample"] == {"syncs": 1.0, "memcpys": 0.5, "launches": 0.0}
    assert got["model"] == {"syncs": 0.0, "memcpys": 0.0, "launches": 0.5}
    assert got["other"]["syncs"] == 0.5


def test_legacy_sampler_reproduces_the_current_results() -> None:
    """The A/B baseline must compute the same tokens and log-probs as the shipped sampler."""
    from miniserve.sampling import Sampler
    from tests.test_sampling import _mixed_batch

    logits, reqs = _mixed_batch()
    current = Sampler()
    new, old = current.sample(logits, reqs), pa.LegacySampler(current).sample(logits, reqs)
    assert new.keys() == old.keys()
    for rid in new:
        assert new[rid][0] == old[rid][0]
        assert (new[rid][1] is None) == (old[rid][1] is None)
        if new[rid][1] is not None:
            assert abs(new[rid][1] - old[rid][1]) <= 1e-6
