"""Engine-level: greedy outputs with `paged_batched` equal those with `reference`, exactly.

Both engines are built through the public EngineConfig. Each run also checks that the chosen
backend class did the attention (a counting wrapper), so a silent fallback cannot pass.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from miniserve.attention.batched import PagedBatchedBackend
from miniserve.attention.reference import PagedReferenceBackend
from miniserve.config import ConfigError, EngineConfig, SchedulerConfig, from_dict
from miniserve.engine import LLMEngine
from miniserve.models.loader import load_model

ARCHS = ["tiny_llama_dir", "tiny_qwen2_dir"]
NEW_TOKENS = 12


def _prompts(n: int) -> list[list[int]]:
    g = torch.Generator().manual_seed(123)
    lengths = [1, 40, 3, 27, 9, 33, 2, 18, 40, 5, 11, 26, 7, 39, 14, 21][:n]  # very uneven
    return [torch.randint(0, 256, (k,), generator=g).tolist() for k in lengths]


def _engine(model_dir: Path, backend: str, *, max_num_seqs: int, budget: int) -> LLMEngine:
    cfg = EngineConfig(model=str(model_dir), dtype="float32", device="cpu", block_size=4,
                       attention_backend=backend,
                       scheduler=SchedulerConfig(max_num_seqs=max_num_seqs,
                                                 max_num_batched_tokens=budget))
    return LLMEngine(load_model(model_dir, dtype=torch.float32, device="cpu").eval(), cfg,
                     num_blocks=512)


def _greedy(engine: LLMEngine, prompts: list[list[int]]) -> tuple[list[list[int]], int]:
    calls = 0
    forward = engine.backend.forward

    def counting(*args, **kwargs):
        nonlocal calls
        calls += 1
        return forward(*args, **kwargs)

    engine.backend.forward = counting
    reqs = [engine.add_request(p, max_new_tokens=NEW_TOKENS) for p in prompts]
    engine.run_until_complete()
    return [list(r.output_ids) for r in reqs], calls


@pytest.mark.parametrize("fixture", ARCHS)
@pytest.mark.parametrize(("batch", "budget"), [(1, 8), (4, 16), (16, 32)])
def test_batched_engine_matches_reference_engine_exactly(
    fixture: str, batch: int, budget: int, request: pytest.FixtureRequest
) -> None:
    """Budgets below the longest prompt force chunked prefill; with batch > 1 the steps mix
    prefill chunks and decodes."""
    model_dir = request.getfixturevalue(fixture)
    prompts = _prompts(16 if batch > 1 else 6)
    ref_engine = _engine(model_dir, "reference", max_num_seqs=batch, budget=budget)
    bat_engine = _engine(model_dir, "paged_batched", max_num_seqs=batch, budget=budget)
    assert isinstance(ref_engine.backend, PagedReferenceBackend)
    assert isinstance(bat_engine.backend, PagedBatchedBackend)
    assert (ref_engine.attention_backend, bat_engine.attention_backend) == (
        "paged_reference", "paged_batched")

    want, ref_calls = _greedy(ref_engine, prompts)
    got, bat_calls = _greedy(bat_engine, prompts)
    assert ref_calls > 0 and bat_calls > 0  # each engine's own backend did the attention
    mismatched = [i for i, (a, b) in enumerate(zip(got, want, strict=True)) if a != b]
    assert not mismatched, f"prompts {mismatched} differ between backends"
    assert all(len(o) == NEW_TOKENS for o in got)


def test_reference_stays_the_default_backend() -> None:
    assert EngineConfig(model="m").attention_backend == "reference"


def test_paged_batched_is_selectable_and_unknown_backends_are_rejected() -> None:
    assert from_dict(EngineConfig, {"model": "m", "attention_backend": "paged_batched"}
                     ).attention_backend == "paged_batched"
    with pytest.raises(ConfigError, match="attention_backend"):
        from_dict(EngineConfig, {"model": "m", "attention_backend": "batched"})


def test_triton_is_still_rejected_clearly(tiny_llama_dir: Path) -> None:
    model = load_model(tiny_llama_dir, dtype=torch.float32, device="cpu")
    cfg = EngineConfig(model="x", dtype="float32", device="cpu", attention_backend="triton")
    with pytest.raises(NotImplementedError, match="triton"):
        LLMEngine(model, cfg, num_blocks=8)


# ------------------------------------------------------------------ run.json records both


def _cli_run(tmp_path: Path, model_dir: Path, backend: str) -> dict:
    import json

    import yaml

    from miniserve.bench.run import main as run_main
    from tests.test_bench_runners import _experiment_yaml, _fake_igb_data

    _fake_igb_data(tmp_path / "data")
    path = _experiment_yaml(tmp_path, model_dir)
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    cfg["engine"]["attention_backend"] = backend
    cfg["data"]["langs"], cfg["data"]["n_docs"] = ["eng_Latn"], 2
    cfg["workload"] = {"modes": ["latency"], "repeats": 3, "warmup": 0}
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    run_dir = run_main(["--config", str(path), "--results-root", str(tmp_path / "results"),
                        "--data-dir", str(tmp_path / "data"), "--no-download"])
    return json.loads((run_dir / "run.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize(("backend", "actual"), [("reference", "paged_reference"),
                                                 ("paged_batched", "paged_batched")])
def test_run_json_records_requested_and_actual_backend(
    tiny_llama_dir: Path, tmp_path: Path, backend: str, actual: str
) -> None:
    meta = _cli_run(tmp_path, tiny_llama_dir, backend)
    assert meta["attention_backend_requested"] == backend
    assert meta["attention_backend"] == actual
    assert meta["attention_kernel_requested"] == "default"
    # float32 on CPU-built tiny models: the table entry for the executed backend is recorded
    assert meta["attention_validation"]["passed"] is True


def test_run_refuses_when_the_executed_backend_is_not_the_requested_one(
    tiny_llama_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(LLMEngine, "attention_backend", property(lambda self: "paged_reference"))
    with pytest.raises(RuntimeError, match="requested"):
        _cli_run(tmp_path, tiny_llama_dir, "paged_batched")
