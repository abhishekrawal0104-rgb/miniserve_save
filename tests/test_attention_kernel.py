"""engine.attention_kernel: the opt-in fused (memory-efficient) SDPA path of paged_batched.

The memory-efficient kernel exists on CUDA only and accepts no grouped-query layout, so the
backend expands K/V to the query heads and forces that kernel. On CPU it must fail clearly
(never fall back); the expansion itself is checked here by forcing the math kernel instead.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from torch.nn.attention import SDPBackend

from miniserve.attention import batched
from miniserve.attention.batched import PagedBatchedBackend
from miniserve.config import ConfigError, EngineConfig, from_dict
from miniserve.engine import LLMEngine
from miniserve.kv_cache.block_manager import BlockManager
from miniserve.kv_cache.cache_engine import CacheEngine
from miniserve.models.loader import load_model
from tests.paged_helpers import schedule_step
from tests.test_paged_attention import D, _args
from tests.test_paged_batched import _compare


def test_default_kernel_and_validation() -> None:
    assert EngineConfig(model="m").attention_kernel == "default"
    cfg = from_dict(EngineConfig, {"model": "m", "attention_backend": "paged_batched",
                                   "attention_kernel": "efficient"})
    assert cfg.attention_kernel == "efficient"
    with pytest.raises(ConfigError, match="attention_kernel"):
        from_dict(EngineConfig, {"model": "m", "attention_kernel": "flash"})
    with pytest.raises(ConfigError, match="paged_batched"):  # reference has one kernel path
        from_dict(EngineConfig, {"model": "m", "attention_kernel": "efficient"})


def test_efficient_kernel_fails_clearly_where_it_does_not_exist() -> None:
    bm = BlockManager(16, 4)
    bat = PagedBatchedBackend(CacheEngine(_args(4, 2), 16, 4, torch.float32, "cpu"),
                              kernel="efficient")
    assert bat.name == "paged_batched_efficient"
    meta = schedule_step(bm, [("a", 5), ("b", 1)])
    q, k = torch.randn(6, 4, D), torch.randn(6, 2, D)
    with pytest.raises(RuntimeError, match="attention_kernel 'efficient'"):
        bat.forward(0, q, k, k.clone(), meta, scale=D**-0.5)


@pytest.mark.parametrize(("n_heads", "n_kv"), [(4, 4), (4, 2), (4, 1)])
def test_expanded_kv_path_matches_the_reference(monkeypatch: pytest.MonkeyPatch, n_heads: int,
                                                n_kv: int) -> None:
    """The K/V expansion + forced-kernel path, run with the math kernel (available on CPU)."""
    monkeypatch.setitem(batched.FORCED_KERNELS, "efficient", SDPBackend.MATH)
    real = batched.PagedBatchedBackend
    monkeypatch.setattr("tests.test_paged_batched.PagedBatchedBackend",
                        lambda cache: real(cache, kernel="efficient"))
    steps = [[("a", 9), ("b", 18)], [("a", 1), ("b", 1), ("c", 4)], [("c", 1), ("a", 1)]]
    _compare({"a": 11, "b": 19, "c": 5}, steps, block_size=4, n_heads=n_heads, n_kv=n_kv)


def test_engine_reports_the_kernel_it_runs(tiny_llama_dir: Path) -> None:
    cfg = EngineConfig(model=str(tiny_llama_dir), dtype="float32", device="cpu",
                       attention_backend="paged_batched", attention_kernel="efficient")
    engine = LLMEngine(load_model(tiny_llama_dir, dtype=torch.float32, device="cpu"), cfg,
                       num_blocks=32)
    assert engine.attention_backend == "paged_batched_efficient"
