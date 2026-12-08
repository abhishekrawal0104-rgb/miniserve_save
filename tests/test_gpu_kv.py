"""GPU checks for the paged KV cache (run on Kaggle with scripts/kaggle_job.py)."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest
import torch
import yaml

from miniserve.attention.batched import PagedBatchedBackend
from miniserve.attention.reference import PagedReferenceBackend
from miniserve.kv_cache.block_manager import BlockManager
from miniserve.kv_cache.cache_engine import CacheEngine, bytes_per_block, profile_num_blocks
from tests.paged_helpers import naive_causal_attention, schedule_step
from tests.test_paged_attention import _args

pytestmark = pytest.mark.gpu

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "models" / "qwen2.5-0.5b-instruct.yaml"


@pytest.fixture(autouse=True)
def _need_cuda() -> None:
    if not torch.cuda.is_available():
        pytest.fail("this @gpu test needs CUDA; run it with -m gpu on a GPU machine")


@pytest.mark.parametrize("backend_cls", [PagedReferenceBackend, PagedBatchedBackend])
def test_paged_attention_matches_dense_on_cuda_fp16(backend_cls) -> None:
    d, n_heads, n_kv, block_size = 16, 4, 2, 16
    g = torch.Generator(device="cuda").manual_seed(0)
    q, k, v = (
        torch.randn(40, h, d, generator=g, device="cuda", dtype=torch.float16)
        for h in (n_heads, n_kv, n_kv)
    )
    expected = naive_causal_attention(q.float().cpu(), k.float().cpu(), v.float().cpu())
    cache = CacheEngine(_args(n_heads, n_kv), 8, block_size, torch.float16, "cuda")
    bm = BlockManager(8, block_size)
    backend = backend_cls(cache)
    done, outs = 0, []
    for n in (17, 1, 1, 21):  # chunk, decode, decode, chunk
        meta = schedule_step(bm, [("a", n)], device="cuda")
        outs.append(backend.forward(0, q[done : done + n], k[done : done + n],
                                    v[done : done + n], meta, scale=d**-0.5))
        done += n
    got = torch.cat(outs).float().cpu()
    assert torch.isfinite(got).all()
    torch.testing.assert_close(got, expected, rtol=0, atol=5e-3)


@pytest.mark.parametrize("kernel", ["default", "efficient"])
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_batched_matches_reference_on_cuda_for_uneven_batches(dtype: torch.dtype,
                                                              kernel: str) -> None:
    """Mixed steps on CUDA (two prefill chunks among decodes, contexts 1..90 tokens)."""
    compare_backends_on(device="cuda", dtype=dtype, kernel=kernel)


def compare_backends_on(*, device: str, dtype: torch.dtype, kernel: str = "default") -> None:
    d, n_heads, n_kv, block_size = 64, 14, 2, 16  # Qwen2.5-0.5B's head layout
    lengths = {"a": 90, "b": 1, "c": 37, "d": 16, "e": 63}
    steps = [[("a", 40), ("b", 1), ("c", 37)], [("a", 50), ("b", 0), ("d", 16), ("e", 30)],
             [("c", 0), ("e", 33)]]
    steps = [[(r, n) for r, n in st if n] for st in steps]
    for _ in range(3):  # then three decode steps for everyone
        steps.append([(r, 1) for r in lengths])
    total = {r: n + 3 for r, n in lengths.items()}
    g = torch.Generator(device=device).manual_seed(1)
    full = {r: [torch.randn(n, h, d, generator=g, device=device, dtype=dtype)
                for h in (n_heads, n_kv, n_kv)] for r, n in total.items()}
    num_blocks = sum(-(-n // block_size) for n in total.values()) + 4
    bm = BlockManager(num_blocks, block_size)
    args = replace(_args(n_heads, n_kv), head_dim=d, hidden_size=n_heads * d)
    caches = [CacheEngine(args, num_blocks, block_size, dtype, device) for _ in range(2)]
    ref, bat = PagedReferenceBackend(caches[0]), PagedBatchedBackend(caches[1], kernel=kernel)
    done = dict.fromkeys(total, 0)
    tol = 1e-5 if dtype == torch.float32 else 2e-3
    for step in steps:
        meta = schedule_step(bm, step, device=device)
        q, k, v = (torch.cat([full[r][i][done[r] : done[r] + n] for r, n in step])
                   for i in range(3))
        want = ref.forward(0, q, k, v, meta, scale=d**-0.5)
        got = bat.forward(0, q, k, v, meta, scale=d**-0.5)
        assert torch.isfinite(got).all()
        torch.testing.assert_close(got.float(), want.float(), rtol=0, atol=tol)
        for r, n in step:
            done[r] += n
    assert done == total


def test_profile_num_blocks_fits_qwen_on_the_gpu() -> None:
    from miniserve.models.loader import load_model, resolve_model_dir

    spec = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    model = load_model(
        resolve_model_dir(spec["hf_id"], spec["revision"]), dtype=torch.float16, device="cuda"
    )
    num_blocks = profile_num_blocks(
        model, block_size=16, max_num_batched_tokens=512, kv_fraction=0.9, device="cuda"
    )
    per_block = bytes_per_block(model.args, 16, torch.float16)
    print(f"profiled num_blocks={num_blocks} ({num_blocks * per_block / 2**30:.2f} GiB)")
    assert num_blocks > 0
    cache = CacheEngine(model.args, num_blocks, 16, torch.float16, "cuda")  # must not OOM
    free, _ = torch.cuda.mem_get_info()
    assert free > 0
    del cache
