"""PagedBatchedBackend equals PagedReferenceBackend (the oracle) and dense causal attention.

Both backends see identical schedules: one BlockManager assigns slots, each backend has its own
cache, and every step's output rows are compared (float32, atol 1e-5) with each other and with
a float64 dense computation over the full sequence.
"""

from __future__ import annotations

import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st

from miniserve.attention.base import AttentionMetadata
from miniserve.attention.batched import PagedBatchedBackend
from miniserve.attention.reference import PagedReferenceBackend
from miniserve.kv_cache.block_manager import BlockManager
from miniserve.kv_cache.cache_engine import CacheEngine
from tests.paged_helpers import naive_causal_attention, schedule_step
from tests.test_paged_attention import D, _args

Step = list[tuple[str, int]]


def _compare(lengths: dict[str, int], steps: list[Step], *, block_size: int, n_heads: int = 4,
             n_kv: int = 2, scramble: bool = True) -> None:
    g = torch.Generator().manual_seed(7 * sum(lengths.values()) + block_size + n_kv)
    full = {rid: tuple(torch.randn(n, h, D, generator=g) for h in (n_heads, n_kv, n_kv))
            for rid, n in lengths.items()}
    dense = {rid: naive_causal_attention(*qkv) for rid, qkv in full.items()}

    args = _args(n_heads, n_kv)
    num_blocks = sum(-(-n // block_size) for n in lengths.values()) + 8
    bm = BlockManager(num_blocks, block_size)
    if scramble:  # non-contiguous, out-of-order block tables
        bm.allocate("_filler", 3 * block_size)
        bm.free("_filler")
    ref = PagedReferenceBackend(CacheEngine(args, num_blocks, block_size, torch.float32, "cpu"))
    bat = PagedBatchedBackend(CacheEngine(args, num_blocks, block_size, torch.float32, "cpu"))
    done = dict.fromkeys(lengths, 0)
    for step in steps:
        meta = schedule_step(bm, step)
        q, k, v = (torch.cat([full[rid][i][done[rid] : done[rid] + n] for rid, n in step])
                   for i in range(3))
        want = ref.forward(1, q, k, v, meta, scale=D**-0.5)
        got = bat.forward(1, q, k, v, meta, scale=D**-0.5)
        assert got.shape == q.shape and got.dtype == q.dtype and got.device == q.device
        assert torch.isfinite(got).all()
        torch.testing.assert_close(got, want, rtol=0, atol=1e-5)
        row = 0
        for rid, n in step:
            torch.testing.assert_close(got[row : row + n], dense[rid][done[rid] : done[rid] + n],
                                       rtol=1e-5, atol=1e-5)
            row += n
            done[rid] += n
    assert done == lengths


@pytest.mark.parametrize("block_size", [1, 16])
def test_single_prefill(block_size: int) -> None:
    _compare({"a": 23}, [[("a", 23)]], block_size=block_size)


@pytest.mark.parametrize("block_size", [1, 16])
@pytest.mark.parametrize("chunk", [3, 8, 16])
def test_chunked_prefill(block_size: int, chunk: int) -> None:
    n = 37  # not a multiple of the chunk or the block size
    steps = [[("a", min(chunk, n - s))] for s in range(0, n, chunk)]
    _compare({"a": n}, steps, block_size=block_size)


@pytest.mark.parametrize("block_size", [1, 16])
def test_single_token_decodes(block_size: int) -> None:
    _compare({"a": 20}, [[("a", 17)], [("a", 1)], [("a", 1)], [("a", 1)]], block_size=block_size)


@pytest.mark.parametrize("block_size", [1, 16])
def test_batched_decodes_with_very_uneven_contexts(block_size: int) -> None:
    lens = {"a": 3, "b": 70, "c": 17, "d": 1, "e": 33}  # one-token prompt, block edges
    steps: list[Step] = [[(r, n) for r, n in lens.items()]]
    lengths = dict(lens)
    for _ in range(4):
        steps.append([(r, 1) for r in lens])
        for r in lengths:
            lengths[r] += 1
    _compare(lengths, steps, block_size=block_size)


@pytest.mark.parametrize("block_size", [1, 16])
def test_mixed_step_prefill_chunks_with_decodes(block_size: int) -> None:
    steps: list[Step] = [
        [("a", 5), ("b", 12)],
        [("a", 1), ("b", 1), ("c", 9)],  # a new prefill next to two decodes
        [("c", 7), ("a", 1), ("d", 16), ("b", 1)],  # two chunks, decodes in between
        [("d", 3), ("c", 1), ("a", 1), ("b", 1)],
    ]
    lengths = {"a": 8, "b": 15, "c": 17, "d": 19}
    _compare(lengths, steps, block_size=block_size)


@pytest.mark.parametrize("block_size", [1, 16])
def test_multi_token_queries_like_speculative_verification(block_size: int) -> None:
    steps: list[Step] = [[("a", 20), ("b", 6)], [("a", 4), ("b", 1)], [("a", 1), ("b", 5)]]
    _compare({"a": 25, "b": 12}, steps, block_size=block_size)


@pytest.mark.parametrize(("n_heads", "n_kv"), [(4, 4), (4, 2), (4, 1)])
@pytest.mark.parametrize("block_size", [1, 16])
def test_gqa_variants(n_heads: int, n_kv: int, block_size: int) -> None:
    steps: list[Step] = [[("a", 9), ("b", 18)], [("a", 1), ("b", 1), ("c", 4)],
                         [("c", 1), ("a", 1)]]
    _compare({"a": 11, "b": 19, "c": 5}, steps, block_size=block_size, n_heads=n_heads,
             n_kv=n_kv)


def test_contiguous_tables_also_work() -> None:
    _compare({"a": 10, "b": 4}, [[("a", 9), ("b", 4)], [("a", 1)]], block_size=4,
             scramble=False)


def test_empty_step_returns_an_empty_output() -> None:
    args = _args(4, 2)
    bat = PagedBatchedBackend(CacheEngine(args, 4, 4, torch.float32, "cpu"))
    meta = AttentionMetadata.for_paged(query_lens=[], context_lens=[], block_tables=[],
                                       slot_mapping=[])
    q, k = torch.empty(0, 4, D), torch.empty(0, 2, D)
    out = bat.forward(0, q, k, k.clone(), meta, scale=D**-0.5)
    assert out.shape == (0, 4, D)


def test_requires_paged_metadata() -> None:
    bat = PagedBatchedBackend(CacheEngine(_args(4, 2), 4, 4, torch.float32, "cpu"))
    meta = AttentionMetadata.for_prefill([3])
    q = torch.randn(3, 4, D)
    with pytest.raises(ValueError, match="for_paged"):
        bat.forward(0, q, torch.randn(3, 2, D), torch.randn(3, 2, D), meta, scale=1.0)


def test_step_plan_is_built_once_per_step_not_per_layer(monkeypatch: pytest.MonkeyPatch) -> None:
    """Index tensors are prepared on the first layer and reused by the others."""
    from miniserve.attention import batched

    calls = []
    real = batched.build_step_plan
    monkeypatch.setattr(batched, "build_step_plan",
                        lambda *a, **kw: calls.append(1) or real(*a, **kw))
    args = _args(4, 2)
    bm = BlockManager(16, 4)
    bat = PagedBatchedBackend(CacheEngine(args, 16, 4, torch.float32, "cpu"))
    meta = schedule_step(bm, [("a", 6), ("b", 1)])
    q, k = torch.randn(7, 4, D), torch.randn(7, 2, D)
    for layer in range(args.num_layers):
        bat.forward(layer, q, k, k.clone(), meta, scale=D**-0.5)
    assert len(calls) == 1


# ------------------------------------------------------------------ randomised schedules


@st.composite
def _schedules(draw) -> tuple[dict[str, int], list[Step], int, int]:
    """Random valid schedules: each sequence is a list of chunks (prompt chunks, then 1-token
    decodes); step k holds chunk k of every sequence that has one, offset by a random start."""
    block_size = draw(st.sampled_from([1, 3, 16]))
    n_kv = draw(st.sampled_from([1, 2, 4]))
    chunks = draw(st.lists(st.lists(st.integers(1, 12), min_size=1, max_size=4),
                           min_size=1, max_size=4))
    starts = [draw(st.integers(0, 2)) for _ in chunks]
    steps: list[Step] = []
    for k in range(max(s + len(c) for s, c in zip(starts, chunks, strict=True))):
        step = [(f"s{i}", c[k - s]) for i, (s, c) in enumerate(zip(starts, chunks, strict=True))
                if 0 <= k - s < len(c)]
        if step:
            steps.append(step)
    lengths = {f"s{i}": sum(c) for i, c in enumerate(chunks)}
    return lengths, steps, block_size, n_kv


@settings(max_examples=40, deadline=None)
@given(_schedules())
def test_random_schedules_match_the_reference(case) -> None:
    lengths, steps, block_size, n_kv = case
    _compare(lengths, steps, block_size=block_size, n_kv=n_kv)
