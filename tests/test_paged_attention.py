"""PagedReferenceBackend equals dense causal attention for chunks, decodes, mixes and GQA."""

from __future__ import annotations

import pytest
import torch

from miniserve.attention.base import AttentionMetadata
from miniserve.attention.reference import PagedReferenceBackend
from miniserve.kv_cache.block_manager import BlockManager
from miniserve.kv_cache.cache_engine import CacheEngine
from miniserve.models.args import ModelArgs, RopeArgs
from tests.paged_helpers import naive_causal_attention, schedule_step

D = 16


def _args(n_heads: int, n_kv: int) -> ModelArgs:
    return ModelArgs(
        architecture="LlamaForCausalLM",
        hidden_size=n_heads * D,
        intermediate_size=8,
        num_layers=2,
        num_heads=n_heads,
        num_kv_heads=n_kv,
        head_dim=D,
        vocab_size=8,
        rms_norm_eps=1e-6,
        max_position_embeddings=1024,
        rope=RopeArgs(rope_type="default", theta=10000.0),
        qkv_bias=False,
        o_bias=False,
        mlp_bias=False,
        tie_word_embeddings=False,
    )


def _run_schedule(
    lengths: dict[str, int],
    steps: list[list[tuple[str, int]]],
    *,
    block_size: int,
    n_heads: int = 4,
    n_kv: int = 2,
    layer: int = 1,
    scramble: bool = True,
) -> None:
    """Feed each sequence's tokens through the paged backend step by step and compare every
    new row with dense causal attention over the full sequence."""
    g = torch.Generator().manual_seed(sum(lengths.values()) + block_size)
    full = {
        rid: (
            torch.randn(n, n_heads, D, generator=g),
            torch.randn(n, n_kv, D, generator=g),
            torch.randn(n, n_kv, D, generator=g),
        )
        for rid, n in lengths.items()
    }
    expected = {rid: naive_causal_attention(*qkv) for rid, qkv in full.items()}

    args = _args(n_heads, n_kv)
    num_blocks = sum(-(-n // block_size) for n in lengths.values()) + 8
    cache = CacheEngine(args, num_blocks, block_size, torch.float32, "cpu")
    bm = BlockManager(num_blocks, block_size)
    if scramble:  # make block tables non-contiguous and out of order
        bm.allocate("_filler", 3 * block_size)
        bm.free("_filler")
    backend = PagedReferenceBackend(cache)
    done = {rid: 0 for rid in lengths}

    for step in steps:
        meta = schedule_step(bm, step)
        q, k, v = (
            torch.cat([full[rid][i][done[rid] : done[rid] + n] for rid, n in step])
            for i in range(3)
        )
        out = backend.forward(layer, q, k, v, meta, scale=D**-0.5)
        row = 0
        for rid, n in step:
            want = expected[rid][done[rid] : done[rid] + n]
            torch.testing.assert_close(out[row : row + n], want, rtol=1e-5, atol=1e-5)
            row += n
            done[rid] += n
    assert done == lengths


@pytest.mark.parametrize("block_size", [1, 16])
def test_single_prefill(block_size: int) -> None:
    _run_schedule({"a": 37}, [[("a", 37)]], block_size=block_size)


@pytest.mark.parametrize("block_size", [1, 16])
@pytest.mark.parametrize("chunk", [3, 8, 16])
def test_prefill_in_chunks(block_size: int, chunk: int) -> None:
    n = 41
    steps = [[("a", min(chunk, n - s))] for s in range(0, n, chunk)]
    _run_schedule({"a": n}, steps, block_size=block_size)


@pytest.mark.parametrize("block_size", [1, 16])
def test_batched_decodes_for_five_sequences(block_size: int) -> None:
    prompts = {"a": 1, "b": 5, "c": 16, "d": 17, "e": 33}
    decode_steps = 6
    lengths = {rid: n + decode_steps for rid, n in prompts.items()}
    steps = [[(rid, n) for rid, n in prompts.items()]]  # batched prefill
    steps += [[(rid, 1) for rid in prompts] for _ in range(decode_steps)]
    _run_schedule(lengths, steps, block_size=block_size)


@pytest.mark.parametrize("block_size", [1, 16])
def test_mixed_step_prefill_chunk_with_decodes(block_size: int) -> None:
    lengths = {"long": 30, "x": 9, "y": 4}
    steps = [
        [("x", 6), ("y", 2)],
        [("x", 1), ("y", 1), ("long", 10)],  # decodes + first chunk
        [("x", 1), ("y", 1), ("long", 10)],
        [("x", 1), ("long", 10)],
    ]
    _run_schedule(lengths, steps, block_size=block_size)


@pytest.mark.parametrize(("n_heads", "n_kv"), [(4, 4), (4, 2), (4, 1)])
def test_gqa_variants(n_heads: int, n_kv: int) -> None:
    steps = [[("a", 7)], [("a", 1)], [("a", 5)]]
    _run_schedule({"a": 13}, steps, block_size=4, n_heads=n_heads, n_kv=n_kv)


def test_multi_token_query_like_speculative_verification() -> None:
    # 12-token prompt, then a 5-token verification step (k + 1 with k = 4), then 1 decode.
    _run_schedule({"a": 18}, [[("a", 12)], [("a", 5)], [("a", 1)]], block_size=4)


def test_contiguous_tables_also_work() -> None:
    _run_schedule({"a": 20}, [[("a", 9)], [("a", 11)]], block_size=4, scramble=False)


def test_for_paged_metadata_layout() -> None:
    meta = AttentionMetadata.for_paged(
        query_lens=[3, 1],
        context_lens=[3, 9],
        block_tables=[[5], [2, 7, 1]],
        slot_mapping=[20, 21, 22, 4],
    )
    assert meta.query_start_loc.tolist() == [0, 3, 4]
    assert meta.positions().tolist() == [0, 1, 2, 8]
    assert meta.block_tables.shape == (2, 3)
    assert meta.block_tables[1].tolist() == [2, 7, 1]
    assert meta.slot_mapping.tolist() == [20, 21, 22, 4]


def test_paged_backend_requires_paged_metadata() -> None:
    cache = CacheEngine(_args(4, 2), 4, 4, torch.float32, "cpu")
    meta = AttentionMetadata.for_prefill([2])
    x = torch.randn(2, 4, D)
    kv = torch.randn(2, 2, D)
    with pytest.raises(ValueError, match="slot_mapping"):
        PagedReferenceBackend(cache).forward(0, x, kv, kv, meta, scale=1.0)
