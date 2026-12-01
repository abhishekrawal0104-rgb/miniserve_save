"""DenseCausalBackend: per-sequence causal attention over a flattened token-major batch."""

from __future__ import annotations

import math

import pytest
import torch

from miniserve.attention.base import AttentionMetadata
from miniserve.attention.dense import DenseCausalBackend


def _naive_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """One sequence, q [L, Hq, D], k/v [L, Hkv, D], explicit mask and softmax."""
    length, n_heads, d = q.shape
    group = n_heads // k.shape[1]
    k = k.repeat_interleave(group, dim=1)
    v = v.repeat_interleave(group, dim=1)
    scores = torch.einsum("qhd,khd->hqk", q, k) / math.sqrt(d)
    mask = torch.ones(length, length, dtype=torch.bool).tril()
    scores = scores.masked_fill(~mask, float("-inf"))
    return torch.einsum("hqk,khd->qhd", scores.softmax(-1), v)


def test_metadata_for_prefill() -> None:
    meta = AttentionMetadata.for_prefill([5, 1, 3])
    assert meta.query_start_loc.tolist() == [0, 5, 6, 9]
    assert meta.query_lens.tolist() == [5, 1, 3]
    assert meta.context_lens.tolist() == [5, 1, 3]
    assert meta.num_seqs == 3 and meta.num_tokens == 9
    assert meta.block_tables is None and meta.slot_mapping is None


def test_metadata_positions_restart_per_sequence() -> None:
    meta = AttentionMetadata.for_prefill([3, 2])
    assert meta.prefill_positions().tolist() == [0, 1, 2, 0, 1]


@pytest.mark.parametrize(("n_heads", "n_kv"), [(4, 4), (4, 2), (4, 1)])
def test_dense_matches_naive_on_mixed_lengths(n_heads: int, n_kv: int) -> None:
    lens = [5, 1, 12, 3]
    meta = AttentionMetadata.for_prefill(lens)
    g = torch.Generator().manual_seed(0)
    t, d = sum(lens), 16
    q = torch.randn(t, n_heads, d, generator=g)
    k = torch.randn(t, n_kv, d, generator=g)
    v = torch.randn(t, n_kv, d, generator=g)

    out = DenseCausalBackend().forward(0, q, k, v, meta, scale=d**-0.5)

    assert out.shape == q.shape
    starts = meta.query_start_loc.tolist()
    for s, e in zip(starts[:-1], starts[1:], strict=True):
        torch.testing.assert_close(out[s:e], _naive_attention(q[s:e], k[s:e], v[s:e]))


def test_sequences_do_not_attend_to_each_other() -> None:
    meta = AttentionMetadata.for_prefill([4, 4])
    q = torch.randn(8, 2, 8)
    k = torch.randn(8, 2, 8)
    v = torch.randn(8, 2, 8)
    out1 = DenseCausalBackend().forward(0, q, k, v, meta, scale=8**-0.5)
    v2 = v.clone()
    v2[:4] += 100.0  # change only the first sequence
    out2 = DenseCausalBackend().forward(0, q, k, v2, meta, scale=8**-0.5)
    torch.testing.assert_close(out1[4:], out2[4:])


def test_dense_rejects_cached_context() -> None:
    meta = AttentionMetadata(
        query_start_loc=torch.tensor([0, 1]),
        query_lens=torch.tensor([1]),
        context_lens=torch.tensor([10]),  # a decode step: needs a KV cache (P2)
    )
    x = torch.randn(1, 2, 8)
    with pytest.raises(ValueError, match="cache"):
        DenseCausalBackend().forward(0, x, x, x, meta, scale=1.0)
