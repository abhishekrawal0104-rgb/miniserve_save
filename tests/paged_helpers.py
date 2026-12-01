"""Shared helpers for paged-attention tests: dense reference and step scheduling."""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch

from miniserve.attention.base import AttentionMetadata
from miniserve.kv_cache.block_manager import BlockManager


def naive_causal_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """One full sequence, q [L, Hq, D], k/v [L, Hkv, D]; explicit mask and softmax."""
    length, n_heads, d = q.shape
    group = n_heads // k.shape[1]
    k = k.repeat_interleave(group, dim=1)
    v = v.repeat_interleave(group, dim=1)
    scores = torch.einsum("qhd,khd->hqk", q.double(), k.double()) / math.sqrt(d)
    mask = torch.ones(length, length, dtype=torch.bool).tril()
    scores = scores.masked_fill(~mask, float("-inf"))
    return torch.einsum("hqk,khd->qhd", scores.softmax(-1), v.double()).to(q.dtype)


def schedule_step(
    bm: BlockManager, step: Sequence[tuple[str, int]], device: torch.device | str = "cpu"
) -> AttentionMetadata:
    """Reserve slots for ``n`` new tokens per request and build the step's metadata.

    This is what the P3 model runner will do; tests use it to drive the paged backend.
    """
    query_lens, context_lens, tables, slots = [], [], [], []
    for rid, n in step:
        if rid in bm:
            assert bm.append_slots(rid, n), "test KV pool too small"
        else:
            bm.allocate(rid, n)
        total = bm.num_tokens(rid)
        query_lens.append(n)
        context_lens.append(total)
        tables.append(bm.block_table(rid))
        slots.extend(bm.slot_mapping(rid, total - n, total))
    return AttentionMetadata.for_paged(
        query_lens=query_lens,
        context_lens=context_lens,
        block_tables=tables,
        slot_mapping=slots,
        device=device,
    )
