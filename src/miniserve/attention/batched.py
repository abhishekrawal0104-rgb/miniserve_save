"""PagedBatchedBackend: paged attention for a whole step in a few batched tensor ops.

Same contract and results as ``PagedReferenceBackend`` (the oracle, ARCHITECTURE §5.4), without
its per-sequence Python loop. A step's sequences are split into two groups, so short decodes
are never padded to the length of a long prefill chunk:

- decode group: ``query_len == 1``;
- chunk group: ``query_len > 1`` (prefill chunks, multi-token queries).

Once per step (first layer), from the host-side layout in the metadata, each group gets
(G sequences, Q = longest query, L = longest context in the group):

- ``slots [G, L]``: cache slot of every key position, padded with slot 0;
- ``mask [G, 1, Q, L]``: key ``p`` is visible to query ``j`` iff ``p < context_len`` and
  ``p <= context_len - query_len + j`` (causal, bottom-right aligned, as in the reference);
- ``rows [G, Q]``: each query's row in the flattened step (padded rows point at row 0), plus
  the flat indices of the valid rows.

These are built on the CPU and copied to the device in one transfer. Per layer: write the new
K/V into the cache (exactly as the reference does), gather K/V for the whole group with one
index op each, gather the queries, run one SDPA call (``enable_gqa``) and copy the valid rows
out. Padded keys are masked out; padded query rows are computed and dropped. Every query row
keeps key 0 visible, so no row is fully masked (which would give NaN).

Temporary memory per layer and group: the gathered K and V, ``2 * G * L * Hkv * D`` elements,
plus the mask; the persistent KV cache is not touched.

Kernel choice (``engine.attention_kernel``): ``default`` lets PyTorch pick (on a T4 with a mask
and grouped-query heads only the math kernel qualifies). ``efficient`` expands K/V to the query
heads (``G * L * Hq * D`` elements each) and forces the memory-efficient fused kernel, which
needs equal head counts; where that kernel cannot run, forward raises instead of falling back.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import accumulate

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from miniserve.attention.base import AttentionMetadata, HostLayout
from miniserve.kv_cache.cache_engine import CacheEngine

# engine.attention_kernel -> the SDPA kernel forced for it ("default" forces nothing)
FORCED_KERNELS = {"efficient": SDPBackend.EFFICIENT_ATTENTION}


@dataclass(frozen=True)
class GroupPlan:
    slots: torch.Tensor  # [G, L] int64
    mask: torch.Tensor  # [G, 1, Q, L] bool
    rows: torch.Tensor  # [G, Q] int64, query row per (sequence, query position)
    valid_idx: torch.Tensor  # [N] int64, flat positions in [G * Q] that are real queries
    valid_rows: torch.Tensor  # [N] int64, their rows in the step's output
    all_valid: bool  # every (sequence, position) is real (always true for decodes)


@dataclass(frozen=True)
class StepPlan:
    groups: tuple[GroupPlan, ...]


def _group_tensors(
    seqs: list[int], starts: list[int], host: HostLayout, block_size: int
) -> list[torch.Tensor]:
    """CPU tensors [slots, mask (as int64), rows, valid_idx, valid_rows] for one group."""
    qlens = torch.tensor([host.query_lens[s] for s in seqs])
    clens = torch.tensor([host.context_lens[s] for s in seqs])
    q_max, l_max = int(qlens.max()), int(clens.max())
    width = max(len(host.block_tables[s]) for s in seqs)
    tables = torch.tensor([list(host.block_tables[s]) + [0] * (width - len(host.block_tables[s]))
                           for s in seqs], dtype=torch.int64)
    pos = torch.arange(l_max)
    slots = tables[:, pos // block_size] * block_size + pos % block_size
    j = torch.arange(q_max)
    q_pos = clens[:, None] - qlens[:, None] + j[None, :]  # absolute position of each query
    mask = (pos[None, None, :] <= q_pos[:, :, None]) & (pos[None, None, :] < clens[:, None, None])
    valid = j[None, :] < qlens[:, None]
    rows = torch.where(valid, torch.tensor([starts[s] for s in seqs])[:, None] + j[None, :], 0)
    valid_idx = valid.flatten().nonzero().squeeze(1)
    return [slots, mask[:, None].to(torch.int64), rows, valid_idx, rows.flatten()[valid_idx]]


def build_step_plan(host: HostLayout, block_size: int, device: torch.device) -> StepPlan:
    """Index tensors for every group of the step, moved to ``device`` in one transfer."""
    starts = [0, *accumulate(host.query_lens)]
    decodes = [s for s, n in enumerate(host.query_lens) if n == 1]
    chunks = [s for s, n in enumerate(host.query_lens) if n > 1]
    groups = [g for g in (decodes, chunks) if g]
    parts = [_group_tensors(g, starts, host, block_size) for g in groups]
    flat = [t for p in parts for t in p]
    packed = torch.cat([t.reshape(-1) for t in flat])
    if device.type == "cuda":
        packed = packed.pin_memory().to(device, non_blocking=True)
    else:
        packed = packed.to(device)
    views, offset = [], 0
    for t in flat:
        views.append(packed[offset : offset + t.numel()].view(t.shape))
        offset += t.numel()
    plans = []
    for k in range(len(groups)):
        slots, mask, rows, valid_idx, valid_rows = views[5 * k : 5 * k + 5]
        plans.append(GroupPlan(slots, mask.bool(), rows, valid_idx, valid_rows,
                               all_valid=valid_idx.numel() == rows.numel()))
    return StepPlan(tuple(plans))


class PagedBatchedBackend:
    def __init__(self, cache: CacheEngine, kernel: str = "default") -> None:
        if kernel != "default" and kernel not in FORCED_KERNELS:
            raise ValueError(f"unknown attention kernel {kernel!r}")
        self.cache = cache
        self.kernel = kernel
        self.name = "paged_batched" if kernel == "default" else f"paged_batched_{kernel}"

    def forward(
        self,
        layer_idx: int,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        meta: AttentionMetadata,
        scale: float,
    ) -> torch.Tensor:
        if meta.slot_mapping is None or meta.block_tables is None or meta.host is None:
            raise ValueError(
                "PagedBatchedBackend needs slot_mapping, block_tables and the host layout "
                "(build metadata with AttentionMetadata.for_paged)"
            )
        self.cache.write_kv(layer_idx, k, v, meta.slot_mapping)
        out = torch.empty_like(q)
        if q.shape[0] == 0:
            return out
        key = ("paged_batched", self.cache.block_size, q.device)
        plan = meta.plan_cache.get(key)
        if plan is None:
            plan = build_step_plan(meta.host, self.cache.block_size, q.device)
            meta.plan_cache[key] = plan
        flat_k, flat_v = self.cache.flat(layer_idx)
        n_heads, head_dim = q.shape[1], q.shape[2]
        for g in plan.groups:
            ks = flat_k[g.slots].to(q.dtype).transpose(1, 2)  # [G, Hkv, L, D]
            vs = flat_v[g.slots].to(q.dtype).transpose(1, 2)
            qs = q[g.rows].transpose(1, 2)  # [G, Hq, Q, D]
            o = self._attend(qs, ks, vs, g.mask, scale)
            o = o.transpose(1, 2).reshape(-1, n_heads, head_dim)  # [G * Q, Hq, D]
            if g.all_valid:
                out[g.valid_rows] = o
            else:
                out[g.valid_rows] = o[g.valid_idx]
        return out

    def _attend(self, q, k, v, mask, scale):
        if self.kernel == "default":
            return F.scaled_dot_product_attention(q, k, v, attn_mask=mask, scale=scale,
                                                  enable_gqa=True)
        group = q.shape[1] // k.shape[1]  # the fused kernels need as many K/V heads as Q heads
        k, v = k.repeat_interleave(group, dim=1), v.repeat_interleave(group, dim=1)
        try:
            with sdpa_kernel([FORCED_KERNELS[self.kernel]]):
                return F.scaled_dot_product_attention(q, k, v, attn_mask=mask, scale=scale)
        except RuntimeError as exc:
            raise RuntimeError(
                f"attention_kernel {self.kernel!r} is not available here ({q.device}, "
                f"{q.dtype}); no fallback is used: {str(exc).splitlines()[0]}"
            ) from exc
