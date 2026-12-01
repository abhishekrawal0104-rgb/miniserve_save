"""PagedReferenceBackend: attention over the paged KV cache in plain PyTorch (ARCHITECTURE §5.4).

One code path serves prefill chunks, decodes and multi-token (speculative) queries:

1. scatter this step's new K/V into their cache slots (``slot_mapping``);
2. per sequence, gather K/V for positions ``[0, context_len)`` through its block table;
3. attend the ``query_len`` new queries to them. New query ``i`` sits at absolute position
   ``context_len - query_len + i`` and may see keys at positions ``<=`` that.

The gather copies every sequence's whole context each step, which is the main cost of this
reference path; a fused kernel (Triton, optional later) reads blocks in place instead.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from miniserve.attention.base import AttentionMetadata
from miniserve.kv_cache.cache_engine import CacheEngine


class PagedReferenceBackend:
    name = "paged_reference"

    def __init__(self, cache: CacheEngine) -> None:
        self.cache = cache

    def forward(
        self,
        layer_idx: int,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        meta: AttentionMetadata,
        scale: float,
    ) -> torch.Tensor:
        if meta.slot_mapping is None or meta.block_tables is None:
            raise ValueError(
                "PagedReferenceBackend needs slot_mapping and block_tables "
                "(build metadata with AttentionMetadata.for_paged)"
            )
        self.cache.write_kv(layer_idx, k, v, meta.slot_mapping)
        flat_k, flat_v = self.cache.flat(layer_idx)
        block_size = self.cache.block_size
        group = q.shape[1] // k.shape[1]
        out = torch.empty_like(q)

        starts = meta.query_start_loc.tolist()
        for s, (qlen, clen) in enumerate(
            zip(meta.query_lens.tolist(), meta.context_lens.tolist(), strict=True)
        ):
            pos = torch.arange(clen, device=q.device)
            slots = meta.block_tables[s, pos // block_size] * block_size + pos % block_size
            ks = flat_k[slots].to(q.dtype).repeat_interleave(group, dim=1).transpose(0, 1)
            vs = flat_v[slots].to(q.dtype).repeat_interleave(group, dim=1).transpose(0, 1)
            qs = q[starts[s] : starts[s + 1]].transpose(0, 1)  # [Hq, qlen, D]
            # Bottom-right aligned causal mask (SDPA's is_causal is top-left aligned).
            q_pos = clen - qlen + torch.arange(qlen, device=q.device)
            mask = pos[None, :] <= q_pos[:, None]  # [qlen, clen]
            o = F.scaled_dot_product_attention(qs, ks, vs, attn_mask=mask, scale=scale)
            out[starts[s] : starts[s + 1]] = o.transpose(0, 1)
        return out
