"""DenseCausalBackend: per-sequence causal attention with no KV cache.

Used for correctness against transformers in P1. Each sequence's tokens attend only to earlier
tokens of the same sequence. The paged backend that reads cached K/V arrives in P2.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from miniserve.attention.base import AttentionMetadata


class DenseCausalBackend:
    name = "dense"

    def forward(
        self,
        layer_idx: int,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        meta: AttentionMetadata,
        scale: float,
    ) -> torch.Tensor:
        if not torch.equal(meta.query_lens, meta.context_lens):
            raise ValueError(
                "DenseCausalBackend has no KV cache: every sequence needs context_len == "
                "query_len (use the paged backend for decodes and chunked prefill)"
            )
        group = q.shape[1] // k.shape[1]  # query heads per KV head (grouped-query attention)
        out = torch.empty_like(q)
        starts = meta.query_start_loc.tolist()
        for start, end in zip(starts[:-1], starts[1:], strict=True):
            qs = q[start:end].transpose(0, 1)  # [Hq, L, D]
            ks = k[start:end].repeat_interleave(group, dim=1).transpose(0, 1)
            vs = v[start:end].repeat_interleave(group, dim=1).transpose(0, 1)
            o = F.scaled_dot_product_attention(qs, ks, vs, is_causal=True, scale=scale)
            out[start:end] = o.transpose(0, 1)
        return out
