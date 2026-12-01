"""Attention metadata and the backend protocol.

The model runs on a flattened, token-major batch: the new tokens of every sequence in a step
are concatenated into one tensor of length T, with no padding. ``AttentionMetadata`` tells a
backend where each sequence starts and how much context it has.

For sequence ``s``:
- its new tokens are rows ``query_start_loc[s] : query_start_loc[s + 1]`` (``query_lens[s]``);
- ``context_lens[s]`` is the total length attended to, *including* the new tokens. A plain
  prefill has ``context_len == query_len``; a decode has ``query_len == 1`` and a longer
  context, which only a cache-backed backend (P2) can serve.

``block_tables`` and ``slot_mapping`` stay ``None`` until the paged KV cache exists (P2).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

import torch


@dataclass
class AttentionMetadata:
    query_start_loc: torch.Tensor  # [S + 1] int64, cumulative query lengths starting at 0
    query_lens: torch.Tensor  # [S] int64, new tokens per sequence in this step
    context_lens: torch.Tensor  # [S] int64, tokens attended to, including the new ones
    block_tables: torch.Tensor | None = None  # [S, max_blocks] int32, filled from P2
    slot_mapping: torch.Tensor | None = None  # [T] int64, cache slot per new token, from P2

    @property
    def num_seqs(self) -> int:
        return int(self.query_lens.numel())

    @property
    def num_tokens(self) -> int:
        return int(self.query_start_loc[-1].item())

    @classmethod
    def for_prefill(
        cls, seq_lens: Sequence[int], device: torch.device | str = "cpu"
    ) -> AttentionMetadata:
        """Metadata for whole-prompt prefills with no cached context."""
        lens = torch.tensor(list(seq_lens), dtype=torch.int64, device=device)
        start = torch.zeros(len(seq_lens) + 1, dtype=torch.int64, device=device)
        start[1:] = torch.cumsum(lens, dim=0)
        return cls(query_start_loc=start, query_lens=lens, context_lens=lens.clone())

    def prefill_positions(self) -> torch.Tensor:
        """Absolute positions [T] of the new tokens: context_len - query_len + 0, 1, ..."""
        first = self.context_lens - self.query_lens  # position of each sequence's first new token
        offsets = torch.arange(self.num_tokens, device=self.query_lens.device)
        offsets = offsets - torch.repeat_interleave(self.query_start_loc[:-1], self.query_lens)
        return torch.repeat_interleave(first, self.query_lens) + offsets


class AttentionBackend(Protocol):
    """Computes attention for the flattened batch described by ``meta``."""

    def forward(
        self,
        layer_idx: int,
        q: torch.Tensor,  # [T, Hq, D], RoPE already applied
        k: torch.Tensor,  # [T, Hkv, D], RoPE already applied
        v: torch.Tensor,  # [T, Hkv, D]
        meta: AttentionMetadata,
        scale: float,
    ) -> torch.Tensor:  # [T, Hq, D]
        ...
