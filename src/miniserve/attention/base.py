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

``for_paged`` also keeps the step's lengths and block tables as host-side tuples (``host``), so a
backend can plan tensor shapes on the CPU without reading device tensors back (which waits for
the GPU). ``plan_cache`` lets a backend build its per-step index tensors once, on the first
layer, and reuse them in every other layer of the same step.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

import torch


@dataclass(frozen=True)
class HostLayout:
    """The step's layout as plain Python values (CPU), in sequence order."""

    query_lens: tuple[int, ...]
    context_lens: tuple[int, ...]
    block_tables: tuple[tuple[int, ...], ...]


@dataclass
class AttentionMetadata:
    query_start_loc: torch.Tensor  # [S + 1] int64, cumulative query lengths starting at 0
    query_lens: torch.Tensor  # [S] int64, new tokens per sequence in this step
    context_lens: torch.Tensor  # [S] int64, tokens attended to, including the new ones
    block_tables: torch.Tensor | None = None  # [S, max_blocks] int64, padded with 0
    slot_mapping: torch.Tensor | None = None  # [T] int64, cache slot per new token, from P2
    host: HostLayout | None = None  # set by for_paged
    plan_cache: dict[Any, Any] = field(default_factory=dict, repr=False, compare=False)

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

    @classmethod
    def for_paged(
        cls,
        *,
        query_lens: Sequence[int],
        context_lens: Sequence[int],
        block_tables: Sequence[Sequence[int]],
        slot_mapping: Sequence[int],
        device: torch.device | str = "cpu",
    ) -> AttentionMetadata:
        """Metadata for a step served from the paged KV cache.

        ``context_lens`` include this step's new tokens. Block tables are padded with 0 to the
        longest table; entries past ``ceil(context_len / B)`` are never read.
        """
        if not len(query_lens) == len(context_lens) == len(block_tables):
            raise ValueError("query_lens, context_lens and block_tables must align")
        if sum(query_lens) != len(slot_mapping):
            raise ValueError("slot_mapping needs one slot per new token")
        lens = torch.tensor(list(query_lens), dtype=torch.int64, device=device)
        start = torch.zeros(len(query_lens) + 1, dtype=torch.int64, device=device)
        start[1:] = torch.cumsum(lens, dim=0)
        width = max((len(t) for t in block_tables), default=0)
        tables = torch.zeros(len(block_tables), width, dtype=torch.int64, device=device)
        for i, table in enumerate(block_tables):
            tables[i, : len(table)] = torch.tensor(list(table), dtype=torch.int64)
        return cls(
            query_start_loc=start,
            query_lens=lens,
            context_lens=torch.tensor(list(context_lens), dtype=torch.int64, device=device),
            block_tables=tables,
            slot_mapping=torch.tensor(list(slot_mapping), dtype=torch.int64, device=device),
            host=HostLayout(tuple(query_lens), tuple(context_lens),
                            tuple(tuple(t) for t in block_tables)),
        )

    def positions(self) -> torch.Tensor:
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
