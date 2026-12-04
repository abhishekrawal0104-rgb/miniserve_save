"""BlockManager: which KV-cache blocks each request owns (ARCHITECTURE §5.2).

The KV pool is ``num_blocks`` fixed-size blocks of ``block_size`` (B) token slots. A request's
*block table* lists its blocks in order: token at position ``p`` lives in block
``table[p // B]`` at offset ``p % B``, i.e. global slot ``table[p // B] * B + p % B``. Blocks
need not be contiguous, so memory is never fragmented: any free block can serve any request,
and a request wastes at most ``B - 1`` slots (in its last block).

Bookkeeping only: no tensors live here (see ``cache_engine.py``). Requests are keyed by id;
there is no prefix sharing in v1, so every block has exactly one owner.

Watermark: ``watermark * num_blocks`` blocks are held back from *new admissions* so that running
requests can keep growing without being preempted immediately. Appends for running requests may
use those blocks (the reserve exists for them).
"""

from __future__ import annotations

import math
from collections.abc import Hashable
from dataclasses import dataclass, field

RequestId = Hashable


class BlockAllocationError(RuntimeError):
    """Not enough free blocks for an allocation."""


@dataclass
class _Allocation:
    num_tokens: int
    blocks: list[int] = field(default_factory=list)


class BlockManager:
    def __init__(self, num_blocks: int, block_size: int, watermark: float = 0.0) -> None:
        if num_blocks < 1:
            raise ValueError(f"num_blocks must be >= 1, got {num_blocks}")
        if block_size < 1:
            raise ValueError(f"block_size must be >= 1, got {block_size}")
        if not 0.0 <= watermark < 1.0:
            raise ValueError(f"watermark must be in [0, 1), got {watermark}")
        self.num_blocks = num_blocks
        self.block_size = block_size
        self.watermark_blocks = int(watermark * num_blocks)
        # LIFO stack: deterministic, and the most recently freed block is reused first.
        self._free: list[int] = list(range(num_blocks - 1, -1, -1))
        self._allocs: dict[RequestId, _Allocation] = {}

    # ------------------------------------------------------------------ queries

    def __contains__(self, rid: RequestId) -> bool:
        return rid in self._allocs

    def blocks_needed(self, n_tokens: int) -> int:
        return math.ceil(n_tokens / self.block_size)

    def num_free_blocks(self) -> int:
        return len(self._free)

    def num_tokens(self, rid: RequestId) -> int:
        return self._get(rid).num_tokens

    def block_table(self, rid: RequestId) -> list[int]:
        return list(self._get(rid).blocks)

    def slot_mapping(self, rid: RequestId, start: int, end: int) -> list[int]:
        """Global cache slots for positions ``[start, end)`` of a request."""
        alloc = self._get(rid)
        if not 0 <= start <= end <= alloc.num_tokens:
            raise ValueError(f"positions [{start}, {end}) outside 0..{alloc.num_tokens}")
        b = self.block_size
        return [alloc.blocks[p // b] * b + p % b for p in range(start, end)]

    def can_allocate(self, rid: RequestId, n_tokens: int) -> bool:
        """Can a *new* request with ``n_tokens`` be admitted without touching the watermark?"""
        if rid in self._allocs:
            return False
        return self.blocks_needed(n_tokens) <= len(self._free) - self.watermark_blocks

    # ------------------------------------------------------------------ mutations

    def allocate(self, rid: RequestId, n_tokens: int) -> None:
        """Reserve slots for the first ``n_tokens`` of a new request."""
        if rid in self._allocs:
            raise ValueError(f"request {rid!r} is already allocated")
        if n_tokens < 0:
            raise ValueError(f"n_tokens must be >= 0, got {n_tokens}")
        if not self.can_allocate(rid, n_tokens):
            raise BlockAllocationError(
                f"request {rid!r} needs {self.blocks_needed(n_tokens)} blocks; "
                f"{len(self._free)} free, {self.watermark_blocks} held back by the watermark"
            )
        alloc = _Allocation(num_tokens=n_tokens)
        alloc.blocks = [self._free.pop() for _ in range(self.blocks_needed(n_tokens))]
        self._allocs[rid] = alloc

    def append_slots(self, rid: RequestId, n: int) -> bool:
        """Grow a running request by ``n`` tokens. All or nothing: False changes nothing."""
        if n < 0:
            raise ValueError(f"n must be >= 0, got {n}")
        alloc = self._get(rid)
        extra = self.blocks_needed(alloc.num_tokens + n) - len(alloc.blocks)
        if extra > len(self._free):
            return False
        alloc.blocks.extend(self._free.pop() for _ in range(extra))
        alloc.num_tokens += n
        return True

    def truncate(self, rid: RequestId, new_len: int) -> None:
        """Shrink to ``new_len`` tokens (speculative rollback); frees blocks that become empty."""
        alloc = self._get(rid)
        if not 0 <= new_len <= alloc.num_tokens:
            raise ValueError(f"cannot truncate {rid!r} from {alloc.num_tokens} to {new_len}")
        keep = self.blocks_needed(new_len)
        while len(alloc.blocks) > keep:
            self._free.append(alloc.blocks.pop())
        alloc.num_tokens = new_len

    def free(self, rid: RequestId) -> None:
        alloc = self._allocs.pop(rid) if rid in self._allocs else None
        if alloc is None:
            raise KeyError(f"request {rid!r} has no allocation")
        self._free.extend(reversed(alloc.blocks))

    # ------------------------------------------------------------------ checks

    def check_invariants(self) -> None:
        """Raise AssertionError if the bookkeeping is inconsistent (used by tests)."""
        owned = [b for a in self._allocs.values() for b in a.blocks]
        assert len(owned) == len(set(owned)), "a block is owned by two requests"
        assert len(self._free) == len(set(self._free)), "duplicate block in the free list"
        assert not set(owned) & set(self._free), "a block is both owned and free"
        assert sorted(owned + self._free) == list(range(self.num_blocks)), "blocks lost"
        for rid, a in self._allocs.items():
            assert len(a.blocks) == self.blocks_needed(a.num_tokens), f"table size for {rid!r}"

    def _get(self, rid: RequestId) -> _Allocation:
        try:
            return self._allocs[rid]
        except KeyError:
            raise KeyError(f"request {rid!r} has no allocation") from None
