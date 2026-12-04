"""BlockManager: allocation, append, truncate, free, watermark and invariants."""

from __future__ import annotations

import math

import pytest
from hypothesis import settings
from hypothesis import strategies as st
from hypothesis.stateful import (
    Bundle,
    RuleBasedStateMachine,
    consumes,
    invariant,
    precondition,
    rule,
)

from miniserve.kv_cache.block_manager import BlockAllocationError, BlockManager


def test_allocate_takes_ceil_blocks_and_builds_table() -> None:
    bm = BlockManager(num_blocks=10, block_size=4)
    bm.allocate("a", 9)
    assert len(bm.block_table("a")) == 3
    assert bm.num_tokens("a") == 9
    assert bm.num_free_blocks() == 7
    bm.check_invariants()


def test_zero_token_allocation_holds_no_blocks() -> None:
    bm = BlockManager(num_blocks=2, block_size=4)
    bm.allocate("a", 0)
    assert bm.block_table("a") == [] and bm.num_free_blocks() == 2
    assert bm.append_slots("a", 1) and len(bm.block_table("a")) == 1


def test_append_fills_last_block_before_taking_a_new_one() -> None:
    bm = BlockManager(num_blocks=10, block_size=4)
    bm.allocate("a", 3)
    assert bm.append_slots("a", 1)  # 4 tokens: still one block
    assert len(bm.block_table("a")) == 1
    assert bm.append_slots("a", 1)  # 5 tokens: second block
    assert len(bm.block_table("a")) == 2


def test_failed_append_changes_nothing() -> None:
    bm = BlockManager(num_blocks=2, block_size=4)
    bm.allocate("a", 8)
    table = bm.block_table("a")
    assert bm.append_slots("a", 1) is False
    assert bm.block_table("a") == table and bm.num_tokens("a") == 8
    bm.check_invariants()


def test_truncate_frees_whole_blocks_only_when_empty() -> None:
    bm = BlockManager(num_blocks=10, block_size=4)
    bm.allocate("a", 10)  # blocks: [4, 4, 2]
    bm.truncate("a", 9)  # still needs 3 blocks
    assert len(bm.block_table("a")) == 3 and bm.num_free_blocks() == 7
    bm.truncate("a", 8)  # third block now empty -> freed
    assert len(bm.block_table("a")) == 2 and bm.num_free_blocks() == 8
    bm.truncate("a", 5)  # second block still holds token 4
    assert len(bm.block_table("a")) == 2
    bm.truncate("a", 0)
    assert bm.block_table("a") == [] and bm.num_free_blocks() == 10
    bm.check_invariants()


def test_truncate_keeps_prefix_blocks_in_place() -> None:
    bm = BlockManager(num_blocks=10, block_size=2)
    bm.allocate("a", 7)
    table = bm.block_table("a")
    bm.truncate("a", 3)
    assert bm.block_table("a") == table[:2]


def test_truncate_cannot_grow() -> None:
    bm = BlockManager(num_blocks=10, block_size=4)
    bm.allocate("a", 5)
    with pytest.raises(ValueError, match="truncate"):
        bm.truncate("a", 6)


def test_free_returns_blocks() -> None:
    bm = BlockManager(num_blocks=4, block_size=4)
    bm.allocate("a", 16)
    bm.free("a")
    assert bm.num_free_blocks() == 4 and "a" not in bm


def test_watermark_blocks_admission_but_not_running_appends() -> None:
    bm = BlockManager(num_blocks=10, block_size=1, watermark=0.2)  # keep 2 blocks back
    assert bm.can_allocate("a", 8)
    assert not bm.can_allocate("a", 9)
    bm.allocate("a", 8)
    assert not bm.can_allocate("b", 1)  # only the 2 reserved blocks remain
    assert bm.append_slots("a", 2)  # a running request may use the reserve
    assert bm.num_free_blocks() == 0


def test_allocate_errors() -> None:
    bm = BlockManager(num_blocks=2, block_size=4)
    bm.allocate("a", 4)
    with pytest.raises(ValueError, match="already"):
        bm.allocate("a", 1)
    with pytest.raises(BlockAllocationError):
        bm.allocate("b", 9)
    assert "b" not in bm
    with pytest.raises(KeyError):
        bm.block_table("missing")
    with pytest.raises(KeyError):
        bm.free("missing")


def test_slot_mapping_uses_block_table() -> None:
    bm = BlockManager(num_blocks=8, block_size=4)
    bm.allocate("x", 4)  # occupy a block so "a" gets non-trivial ids
    bm.allocate("a", 6)
    table = bm.block_table("a")
    expected = [table[p // 4] * 4 + p % 4 for p in range(2, 6)]
    assert bm.slot_mapping("a", 2, 6) == expected
    with pytest.raises(ValueError):
        bm.slot_mapping("a", 0, 7)


@pytest.mark.parametrize("bad", [dict(num_blocks=0), dict(block_size=0), dict(watermark=1.0)])
def test_constructor_validation(bad: dict) -> None:
    kwargs = dict(num_blocks=4, block_size=4, watermark=0.0) | bad
    with pytest.raises(ValueError):
        BlockManager(**kwargs)


# ----------------------------------------------------------------------------- random sequences


def _make_machine(block_size: int):
    class BlockManagerMachine(RuleBasedStateMachine):
        """Random allocate/append/truncate/free sequences against a simple length model."""

        requests = Bundle("requests")

        def __init__(self) -> None:
            super().__init__()
            self.bm = BlockManager(num_blocks=12, block_size=block_size, watermark=0.1)
            self.lengths: dict[str, int] = {}
            self.counter = 0

        @rule(target=requests, n=st.integers(0, 40))
        def allocate(self, n: int):
            rid = f"r{self.counter}"
            self.counter += 1
            ok = self.bm.can_allocate(rid, n)
            if ok:
                self.bm.allocate(rid, n)
                self.lengths[rid] = n
            else:
                with pytest.raises(BlockAllocationError):
                    self.bm.allocate(rid, n)
            return rid

        @precondition(lambda self: self.lengths)
        @rule(rid=requests, n=st.integers(1, 20))
        def append(self, rid: str, n: int) -> None:
            if rid not in self.lengths:
                return
            before = self.bm.block_table(rid)
            if self.bm.append_slots(rid, n):
                self.lengths[rid] += n
            else:
                assert self.bm.block_table(rid) == before

        @precondition(lambda self: self.lengths)
        @rule(rid=requests, data=st.data())
        def truncate(self, rid: str, data) -> None:
            if rid not in self.lengths:
                return
            new_len = data.draw(st.integers(0, self.lengths[rid]))
            self.bm.truncate(rid, new_len)
            self.lengths[rid] = new_len

        @rule(rid=consumes(requests))
        def free(self, rid: str) -> None:
            if rid in self.lengths:
                self.bm.free(rid)
                del self.lengths[rid]

        @invariant()
        def invariants_hold(self) -> None:
            self.bm.check_invariants()
            owned = 0
            for rid, n in self.lengths.items():
                assert self.bm.num_tokens(rid) == n
                assert len(self.bm.block_table(rid)) == math.ceil(n / block_size)
                owned += len(self.bm.block_table(rid))
            assert owned + self.bm.num_free_blocks() == 12

    return BlockManagerMachine


TestBlockManagerB1 = _make_machine(1).TestCase
TestBlockManagerB16 = _make_machine(16).TestCase
TestBlockManagerB4 = _make_machine(4).TestCase
for _case in (TestBlockManagerB1, TestBlockManagerB16, TestBlockManagerB4):
    _case.settings = settings(max_examples=60, stateful_step_count=40, deadline=None)
