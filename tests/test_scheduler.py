"""Scheduler step algorithm (ARCHITECTURE §6.2) with fake execution: no model involved."""

from __future__ import annotations

import pytest

from miniserve.clock import ManualClock
from miniserve.config import SchedulerConfig
from miniserve.kv_cache.block_manager import BlockManager
from miniserve.scheduler.policies import FCFSPolicy
from miniserve.scheduler.request import Request, RequestStatus
from miniserve.scheduler.scheduler import Scheduler, SchedulerOutput

TOKEN = 7


def _scheduler(
    *, max_num_seqs: int = 8, budget: int = 16, num_blocks: int = 64, block_size: int = 4,
    chunked: bool = True, watermark: float = 0.0, max_model_len: int = 1024,
) -> Scheduler:
    cfg = SchedulerConfig(
        max_num_seqs=max_num_seqs,
        max_num_batched_tokens=budget,
        chunked_prefill=chunked,
        watermark=watermark,
    )
    bm = BlockManager(num_blocks, block_size, watermark)
    return Scheduler(cfg, bm, FCFSPolicy(), max_model_len=max_model_len, clock=ManualClock())


def _add(s: Scheduler, rid: str, n_prompt: int, max_new: int = 4, **kw) -> Request:
    req = Request(request_id=rid, prompt_ids=[1] * n_prompt, max_new_tokens=max_new, **kw)
    s.add(req)
    return req


def _fake_execute(s: Scheduler, out: SchedulerOutput) -> list[Request]:
    """Pretend the model ran: every request whose chunk completes samples TOKEN."""
    samples = {
        x.request.request_id: (TOKEN, None)
        for x in out.scheduled
        if x.request.num_computed_tokens + x.num_tokens == x.request.num_tokens
    }
    return s.update(out, samples)


def _plan(out: SchedulerOutput) -> list[tuple[str, int]]:
    return [(x.request.request_id, x.num_tokens) for x in out.scheduled]


def _run_to_completion(s: Scheduler, max_steps: int = 1000) -> list[SchedulerOutput]:
    outs = []
    for _ in range(max_steps):
        if not s.has_unfinished():
            return outs
        out = s.schedule()
        outs.append(out)
        _fake_execute(s, out)
    raise AssertionError("did not finish")


def test_prompt_is_chunked_to_the_budget() -> None:
    s = _scheduler(budget=8)
    a = _add(s, "a", 20)
    plans = [_plan(s.schedule()) for _ in range(1)]
    assert plans == [[("a", 8)]]
    assert a.status is RequestStatus.PREFILLING


def test_decodes_go_first_and_budget_is_shared() -> None:
    s = _scheduler(budget=8)
    _add(s, "a", 3)
    _fake_execute(s, s.schedule())  # a: prefill 3 -> first token -> decoding
    _add(s, "b", 20)
    out = s.schedule()
    assert _plan(out) == [("a", 1), ("b", 7)]
    assert out.num_decode_tokens == 1 and out.num_prefill_tokens == 7


def test_budget_never_exceeded_and_everything_finishes() -> None:
    s = _scheduler(budget=10, max_num_seqs=3)
    reqs = [_add(s, f"r{i}", n, max_new=5) for i, n in enumerate([1, 9, 23, 4, 17])]
    for out in _run_to_completion(s):
        assert out.num_prefill_tokens + out.num_decode_tokens <= 10
        assert len(out.scheduled) <= 3
    assert all(r.status is RequestStatus.FINISHED for r in reqs)
    assert all(r.output_ids == [TOKEN] * 5 for r in reqs)
    assert s.block_manager.num_free_blocks() == 64


def test_max_num_seqs_limits_running() -> None:
    s = _scheduler(max_num_seqs=2, budget=64)
    for i in range(4):
        _add(s, f"r{i}", 3)
    assert [rid for rid, _ in _plan(s.schedule())] == ["r0", "r1"]


def test_head_of_line_blocking_with_running_request() -> None:
    s = _scheduler(num_blocks=5, block_size=4, budget=64)
    _add(s, "big", 15, max_new=2)  # 4 blocks
    _fake_execute(s, s.schedule())
    _add(s, "r0", 8)  # needs 2 blocks: only 1 free
    _add(s, "r1", 1)  # needs 1 block: would fit, but must not jump ahead of r0
    out = s.schedule()
    assert _plan(out) == [("big", 1)]


def test_watermark_holds_back_admission() -> None:
    def scheduled_after(b_prompt: int) -> list[tuple[str, int]]:
        s = _scheduler(num_blocks=10, block_size=1, budget=64, watermark=0.2)  # keep 2 back
        _add(s, "a", 5, max_new=1)
        _add(s, "b", b_prompt, max_new=1)
        return _plan(s.schedule())

    assert scheduled_after(4) == [("a", 5)]  # 5 free - 2 reserved < 4
    assert scheduled_after(3) == [("a", 5), ("b", 3)]


def test_preemption_picks_latest_arrival_and_recomputes() -> None:
    s = _scheduler(num_blocks=4, block_size=2, budget=64)  # 8 token slots
    a = _add(s, "a", 3, max_new=4)  # up to 6 computed tokens = 3 blocks
    b = _add(s, "b", 3, max_new=4)
    _fake_execute(s, s.schedule())  # both prefilled: 2 blocks each, pool full
    _fake_execute(s, s.schedule())  # both decode position 3 inside their 2nd block
    out = s.schedule()  # a needs a 3rd block -> preempt b, the latest arrival
    assert [r.request_id for r in out.preempted] == ["b"]
    assert _plan(out) == [("a", 1)]
    assert b.status is RequestStatus.WAITING
    assert b.num_computed_tokens == 0 and b.num_preemptions == 1
    assert b.output_ids == [TOKEN, TOKEN]  # generated tokens are kept
    _fake_execute(s, out)
    _run_to_completion(s)
    assert a.output_ids == b.output_ids == [TOKEN] * 4
    assert s.block_manager.num_free_blocks() == 4


def test_request_preempts_itself_when_it_is_the_victim() -> None:
    s = _scheduler(num_blocks=3, block_size=2, budget=64)
    a = _add(s, "a", 3, max_new=3)  # 2 blocks
    b = _add(s, "b", 2, max_new=3)  # 1 block; pool now full
    _fake_execute(s, s.schedule())
    out = s.schedule()  # a's decode fits its block; b needs a new block and is the victim
    assert [r.request_id for r in out.preempted] == ["b"]
    assert _plan(out) == [("a", 1)]
    assert b.num_preemptions == 1 and a.num_preemptions == 0
    _fake_execute(s, out)
    _run_to_completion(s)
    assert a.status is b.status is RequestStatus.FINISHED
    assert b.output_ids == [TOKEN] * 3


def test_unchunked_prefill_schedules_whole_prompts_only() -> None:
    s = _scheduler(budget=16, chunked=False)
    _add(s, "a", 10)
    _add(s, "b", 10)
    assert _plan(s.schedule()) == [("a", 10)]  # b does not fit in the remaining 6


@pytest.mark.parametrize(
    ("kwargs", "n_prompt", "max_new", "match"),
    [
        (dict(max_model_len=16), 10, 7, "max_model_len"),
        (dict(num_blocks=4, block_size=4), 14, 4, "never fit"),
        (dict(chunked=False, budget=16), 10, 8, "chunked_prefill"),
    ],
)
def test_impossible_requests_are_rejected(kwargs, n_prompt, max_new, match) -> None:
    s = _scheduler(**kwargs)
    with pytest.raises(ValueError, match=match):
        _add(s, "a", n_prompt, max_new=max_new)


def test_forced_and_eos_stop_conditions() -> None:
    s = _scheduler()
    forced = _add(s, "f", 3, max_new=3, forced_output_ids=[4, 4, 4])
    eos = _add(s, "e", 3, max_new=9, eos_token_ids=(TOKEN,))
    forced_eos = _add(s, "g", 3, max_new=2, forced_output_ids=[TOKEN, TOKEN],
                      eos_token_ids=(TOKEN,))
    _run_to_completion(s)
    assert forced.finish_reason == "forced_done" and len(forced.output_ids) == 3
    assert eos.finish_reason == "eos" and eos.output_ids == [TOKEN]
    # EOS is ignored under forced decoding (§7.1)
    assert forced_eos.finish_reason == "forced_done" and len(forced_eos.output_ids) == 2


def test_first_scheduled_timestamp_set_once() -> None:
    s = _scheduler(budget=4, max_num_seqs=1)
    a = _add(s, "a", 10)
    s.clock.advance(5.0)
    _fake_execute(s, s.schedule())
    first = a.first_scheduled_ts
    s.clock.advance(5.0)
    _fake_execute(s, s.schedule())
    assert first == 5.0 and a.first_scheduled_ts == first
