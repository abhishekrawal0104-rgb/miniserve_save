"""Request bookkeeping and the FCFS policy."""

from __future__ import annotations

import pytest

from miniserve.clock import ManualClock, RealClock
from miniserve.scheduler.policies import FCFSPolicy, make_policy
from miniserve.scheduler.request import Request, RequestStatus


def _req(rid: str, arrival: float, seq: int, n_prompt: int = 4) -> Request:
    r = Request(request_id=rid, prompt_ids=list(range(n_prompt)), max_new_tokens=8)
    r.arrival_ts, r.arrival_seq = arrival, seq
    return r


def test_new_request_state() -> None:
    r = Request(request_id="a", prompt_ids=[5, 6, 7], max_new_tokens=4)
    assert r.status is RequestStatus.WAITING
    assert r.all_token_ids == [5, 6, 7]
    assert r.num_tokens == 3 and r.num_remaining == 3
    assert r.output_ids == [] and r.num_preemptions == 0
    r.output_ids.append(9)
    r.num_computed_tokens = 3
    assert r.all_token_ids == [5, 6, 7, 9] and r.num_remaining == 1


def test_request_validation() -> None:
    with pytest.raises(ValueError, match="prompt"):
        Request(request_id="a", prompt_ids=[], max_new_tokens=1)
    with pytest.raises(ValueError, match="max_new_tokens"):
        Request(request_id="a", prompt_ids=[1], max_new_tokens=0)
    with pytest.raises(ValueError, match="forced"):
        Request(request_id="a", prompt_ids=[1], max_new_tokens=2, forced_output_ids=[1, 2, 3])


def test_fcfs_orders_by_arrival_then_sequence() -> None:
    a, b, c = _req("a", 5.0, 2), _req("b", 1.0, 0), _req("c", 5.0, 1)
    policy = FCFSPolicy()
    assert [r.request_id for r in policy.order_waiting([a, b, c])] == ["b", "c", "a"]
    assert [r.request_id for r in policy.order_running([a, b, c])] == ["b", "c", "a"]
    assert policy.select_victim([a, b, c]).request_id == "a"  # latest arrival


def test_make_policy() -> None:
    assert isinstance(make_policy("fcfs"), FCFSPolicy)
    with pytest.raises(NotImplementedError, match="P9"):
        make_policy("vtc_token")


def test_clocks() -> None:
    clock = ManualClock(10.0)
    assert clock.now() == 10.0
    clock.advance(2.5)
    assert clock.now() == 12.5
    real = RealClock()
    t0 = real.now()
    assert real.now() >= t0
