"""Scheduling policies (ARCHITECTURE §6.3–6.4). P3 implements FCFS only; SJF-tokens,
VTC-token and CF-VTC arrive in P9."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

from miniserve.scheduler.request import Request


class Policy(Protocol):
    def on_arrival(self, req: Request) -> None: ...

    def order_waiting(self, waiting: Sequence[Request]) -> list[Request]: ...

    def order_running(self, running: Sequence[Request]) -> list[Request]: ...

    def select_victim(self, running: Sequence[Request]) -> Request: ...

    def on_tokens_processed(self, req: Request, n_prefill: int, n_decode: int) -> None: ...


def _arrival_key(req: Request) -> tuple[float, int]:
    return req.arrival_ts, req.arrival_seq


class FCFSPolicy:
    """First come, first served: admit and run by arrival; preempt the latest arrival."""

    name = "fcfs"

    def on_arrival(self, req: Request) -> None:
        pass

    def order_waiting(self, waiting: Sequence[Request]) -> list[Request]:
        return sorted(waiting, key=_arrival_key)

    def order_running(self, running: Sequence[Request]) -> list[Request]:
        return sorted(running, key=_arrival_key)

    def select_victim(self, running: Sequence[Request]) -> Request:
        return max(running, key=_arrival_key)

    def on_tokens_processed(self, req: Request, n_prefill: int, n_decode: int) -> None:
        pass


def make_policy(name: str) -> Policy:
    if name == "fcfs":
        return FCFSPolicy()
    raise NotImplementedError(f"policy {name!r} is not implemented yet (planned for P9)")
