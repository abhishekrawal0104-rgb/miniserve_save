"""Clocks for request timestamps, in milliseconds.

The engine never calls ``time`` directly: it reads an injectable ``Clock``. ``RealClock`` is
used for measurements; ``ManualClock`` lets tests (and the P9 simulator) control time.
"""

from __future__ import annotations

import time
from typing import Protocol


class Clock(Protocol):
    def now(self) -> float:
        """Current time in milliseconds (monotonic; the origin is arbitrary)."""
        ...


class RealClock:
    def now(self) -> float:
        return time.perf_counter_ns() / 1e6


class ManualClock:
    def __init__(self, start_ms: float = 0.0) -> None:
        self._now = start_ms

    def now(self) -> float:
        return self._now

    def advance(self, ms: float) -> None:
        if ms < 0:
            raise ValueError("time cannot go backwards")
        self._now += ms
