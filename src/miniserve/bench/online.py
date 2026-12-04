"""Online runner: requests arrive over time (Poisson) while the engine keeps stepping.

Requests are added when their scheduled arrival time has passed, with ``arrival_ts`` set to
that scheduled time, so time spent waiting for a busy step counts as queueing delay. When
nothing is running, the loop sleeps until the next arrival. One repeat is recorded all at
once at its end (atomic for resume).
"""

from __future__ import annotations

import time
from collections.abc import Sequence

from miniserve.bench.offline import submit
from miniserve.bench.records import request_record, work_id
from miniserve.bench.schema import RawWriter
from miniserve.bench.workloads import OnlineItem
from miniserve.engine import LLMEngine
from miniserve.utils.runs import Run, completed_keys


def run_online(
    engine: LLMEngine,
    workload: Sequence[OnlineItem],
    *,
    run: Run,
    repeat: int,
    system: str = "miniserve",
) -> None:
    raw_path = run.path / "raw.jsonl"
    done = completed_keys(raw_path, "work_id")
    if any(work_id(system, "online", repeat, it.work) in done for it in workload):
        return
    pending = sorted(workload, key=lambda it: it.arrival_ms)
    submitted = []
    t0 = engine.clock.now()
    i = 0
    while i < len(pending) or engine.has_unfinished():
        now = engine.clock.now()
        while i < len(pending) and t0 + pending[i].arrival_ms <= now:
            item = pending[i]
            submitted.append((submit(engine, item.work, arrival_ts=t0 + item.arrival_ms), item))
            i += 1
        if engine.has_unfinished():
            engine.step()
        elif i < len(pending):
            time.sleep(max(0.0, (t0 + pending[i].arrival_ms - now) / 1000.0))

    with RawWriter(raw_path) as raw:
        for req, item in submitted:
            raw.write(
                request_record(req, item.work, system=system, mode="online", repeat=repeat, t0=t0)
            )
