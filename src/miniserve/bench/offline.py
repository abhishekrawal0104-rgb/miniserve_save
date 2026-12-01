"""Offline runner: isolated per-answer costs and single-language saturation throughput.

Modes (ARCHITECTURE §8.4):
- ``latency``: batch 1. One request at a time, so TTFT, prefill and decode times are the
  request's own costs, with no interference.
- ``throughput``: per language, all requests submitted at once; answers/s and EEW/s over the
  wall time from first arrival to last finish.

Warm-up requests run first and are not recorded. Every mode runs ``repeats`` times. Runs are
resumable: latency skips recorded work ids; a throughput (repeat, language) batch is written
all at once at its end, so it is either fully recorded (and skipped on resume) or redone.
"""

from __future__ import annotations

import json
import logging
from collections import defaultdict
from collections.abc import Callable, Sequence
from typing import Any

from miniserve.bench.records import TaggedWriter, Timing, request_record, timing_record, work_id
from miniserve.bench.schema import RawWriter, validate_summary
from miniserve.bench.summary import summarize
from miniserve.bench.workloads import WorkItem
from miniserve.engine import LLMEngine
from miniserve.scheduler.request import Request
from miniserve.utils.runs import JsonlWriter, Run, completed_keys, read_jsonl

logger = logging.getLogger(__name__)


def submit(engine: LLMEngine, w: WorkItem, arrival_ts: float | None = None) -> Request:
    return engine.add_request(
        w.prompt_ids,
        forced_output_ids=w.forced_ids,
        client_id=w.client_id,
        lang=w.lang,
        item_id=w.doc_id,
        eew_in=w.eew_in,
        eew_out=w.eew_out,
        arrival_ts=arrival_ts,
    )


def warm_up(engine: LLMEngine, work: Sequence[WorkItem]) -> None:
    if not work:
        return
    trace, engine.step_trace = engine.step_trace, None
    for w in work:
        submit(engine, w)
    engine.run_until_complete()
    engine.step_trace = trace
    logger.info("warm-up: %d requests", len(work))


def run_offline(
    engine: LLMEngine,
    work: Sequence[WorkItem],
    *,
    run: Run,
    modes: Sequence[str],
    repeats: int,
    warmup: int,
    system: str = "miniserve",
) -> dict[str, Any]:
    raw_path = run.path / "raw.jsonl"
    done = completed_keys(raw_path, "work_id")
    by_lang: dict[str, list[WorkItem]] = defaultdict(list)
    for w in work:
        by_lang[w.lang].append(w)

    with RawWriter(raw_path) as raw, JsonlWriter(run.path / "steps.jsonl") as steps:
        warm_up(engine, list(work)[:warmup])
        for mode in modes:
            for rep in range(repeats):
                engine.step_trace = TaggedWriter(steps, {"mode": mode, "repeat": rep})
                if mode == "latency":
                    _latency(engine, work, raw, done, system, rep)
                elif mode == "throughput":
                    for items in by_lang.values():
                        _throughput(engine, items, raw, done, system, rep)
                else:
                    raise ValueError(f"run_offline does not handle mode {mode!r}")
        engine.step_trace = None

    return write_summary(run)


def _latency(engine, work, raw, done, system, rep) -> None:
    for w in work:
        if work_id(system, "latency", rep, w) in done:
            continue
        t0 = engine.clock.now()
        req = submit(engine, w)
        engine.run_until_complete()
        raw.write(request_record(req, w, system=system, mode="latency", repeat=rep, t0=t0))


def _throughput(engine, items, raw, done, system, rep) -> None:
    if any(work_id(system, "throughput", rep, w) in done for w in items):
        return
    t0 = engine.clock.now()
    reqs = [submit(engine, w) for w in items]
    engine.run_until_complete()
    for req, w in zip(reqs, items, strict=True):
        raw.write(request_record(req, w, system=system, mode="throughput", repeat=rep, t0=t0))


# ----------------------------------------------------------------- external systems (HF, vLLM)

OneFn = Callable[[WorkItem], Timing]
BatchFn = Callable[[list[WorkItem]], list[Timing]]


def run_timed_offline(
    work: Sequence[WorkItem],
    *,
    run: Run,
    modes: Sequence[str],
    repeats: int,
    warmup: int,
    system: str,
    now: Callable[[], float],
    one: OneFn,
    batch: BatchFn | None = None,
) -> dict[str, Any]:
    """The same modes, repeats, warm-up and resume rules as ``run_offline``, for a system that
    times its own requests. ``one`` runs a single request (latency mode); ``batch`` submits a
    whole language at once (throughput mode). Both return ``Timing``s on the ``now`` clock."""
    if "throughput" in modes and batch is None:
        raise ValueError(f"{system} has no throughput mode")
    raw_path = run.path / "raw.jsonl"
    done = completed_keys(raw_path, "work_id")
    by_lang: dict[str, list[WorkItem]] = defaultdict(list)
    for w in work:
        by_lang[w.lang].append(w)

    for w in list(work)[:warmup]:
        one(w)
    logger.info("warm-up: %d requests", min(warmup, len(work)))
    with RawWriter(raw_path) as raw:
        for mode in modes:
            for rep in range(repeats):
                if mode == "latency":
                    for w in work:
                        if work_id(system, mode, rep, w) in done:
                            continue
                        t0 = now()
                        rec = timing_record(one(w), w, system=system, mode=mode, repeat=rep, t0=t0)
                        raw.write(rec)
                elif mode == "throughput":
                    assert batch is not None
                    for items in by_lang.values():
                        if any(work_id(system, mode, rep, w) in done for w in items):
                            continue
                        t0 = now()
                        timings = batch(list(items))
                        for t, w in zip(timings, items, strict=True):
                            raw.write(timing_record(t, w, system=system, mode=mode, repeat=rep,
                                                    t0=t0))
                else:
                    raise ValueError(f"run_timed_offline does not handle mode {mode!r}")
    return write_summary(run)


def write_summary(run: Run) -> dict[str, Any]:
    summary = summarize(read_jsonl(run.path / "raw.jsonl"))
    validate_summary(summary)
    (run.path / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary
