"""Offline runner: isolated per-answer costs and single-language saturation throughput.

Modes (ARCHITECTURE §8.4):
- ``latency``: batch 1. One request at a time, so TTFT, prefill and decode times are the
  request's own costs, with no interference.
- ``throughput``: per language, all requests submitted at once; answers/s and EEW/s over the
  wall time from first arrival to last finish.
- ``batch``: the batch-size sweep. For each B in ``batch_sizes`` and each language, the
  requests go in waves of B: a wave is submitted at once and the next starts when it has
  finished. One untimed warm-up wave runs before each B. Each wave records its peak KV-cache
  bytes in use. A wave is written all at once, so resume redoes only unfinished waves.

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

import torch

from miniserve.bench.records import (
    TaggedWriter,
    Timing,
    WaveResult,
    batch_work_id,
    request_record,
    timing_from_request,
    timing_record,
    wave_records,
    work_id,
)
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
    batch_sizes: Sequence[int] = (),
) -> dict[str, Any]:
    _check_batch_sizes(modes, batch_sizes)
    raw_path = run.path / "raw.jsonl"
    done = completed_keys(raw_path, "work_id")
    by_lang: dict[str, list[WorkItem]] = defaultdict(list)
    for w in work:
        by_lang[w.lang].append(w)

    with RawWriter(raw_path) as raw, JsonlWriter(run.path / "steps.jsonl") as steps:
        warm_up(engine, list(work)[:warmup])
        for mode in modes:
            if mode == "batch":
                engine.step_trace = TaggedWriter(steps, {"mode": mode})
                run_waves(by_lang, batch_sizes, repeats, raw, done, system,
                          now=engine.clock.now, run_wave=lambda items: engine_wave(engine, items))
                continue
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


# ----------------------------------------------------------------- batch sweep (all systems)

WaveFn = Callable[[list[WorkItem]], WaveResult]


def _check_batch_sizes(modes: Sequence[str], batch_sizes: Sequence[int]) -> None:
    if "batch" in modes and not batch_sizes:
        raise ValueError("batch mode needs batch_sizes")


def waves_of(items: Sequence[WorkItem], size: int) -> list[list[WorkItem]]:
    """Consecutive waves of exactly ``size`` requests (the config makes n_docs divisible)."""
    if len(items) % size:
        raise ValueError(f"{len(items)} requests do not split into waves of {size}")
    return [list(items[i : i + size]) for i in range(0, len(items), size)]


def run_waves(
    by_lang: dict[str, list[WorkItem]],
    batch_sizes: Sequence[int],
    repeats: int,
    raw: RawWriter,
    done: set,
    system: str,
    *,
    now: Callable[[], float],
    run_wave: WaveFn,
) -> None:
    """Every (B, repeat, language, wave) not yet recorded; one warm-up wave per B first."""
    for size in batch_sizes:
        todo = [
            (rep, lang, k, wave)
            for rep in range(repeats)
            for lang, items in by_lang.items()
            for k, wave in enumerate(waves_of(items, size))
            if not any(batch_work_id(system, size, rep, w) in done for w in wave)
        ]
        if not todo:
            continue
        run_wave(todo[0][3])  # warm-up at this batch size: not recorded
        logger.info("batch size %d: %d waves to run", size, len(todo))
        for rep, _lang, k, wave in todo:
            t0 = now()
            result = run_wave(wave)
            for row in wave_records(result, wave, system=system, repeat=rep, batch_size=size,
                                    wave_index=k, t0=t0):
                raw.write(row)


def engine_wave(engine: LLMEngine, items: list[WorkItem]) -> WaveResult:
    """Submit a wave to MiniServe at once and run it to completion."""
    on_cuda = str(engine.config.device).startswith("cuda")
    if on_cuda:
        torch.cuda.reset_peak_memory_stats(engine.config.device)
    engine.reset_kv_peak()
    arrival = engine.clock.now()  # the wave arrives at one instant
    reqs = [submit(engine, w, arrival_ts=arrival) for w in items]
    engine.run_until_complete()
    gpu = torch.cuda.max_memory_allocated(engine.config.device) if on_cuda else None
    return WaveResult([timing_from_request(r) for r in reqs], engine.peak_kv_bytes, gpu)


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
    wave: WaveFn | None = None,
    batch_sizes: Sequence[int] = (),
) -> dict[str, Any]:
    """The same modes, repeats, warm-up and resume rules as ``run_offline``, for a system that
    times its own requests. ``one`` runs a single request (latency mode); ``batch`` submits a
    whole language at once (throughput mode). Both return ``Timing``s on the ``now`` clock.
    ``wave`` runs one batch-sweep wave (batch mode) and returns a ``WaveResult``."""
    if "throughput" in modes and batch is None:
        raise ValueError(f"{system} has no throughput mode")
    if "batch" in modes and wave is None:
        raise ValueError(f"{system} has no batch mode")
    _check_batch_sizes(modes, batch_sizes)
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
            if mode == "batch":
                assert wave is not None
                run_waves(by_lang, batch_sizes, repeats, raw, done, system, now=now,
                          run_wave=wave)
                continue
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
