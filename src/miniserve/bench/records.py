"""Converting finished requests into raw.jsonl records, and tagging step-trace rows.

MiniServe requests carry their own timestamps (``request_record``); the HF and vLLM baselines
measure the same four instants themselves and pass them as a ``Timing`` (``timing_record``), so
every system produces rows with identical fields and definitions.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from miniserve.bench.workloads import WorkItem
from miniserve.scheduler.request import Request
from miniserve.utils.runs import JsonlWriter


@dataclass(frozen=True)
class Timing:
    """The four instants of one request on one clock (ms), plus its token counts."""

    request_id: str
    arrival: float
    first_scheduled: float
    first_token: float
    finish: float
    n_prompt: int
    n_out: int
    finish_reason: str | None = "length"
    num_preemptions: int = 0
    spec_proposed: int = 0
    spec_accepted: int = 0
    sum_logprob: float | None = None


@dataclass(frozen=True)
class WaveResult:
    """One wave of the batch sweep: its requests' timings (in submission order) and the peak
    KV-cache bytes in use during the wave. ``peak_gpu_bytes`` is the peak memory allocated by
    torch, or None where it is meaningless (CPU, or vLLM, which reserves its memory up front)."""

    timings: list[Timing]
    peak_kv_bytes: int
    peak_gpu_bytes: int | None = None


def timing_from_request(req: Request) -> Timing:
    """A finished MiniServe request's four instants and counts."""
    sched, first, finish = req.first_scheduled_ts, req.first_token_ts, req.finish_ts
    assert sched is not None and first is not None and finish is not None, "request unfinished"
    return Timing(
        request_id=req.request_id,
        arrival=req.arrival_ts,
        first_scheduled=sched,
        first_token=first,
        finish=finish,
        n_prompt=len(req.prompt_ids),
        n_out=len(req.output_ids),
        finish_reason=req.finish_reason,
        num_preemptions=req.num_preemptions,
        spec_proposed=req.spec_proposed,
        spec_accepted=req.spec_accepted,
        sum_logprob=sum(req.output_logprobs) if req.output_logprobs else None,
    )


def request_record(
    req: Request, work: WorkItem, *, system: str, mode: str, repeat: int, t0: float
) -> dict[str, Any]:
    """One raw.jsonl row for a finished MiniServe request. Never text."""
    return timing_record(timing_from_request(req), work, system=system, mode=mode,
                         repeat=repeat, t0=t0)


def timing_record(
    t: Timing, work: WorkItem, *, system: str, mode: str, repeat: int, t0: float
) -> dict[str, Any]:
    """One raw.jsonl row: ids, counts, EEW and timings in ms relative to ``t0``. Never text."""
    return {
        "system": system,
        "mode": mode,
        "repeat": repeat,
        "work_id": work_id(system, mode, repeat, work),
        "request_id": t.request_id,
        "item_id": work.doc_id,
        "lang": work.lang,
        "client_id": work.client_id,
        "n_prompt": t.n_prompt,
        "n_out": t.n_out,
        "eew_in": work.eew_in,
        "eew_out": work.eew_out,
        "native_words_out": work.native_words_out,
        "chars_out": work.chars_out,
        "arrival_ms": t.arrival - t0,
        "first_scheduled_ms": t.first_scheduled - t0,
        "first_token_ms": t.first_token - t0,
        "finish_ms": t.finish - t0,
        "queue_ms": t.first_scheduled - t.arrival,
        "ttft_ms": t.first_token - t.arrival,
        "prefill_ms": t.first_token - t.first_scheduled,
        "decode_ms": t.finish - t.first_token,
        "total_ms": t.finish - t.arrival,
        "num_preemptions": t.num_preemptions,
        "spec_proposed": t.spec_proposed,
        "spec_accepted": t.spec_accepted,
        "finish_reason": t.finish_reason,
        "sum_logprob": t.sum_logprob,
    }


def wave_records(
    result: WaveResult, wave: Sequence[WorkItem], *, system: str, repeat: int, batch_size: int,
    wave_index: int, t0: float,
) -> list[dict[str, Any]]:
    """raw.jsonl rows for one batch-sweep wave: mode "batch", plus the batch size, the wave
    index and the wave's peaks on every row. Work ids carry the batch size."""
    if len(result.timings) != len(wave):
        raise ValueError(f"wave of {len(wave)} requests returned {len(result.timings)} timings")
    rows = []
    for t, w in zip(result.timings, wave, strict=True):
        row = timing_record(t, w, system=system, mode="batch", repeat=repeat, t0=t0)
        row.update(
            work_id=batch_work_id(system, batch_size, repeat, w),
            batch_size=batch_size,
            wave=wave_index,
            wave_peak_kv_bytes=result.peak_kv_bytes,
            wave_peak_gpu_bytes=result.peak_gpu_bytes,
        )
        rows.append(row)
    return rows


def work_id(system: str, mode: str, repeat: int, work: WorkItem) -> str:
    return f"{system}:{mode}:r{repeat}:{work.work_id}"


def batch_work_id(system: str, batch_size: int, repeat: int, work: WorkItem) -> str:
    return work_id(system, f"batch{batch_size}", repeat, work)


class TaggedWriter:
    """Adds fixed fields (mode, repeat, ...) to every row written to a JsonlWriter."""

    def __init__(self, writer: JsonlWriter, tags: Mapping[str, Any]) -> None:
        self.writer = writer
        self.tags = dict(tags)

    def write(self, row: Mapping[str, Any]) -> None:
        self.writer.write({**self.tags, **row})
