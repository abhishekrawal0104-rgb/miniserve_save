"""Converting finished requests into raw.jsonl records, and tagging step-trace rows.

MiniServe requests carry their own timestamps (``request_record``); the HF and vLLM baselines
measure the same four instants themselves and pass them as a ``Timing`` (``timing_record``), so
every system produces rows with identical fields and definitions.
"""

from __future__ import annotations

from collections.abc import Mapping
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


def request_record(
    req: Request, work: WorkItem, *, system: str, mode: str, repeat: int, t0: float
) -> dict[str, Any]:
    """One raw.jsonl row for a finished MiniServe request. Never text."""
    sched, first, finish = req.first_scheduled_ts, req.first_token_ts, req.finish_ts
    assert sched is not None and first is not None and finish is not None, "request unfinished"
    timing = Timing(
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
    return timing_record(timing, work, system=system, mode=mode, repeat=repeat, t0=t0)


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


def work_id(system: str, mode: str, repeat: int, work: WorkItem) -> str:
    return f"{system}:{mode}:r{repeat}:{work.work_id}"


class TaggedWriter:
    """Adds fixed fields (mode, repeat, ...) to every row written to a JsonlWriter."""

    def __init__(self, writer: JsonlWriter, tags: Mapping[str, Any]) -> None:
        self.writer = writer
        self.tags = dict(tags)

    def write(self, row: Mapping[str, Any]) -> None:
        self.writer.write({**self.tags, **row})
