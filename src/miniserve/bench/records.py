"""Converting finished requests into raw.jsonl records, and tagging step-trace rows."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from miniserve.bench.workloads import WorkItem
from miniserve.scheduler.request import Request
from miniserve.utils.runs import JsonlWriter


def request_record(
    req: Request, work: WorkItem, *, system: str, mode: str, repeat: int, t0: float
) -> dict[str, Any]:
    """One raw.jsonl row: ids, counts, EEW and timings in ms relative to ``t0``. Never text."""
    arrival, sched = req.arrival_ts, req.first_scheduled_ts
    first, finish = req.first_token_ts, req.finish_ts
    assert sched is not None and first is not None and finish is not None, "request unfinished"
    return {
        "system": system,
        "mode": mode,
        "repeat": repeat,
        "work_id": work_id(system, mode, repeat, work),
        "request_id": req.request_id,
        "item_id": work.doc_id,
        "lang": work.lang,
        "client_id": work.client_id,
        "n_prompt": len(req.prompt_ids),
        "n_out": len(req.output_ids),
        "eew_in": work.eew_in,
        "eew_out": work.eew_out,
        "native_words_out": work.native_words_out,
        "chars_out": work.chars_out,
        "arrival_ms": arrival - t0,
        "first_scheduled_ms": sched - t0,
        "first_token_ms": first - t0,
        "finish_ms": finish - t0,
        "queue_ms": sched - arrival,
        "ttft_ms": first - arrival,
        "prefill_ms": first - sched,
        "decode_ms": finish - first,
        "total_ms": finish - arrival,
        "num_preemptions": req.num_preemptions,
        "spec_proposed": req.spec_proposed,
        "spec_accepted": req.spec_accepted,
        "finish_reason": req.finish_reason,
        "sum_logprob": sum(req.output_logprobs) if req.output_logprobs else None,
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
