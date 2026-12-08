"""bench.schema (no text in results) and bench.units (EEW and content counts)."""

from __future__ import annotations

from pathlib import Path

import pytest

from miniserve.bench.schema import RawWriter, SchemaError, validate_raw, validate_summary
from miniserve.bench.units import content_counts, eew
from miniserve.utils.runs import read_jsonl

GOOD = {
    "system": "miniserve",
    "mode": "latency",
    "repeat": 0,
    "work_id": "miniserve:latency:r0:doc-12",
    "request_id": "req-3",
    "item_id": "indicgenbench:test:12",
    "lang": "hin_Deva",
    "client_id": "hi-01",
    "n_prompt": 57,
    "n_out": 31,
    "eew_in": 40.0,
    "eew_out": 22.0,
    "ttft_ms": 12.5,
    "decode_ms": 80.25,
    "num_preemptions": 0,
    "finish_reason": "forced_done",
}


def test_good_record_passes() -> None:
    validate_raw(GOOD)


@pytest.mark.parametrize(
    ("change", "match"),
    [
        ({"prompt_text": "The capital of France"}, "unknown field"),
        ({"lang": "this is a sentence with spaces"}, "id-like"),
        ({"item_id": "x" * 200}, "id-like"),
        ({"n_out": "31"}, "n_out"),
        ({"n_out": True}, "n_out"),
        ({"ttft_ms": "fast"}, "ttft_ms"),
    ],
)
def test_bad_records_are_rejected(change: dict, match: str) -> None:
    with pytest.raises(SchemaError, match=match):
        validate_raw({**GOOD, **change})


def test_none_allowed_for_optional_timings() -> None:
    validate_raw({**GOOD, "first_token_ms": None, "sum_logprob": None})


def test_raw_writer_validates_before_writing(tmp_path: Path) -> None:
    path = tmp_path / "raw.jsonl"
    with RawWriter(path) as w:
        w.write(GOOD)
        with pytest.raises(SchemaError):
            w.write({**GOOD, "text": "hello world"})
    assert read_jsonl(path) == [GOOD]


def test_summary_validation_rejects_text_anywhere() -> None:
    validate_summary({"miniserve": {"latency": {"hin_Deva": {"ttft_ms": {"median": 1.0}}}}})
    with pytest.raises(SchemaError, match="id-like"):
        validate_summary({"notes": {"example": "a sentence copied from the dataset"}})


def test_eew_counts_whitespace_words_of_english() -> None:
    assert eew("The cat sat on the mat.") == 6
    assert eew("  spaced\tout \n words ") == 3
    assert eew("") == 0


def test_content_counts() -> None:
    counts = content_counts("नमस्ते दुनिया")
    assert counts == {"native_words": 2, "chars": len("नमस्ते दुनिया")}
