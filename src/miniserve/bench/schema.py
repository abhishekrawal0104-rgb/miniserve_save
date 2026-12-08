"""What may be written to ``results/`` (ARCHITECTURE §9, CLAUDE.md golden rule 3).

``raw.jsonl`` records are checked against an allow-list of fields and types, and every string
value must look like an identifier (no spaces, at most 80 characters). Dataset sentences can
therefore never be written into a results folder by accident; ``summary.json`` is checked the
same way, recursively.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from miniserve.utils.runs import JsonlWriter

_ID_LIKE = re.compile(r"[A-Za-z0-9_.:/+@=-]{0,80}")
_NUM = (int, float)

# field -> allowed types (None means the value may be null)
RAW_FIELDS: dict[str, tuple[type | None, ...]] = {
    "system": (str,),
    "mode": (str,),
    "repeat": (int,),
    "work_id": (str,),
    "request_id": (str,),
    "item_id": (str,),
    "lang": (str,),
    "client_id": (str,),
    "n_prompt": (int,),
    "n_out": (int,),
    "eew_in": (*_NUM, None),
    "eew_out": (*_NUM, None),
    "native_words_out": (int, None),
    "chars_out": (int, None),
    "arrival_ms": (*_NUM, None),
    "first_scheduled_ms": (*_NUM, None),
    "first_token_ms": (*_NUM, None),
    "finish_ms": (*_NUM, None),
    "queue_ms": (*_NUM, None),
    "ttft_ms": (*_NUM, None),
    "prefill_ms": (*_NUM, None),
    "decode_ms": (*_NUM, None),
    "total_ms": (*_NUM, None),
    "num_preemptions": (int,),
    "spec_proposed": (int,),
    "spec_accepted": (int,),
    "finish_reason": (str, None),
    "sum_logprob": (*_NUM, None),
    # batch-sweep rows only (mode "batch")
    "batch_size": (int,),
    "wave": (int,),
    "wave_peak_kv_bytes": (int,),
    "wave_peak_gpu_bytes": (int, None),
}


# tokens.jsonl (tokenizer study): one row per tokenizer x language x item
TOKEN_FIELDS: dict[str, tuple[type | None, ...]] = {
    "tokenizer": (str,),
    "lang": (str,),
    "item_id": (str,),
    "n_tokens": (int,),
    "eew": _NUM,
    "native_words": (int,),
    "chars": (int,),
}


class SchemaError(ValueError):
    """A record would put unexpected fields or text into results/."""


def _check_string(value: str, where: str) -> None:
    if not _ID_LIKE.fullmatch(value):
        raise SchemaError(f"{where}: strings in results must be id-like, got {value[:40]!r}")


def validate_raw(record: Mapping[str, Any]) -> None:
    validate_record(record, RAW_FIELDS)


def validate_token_row(record: Mapping[str, Any]) -> None:
    missing = TOKEN_FIELDS.keys() - record.keys()
    if missing:
        raise SchemaError(f"token row is missing {sorted(missing)}")
    validate_record(record, TOKEN_FIELDS)


def validate_record(
    record: Mapping[str, Any], fields: Mapping[str, tuple[type | None, ...]]
) -> None:
    for key, value in record.items():
        allowed = fields.get(key)
        if allowed is None:
            raise SchemaError(f"unknown field {key!r} (allowed: {sorted(fields)})")
        if value is None:
            if None not in allowed:
                raise SchemaError(f"{key}: must not be null")
            continue
        types = tuple(t for t in allowed if t is not None)
        if isinstance(value, bool) or not isinstance(value, types):
            raise SchemaError(f"{key}: expected {types}, got {type(value).__name__}")
        if isinstance(value, str):
            _check_string(value, key)


def validate_summary(obj: Any, where: str = "summary") -> None:
    """Recursively allow only numbers, bools, nulls, id-like strings, lists and mappings."""
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            _check_string(str(k), f"{where} key")
            validate_summary(v, f"{where}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            validate_summary(v, f"{where}[{i}]")
    elif isinstance(obj, str):
        _check_string(obj, where)
    elif obj is not None and not isinstance(obj, (bool, int, float)):
        raise SchemaError(f"{where}: unsupported type {type(obj).__name__}")


class RawWriter(JsonlWriter):
    """JsonlWriter that validates every record against RAW_FIELDS before writing."""

    def __init__(self, path: str | Path) -> None:
        super().__init__(path)

    def write(self, record: Mapping[str, Any]) -> None:
        validate_raw(record)
        super().write(record)

    def __enter__(self) -> RawWriter:
        return self


class TokenWriter(JsonlWriter):
    """JsonlWriter that validates every tokens.jsonl row against TOKEN_FIELDS."""

    def write(self, record: Mapping[str, Any]) -> None:
        validate_token_row(record)
        super().write(record)

    def __enter__(self) -> TokenWriter:
        return self
