"""attention_validation: what a run's executed backend and dtype have passed (with run IDs)."""

from __future__ import annotations

from miniserve.attention.validation import VALIDATION, validation_status


def test_float32_paths_passed_and_float16_is_marked_failed() -> None:
    assert validation_status("paged_reference", "float32")[0] is True
    assert validation_status("paged_batched", "float32")[0] is True
    for backend in ("paged_reference", "paged_batched"):
        passed, text = validation_status(backend, "float16")
        assert passed is False and "FAILED" in text and "28/32" in text


def test_unknown_combinations_are_not_validated() -> None:
    assert validation_status("paged_batched", "bfloat16") == (False, "not validated on the GPU")


def test_fused_kernel_is_validated_in_float32_only() -> None:
    assert validation_status("paged_batched_efficient", "float32")[0] is True
    passed, text = validation_status("paged_batched_efficient", "float16")
    assert passed is False and "27/32" in text


def test_every_entry_cites_a_run_id() -> None:
    import re

    for _passed, text in VALIDATION.values():
        assert re.search(r"20\d{6}T\d{6}Z", text), text
