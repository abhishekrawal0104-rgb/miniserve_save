"""What each (executed attention backend, dtype) has passed on the GPU, with run IDs.

Recorded in every run.json (``attention_validation``) and logged as a warning when the gate for
that combination has not passed, so a result can never be presented as gate-passing by
accident. Update this table only from results/ runs (CLAUDE.md golden rule 2).

Gates (docs/PROMPTS.md P4, docs/notes/phase-1e.md): float32 32/32 identical sequences against
HF; float16 >= 31/32 against HF one prompt at a time, with MiniServe batching all prompts.
"""

from __future__ import annotations

_FP16_BLOCKED = ("FAILED batched float16 gate: 28/32 (bar 31/32). Blocked: float16 matmul "
                 "results depend on the batch size (HF batched also 28/32; fp16_diagnosis "
                 "20261204T084828Z, 20261204T102902Z). One prompt at a time: 32/32")

VALIDATION: dict[tuple[str, str], tuple[bool, str]] = {
    ("paged_reference", "float32"): (True, "float32 gate passed: 32/32 (gpu_equivalence "
                                           "20261204T103542Z)"),
    ("paged_reference", "float16"): (False, _FP16_BLOCKED + " (20261204T103719Z)"),
    ("paged_batched", "float32"): (True, "float32 gate passed: 32/32; vs reference max |logit "
                                         "diff| 1.79e-4 (gpu_equivalence 20261204T103549Z)"),
    ("paged_batched", "float16"): (False, _FP16_BLOCKED + " (20261204T103831Z)"),
    ("paged_batched_efficient", "float32"): (True, "float32 gate passed: 32/32; vs reference "
                                                   "max |logit diff| 1.37e-4 (gpu_equivalence "
                                                   "20261204T141406Z)"),
    ("paged_batched_efficient", "float16"): (False, "FAILED batched float16 gate: 28/32 "
                                                    "(20261204T141211Z) and FAILED the one-prompt-"
                                                    "at-a-time guard: 27/32 (20261204T141815Z); "
                                                    "the fused kernel rounds differently from HF"),
}


def validation_status(backend: str, dtype: str) -> tuple[bool, str]:
    """(passed, description) for the backend that actually ran and its dtype."""
    return VALIDATION.get((backend, dtype), (False, "not validated on the GPU"))
