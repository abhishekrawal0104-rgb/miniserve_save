"""CPU checks of the divergence report used by the @gpu engine-vs-HF test (hand-built logits)."""

from __future__ import annotations

import math
from pathlib import Path

import pytest
import torch

from tests import test_gpu_engine as ge

V = 5  # vocabulary size of the hand-built logits


def _gen(ours: list[int], hf: list[int], our_logits: torch.Tensor,
         hf_logits: torch.Tensor) -> ge.Generation:
    return ge.Generation(dtype="float16", backend="reference", attention_backend="paged_reference",
                         ours=[ours], hf_ids=[hf], our_logits=[our_logits], hf_logits=[hf_logits])


def _pad(tokens: list[int]) -> list[int]:
    return tokens + [0] * (ge.NEW_TOKENS - len(tokens))


def test_identical_outputs_report_no_divergence_and_the_max_logit_difference() -> None:
    hf_l = torch.zeros(ge.NEW_TOKENS, V)
    our_l = hf_l.clone()
    our_l[10, 3] = 0.25
    our_l[40, 1] = -0.5
    row = ge.compare_prompt(_gen(_pad([]), _pad([]), our_l, hf_l), 0)
    assert row["diverged_at"] is None
    assert row["max_abs_logit_diff"] == pytest.approx(0.5)
    assert row["max_abs_logit_diff_at"] == 40
    assert "hf_gap" not in row


def test_divergence_reports_both_gaps_and_ignores_logits_after_it() -> None:
    ours, hf = _pad([1, 2, 3]), _pad([1, 2, 4])  # first difference at position 2
    hf_l = torch.zeros(ge.NEW_TOKENS, V)
    hf_l[2, 4], hf_l[2, 3] = 20.0, 19.98  # HF prefers 4 by 0.02
    our_l = hf_l.clone()
    our_l[2, 3], our_l[2, 4] = 20.01, 20.0  # we prefer 3 by 0.01
    our_l[30] = 100.0  # after the divergence the inputs differ: must not count
    row = ge.compare_prompt(_gen(ours, hf, our_l, hf_l), 0)
    assert row["diverged_at"] == 2
    assert (row["ours_token"], row["hf_token"]) == (3, 4)
    assert row["hf_gap"] == pytest.approx(0.02, abs=1e-5)
    assert row["our_gap"] == pytest.approx(0.01, abs=1e-5)
    assert row["max_abs_logit_diff"] == pytest.approx(0.03, abs=1e-5)
    assert row["top_logit"] == pytest.approx(20.0)
    assert row["float16_step_at_top"] == 2.0**-6  # 16 <= 20 < 32: float16 spacing 1/64


@pytest.mark.parametrize(("x", "step"), [(1.0, 2.0**-10), (1.5, 2.0**-10), (17.0, 2.0**-6),
                                         (-17.0, 2.0**-6), (0.0, 2.0**-24)])
def test_float16_step_matches_torch(x: float, step: float) -> None:
    assert ge.float16_step(x) == step
    if x:
        h = torch.tensor(abs(x), dtype=torch.float16)
        assert (torch.nextafter(h, torch.tensor(1e4, dtype=torch.float16)) - h).item() == step


def test_backend_comparison_uses_only_positions_with_identical_inputs() -> None:
    hf_l = torch.zeros(ge.NEW_TOKENS, V)
    ref_l, bat_l = hf_l.clone(), hf_l.clone()
    bat_l[3, 1] = 2e-4  # before the backends' outputs split: counts
    bat_l[20] = 50.0  # after they split at position 10: inputs differ, must not count
    ref = ge.Generation(dtype="float32", backend="reference", attention_backend="paged_reference",
                        ours=[_pad([1] * 11)], hf_ids=[_pad([])], our_logits=[ref_l],
                        hf_logits=[hf_l])
    bat = ge.Generation(dtype="float32", backend="paged_batched", attention_backend="paged_batched",
                        ours=[_pad([1] * 10 + [2])], hf_ids=[_pad([])], our_logits=[bat_l],
                        hf_logits=[hf_l])
    ref.report_dir = bat.report_dir = Path("r")
    orig = ge.PROMPTS
    ge.PROMPTS = ["only one"]
    try:
        report = ge.compare_backends(ref, bat)
    finally:
        ge.PROMPTS = orig
    assert report["prompts"][0]["outputs_diverge_at"] == 10
    assert report["max_abs_logit_diff"] == pytest.approx(2e-4)
    assert report["identical_sequences"] == 0
    assert report["rms_logit_diff"] == pytest.approx(math.sqrt((2e-4) ** 2 / (11 * V)))
