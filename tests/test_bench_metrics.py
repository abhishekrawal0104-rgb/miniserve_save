"""bench.metrics: every ARCHITECTURE §8.4 metric on toy data, and the bootstrap CIs."""

from __future__ import annotations

import random

import pytest

from miniserve.bench import metrics as m


def test_bootstrap_ci_brackets_estimate_and_is_seeded() -> None:
    vals = [float(x) for x in range(1, 101)]
    est, lo, hi = m.bootstrap_ci(vals, seed=0)
    assert est == 50.5 and lo < est < hi
    assert (est, lo, hi) == m.bootstrap_ci(vals, seed=0)


def test_bootstrap_ci_covers_true_median_most_of_the_time() -> None:
    rng = random.Random(0)
    covered = 0
    for trial in range(100):
        sample = [rng.gauss(10.0, 2.0) for _ in range(60)]
        _, lo, hi = m.bootstrap_ci(sample, n_boot=400, seed=trial)
        covered += lo <= 10.0 <= hi
    assert covered >= 85  # nominal 95%


def test_hierarchical_bootstrap_uses_runs_then_requests() -> None:
    runs = [[1.0, 2.0, 3.0], [2.0, 3.0, 4.0], [3.0, 4.0, 5.0]]
    est, lo, hi = m.hierarchical_bootstrap(runs, seed=0)
    assert est == 3.0 and lo <= est <= hi
    assert m.hierarchical_bootstrap([[5.0, 5.0], [5.0]], seed=0) == (5.0, 5.0, 5.0)


def test_paired_ratio_keeps_items_aligned() -> None:
    en = {"a": 10.0, "b": 20.0, "c": 40.0}
    hi = {"a": 30.0, "b": 60.0, "c": 120.0, "extra": 1.0}  # only shared items are paired
    est, lo, hi_ = m.paired_ratio(hi, en, seed=0)
    assert est == lo == hi_ == 3.0  # every pair has ratio 3: no resample can change it


def test_token_parity() -> None:
    res = m.token_parity({"a": 30, "b": 20, "c": 90}, {"a": 10, "b": 10, "c": 30}, seed=0)
    assert res["median"] == 3.0
    assert res["mean"] == pytest.approx((3 + 2 + 3) / 3)
    assert res["ci_lo"] <= res["median"] <= res["ci_hi"]
    assert res["n"] == 3


def test_kv_bytes_and_capacity() -> None:
    # (n_prompt + n_out) * 2 * n_layers * n_kv_heads * head_dim * bytes
    assert m.kv_bytes_per_answer(100, 28, n_layers=24, n_kv_heads=2, head_dim=64,
                                 bytes_per_elem=2) == 128 * 2 * 24 * 2 * 64 * 2
    assert m.blocks_per_answer(33, block_size=16) == 3
    assert m.capacity_answers(num_blocks=100, block_size=16, tokens_per_answer=33) == 33


def test_throughput_and_cost() -> None:
    assert m.saturation_throughput(n_answers=50, total_eew=1000.0, wall_ms=10_000.0) == {
        "answers_per_s": 5.0,
        "eew_per_s": 100.0,
    }
    # 1000 * price / 3600 / answers_per_s
    assert m.cost_per_1000_answers(0.36, answers_per_s=2.0) == pytest.approx(0.05)


def test_latency_metrics() -> None:
    assert m.tpot_ms(first_token_ms=100.0, finish_ms=190.0, n_out=10) == 10.0
    assert m.tpot_ms(first_token_ms=100.0, finish_ms=100.0, n_out=1) is None
    assert m.tpew_ms(first_token_ms=100.0, finish_ms=190.0, eew_out=4.5) == 20.0
    q = m.percentiles([float(x) for x in range(1, 101)], (50, 95, 99))
    assert q == {"p50": 50.5, "p95": pytest.approx(95.05), "p99": pytest.approx(99.01)}


def test_fairness_metrics() -> None:
    assert m.fairness_gap([10.0, 20.0, 30.0], [5.0, 10.0, 15.0], p=50) == 2.0
    assert m.jain_index([1.0, 1.0, 1.0, 1.0]) == 1.0
    assert m.jain_index([1.0, 0.0, 0.0, 0.0]) == 0.25
    assert m.price_of_fairness(aps_policy=8.0, aps_fcfs=10.0) == pytest.approx(0.2)


def test_speculation_and_quantization_metrics() -> None:
    s = m.speculation_stats(proposed=100, accepted=60, verify_steps=25)
    assert s == {"alpha": 0.6, "tau": 2.4}
    assert m.speedup(decode_ms_per_eew_base=30.0, decode_ms_per_eew_spec=20.0) == 1.5
    base = {"a": 10.0, "b": 20.0}
    quant = {"a": 11.0, "b": 22.0}
    eew = {"a": 5.0, "b": 10.0}
    res = m.delta_nll_per_eew(base, quant, eew, seed=0)
    assert res["median"] == pytest.approx(0.2) and res["n"] == 2


def test_empty_inputs_raise() -> None:
    with pytest.raises(ValueError):
        m.bootstrap_ci([])
    with pytest.raises(ValueError):
        m.paired_ratio({"a": 1.0}, {"b": 1.0})
    with pytest.raises(ValueError):
        m.jain_index([])
