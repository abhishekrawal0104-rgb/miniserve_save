"""Every metric of ARCHITECTURE §8.4, plus bootstrap confidence intervals (§8.5).

Pure functions on plain numbers, so each one is tested on toy data. Units: time in ms, memory
in bytes, content in EEW (English-equivalent words).

Confidence intervals are percentile bootstraps (95% by default):
- ``bootstrap_ci``: resample values;
- ``hierarchical_bootstrap``: resample runs (repeats), then requests within each chosen run;
- ``paired_ratio``: resample *items*, keeping each language's value paired with English on the
  same item.
"""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Mapping, Sequence
from statistics import mean, median

import numpy as np

Stat = Callable[[Sequence[float]], float]
CI = tuple[float, float, float]  # estimate, lower, upper


def _percentile_ci(boot: list[float], alpha: float) -> tuple[float, float]:
    lo, hi = np.percentile(boot, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)


def bootstrap_ci(
    values: Sequence[float], stat: Stat = median, n_boot: int = 2000, alpha: float = 0.05,
    seed: int = 0,
) -> CI:
    if not values:
        raise ValueError("bootstrap_ci needs at least one value")
    rng = random.Random(seed)
    vals = list(values)
    boot = [stat(rng.choices(vals, k=len(vals))) for _ in range(n_boot)]
    return float(stat(vals)), *_percentile_ci(boot, alpha)


def hierarchical_bootstrap(
    runs: Sequence[Sequence[float]], stat: Stat = median, n_boot: int = 2000,
    alpha: float = 0.05, seed: int = 0,
) -> CI:
    """Estimate on all values pooled; CI from resampling runs, then values within runs."""
    runs = [list(r) for r in runs if r]
    if not runs:
        raise ValueError("hierarchical_bootstrap needs at least one non-empty run")
    rng = random.Random(seed)
    boot = []
    for _ in range(n_boot):
        sample: list[float] = []
        for run in rng.choices(runs, k=len(runs)):
            sample.extend(rng.choices(run, k=len(run)))
        boot.append(stat(sample))
    pooled = [v for r in runs for v in r]
    return float(stat(pooled)), *_percentile_ci(boot, alpha)


def paired_ratio(
    num: Mapping[str, float], den: Mapping[str, float], stat: Stat = median,
    n_boot: int = 2000, alpha: float = 0.05, seed: int = 0,
) -> CI:
    """``stat`` over shared items of num[i] / den[i]; items are resampled as pairs."""
    keys = sorted(set(num) & set(den))
    if not keys:
        raise ValueError("paired_ratio needs items present in both mappings")
    ratios = [num[k] / den[k] for k in keys]
    return bootstrap_ci(ratios, stat, n_boot, alpha, seed)


def ratio_of_sums(
    num: Mapping[str, float], den: Mapping[str, float], n_boot: int = 2000, alpha: float = 0.05,
    seed: int = 0,
) -> CI:
    """``sum(num) / sum(den)`` over shared items; items are resampled as pairs. Used for
    kappa (EEW per token): long items weigh more, as they do in a scheduler's token budget."""
    keys = sorted(set(num) & set(den))
    if not keys:
        raise ValueError("ratio_of_sums needs items present in both mappings")
    pairs = [(num[k], den[k]) for k in keys]
    if sum(d for _, d in pairs) == 0:
        raise ValueError("ratio_of_sums: denominator sums to zero")
    rng = random.Random(seed)
    boot = []
    for _ in range(n_boot):
        sample = rng.choices(pairs, k=len(pairs))
        d = sum(x for _, x in sample)
        if d:
            boot.append(sum(x for x, _ in sample) / d)
    est = sum(x for x, _ in pairs) / sum(x for _, x in pairs)
    return float(est), *_percentile_ci(boot, alpha)


# ----------------------------------------------------------------------------- RQ1


def token_parity(
    tok_lang: Mapping[str, float], tok_en: Mapping[str, float], seed: int = 0
) -> dict[str, float]:
    """rho_L: median over items of tok_L(i) / tok_en(i), plus mean and a paired 95% CI."""
    est, lo, hi = paired_ratio(tok_lang, tok_en, seed=seed)
    keys = sorted(set(tok_lang) & set(tok_en))
    return {
        "median": est,
        "mean": mean(tok_lang[k] / tok_en[k] for k in keys),
        "ci_lo": lo,
        "ci_hi": hi,
        "n": len(keys),
    }


def per_eew(value: float, eew: float) -> float:
    return value / eew


def kv_bytes_per_answer(
    n_prompt: int, n_out: int, *, n_layers: int, n_kv_heads: int, head_dim: int,
    bytes_per_elem: int,
) -> int:
    return (n_prompt + n_out) * 2 * n_layers * n_kv_heads * head_dim * bytes_per_elem


def blocks_per_answer(tokens_per_answer: int, block_size: int) -> int:
    return math.ceil(tokens_per_answer / block_size)


def capacity_answers(num_blocks: int, block_size: int, tokens_per_answer: int) -> int:
    """Answers that fit at once in a fixed KV pool: floor(num_blocks / blocks_per_answer)."""
    return num_blocks // blocks_per_answer(tokens_per_answer, block_size)


def saturation_throughput(n_answers: int, total_eew: float, wall_ms: float) -> dict[str, float]:
    seconds = wall_ms / 1000.0
    return {"answers_per_s": n_answers / seconds, "eew_per_s": total_eew / seconds}


def cost_per_1000_answers(gpu_price_per_hour: float, answers_per_s: float) -> float:
    return 1000.0 * gpu_price_per_hour / 3600.0 / answers_per_s


# ----------------------------------------------------------------------------- latency


def tpot_ms(first_token_ms: float, finish_ms: float, n_out: int) -> float | None:
    """Time per output token after the first; undefined for one-token answers."""
    if n_out < 2:
        return None
    return (finish_ms - first_token_ms) / (n_out - 1)


def decode_tokens_per_s(decode_ms: float, n_out: int) -> float | None:
    """Decode speed of one request: tokens after the first, per second of decode time
    (the first token belongs to prefill). None when there is no decode phase."""
    if n_out < 2 or decode_ms <= 0:
        return None
    return (n_out - 1) / decode_ms * 1000.0


def tpew_ms(first_token_ms: float, finish_ms: float, eew_out: float) -> float:
    """Time per English-equivalent word of output: (finish - first_token) / EEW_out."""
    return (finish_ms - first_token_ms) / eew_out


def percentiles(values: Sequence[float], ps: Sequence[int] = (50, 95, 99)) -> dict[str, float]:
    qs = np.percentile(list(values), list(ps))
    return {f"p{p}": float(q) for p, q in zip(ps, qs, strict=True)}


# ----------------------------------------------------------------------------- fairness (RQ3)


def fairness_gap(tpew_lang: Sequence[float], tpew_en: Sequence[float], p: int) -> float:
    """G_p = quantile_p(TPEW_L) / quantile_p(TPEW_en)."""
    return float(np.percentile(tpew_lang, p) / np.percentile(tpew_en, p))


def jain_index(xs: Sequence[float]) -> float:
    """(sum x)^2 / (n * sum x^2): 1 when all equal, 1/n when one client gets everything."""
    if not xs:
        raise ValueError("jain_index needs at least one value")
    s, s2 = sum(xs), sum(x * x for x in xs)
    return s * s / (len(xs) * s2) if s2 else 1.0


def price_of_fairness(aps_policy: float, aps_fcfs: float) -> float:
    return 1.0 - aps_policy / aps_fcfs


# ----------------------------------------------------------------------------- RQ2


def speculation_stats(proposed: int, accepted: int, verify_steps: int) -> dict[str, float]:
    """alpha = accepted / proposed; tau = mean accepted draft tokens per verification step."""
    return {"alpha": accepted / proposed, "tau": accepted / verify_steps}


def speedup(decode_ms_per_eew_base: float, decode_ms_per_eew_spec: float) -> float:
    return decode_ms_per_eew_base / decode_ms_per_eew_spec


def delta_nll_per_eew(
    nll_base: Mapping[str, float], nll_quant: Mapping[str, float], eew: Mapping[str, float],
    seed: int = 0,
) -> dict[str, float]:
    """Per item (NLL_quant - NLL_base) / EEW, paired by item; median and bootstrap CI."""
    keys = sorted(set(nll_base) & set(nll_quant) & set(eew))
    if not keys:
        raise ValueError("no shared items")
    deltas = [(nll_quant[k] - nll_base[k]) / eew[k] for k in keys]
    est, lo, hi = bootstrap_ci(deltas, seed=seed)
    return {"median": est, "ci_lo": lo, "ci_hi": hi, "n": len(keys)}
