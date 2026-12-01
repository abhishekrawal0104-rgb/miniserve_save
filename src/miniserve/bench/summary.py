"""summary.json from raw.jsonl records: medians with 95% bootstrap CIs (ARCHITECTURE §8.4–8.5).

Layout: ``summary[system][mode][lang][metric] = {median, ci_lo, ci_hi, n}``.
- latency / online: per-request metrics; CI resamples repeats, then requests within them.
  ``ratio_to_eng_Latn`` holds paired ratios to English on the same documents (each document's
  value is first reduced to its median over repeats).
- throughput: one value per repeat (answers/s, EEW/s); CI resamples repeats.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Sequence
from statistics import median
from typing import Any

from miniserve.bench import metrics as m
from miniserve.bench.data import ENGLISH

Record = dict[str, Any]

_LATENCY_METRICS: dict[str, Callable[[Record], float | None]] = {
    "ttft_ms": lambda r: r["ttft_ms"],
    "prefill_ms": lambda r: r["prefill_ms"],
    "decode_ms": lambda r: r["decode_ms"],
    "total_ms": lambda r: r["total_ms"],
    "queue_ms": lambda r: r["queue_ms"],
    "ttft_ms_per_eew_in": lambda r: r["ttft_ms"] / r["eew_in"],
    "decode_ms_per_eew_out": lambda r: r["decode_ms"] / r["eew_out"],
    "total_ms_per_eew_out": lambda r: r["total_ms"] / r["eew_out"],
    "tpot_ms": lambda r: m.tpot_ms(r["first_token_ms"], r["finish_ms"], r["n_out"]),
    "n_prompt": lambda r: float(r["n_prompt"]),
    "n_out": lambda r: float(r["n_out"]),
}
_RATIO_METRICS = ("ttft_ms", "decode_ms", "total_ms", "n_prompt", "n_out")


def _ci_dict(ci: tuple[float, float, float], n: int) -> dict[str, float]:
    est, lo, hi = ci
    return {"median": est, "ci_lo": lo, "ci_hi": hi, "n": n}


def _by(records: Sequence[Record], *keys: str) -> dict[tuple, list[Record]]:
    groups: dict[tuple, list[Record]] = defaultdict(list)
    for r in records:
        groups[tuple(r[k] for k in keys)].append(r)
    return groups


def _latency_lang(records: Sequence[Record]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    runs = _by(records, "repeat")
    for name, fn in _LATENCY_METRICS.items():
        per_run = [[v for r in rs if (v := fn(r)) is not None] for rs in runs.values()]
        if any(per_run):
            out[name] = _ci_dict(m.hierarchical_bootstrap(per_run), sum(map(len, per_run)))
    tpew = [m.tpew_ms(r["first_token_ms"], r["finish_ms"], r["eew_out"]) for r in records]
    out["tpew_ms"] = {**_ci_dict(m.bootstrap_ci(tpew), len(tpew)), **m.percentiles(tpew)}
    return out


def _per_item(records: Sequence[Record], metric: str) -> dict[str, float]:
    fn = _LATENCY_METRICS[metric]
    vals: dict[str, list[float]] = defaultdict(list)
    for r in records:
        v = fn(r)
        if v is not None:
            vals[r["item_id"]].append(v)
    return {k: median(v) for k, v in vals.items()}


def _throughput_lang(records: Sequence[Record]) -> dict[str, Any]:
    answers, eews = [], []
    for rs in _by(records, "repeat").values():
        wall = max(r["finish_ms"] for r in rs) - min(r["arrival_ms"] for r in rs)
        t = m.saturation_throughput(len(rs), sum(r["eew_out"] for r in rs), wall)
        answers.append(t["answers_per_s"])
        eews.append(t["eew_per_s"])
    return {
        "answers_per_s": _ci_dict(m.bootstrap_ci(answers), len(answers)),
        "eew_per_s": _ci_dict(m.bootstrap_ci(eews), len(eews)),
    }


def summarize(records: Sequence[Record]) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    for (system, mode), rs in _by(records, "system", "mode").items():
        by_lang = {lang: g for (lang,), g in _by(rs, "lang").items()}
        block: dict[str, Any] = {}
        for lang, g in by_lang.items():
            block[lang] = _throughput_lang(g) if mode == "throughput" else _latency_lang(g)
        if mode != "throughput" and ENGLISH in by_lang:
            for lang, g in by_lang.items():
                if lang == ENGLISH:
                    continue
                ratios = {}
                for metric in _RATIO_METRICS:
                    num, den = _per_item(g, metric), _per_item(by_lang[ENGLISH], metric)
                    if set(num) & set(den):
                        shared = len(set(num) & set(den))
                        ratios[metric] = _ci_dict(m.paired_ratio(num, den), shared)
                block[lang][f"ratio_to_{ENGLISH}"] = ratios
        summary.setdefault(system, {})[mode] = block
    return summary
