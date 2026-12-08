"""Tables and figures from one run folder.

    python -m miniserve.bench.report results/<experiment>/<run_id>

Writes ``report.md`` (median [95% CI] tables, with the run ID) and ``figures/*.png`` into the
run folder. Every number comes from that run's ``summary.json``.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Single-series styling (dataviz reference palette, light surface).
SERIES = "#257de0"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
INK = "#0b0b0b"
INK_2 = "#5c5c5c"

LATENCY_COLS = [
    ("ttft_ms", "TTFT ms"),
    ("decode_ms", "decode ms"),
    ("total_ms", "total ms"),
    ("decode_ms_per_eew_out", "decode ms / EEW"),
    ("tpot_ms", "TPOT ms"),
    ("n_prompt", "prompt tokens"),
    ("n_out", "output tokens"),
]
THROUGHPUT_COLS = [("answers_per_s", "answers/s"), ("eew_per_s", "EEW/s")]
BATCH_COLS = [
    ("ttft_ms", "TTFT ms", 1.0),
    ("decode_tokens_per_s", "decode tokens/s per request", 1.0),
    ("output_tokens_per_s", "output tokens/s", 1.0),
    ("answers_per_s", "answers/s", 1.0),
    ("eew_per_s", "EEW/s", 1.0),
    ("peak_kv_bytes", "peak KV MiB", 2.0**-20),
    ("peak_gpu_bytes", "peak GPU MiB", 2.0**-20),
]
FIGURES = [
    ("latency", "ttft_ms", "TTFT (ms)"),
    ("latency", "decode_ms_per_eew_out", "Decode time per English-equivalent word (ms)"),
    ("throughput", "answers_per_s", "Saturation throughput (answers/s)"),
]


def _fmt(cell: dict[str, float] | None) -> str:
    if not cell:
        return "-"
    est = next(cell[k] for k in ("median", "mean", "value") if k in cell)
    return f"{est:.4g} [{cell['ci_lo']:.4g}, {cell['ci_hi']:.4g}]"


def _est(cell: dict[str, float]) -> float:
    return next(cell[k] for k in ("median", "mean", "value") if k in cell)


def _table(block: dict[str, Any], cols: list[tuple[str, str]]) -> list[str]:
    lines = ["| lang | " + " | ".join(label for _, label in cols) + " |"]
    lines.append("|---" * (len(cols) + 1) + "|")
    for lang, metrics in sorted(block.items()):
        lines.append(f"| {lang} | " + " | ".join(_fmt(metrics.get(k)) for k, _ in cols) + " |")
    return lines


def _scaled(cell: dict[str, float] | None, factor: float) -> dict[str, float] | None:
    if not cell:
        return None
    return {k: (v * factor if k in ("median", "ci_lo", "ci_hi") else v) for k, v in cell.items()}


def _batch_size(key: str) -> int:
    return int(key[1:])  # "b16" -> 16


def _batch_table(block: dict[str, Any]) -> list[str]:
    """One row per (batch size, language) of the batch sweep; bytes shown in MiB."""
    lines = ["| batch size | lang | " + " | ".join(label for _, label, _ in BATCH_COLS) + " |"]
    lines.append("|---" * (len(BATCH_COLS) + 2) + "|")
    for key in sorted(block, key=_batch_size):
        for lang, metrics in sorted(block[key].items()):
            cells = [_fmt(_scaled(metrics.get(k), f)) for k, _, f in BATCH_COLS]
            lines.append(f"| {_batch_size(key)} | {lang} | " + " | ".join(cells) + " |")
    return lines


def _batch_chart(block: dict[str, Any], metric: str, title: str, path: Path,
                 run_id: str) -> None:
    """Metric against batch size (log2 axis): one line per language, median and 95% CI."""
    sizes = sorted(block, key=_batch_size)
    langs = sorted({lang for k in sizes for lang in block[k]})
    fig, ax = plt.subplots(figsize=(5.2, 3.6), dpi=150)
    for lang in langs:
        xs = [_batch_size(k) for k in sizes if metric in block[k].get(lang, {})]
        cells = [block[f"b{x}"][lang][metric] for x in xs]
        med = [c["median"] for c in cells]
        err = [[c["median"] - c["ci_lo"] for c in cells], [c["ci_hi"] - c["median"] for c in cells]]
        ax.errorbar(xs, med, yerr=err, marker="o", markersize=4, linewidth=2, capsize=3,
                    color=SERIES if len(langs) == 1 else None, label=lang)
    ax.set_xscale("log", base=2)
    ax.set_xticks(sorted({_batch_size(k) for k in sizes}),
                  [str(_batch_size(k)) for k in sorted(sizes, key=_batch_size)])
    ax.set_xlabel("batch size (requests per wave)", color=INK_2, fontsize=8)
    ax.set_title(title, color=INK, fontsize=10, loc="left")
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.tick_params(colors=INK_2, labelsize=8, length=0)
    if len(langs) > 1:
        ax.legend(frameon=False, fontsize=8)
    fig.text(0.99, 0.01, f"run {run_id} · median, 95% CI", ha="right", fontsize=6, color=INK_2)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def _ratio_table(block: dict[str, Any]) -> list[str]:
    rows = {lang: v[k] for lang, v in block.items() for k in v if k.startswith("ratio_to_")}
    if not rows:
        return []
    metrics = sorted({m for r in rows.values() for m in r})
    lines = ["", "Paired ratio to English (same documents):", ""]
    lines.append("| lang | " + " | ".join(metrics) + " |")
    lines.append("|---" * (len(metrics) + 1) + "|")
    for lang, r in sorted(rows.items()):
        lines.append(f"| {lang} | " + " | ".join(_fmt(r.get(m)) for m in metrics) + " |")
    return lines


def _bar_chart(block: dict[str, Any], metric: str, title: str, path: Path, run_id: str) -> None:
    langs = sorted(lang for lang, v in block.items() if metric in v)
    if not langs:
        return
    cells = [block[lang][metric] for lang in langs]
    med = [c["median"] for c in cells]
    err = [[c["median"] - c["ci_lo"] for c in cells], [c["ci_hi"] - c["median"] for c in cells]]
    fig, ax = plt.subplots(figsize=(1.2 * len(langs) + 2.5, 3.6), dpi=150)
    ax.bar(langs, med, width=0.5, color=SERIES, yerr=err, ecolor=INK_2, capsize=3,
           error_kw={"elinewidth": 1})
    ax.set_title(title, color=INK, fontsize=10, loc="left")
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.tick_params(colors=INK_2, labelsize=8, length=0)
    fig.text(0.99, 0.01, f"run {run_id} · median, 95% CI", ha="right", fontsize=6, color=INK_2)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# ----------------------------------------------------------------------------- tokenizer study

TOKENIZER_TABLES = [
    ("rho", "Token parity rho_L (median over items of tok_L / tok_en)"),
    ("rho_mean", "Token parity, mean over items"),
    ("rho_sum", "Token parity, corpus level (total tokens in L / total in English)"),
    ("tokens_per_eew", "Tokens per English-equivalent word (total tokens / total EEW)"),
    ("kappa", "kappa: EEW per token (total EEW / total tokens), used by CF-VTC"),
    ("tokens_per_item", "Tokens per item (median)"),
]


def _lang_by_tokenizer_table(block: dict[str, Any], metric: str) -> list[str]:
    names = sorted(block)
    langs = sorted({lang for v in block.values() for lang in v})
    lines = ["| lang | " + " | ".join(names) + " |", "|---" * (len(names) + 1) + "|"]
    for lang in langs:
        cells = [_fmt(block[n].get(lang, {}).get(metric)) for n in names]
        lines.append(f"| {lang} | " + " | ".join(cells) + " |")
    return lines


def _parity_panels(block: dict[str, Any], path: Path, run_id: str) -> None:
    """Small multiples: one panel per tokenizer, languages and the rho scale shared by every
    panel (so bars compare across tokenizers), median rho with its 95% CI, and a reference line
    at parity (1.0). One colour: panels, not hues, separate tokenizers."""
    names = sorted(block)
    langs = sorted({lang for v in block.values() for lang in v})
    fig, axes = plt.subplots(1, len(names), figsize=(2.3 * len(names) + 1.2, 0.28 * len(langs)
                             + 1.4), dpi=150, sharex=True, sharey=True, squeeze=False)
    for ax, name in zip(axes[0], names, strict=True):
        ys = [i for i, lang in enumerate(langs) if "rho" in block[name].get(lang, {})]
        cells = [block[name][langs[i]]["rho"] for i in ys]
        med = [c["median"] for c in cells]
        err = [[c["median"] - c["ci_lo"] for c in cells], [c["ci_hi"] - c["median"] for c in cells]]
        ax.barh(ys, med, height=0.55, color=SERIES, xerr=err, ecolor=INK_2, capsize=2,
                error_kw={"elinewidth": 1})
        ax.axvline(1.0, color=INK_2, linewidth=1, linestyle=(0, (3, 2)))
        ax.set_title(name, color=INK, fontsize=9, loc="left")
        ax.grid(axis="x", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(AXIS)
        ax.tick_params(colors=INK_2, labelsize=7, length=0)
    axes[0][0].set_yticks(range(len(langs)), langs)
    axes[0][0].invert_yaxis()
    fig.suptitle("Token parity with English (rho_L; 1.0 = same number of tokens)", x=0.01,
                 ha="left", fontsize=10, color=INK)
    fig.text(0.99, 0.01, f"run {run_id} · median, 95% CI", ha="right", fontsize=6, color=INK_2)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def write_tokenizer_report(run_dir: Path, summary: dict[str, Any], meta: dict[str, Any]) -> Path:
    block = summary["tokenizer_tax"]
    run_id = meta["run_id"]
    data = (f"{meta.get('data_source')}/{meta.get('data_split')} @ "
            f"{str(meta.get('data_revision'))[:12]}, {meta.get('n_items')} items")
    lines = [
        f"# {meta['experiment']} — run {run_id}",
        "",
        f"- commit `{meta.get('git_commit')}` (dirty: {meta.get('git_dirty')}), CPU only",
        f"- data: {data}",
    ]
    if meta.get("data_fallback_reason"):
        lines.append(f"- fallback data used because: {meta['data_fallback_reason']}")
    pending = meta.get("tokenizers_pending") or []
    if pending:
        lines.append(f"- tokenizers not yet run: {', '.join(pending)}")
    lines.append("- cells: estimate [95% bootstrap CI over items]")
    for metric, title in TOKENIZER_TABLES:
        lines += ["", f"## {title}", ""] + _lang_by_tokenizer_table(block, metric)
    figures = run_dir / "figures"
    figures.mkdir(exist_ok=True)
    _parity_panels(block, figures / "tokenizer_parity.png", run_id)
    lines += ["", "![Token parity](figures/tokenizer_parity.png)"]
    report = run_dir / "report.md"
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report


def write_report(run_dir: str | Path) -> Path:
    run_dir = Path(run_dir)
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    meta = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    if "tokenizer_tax" in summary:
        return write_tokenizer_report(run_dir, summary, meta)
    run_id = meta["run_id"]
    lines = [
        f"# {meta['experiment']} — run {run_id}",
        "",
        f"- commit `{meta.get('git_commit')}` (dirty: {meta.get('git_dirty')}), "
        f"GPU {meta.get('gpu_name')}, dtype {meta.get('dtype')}, "
        f"backend {meta.get('attention_backend')}",
        f"- data: {meta.get('data_source')} @ {str(meta.get('data_revision'))[:12]}, "
        f"grouping {meta.get('grouping')}",
        "- cells: median [95% bootstrap CI]",
    ]
    figures = run_dir / "figures"
    figures.mkdir(exist_ok=True)
    for system, modes in summary.items():
        for mode, block in modes.items():
            lines += ["", f"## {system} · {mode}", ""]
            if mode == "batch":
                lines += _batch_table(block)
                _batch_chart(block, "output_tokens_per_s", "Output tokens/s by batch size",
                             figures / f"{system}_batch_output_tokens_per_s.png", run_id)
                continue
            cols = THROUGHPUT_COLS if mode == "throughput" else LATENCY_COLS
            lines += _table(block, cols)
            if mode != "throughput":
                lines += _ratio_table(block)
        for mode, metric, title in FIGURES:
            if mode in modes:
                _bar_chart(modes[mode], metric, title,
                           figures / f"{system}_{mode}_{metric}.png", run_id)
    report = run_dir / "report.md"
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Write report.md and figures for a run")
    parser.add_argument("run_dir")
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logging.getLogger(__name__).info("wrote %s", write_report(parser.parse_args(argv).run_dir))


if __name__ == "__main__":
    main()
