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
FIGURES = [
    ("latency", "ttft_ms", "TTFT (ms)"),
    ("latency", "decode_ms_per_eew_out", "Decode time per English-equivalent word (ms)"),
    ("throughput", "answers_per_s", "Saturation throughput (answers/s)"),
]


def _fmt(cell: dict[str, float] | None) -> str:
    if not cell:
        return "-"
    return f"{cell['median']:.4g} [{cell['ci_lo']:.4g}, {cell['ci_hi']:.4g}]"


def _table(block: dict[str, Any], cols: list[tuple[str, str]]) -> list[str]:
    lines = ["| lang | " + " | ".join(label for _, label in cols) + " |"]
    lines.append("|---" * (len(cols) + 1) + "|")
    for lang, metrics in sorted(block.items()):
        lines.append(f"| {lang} | " + " | ".join(_fmt(metrics.get(k)) for k, _ in cols) + " |")
    return lines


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


def write_report(run_dir: str | Path) -> Path:
    run_dir = Path(run_dir)
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    meta = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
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
