"""Compare batch-sweep runs of several systems in one figure (one run folder per system).

    python scripts/plot_batch_sweep.py results/m1_batch_sweep/<id1> <id2> <id3> \
        --lang eng_Latn --out docs/figures/m1_batch_sweep.png

Four panels against batch size: TTFT, decode tokens/s per request, output tokens/s and peak KV
bytes in use. Each point is the run's median with its 95% CI; every number comes from the
runs' summary.json files, whose run IDs are printed under the figure.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Categorical slots 1-5 of the dataviz reference palette (light surface), in fixed order.
# MiniServe runs are told apart by the attention backend recorded in run.json.
COLORS = {"miniserve": "#257de0", "hf": "#f47230", "vllm": "#00b894",
          "miniserve:paged_reference": "#f2a600", "miniserve:paged_batched": "#257de0",
          "miniserve:paged_batched_efficient": "#ee7fac"}
LABELS = {"miniserve": "MiniServe", "hf": "HF generate", "vllm": "vLLM",
          "miniserve:paged_reference": "MiniServe (reference)",
          "miniserve:paged_batched": "MiniServe (paged_batched)",
          "miniserve:paged_batched_efficient": "MiniServe (paged_batched, fused SDPA)"}
GRID, AXIS, INK, INK_2 = "#e7e7e7", "#c2c2c2", "#0b0b0b", "#5c5c5c"
PANELS = [
    ("ttft_ms", "Time to first token (ms)", 1.0, True),
    ("decode_tokens_per_s", "Decode tokens/s per request", 1.0, False),
    ("output_tokens_per_s", "Output tokens/s, all requests", 1.0, True),
    ("peak_kv_bytes", "Peak KV cache in use (MiB)", 2.0**-20, False),
]


def load_series(run_dir: Path, lang: str) -> tuple[str, str, dict[int, dict]]:
    """(series key, run_id, {batch size: metrics}) from one batch-sweep run folder. The key is
    the system, plus the attention backend for MiniServe runs that record one."""
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    meta = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    (system, modes), = summary.items()
    if "batch" not in modes:
        raise ValueError(f"{run_dir} has no batch-sweep results")
    if system == "miniserve" and f"miniserve:{meta.get('attention_backend')}" in LABELS:
        system = f"miniserve:{meta['attention_backend']}"
    by_size = {int(k[1:]): v[lang] for k, v in modes["batch"].items() if lang in v}
    return system, meta["run_id"], by_size


def _label_line_ends(ax, ends: list[tuple[float, float, str]], gap_px: float = 12.0) -> None:
    """Name each line at its last point, nudging labels apart vertically so none overlap."""
    fig = ax.figure
    fig.canvas.draw()  # final limits and scales, so data -> pixel is exact
    to_px = ax.transData.transform
    placed = sorted((to_px((x, y))[1], x, y, text) for x, y, text in ends)
    ys: list[float] = []
    for py, *_ in placed:
        ys.append(max(py, ys[-1] + gap_px) if ys else py)
    for (py, x, y, text), ny in zip(placed, ys, strict=True):
        ax.annotate(text, (x, y), xytext=(6, ny - py), textcoords="offset points",
                    va="center", fontsize=7, color=INK_2)


def plot(runs: list[Path], lang: str, out: Path) -> Path:
    series = [load_series(r, lang) for r in runs]
    fig, axes = plt.subplots(2, 2, figsize=(10.0, 6.8), dpi=150)
    for ax, (metric, title, scale, log_y) in zip(axes.flat, PANELS, strict=True):
        ends: list[tuple[float, float, str]] = []
        for system, _, by_size in series:
            sizes = sorted(b for b, m in by_size.items() if metric in m)
            cells = [by_size[b][metric] for b in sizes]
            med = [c["median"] * scale for c in cells]
            err = [[(c["median"] - c["ci_lo"]) * scale for c in cells],
                   [(c["ci_hi"] - c["median"]) * scale for c in cells]]
            ax.errorbar(sizes, med, yerr=err, color=COLORS[system], marker="o", markersize=4,
                        linewidth=2, capsize=3, label=LABELS[system])
            ends.append((sizes[-1], med[-1], LABELS[system]))
        ax.set_xscale("log", base=2)
        all_sizes = sorted({b for _, _, s in series for b in s})
        ax.set_xticks(all_sizes, [str(b) for b in all_sizes])
        ax.set_xlim(all_sizes[0] / 1.4, all_sizes[-1] * 2.6)  # room for the line labels
        if log_y:
            ax.set_yscale("log")
        ax.set_title(title, color=INK, fontsize=9, loc="left")
        ax.grid(axis="y", color=GRID, linewidth=0.8, which="both")
        ax.set_axisbelow(True)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(AXIS)
        ax.tick_params(colors=INK_2, labelsize=7, length=0)
        _label_line_ends(ax, ends)
    for ax in axes[1]:
        ax.set_xlabel("batch size (requests per wave)", color=INK_2, fontsize=8)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", frameon=False, fontsize=8, ncol=len(series))
    ids = [f"{LABELS[s]} {rid}" for s, rid, _ in series]
    lines = [" · ".join(ids[i : i + 3]) for i in range(0, len(ids), 3)]
    footer = f"{lang} · median, 95% CI · runs: " + "\n".join(lines)
    fig.text(0.01, 0.01, footer, fontsize=6, color=INK_2, va="bottom")
    fig.tight_layout(rect=(0, 0.02 + 0.018 * len(lines), 1, 0.95))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    return out


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--lang", default="eng_Latn")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    print(plot(args.runs, args.lang, args.out))  # noqa: T201


if __name__ == "__main__":
    main()
