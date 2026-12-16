#!/usr/bin/env python
"""Figure D of paper section 4.3 (TASKS E7): low perplexity can mean collapse.

Left: Gen PPL against entropy H (GPT-2 tokens) at every milestone of every arm,
with our real-data row as the reference point. Right: ``pairwise_agree`` over
generator steps, with the SPEC 10.5 flag at 0.5. Milestones above the flag are
drawn hollow. Every point comes from the merged milestone evals
(``results/<run_id>/eval/step_<n>.json``), read as in ``gate_report.py``.

Usage:
    python scripts/plot_fig_d.py
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import LogLocator, NullFormatter, ScalarFormatter  # noqa: E402

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.gate_report import FLAG_AGREE, REF_H, REF_PPL, curve, load_run  # noqa: E402
from scripts.paper_results import parse_arms  # noqa: E402
from scripts.paper_style import GRID, INK, MUTED, arm_style  # noqa: E402

FIG_SIZE = (7.0, 2.9)
DPI = 300
NEEDED = ("h_gpt2", "pairwise_agree")


def load(results_dir: str | Path, arms: list[tuple[str, str]]) -> list[dict[str, Any]]:
    """Every arm's milestone points; a missing run or metric raises.

    Raises:
        FileNotFoundError: a run has no merged eval records.
        ValueError: a record lacks entropy or ``pairwise_agree``.
    """
    out = []
    for index, (label, run_id) in enumerate(arms):
        points = curve(load_run(results_dir, run_id))
        for point in points:
            for key in NEEDED:
                if point[key] is None:
                    raise ValueError(f"{run_id} step {point['step']}: no {key} in its record")
        style = arm_style(label, index)
        out.append({"label": label, "run_id": run_id, "points": points,
                    "color": style.color, "marker": style.marker})
    return out


def collapsed(points: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [p for p in points if p["pairwise_agree"] > FLAG_AGREE]


def _series(ax: Any, arm: dict[str, Any], xs: list[float], ys: list[float]) -> None:
    ax.plot(xs, ys, "-", color=arm["color"], linewidth=1.3, alpha=0.85, zorder=2)
    for x, y, point in zip(xs, ys, arm["points"]):
        hollow = point["pairwise_agree"] > FLAG_AGREE
        ax.plot([x], [y], arm["marker"], markersize=4.5, zorder=3,
                markerfacecolor="white" if hollow else arm["color"],
                markeredgecolor=arm["color"], markeredgewidth=1.1)


def plot(arms: list[dict[str, Any]], out_path: Path) -> None:
    fig, (left, right) = plt.subplots(1, 2, figsize=FIG_SIZE,
                                      gridspec_kw={"width_ratios": [1.25, 1.0]})
    for arm in arms:
        points = arm["points"]
        _series(left, arm, [p["h_gpt2"] for p in points], [p["ppl"] for p in points])
        _series(right, arm, [p["step"] / 1000 for p in points],
                [p["pairwise_agree"] for p in points])
    left.plot([REF_H], [REF_PPL], "*", markersize=12, color=INK, zorder=5)
    left.annotate(f"real text\n({REF_PPL:.2f}, H {REF_H:.2f})", (REF_H, REF_PPL),
                  xytext=(-8, -4), textcoords="offset points", ha="right", va="top",
                  fontsize=7, color=INK)
    left.set_yscale("log")
    left.yaxis.set_major_locator(LogLocator(subs=(1.0, 2.0, 5.0)))
    left.yaxis.set_major_formatter(ScalarFormatter())
    left.yaxis.set_minor_formatter(NullFormatter())
    left.set_xlabel("entropy H per sample (nats, GPT-2 tokens)", fontsize=8)
    left.set_ylabel("Gen PPL (GPT-2-large, log)", fontsize=8)
    left.set_title("perplexity against entropy, every milestone", fontsize=8)
    right.axhline(FLAG_AGREE, color=MUTED, linestyle=(0, (6, 4)), linewidth=1.0, zorder=1)
    right.annotate("collapse flag, 0.5", (0.6, FLAG_AGREE), xytext=(0, 3),
                   textcoords="offset points", fontsize=7, color=MUTED)
    right.set_ylim(0.0, 0.7)
    right.set_xlabel("generator steps (thousands)", fontsize=8)
    right.set_ylabel("pairwise token agreement", fontsize=8)
    right.set_title("how alike two samples are", fontsize=8)
    for ax in (left, right):
        ax.grid(True, color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
        ax.tick_params(labelsize=7)
        ax.spines[["top", "right"]].set_visible(False)
    handles = [plt.Line2D([], [], color=a["color"], marker=a["marker"], markersize=4.5,
                          linewidth=1.3, label=a["label"]) for a in arms]
    handles.append(plt.Line2D([], [], color=MUTED, marker="^", markersize=4.5,
                              markerfacecolor="white", linestyle="none",
                              label="collapsed milestone"))
    fig.legend(handles=handles, loc="lower center", ncol=5, fontsize=7, frameon=False)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=DPI)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--arm", action="append", metavar="LABEL=RUN_ID")
    parser.add_argument("--out", type=Path, default=Path("figures/fig_d_collapse.png"))
    args = parser.parse_args(argv)
    arms = load(args.results, parse_arms(args.arm))
    plot(arms, args.out)
    for arm in arms:
        for p in collapsed(arm["points"]):
            print(f"{arm['label']} step {p['step']}: collapsed "
                  f"(pairwise_agree {p['pairwise_agree']:.3f})")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
