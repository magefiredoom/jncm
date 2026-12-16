#!/usr/bin/env python
"""Method diagrams of the paper (section 3): schematics, not results.

Three figures, each drawn with matplotlib shapes:

  - ``diagram_hierarchy.png``: the K levels, one cell per code, and the loop that
    generates them coarse to fine (SPEC 2, 4.1, 5.6).
  - ``diagram_codes.png``: the discrete and the continuous code, and the three
    predictors (SPEC 4.2, 4.3, 5.3). Its small curves are schematic.
  - ``diagram_jepa.png``: joint training with EMA targets (SPEC 8).

Every number printed in them (level lengths, codebook size, code width, noise,
bits per position, Euler steps) is read from the dev config, so a diagram cannot
drift from the runs.

Usage:
    python scripts/plot_diagrams.py
    python scripts/plot_diagrams.py --out_dir figures --format pdf
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import sys
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402
import numpy as np  # noqa: E402

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from jncm.config import load_config  # noqa: E402
from jncm.levels import get_level_schedule  # noqa: E402
from jncm.utils import bits_per_position  # noqa: E402
from scripts.paper_style import AQUA, BLUE, INK, MUTED, ORANGE, VIOLET  # noqa: E402

DEV_CONFIG = Path(__file__).resolve().parent.parent / "configs" / "tinystories_dev.yaml"
WIDTH = 5.5  # inches: the ICLR text width, so nothing is rescaled in print
DPI = 300
PANEL = "#f4f5f7"
EDGE = "#b9bec6"


@dataclass(frozen=True)
class MethodValues:
    levels: list[int]
    length: int
    codebook: int
    code_width: int
    sigma: float
    vq_bits: float
    noisy_bits: float
    flow_steps: int


def method_values(config: str | Path) -> MethodValues:
    """The numbers printed in the diagrams, from one config file."""
    cfg = load_config(config)
    tok = cfg.tokenizer
    return MethodValues(
        levels=get_level_schedule(cfg.L, tok.K),
        length=cfg.L,
        codebook=tok.V_k,
        code_width=tok.d_k,
        sigma=tok.sigma_k,
        vq_bits=bits_per_position(quantizer="vq", V_k=tok.V_k),
        noisy_bits=bits_per_position(quantizer="noisy", d_k=tok.d_k, sigma_k=tok.sigma_k),
        flow_steps=cfg.generator.flow_steps,
    )


def _canvas(height: float) -> tuple[Any, Any]:
    """A figure whose data units are inches."""
    fig = plt.figure(figsize=(WIDTH, height))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, WIDTH)
    ax.set_ylim(0, height)
    ax.axis("off")
    return fig, ax


def _box(ax: Any, x: float, y: float, w: float, h: float, text: str, *,
         face: str = PANEL, edge: str = EDGE, size: float = 7, color: str = INK) -> None:
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.05",
                                facecolor=face, edgecolor=edge, linewidth=0.9, zorder=2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size,
            color=color, zorder=3, linespacing=1.25)


def _arrow(ax: Any, start: tuple[float, float], end: tuple[float, float], *,
           color: str = INK, style: str = "-", bend: str = "arc3") -> None:
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=7,
                                 linewidth=0.9, color=color, linestyle=style,
                                 connectionstyle=bend, shrinkA=0, shrinkB=0, zorder=2))


def _text(ax: Any, x: float, y: float, text: str, *, size: float = 7,
          color: str = INK, ha: str = "left", va: str = "center",
          weight: str = "normal") -> None:
    ax.text(x, y, text, ha=ha, va=va, fontsize=size, color=color, weight=weight,
            linespacing=1.25, zorder=4)


def _save(fig: Any, out: Path) -> Path:
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=DPI, facecolor="white")
    plt.close(fig)
    return out


def draw_hierarchy(v: MethodValues, out: Path) -> Path:
    """Figure 1: the levels, one cell per code, and the generation loop."""
    height = 2.95
    fig, ax = _canvas(height)
    _text(ax, 0.08, height - 0.14, "(a) One text as codes, coarse to fine", weight="bold")
    left, width, cell_h, pitch = 0.42, 2.3, 0.125, 0.185
    top = height - 0.60
    _text(ax, 0.30, top + 0.24, "level", size=6, color=MUTED, ha="right")
    _text(ax, left + width + 0.08, top + 0.24, "codes", size=6, color=MUTED)
    tints = plt.get_cmap("Blues")(np.linspace(0.40, 0.85, len(v.levels)))
    for k, (count, tint) in enumerate(zip(v.levels, tints), start=1):
        y = top - (k - 1) * pitch
        gap = min(0.02, width / count * 0.22)
        cell_w = (width - gap * (count - 1)) / count
        for i in range(count):
            cell = Rectangle((left + i * (cell_w + gap), y), cell_w, cell_h, linewidth=0,
                             facecolor=tint, zorder=2)
            cell.set_gid("code")
            ax.add_patch(cell)
        _text(ax, 0.30, y + cell_h / 2, str(k), size=6.5, ha="right")
        _text(ax, left + width + 0.08, y + cell_h / 2, str(count), size=6.5)
    _text(ax, left, 0.14, f"Every level spans the same {v.length} tokens.", size=6.5,
          color=MUTED)

    x, w, h = 3.42, 1.62, 0.34
    mid = x + w / 2
    _text(ax, x - 0.12, height - 0.14, "(b) Generating level k", weight="bold")
    ys = [2.28, 1.74, 1.20, 0.66]
    _box(ax, x, ys[0], w, h, "Reconstruction so far\n" + r"$\hat{z}_{k-1}$  (empty at $k=1$)",
         size=6.5)
    _box(ax, x, ys[1], w, h, "Transformer\n(attends within level k)", size=6.5)
    _box(ax, x, ys[2], w, h, "Head predicts all\nlevel-k codes at once", size=6.5,
         face="#e4effc", edge=BLUE)
    _box(ax, x, ys[3], w, h, r"$\hat{z}_k=\hat{z}_{k-1}+R_k(\mathrm{codes})$", size=7)
    for upper, lower in zip(ys, ys[1:]):
        _arrow(ax, (mid, upper), (mid, lower + h))
    side = x + w + 0.17
    ax.plot([x + w, side, side], [ys[3] + h / 2, ys[3] + h / 2, ys[0] + h / 2],
            color=INK, linewidth=0.9, zorder=2)
    _arrow(ax, (side, ys[0] + h / 2), (x + w, ys[0] + h / 2))
    ax.text(side + 0.09, (ys[0] + ys[3] + h) / 2, f"next level, {len(v.levels)} passes in all",
            rotation=90, ha="center", va="center", fontsize=6.5, color=MUTED)
    _box(ax, x, 0.08, w, 0.30, f"Decoder writes all {v.length}\ntokens once, at the end",
         size=6.5)
    _arrow(ax, (mid, ys[3]), (mid, 0.38))
    return _save(fig, out)


def _bimodal(x: np.ndarray) -> np.ndarray:
    return np.exp(-((x + 1.15) ** 2) / 0.18) + 0.8 * np.exp(-((x - 1.15) ** 2) / 0.18)


def draw_codes(v: MethodValues, out: Path) -> Path:
    """Figure 2: the two code types and the three predictors (schematic curves)."""
    height = 3.05
    fig, ax = _canvas(height)
    cols = [(0.62, BLUE, ("Discrete (vq)", "+ categorical")),
            (2.28, ORANGE, ("Continuous", "+ flow matching")),
            (3.94, AQUA, ("Continuous", "+ regression"))]
    w = 1.46
    for x, color, title in cols:
        ax.add_patch(Rectangle((x, height - 0.10), w, 0.045, facecolor=color, linewidth=0))
        for line, text in enumerate(title):
            _text(ax, x + w / 2, height - 0.27 - 0.12 * line, text, ha="center",
                  va="baseline", weight="bold")
    for y, label in ((2.02, "Code for\none\nposition"), (0.80, "How it is\npredicted")):
        _text(ax, 0.06, y, label, size=6.5, color=MUTED)
    ax.plot([0.06, WIDTH - 0.08], [1.40, 1.40], color=EDGE, linewidth=0.6)

    # Codes: one entry of a codebook; a point sent through a noisy channel.
    x0 = cols[0][0] + 0.25
    for row in range(5):
        for col in range(9):
            chosen = (row, col) == (2, 5)
            ax.add_patch(Circle((x0 + col * 0.12, 1.86 + row * 0.12),
                                0.045 if chosen else 0.026, linewidth=0,
                                facecolor=BLUE if chosen else "#c4c9d0", zorder=3))
    _text(ax, cols[0][0] + w / 2, 1.60, f"1 of {v.codebook:,} codebook entries\n"
          f"{v.vq_bits:.0f} bits", size=6.5, ha="center")
    span_left, span_right = cols[1][0], cols[2][0] + w
    cx, cy = (span_left + span_right) / 2, 2.10
    for radius, alpha in ((0.30, 0.10), (0.21, 0.16), (0.12, 0.24)):
        ax.add_patch(Circle((cx, cy), radius, facecolor=MUTED, alpha=alpha, linewidth=0))
    ax.add_patch(Circle((cx, cy), 0.035, facecolor=INK, linewidth=0, zorder=4))
    sent = (cx + 0.16, cy + 0.11)
    ax.add_patch(Circle(sent, 0.035, facecolor="white", edgecolor=INK, linewidth=1.0, zorder=4))
    ax.annotate("clean code", (cx - 0.04, cy), (cx - 0.52, cy), fontsize=6.5, ha="right",
                va="center", color=INK, arrowprops={"arrowstyle": "-", "lw": 0.6})
    ax.annotate("what the decoder gets", (sent[0] + 0.04, sent[1]), (cx + 0.52, sent[1]),
                fontsize=6.5, ha="left", va="center", color=INK,
                arrowprops={"arrowstyle": "-", "lw": 0.6})
    _text(ax, cx, 1.60, f"{v.code_width} numbers plus Gaussian noise "
          rf"($\sigma={v.sigma:g}$)" + f"\nat most {v.noisy_bits:.2f} bits", size=6.5,
          ha="center")

    # Predictors.
    base = 0.62
    bars = np.array([0.10, 0.22, 0.52, 0.18, 0.07, 0.14, 0.42, 0.12])
    for i, value in enumerate(bars):
        ax.add_patch(Rectangle((cols[0][0] + 0.25 + i * 0.12, base), 0.09, value, linewidth=0,
                               facecolor=BLUE if i == 6 else "#c4c9d0", zorder=3))
    grid = np.linspace(-2.2, 2.2, 200)
    for x, color, _ in cols[1:]:
        ax.fill_between(x + w / 2 + grid * 0.28, base, base + 0.50 * _bimodal(grid),
                        color="#c4c9d0", linewidth=0, zorder=2)
        ax.plot([x + 0.10, x + w - 0.10], [base, base], color=EDGE, linewidth=0.8, zorder=3)
    flow_mid = cols[1][0] + w / 2
    for start, end in ((-0.10, -0.32), (0.06, 0.32)):
        _arrow(ax, (flow_mid + start, base + 0.62), (flow_mid + end, base + 0.12), color=ORANGE)
    _text(ax, flow_mid, base + 0.69, "noise", size=6, color=MUTED, ha="center")
    reg_mid = cols[2][0] + w / 2
    mean = float((grid * _bimodal(grid)).sum() / _bimodal(grid).sum())
    ax.plot([reg_mid + mean * 0.28] * 2, [base, base + 0.58], color=AQUA, linewidth=2.0, zorder=4)
    _text(ax, reg_mid, base + 0.69, "mean", size=6, color=MUTED, ha="center")
    notes = ("Scores every entry,\nthen samples one",
             f"Moves noise to one likely\ncode in {v.flow_steps} steps",
             "Gives the average code,\nthe same every time")
    for (x, _, _), note in zip(cols, notes):
        _text(ax, x + w / 2, 0.34, note, size=6.5, ha="center")
    _text(ax, WIDTH - 0.08, 0.07, "Schematic, not data", size=5.5, color=MUTED, ha="right")
    return _save(fig, out)


def draw_jepa(v: MethodValues, out: Path) -> Path:
    """Figure 3: joint training of tokenizer and generator with EMA targets."""
    height = 2.55
    fig, ax = _canvas(height)
    h, top, mid, low = 0.46, 1.92, 1.10, 0.28
    col = {"x": 0.08, "enc": 0.76, "code": 2.06, "net": 3.30, "loss": 4.36}
    w_enc, w_code, w_net, w_loss = 0.98, 0.98, 0.80, 1.06
    _box(ax, col["x"], mid, 0.46, h, "Text\n$x$")
    _box(ax, col["enc"], top, w_enc, h, "Encoder $E$\n(trained)", face="#ece8fc", edge=VIOLET)
    _box(ax, col["enc"], low, w_enc, h, r"Encoder $\bar{E}$" + "\n(moving average)")
    _box(ax, col["code"], top, w_code, h, "Codes $c_k$ + noise,\n" + r"sums $\hat{z}_k$")
    _box(ax, col["code"], mid, w_code, h, "Generator $G$\n(trained)", face="#ece8fc",
         edge=VIOLET)
    _box(ax, col["code"], low, w_code, h, "Targets $t_k$\n(no gradient)")
    _box(ax, col["net"], top, w_net, h, "Decoder $D$\n(trained)", face="#ece8fc", edge=VIOLET)
    _box(ax, col["net"], mid, w_net, h, "Predicted\n" + r"codes $\hat{c}_k$")
    for y, name, what in ((top, r"$L_\mathrm{dec}$", "rebuild the text"),
                          (mid, r"$L_\mathrm{pred}$", "match the targets")):
        _box(ax, col["loss"], y, w_loss, h, f"{name}\n{what}", face="white", edge=INK, size=6.5)
    _box(ax, col["loss"], low, w_loss, h, r"$L_\mathrm{vic}$ on $c_k$, $\hat{c}_k$" + "\nkeep codes varied",
         face="white", edge=INK, size=6.5)

    for y in (top, low):
        _arrow(ax, (col["x"] + 0.23, mid + (h if y == top else 0)), (col["enc"], y + h / 2),
               bend="angle,angleA=90,angleB=0,rad=4")
        _arrow(ax, (col["enc"] + w_enc, y + h / 2), (col["code"], y + h / 2))
    _arrow(ax, (col["code"] + w_code, top + h / 2), (col["net"], top + h / 2))
    _arrow(ax, (col["net"] + w_net, top + h / 2), (col["loss"], top + h / 2))
    _arrow(ax, (col["code"] + w_code / 2, top), (col["code"] + w_code / 2, mid + h))
    _text(ax, col["code"] + w_code / 2 + 0.06, (top + mid + h) / 2,
          r"$\hat{z}_{k-1}$, corrupted", size=6.5, color=MUTED)
    _arrow(ax, (col["code"] + w_code, mid + h / 2), (col["net"], mid + h / 2))
    _arrow(ax, (col["net"] + w_net, mid + h / 2), (col["loss"], mid + h / 2))
    _arrow(ax, (col["code"] + w_code, low + h / 2), (col["loss"], mid + 0.10),
           bend="arc3,rad=0.12")
    enc_mid = col["enc"] + w_enc / 2
    _arrow(ax, (enc_mid, top), (enc_mid, low + h), style=(0, (4, 3)), color=VIOLET)
    _text(ax, enc_mid + 0.06, mid + h / 2, "copied slowly\nafter each step", size=6.5,
          color=MUTED)
    _text(ax, 0.08, 0.09, r"Target $t_k$ is what $\bar{E}$ sees in the text that the sum "
          r"$\hat{z}_{k-1}$ still misses.", size=6.5, color=MUTED)
    return _save(fig, out)


DIAGRAMS = {"diagram_hierarchy": draw_hierarchy, "diagram_codes": draw_codes,
            "diagram_jepa": draw_jepa}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=DEV_CONFIG)
    parser.add_argument("--out_dir", type=Path, default=Path("figures"))
    parser.add_argument("--format", choices=("png", "pdf"), default="png")
    args = parser.parse_args(argv)
    values = method_values(args.config)
    for name, draw in DIAGRAMS.items():
        print(f"wrote {draw(values, args.out_dir / f'{name}.{args.format}')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
