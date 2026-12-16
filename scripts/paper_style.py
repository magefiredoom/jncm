"""One colour and marker per arm, shared by every paper figure (TASKS E7).

The four arm colours pass the colour-blindness and normal-vision checks in the
order the curves stack in Figure A (JEPA, flow, vq, regression). Markers repeat
the identity for grey-scale print.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Style:
    color: str
    marker: str


BLUE, ORANGE, AQUA, VIOLET = "#257de0", "#f47230", "#00b894", "#6a4ce2"
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"

ARM_STYLES: dict[str, Style] = {
    "vq + categorical": Style(BLUE, "o"),
    "continuous + flow": Style(ORANGE, "s"),
    "continuous + regression": Style(AQUA, "^"),
    "JEPA (base)": Style(VIOLET, "D"),
}
# The two tokenizers of Figures B and C.
TOKENIZER_STYLES: dict[str, Style] = {
    "vq": Style(BLUE, "o"),
    "continuous": Style(ORANGE, "s"),
}
EXTRA_STYLES = (Style("#8c564b", "v"), Style("#e377c2", "P"), Style("#7f7f7f", "X"))


def arm_style(label: str, index: int = 0) -> Style:
    """Style of an arm or tokenizer; other labels take an extra style by ``index``."""
    known = {**ARM_STYLES, **TOKENIZER_STYLES}
    return known.get(label, EXTRA_STYLES[index % len(EXTRA_STYLES)])
