"""Shared figure style (validated colour-blind-safe palette, thin marks, recessive axes).

Categorical colours are assigned in a fixed order and follow the entity (a stage, a cohort, a class)
- never its rank.  Palette validated with the dataviz checks: adjacent CVD dE >= 9.1, normal-vision
dE >= 19.6.  Three slots are < 3:1 contrast on white, so every figure carries a legend or direct labels.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt

SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7", "#e34948"]
BLUE_RAMP = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
DIVERGING = ["#184f95", "#3987e5", "#9ec5f4", "#f0efec", "#f4a9a8", "#e66767", "#b93434"]
SURFACE, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"

STAGE_COLORS = dict(zip(["W", "N1", "N2", "N3", "R"], SERIES[:5]))
COHORT_COLORS = {"export": SERIES[0], "domino": SERIES[1]}
CLASS_COLORS = {"normal": SERIES[0], "event": SERIES[1]}
SEVERITY_ORDER = ["normal", "mild", "moderate", "severe"]
SEVERITY_COLORS = dict(zip(SEVERITY_ORDER, ["#86b6ef", "#3987e5", "#1c5cab", "#0d366b"]))  # ordinal ramp


def setup() -> None:
    mpl.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "figure.dpi": 110, "savefig.dpi": 150, "savefig.bbox": "tight",
        "font.family": ["Segoe UI", "DejaVu Sans", "sans-serif"], "font.size": 10,
        "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.labelcolor": INK2, "axes.edgecolor": AXIS, "axes.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
        "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK2, "ytick.labelcolor": INK2,
        "text.color": INK, "legend.frameon": False, "legend.fontsize": 9,
        "lines.linewidth": 2, "lines.markersize": 5, "patch.linewidth": 0,
        "axes.prop_cycle": mpl.cycler(color=SERIES),
        "image.cmap": mpl.colors.LinearSegmentedColormap.from_list("seq_blue", BLUE_RAMP).name,
    })
    mpl.colormaps.register(mpl.colors.LinearSegmentedColormap.from_list("seq_blue", BLUE_RAMP), force=True)
    mpl.colormaps.register(mpl.colors.LinearSegmentedColormap.from_list("div_blue_red", DIVERGING), force=True)


def save(fig, name: str, folder: Path) -> Path:
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    p = folder / f"{name}.png"
    fig.savefig(p)
    return p


def bar_gap(ax) -> None:
    """2-px surface gap between adjacent filled bars."""
    for p in ax.patches:
        p.set_edgecolor(SURFACE)
        p.set_linewidth(1.5)
