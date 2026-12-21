"""Shared matplotlib style for the paper figures: Arial 8-9 pt, no top or
right spines, light y grid, no titles (captions are in the manuscript),
colour-blind-safe Okabe-Ito colours.
"""
from __future__ import annotations

import os
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt

# Journal column widths (inches).
COL_WIDTH = 5.5
WIDE = 6.9

# Arial, or a metric-compatible substitute where it is not installed.
FONT_STACK = ["Arial", "Liberation Sans", "Helvetica", "Nimbus Sans",
              "DejaVu Sans", "sans-serif"]

# Okabe-Ito colours plus a few neutrals.
PALETTE = {
    "blue":      "#0072B2",
    "skyblue":   "#56B4E9",
    "lightblue": "#cbe2ef",
    "darkblue":  "#003e6b",
    "orange":    "#E69F00",
    "vermilion": "#D55E00",
    "green":     "#009E73",
    "yellow":    "#F0E442",
    "purple":    "#CC79A7",
    "grey":      "#7a7a7a",
    "lightgrey": "#cccccc",
    "black":     "#1a1a1a",
}

# Ordered cycle for categorical encodings (use [0..k]).
CATEGORICAL = [
    PALETTE["blue"], PALETTE["orange"], PALETTE["green"], PALETTE["vermilion"],
    PALETTE["purple"], PALETTE["skyblue"], PALETTE["yellow"], PALETTE["grey"],
]

# Sequential ramp for heatmaps (perceptually uniform, light->dark blue).
SEQUENTIAL_BLUE = ["#f7fbff", "#deebf7", "#c6dbef", "#9ecae1",
                  "#6baed6", "#4292c6", "#2171b5", "#08519c", "#08306b"]


def apply_plot_style() -> None:
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": FONT_STACK,
        "mathtext.fontset": "dejavusans",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.size": 9,
        "axes.titlesize": 9,
        "axes.labelsize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "legend.title_fontsize": 8,
        "figure.titlesize": 10,
        "axes.linewidth": 0.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#333333",
        "axes.labelcolor": "#1a1a1a",
        "axes.titlepad": 4,
        "axes.titleweight": "normal",
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 3,
        "ytick.major.size": 3,
        "xtick.color": "#333333",
        "ytick.color": "#333333",
        "xtick.direction": "out",
        "ytick.direction": "out",
        "axes.grid": True,
        "axes.grid.axis": "y",
        "grid.color": "#e6e6e6",
        "grid.linewidth": 0.5,
        "grid.linestyle": "-",
        "axes.axisbelow": True,
        "legend.frameon": False,
        "legend.borderpad": 0.3,
        "legend.handlelength": 1.4,
        "legend.handletextpad": 0.5,
        "legend.columnspacing": 1.2,
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.04,
        "savefig.transparent": False,
        "lines.linewidth": 1.2,
        "lines.markersize": 4,
        "patch.linewidth": 0.5,
        "patch.edgecolor": "white",
    })


# File types each figure is saved as. PNG only by default; make_figures.py
# --formats png,pdf (or the FIGURE_FORMATS environment variable) adds vector
# PDFs for the manuscript, which are not kept in the repository.
FORMATS = tuple(os.environ.get("FIGURE_FORMATS", "png").split(","))


def save(fig, path, formats=None) -> None:
    """Write the figure in each of FORMATS (PNG at 300 dpi), then close it."""
    formats = formats or FORMATS
    stem = Path(path)
    stem.parent.mkdir(parents=True, exist_ok=True)
    for ext in formats:
        # no creation date, so an unchanged figure gives an unchanged PDF
        extra = {"metadata": {"CreationDate": None}} if ext == "pdf" else {}
        fig.savefig(stem.with_suffix(f".{ext}"), **extra)
    plt.close(fig)


def despine(ax, sides=("top", "right")) -> None:
    for s in sides:
        ax.spines[s].set_visible(False)


# Neutral for a band or backdrop that must recede.
NOT_ASSESSED_GREY = "#e3e3e3"
INK_MUTED = "#898781"
INK_SECONDARY = "#52514e"
GRID = "#e6e6e6"

# Vendor country blocs (the flag on each wedge identifies the country).
BLOC_COLORS = {
    "United Kingdom": "#0072b2",
    "United States":  "#d55e00",
    "European Union": "#009e73",
    "Rest of world":  "#6a3d9a",
}

THEME = {
    "surface": "#ffffff",
    "ink": "#1a1a1a",
    "ink_secondary": INK_SECONDARY,
    "ink_muted": INK_MUTED,
    "grid": GRID,
    "rule": "#8c8c8c",   # leader lines, median ticks, hatch edges
    "spine": "#333333",
    "tick": "#333333",
    "categorical": CATEGORICAL,
    "bloc": BLOC_COLORS,
    "not_assessed": NOT_ASSESSED_GREY,
    "neutral": "#9a9a9a",
}


def apply_theme() -> dict:
    """Set the remaining rcParams (colours, hatch width) and return THEME.
    Call after apply_plot_style."""
    th = THEME
    mpl.rcParams.update({
        "hatch.linewidth": 0.35,
        "text.color": th["ink"],
        "axes.labelcolor": th["ink"],
        "axes.edgecolor": th["spine"],
        "xtick.color": th["tick"],
        "ytick.color": th["tick"],
        "grid.color": th["grid"],
        "figure.facecolor": th["surface"],
        "axes.facecolor": th["surface"],
        "savefig.facecolor": th["surface"],
        "patch.edgecolor": th["surface"],  # gaps between adjacent fills show the surface
    })
    return th
