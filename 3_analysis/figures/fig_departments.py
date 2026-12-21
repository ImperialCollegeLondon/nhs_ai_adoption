"""Deployed vs in-development AI per top-10 department (paired bars)."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import sys  # noqa: E402
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "paths.py").exists())))
import paths  # noqa: E402
from data_loading import (
    deployed_mask,
    dev_mask,
    explode_departments,
    load_synthesis,
)
from plot_style import (
    COL_WIDTH,
    GRID,
    PALETTE,
    apply_plot_style,
    despine,
    save,
)


def make_figure(out_path: Path, top_n: int = 10) -> None:
    syn = load_synthesis()
    syn = explode_departments(syn)
    dep = syn[deployed_mask(syn)]
    dev = syn[dev_mask(syn)]

    top = dep["_dept"].value_counts().head(top_n).index.tolist()
    dep_c = dep["_dept"].value_counts().reindex(top, fill_value=0)
    dev_c = dev["_dept"].value_counts().reindex(top, fill_value=0)

    order = (dep_c + dev_c).sort_values(ascending=True).index.tolist()
    dep_c = dep_c.reindex(order)
    dev_c = dev_c.reindex(order)

    y = np.arange(len(order))
    h = 0.38

    fig, ax = plt.subplots(figsize=(COL_WIDTH, 0.4 * top_n + 0.6))
    ax.barh(y + h/2, dep_c.values, h, color=PALETTE["blue"],
            label="Deployed", edgecolor="white")
    ax.barh(y - h/2, dev_c.values, h, color=PALETTE["orange"],
            label="In development", edgecolor="white")
    for yi, v in zip(y, dep_c.values):
        if v:
            ax.text(v + 0.6, yi + h/2, str(int(v)), va="center", fontsize=7.5, color="#333")
    for yi, v in zip(y, dev_c.values):
        if v:
            ax.text(v + 0.6, yi - h/2, str(int(v)), va="center", fontsize=7.5, color="#333")

    ax.set_yticks(y)
    ax.set_yticklabels(order)
    ax.set_xlabel("AI instances (count)")
    ax.grid(axis="x", color=GRID)
    ax.grid(axis="y", visible=False)
    despine(ax)
    ax.legend(loc="lower right", frameon=False, fontsize=8)
    save(fig, out_path)


if __name__ == "__main__":
    apply_plot_style()
    make_figure(paths.FIGURES_OUT / "departments")
    print("wrote departments.png")
