"""Organisational characteristics and the Public-Source AI Adoption Index (PSAI) (forest plot).

Two panels, UK-wide (nation fixed effects) and England. Each row is a
characteristic's estimate in the combined (multivariable) model with its 95%
confidence interval (HC3). Single-characteristic ("alone") estimates are reported in Extended Data
only. Continuous characteristics are per standard
deviation; teaching and specialist are compared with other organisation types.
Income per bed, digital maturity and league-table performance exist only for
English trusts, so the UK panel leaves those rows empty.

Under each panel: in-sample R^2 of the full model and the repeated 10-fold
cross-validated R^2 of the full model and of the best small model (size alone UK-wide;
size and income per bed in England).

Built from 3_analysis/output/ai_index_models.csv and ai_index_cv.csv
(model_adoption_index.py). The CSV twin holds every plotted number.

Colour: one series hue; a single series, so no legend.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import sys  # noqa: E402
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "paths.py").exists())))
import paths  # noqa: E402
from plot_style import WIDE, apply_plot_style, apply_theme, despine, save

OUT = paths.OUTPUT

# model-output label -> display label, in plotting order (top to bottom)
ROWS = [
    ("Size (log beds, per SD)", "Size (beds)"),
    ("Teaching trust", "Teaching trust"),
    ("Specialist trust", "Specialist trust"),
    ("Resources (log income per bed, per SD)", "Income per bed"),
    ("Catchment deprivation (per SD, more deprived)", "Catchment deprivation"),
    ("Population density (per SD)", "Population density"),
    ("Digital maturity 2025 (per SD)", "Digital maturity"),
    ("League-table performance (per SD, better)", "League-table performance"),
]
# (panel, combined model, cross-validated small model, cross-validated full model)
PANELS = [
    ("UK-wide", "TOE model (UK)", "UK: size only", "UK: full TOE"),
    ("England", "TOE model (England)", "England: size + resources", "England: full TOE (with DMA)"),
]


def build_frame() -> tuple[pd.DataFrame, pd.DataFrame]:
    m = pd.read_csv(OUT / "ai_index_models.csv")
    cv = pd.read_csv(OUT / "ai_index_cv.csv").set_index("model")
    rows = []
    for panel, full, _, _ in PANELS:
        for key, label in ROWS:
            r = m[(m["model"] == full) & (m["predictor"] == key)]
            if len(r):
                r = r.iloc[0]
                rows.append({"panel": panel, "characteristic": label, "estimate": "combined model",
                             "beta": r["beta"], "lo": r["lo"], "hi": r["hi"], "p": r["p"],
                             "n": int(r["n"]), "model_r2": r["r2"]})
    return pd.DataFrame(rows), cv


def make_figure(out_path: Path) -> None:
    th = apply_theme()
    d, cv = build_frame()
    m = pd.read_csv(OUT / "ai_index_models.csv")
    colour = th["categorical"][0]
    fig, axes = plt.subplots(1, 2, figsize=(WIDE, 3.5), sharey=True,
                             gridspec_kw={"wspace": 0.06})
    fig.set_facecolor(th["surface"])
    y_of = {label: len(ROWS) - 1 - i for i, (_, label) in enumerate(ROWS)}

    for ax, (panel, full, cv_size, cv_full) in zip(axes, PANELS):
        g = d[d["panel"] == panel]
        ax.axvline(0, color=th["rule"], lw=0.8, zorder=1)
        for _, r in g.iterrows():
            y = y_of[r["characteristic"]]
            ax.plot([r["lo"], r["hi"]], [y, y], color=colour, lw=1.4,
                    solid_capstyle="round", zorder=2)
            ax.plot(r["beta"], y, marker="o", ms=5.5, zorder=3,
                    markerfacecolor=colour,
                    markeredgecolor=colour, markeredgewidth=1.3)
        missing = [lab for _, lab in ROWS if lab not in set(g["characteristic"])]
        for lab in missing:
            ax.text(0.5, y_of[lab], "England only", transform=ax.get_yaxis_transform(),
                    ha="center", va="center", fontsize=6.5, color=th["ink_muted"],
                    style="italic", zorder=4,
                    bbox={"facecolor": th["surface"], "edgecolor": "none", "pad": 1.5})
        n = int(g["n"].iloc[0])
        r2 = m.loc[m["model"] == full, "r2"].iloc[0]
        ax.set_title(f"{panel} (n = {n})", fontsize=8.5, color=th["ink"], loc="left")
        ax.text(0.0, -0.2,
                f"Combined model R² {r2:.2f}; CV R² {cv.loc[cv_full, 'cv_r2']:.2f} "
                f"({'size alone' if panel == 'UK-wide' else 'size and income per bed'} "
                f"{cv.loc[cv_size, 'cv_r2']:.2f})",
                transform=ax.transAxes, fontsize=6.5, color=th["ink_secondary"], va="top")
        ax.set_xlabel("Difference in index points (95% CI)", fontsize=7.5)
        ax.grid(axis="x", color=th["grid"], lw=0.6)
        ax.grid(axis="y", visible=False)
        despine(ax)
        for sp in ("left", "bottom"):
            ax.spines[sp].set_color(th["spine"])
        ax.tick_params(axis="x", labelsize=7)

    lo = min(d["lo"].min(), -5) - 1
    hi = d["hi"].max() + 1
    for ax in axes:
        ax.set_xlim(lo, hi)
    axes[0].set_yticks(list(y_of.values()))
    axes[0].set_yticklabels(list(y_of.keys()), fontsize=7.5)
    axes[0].set_ylim(-0.6, len(ROWS) - 0.4)
    axes[1].tick_params(axis="y", length=0)

    fig.text(0.01, 0.03,
             "All characteristics in each panel modelled together; UK-wide model adjusted for nation. "
             "Continuous characteristics per SD; teaching and specialist trusts vs other organisation types.",
             fontsize=6, color=th["ink_muted"])
    fig.subplots_adjust(left=0.19, right=0.98, top=0.9, bottom=0.25)

    d.round(4).to_csv(Path(out_path).with_suffix(".csv"), index=False)
    save(fig, out_path)


if __name__ == "__main__":
    apply_plot_style()
    make_figure(paths.FIGURES_OUT / "psai_predictors")
    print("\nwrote psai_predictors.{png,csv}")
