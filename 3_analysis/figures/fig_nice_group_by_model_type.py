"""How AI output is used (NICE ESF group) by AI model type (OECD), deployed vs in development.

Two panels on one shared x scale -- deployed instances (left) and instances in
development or pilot (right). One horizontal bar per NICE Evidence Standards
Framework group, stacked by OECD AI model type. The point the figure carries:
deployed tier C AI is almost all discriminative, generative AI is almost all
tier A, and the pipeline leans further towards generative tier A tools than the
deployed base does.

Classification comes from 2_tables/output/ai_system_inventory.csv
(2_tables/inputs/nice_oecd_classifications.csv); instance status from census via
data_loading. A shared x axis, not per-panel scales, so bar lengths compare
across panels.

Colour: model type is categorical identity. Okabe-Ito blue / orange / green /
vermilion, validated adjacent-pair with the dataviz validator: worst CVD dE
11.0. Orange is
2.19:1 on white, relieved by the legend, the total labels and the Extended Data
table. "Unknown" is the neutral with a hatch, so it never reads as a fifth hue.
"""
from __future__ import annotations

from pathlib import Path

import sys  # noqa: E402
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "paths.py").exists())))
import paths  # noqa: E402
import matplotlib.pyplot as plt
import pandas as pd
from data_loading import deployed_mask, dev_mask, load_synthesis
from matplotlib.patches import Patch
from plot_style import apply_theme, despine, save

CLASS_CSV = paths.TABLES_OUT / "ai_system_inventory.csv"

GROUPS = [  # top to bottom
    ("Tier C: diagnose", "Tier C: diagnose"),
    ("Tier C: drive clinical management", "Tier C: drive clinical\nmanagement"),
    ("Tier C: inform clinical management", "Tier C: inform clinical\nmanagement"),
    ("Tier A: system service", "Tier A: system service"),
    ("Outside ESF scope", "Outside framework scope"),
    ("Not classifiable", "Not classifiable"),
]
TYPES = [  # stacking order, left to right
    ("Statistical: discriminative", "Discriminative"),
    ("Statistical: generative", "Generative"),
    ("Symbolic (rule-based)", "Symbolic"),
    ("Hybrid", "Hybrid"),
    ("Unknown", "Unknown"),
]
COLOURS = ["#0072B2", "#E69F00", "#009E73", "#D55E00"]


def build_counts() -> dict[str, pd.DataFrame]:
    syn = load_synthesis()
    cls = pd.read_csv(CLASS_CSV)[
        ["canonical_ai_name", "nice_esf_group", "oecd_model_type"]]
    df = syn.merge(cls, on="canonical_ai_name", how="left")
    missing = sorted(df.loc[df["nice_esf_group"].isna(), "canonical_ai_name"].unique())
    if missing:
        raise SystemExit(f"instances without a classification: {missing}")
    rows, cols = [g for g, _ in GROUPS], [t for t, _ in TYPES]
    out = {}
    for name, mask in [("Deployed", deployed_mask(df)), ("In development", dev_mask(df))]:
        ct = pd.crosstab(df.loc[mask, "nice_esf_group"], df.loc[mask, "oecd_model_type"])
        out[name] = ct.reindex(index=rows, columns=cols, fill_value=0)
    return out


def make_figure(out_path: Path) -> None:
    th = apply_theme()
    counts = build_counts()
    fills = COLOURS + [th["neutral"]]
    xmax = max(c.sum(axis=1).max() for c in counts.values())

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.4), sharey=True,
                             facecolor=th["surface"])
    fig.subplots_adjust(left=0.205, right=0.975, top=0.80, bottom=0.14, wspace=0.08)
    ypos = list(range(len(GROUPS)))[::-1]

    for ax, (title, ct) in zip(axes, counts.items()):
        ax.set_facecolor(th["surface"])
        left = pd.Series(0, index=ct.index)
        for (t, _), colour in zip(TYPES, fills):
            vals = ct[t]
            ax.barh(ypos, vals, left=left, height=0.62, color=colour,
                    edgecolor=th["surface"], linewidth=0.6,
                    hatch="////" if t == "Unknown" else None, zorder=3)
            left = left + vals
        for y, tot in zip(ypos, left):
            ax.text(tot + xmax * 0.012, y, f"{int(tot)}", va="center", ha="left",
                    fontsize=7, color=th["ink"], zorder=4)
        ax.set_xlim(0, xmax * 1.12)
        ax.set_title(f"{title} (n = {int(ct.values.sum())})", fontsize=8.6,
                     loc="left", color=th["ink"], pad=6)
        ax.set_xlabel("AI system instances")
        ax.grid(axis="x", color=th["grid"], lw=0.6, zorder=0)
        ax.grid(axis="y", visible=False)
        despine(ax)
        ax.spines["left"].set_color(th["spine"])
        ax.spines["bottom"].set_color(th["spine"])
        ax.tick_params(axis="y", length=0)

    axes[0].set_yticks(ypos)
    axes[0].set_yticklabels([lab for _, lab in GROUPS], fontsize=7.4)

    handles = [Patch(facecolor=c, edgecolor=th["surface"],
                     hatch="////" if t == "Unknown" else None, label=lab)
               for (t, lab), c in zip(TYPES, fills)]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.205, 0.995),
               ncol=5, frameon=False, fontsize=7.4, handlelength=1.4,
               columnspacing=1.2, title="OECD AI model type", title_fontsize=7.4,
               alignment="left", labelcolor=th["ink"])

    # Table-view twin: one tidy row per status x group x model type.
    tidy = pd.concat({k: v.stack().rename("instances") for k, v in counts.items()},
                     names=["status", "nice_esf_group", "oecd_model_type"]).reset_index()
    tidy.to_csv(Path(out_path).with_suffix(".csv"), index=False)

    print(" / ".join(f"{k} {int(v.values.sum())}" for k, v in counts.items()), end=" ")
    save(fig, out_path)


if __name__ == "__main__":
    from plot_style import apply_plot_style
    apply_plot_style()
    make_figure(paths.FIGURES_OUT / "nice_group_by_model_type")
