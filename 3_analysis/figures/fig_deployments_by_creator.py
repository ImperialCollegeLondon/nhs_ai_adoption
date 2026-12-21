"""Top vendors by deployment count, colour-encoded by creator type."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import sys  # noqa: E402
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "paths.py").exists())))
import paths  # noqa: E402
from data_loading import deployed_mask, load_synthesis
from plot_style import (
    COL_WIDTH,
    GRID,
    PALETTE,
    apply_plot_style,
    despine,
    save,
)

CREATOR_COLOR = {
    "commercial": PALETTE["blue"],
    "in-house": PALETTE["orange"],
    "university": PALETTE["green"],
    "unknown": PALETTE["lightgrey"],
    "other": PALETTE["grey"],
}


def make_figure(out_path: Path, top_n: int = 20) -> None:
    syn = load_synthesis()
    sub = syn[deployed_mask(syn)].copy()
    sub["canonical_vendor"] = sub["canonical_vendor"].fillna("Unknown").astype(str).str.strip()
    sub.loc[sub["canonical_vendor"].isin(["N/A", ""]), "canonical_vendor"] = "Unknown"
    sub["creator_type"] = sub["creator_type"].fillna("unknown").astype(str).str.lower().str.strip()

    # Combine all in-house models into one lollipop row
    is_in_house = sub["creator_type"] == "in-house"
    n_orgs = sub.loc[is_in_house, "org_name"].nunique()
    sub.loc[is_in_house, "canonical_vendor"] = f"In-house (from {n_orgs} organisations)"

    all_counts = sub.groupby("canonical_vendor").size().sort_values(ascending=False)

    # Separate out Unknown so it's not plotted as a single bar in the top 20
    unknown_count = all_counts.get("Unknown", 0)
    if "Unknown" in all_counts:
        all_counts = all_counts.drop("Unknown")

    counts = all_counts.head(top_n)
    remaining_counts = all_counts.iloc[top_n:]

    vendor_creator = (
        sub.groupby("canonical_vendor")["creator_type"]
        .agg(lambda s: s.mode().iat[0] if not s.mode().empty else "unknown")
    )

    df = pd.DataFrame({"vendor": counts.index, "n": counts.values})
    df["creator"] = df["vendor"].map(vendor_creator)

    if len(remaining_counts) > 0 or unknown_count > 0:
        other_n = remaining_counts.sum() + unknown_count
        other_num_vendors = len(remaining_counts)
        label = f"Other ({other_num_vendors} vendors + unknown)"
        other_row = pd.DataFrame({
            "vendor": [label],
            "n": [other_n],
            "creator": ["other"]
        })
        df = pd.concat([df, other_row], ignore_index=True)

    df = df.iloc[::-1]  # plot largest on top

    fig, ax = plt.subplots(figsize=(COL_WIDTH, 0.28 * top_n + 0.4))
    y = range(len(df))
    colours = [CREATOR_COLOR.get(c, PALETTE["grey"]) for c in df["creator"]]
    ax.hlines(y, 0, df["n"], color=PALETTE["lightgrey"], linewidth=1.2, zorder=1)
    ax.scatter(df["n"], y, s=42, color=colours, zorder=3, edgecolor="white", linewidth=0.6)
    for yi, n in zip(y, df["n"]):
        ax.text(n + max(df["n"]) * 0.012, yi, str(int(n)),
                va="center", ha="left", fontsize=7.5, color="#333")
    ax.set_yticks(list(y))
    ax.set_yticklabels(df["vendor"])
    ax.set_xlabel("Deployments (count)")
    ax.set_xlim(0, max(df["n"]) * 1.12)
    ax.grid(axis="x", color=GRID)
    ax.grid(axis="y", visible=False)
    despine(ax, ("top", "right"))

    # Inline legend
    present = set(df["creator"])
    handles = [plt.Line2D([0], [0], marker="o", linestyle="", markersize=6,
                          markerfacecolor=CREATOR_COLOR[k], markeredgecolor="white",
                          label=k.capitalize())
               for k in ["commercial", "in-house", "university", "unknown", "other"] if k in present]
    if handles:
        ax.legend(handles=handles, loc="upper right", frameon=False, fontsize=7.5)
    save(fig, out_path)


if __name__ == "__main__":
    apply_plot_style()
    make_figure(paths.FIGURES_OUT / "deployments_by_creator")
    print("wrote deployments_by_creator.png")
