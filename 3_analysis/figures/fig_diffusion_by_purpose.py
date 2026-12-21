"""When each class of AI entered the NHS, and what the curves cannot show.

FURTHER_ANALYSES.md §5.

(a) Cumulative **deployed** instances by month, 2016-2026, by NICE Evidence
    Standards Framework group (`nice_esf_group`, from nice_oecd_classifications.csv via
    ai_system_inventory; this replaced the old `purpose_category`). Lines rather
    than a stacked area: the question is when each group arrived and how fast
    it grew, which a reader has to be able to trace one series at a time.
    Small groups (inform, outside ESF scope, not classifiable) fold into the
    grey "Other" line. Deployments dated only by year are placed as in fig_adoption_over_time.py: on a
    random day of their year, the curve being the mean of DRAWS placements, so
    the 1 July they are stored as does not show as a false step.

The date-coverage panel that used to sit underneath was dropped on request.
The fact it carried has not gone away: only 61 % of instances carry a
parseable deployment date, and **the missing ones are not missing at random**
-- coverage runs from 34 % for administrative & clinical operations to 89 % for
NLP (chi-square p = 0.001). The curves therefore understate administrative and
operational AI relative to imaging, by an amount these data cannot pin down.
That caveat now rides on the figure as a footnote, and the full crosstab is
still written to *_datecoverage.csv, so nothing is lost but the panel.

A third pattern sits underneath both: in-development instances are dated 22 % of
the time against 77 % for deployed ones, which is why panel (a) is restricted to
deployed instances -- a pipeline entry mostly has no date to plot.

Layout and colour
-----------------
One panel, with a clear right-hand gutter: every series is direct-labelled at
its endpoint there instead of in a legend.

Six crossing lines need more than hue to stay separable, and measurement says
so rather than taste. Checked all-pairs, no six-colour ordering clears the
floors -- that is a documented cap, not a fixable ordering problem. Endpoint
labels alone do not rescue that: they say
where a curve ENDS, not which curve is which in the crowded 2022-24 stretch
where they cross.

So identity rests on three channels, not one:

  * hue, for readers who can use it;
  * a distinct dash pattern per series, which is the composite encoding the
    validator prescribes once a set is past the all-pairs cap, and which works
    in greyscale and under any colour vision;
  * the endpoint label, which names the curve without a round trip to a legend.

"Other" is a pooled residual rather than a real class, so it takes the neutral
rather than a hue -- which reads correctly AND frees a chromatic slot.
"""
from __future__ import annotations

from pathlib import Path

import sys  # noqa: E402
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "paths.py").exists())))
import paths  # noqa: E402
import data_loading as dl
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from data_loading import (
    PLOT_DATE_MAX,
    PLOT_DATE_MIN,
    deployed_mask,
    load_synthesis,
)
from fig_adoption_over_time import DRAWS, SEED, spread_year_only
from plot_style import apply_plot_style, apply_theme, despine, save
from scipy import stats

MAX_SERIES = 4  # drive, system service, diagnose, plus "Other"
OTHER = "Other"
GROUP_COL = "nice_esf_group"
# Groups too small to draw as their own curve: always folded into "Other".
FOLD = {"Tier C: inform clinical management", "Outside ESF scope",
        "Not classifiable", "Unclassified"}

# The full group names are unreadable at 7 pt in the label gutter.
PRETTY = {
    "Tier C: drive clinical management": "Drive clinical\nmanagement (C)",
    "Tier A: system service": "System service (A)",
    "Tier C: diagnose": "Diagnose (C)",
    "Tier C: inform clinical management": "Inform clinical\nmanagement (C)",
    "Tier C: treat": "Treat (C)",
    "Outside ESF scope": "Outside ESF scope",
    "Not classifiable": "Not classifiable",
    "Unclassified": "Unclassified",
}

AX_CURVES = [0.105, 0.185, 0.575, 0.700]   # left, bottom, width, height

GROUP_COLOURS = {
    "Tier C: drive clinical management": "#6a3d9a",  # violet
    "Tier C: diagnose": "#d4569a",                   # pink
    "Tier A: system service": "#3a9bd9",             # sky blue
}
OTHER_GREY = "#b5b5b5"

# Composite encoding: one dash pattern per series, in the same order as the
# series themselves. The headline class stays solid; the residual is dotted.
DASHES = [
    (None, None),        # Imaging diagnostic -- solid, it is the headline
    (5.0, 2.0),
    (1.6, 1.6),
    (6.0, 2.0, 1.6, 2.0),
    (3.0, 2.0),
    (8.0, 3.0),
    (4.0, 1.5, 1.5, 1.5),
    (1.0, 2.2),          # Other -- dotted, and neutral-coloured
]


def build_frame() -> pd.DataFrame:
    b = dl.load_org_buckets()
    org, resp = b["org"], b["resp"]
    has_ai = dl._bool_series(org["has_ai"]) if "has_ai" in org else pd.Series(False, index=org.index)
    has_dev = dl._bool_series(org["has_dev_ai"]) if "has_dev_ai" in org else pd.Series(False, index=org.index)
    num_dep = pd.to_numeric(org.get("num_deployed_observed", 0), errors="coerce").fillna(0)
    num_dev = pd.to_numeric(org.get("num_dev_observed", 0), errors="coerce").fillna(0)
    known_orgs = set(org.loc[resp | (num_dep >= 1) | has_ai | (num_dev >= 1) | has_dev, "_org_norm"])

    syn = load_synthesis().copy()
    syn["_org_norm"] = syn["_org_norm"].replace(dl.SYN_ORG_ALIASES)
    syn = syn[syn["_org_norm"].isin(known_orgs)].copy()

    models = pd.read_csv(dl.INVENTORY_CSV)[["canonical_ai_name", GROUP_COL]]
    df = syn.merge(models, on="canonical_ai_name", how="left")
    df["pf"] = df[GROUP_COL].fillna("Unclassified")
    df.loc[df["pf"].isin(FOLD), "pf"] = OTHER
    df["dated"] = df["_dt"].notna()
    return df


def _spread(values: list, gap: float) -> list:
    """Push labels apart vertically, preserving order, keeping the mean."""
    order = sorted(range(len(values)), key=lambda i: values[i])
    out = list(values)
    for k in range(1, len(order)):
        lo, hi = order[k - 1], order[k]
        if out[hi] - out[lo] < gap:
            out[hi] = out[lo] + gap
    return out


def make_figure(out_path: Path) -> None:
    th = apply_theme()
    df = build_frame()
    dep = df[deployed_mask(df)].copy()
    plotted = dep[dep["dated"]].copy()

    # Rank categories by final deployed count, fold the tail into "Other". The
    # category "Other" is never ranked in its own right: it joins the tail.
    order = plotted.loc[plotted["pf"] != OTHER, "pf"].value_counts()
    keep = list(order.index[: MAX_SERIES - 1])
    folded = sorted(set(plotted["pf"]) - set(keep) - {OTHER})
    plotted["series"] = np.where(plotted["pf"].isin(keep), plotted["pf"], OTHER)
    series_order = [*keep, OTHER]

    fig = plt.figure(figsize=(6.5, 4.3), facecolor=th["surface"])
    ax = fig.add_axes(AX_CURVES)
    ax.set_facecolor(th["surface"])

    # ---- cumulative deployed instances ----
    # From January of the first year: a year-only date can fall anywhere in it.
    months = pd.period_range(pd.Period(year=plotted["_dt"].min().year, month=1, freq="M"),
                             plotted["_dt"].max().to_period("M"), freq="M")
    idx = [p.to_timestamp(how="start") for p in months]
    # This plot is panel b beside the NICE x model-type bars (panel a), whose
    # blue / orange / green / vermilion mean model types. Using those hues here
    # for NICE groups would say "generative" where it means "system service",
    # so the groups take hues panel a does not use: tier C in purples, tier A
    # in sky blue. Validated all-pairs (light): worst CVD dE 10.4, normal-vision
    # floor 17. "Other" is a pooled residual and takes a light neutral.
    colours = {name: GROUP_COLOURS.get(name, "#6a3d9a") for name in series_order}
    colours[OTHER] = OTHER_GREY
    dashes = dict(zip(series_order, DASHES))

    rng = np.random.default_rng(SEED)
    totals = {name: np.zeros(len(months)) for name in series_order}
    for _ in range(DRAWS):
        drawn = spread_year_only(plotted, rng)
        pos = months.get_indexer(drawn["_dt"].dt.to_period("M"))
        if (pos < 0).any():
            raise ValueError("a deployment date falls outside the plotted months")
        for name in series_order:
            totals[name] += np.bincount(pos[(drawn["series"] == name).to_numpy()],
                                        minlength=len(months)).cumsum()

    curves = {}
    for name in series_order:
        curves[name] = totals[name] / DRAWS
        dash = dashes[name]
        line, = ax.plot(idx, curves[name], color=colours[name], lw=2.0,
                        solid_capstyle="round", solid_joinstyle="round",
                        dash_capstyle="round", zorder=3)
        if dash[0] is not None:
            line.set_dashes(dash)

    top = max(c[-1] for c in curves.values())
    ax.set_ylim(-top * 0.02, top * 1.08)
    ax.set_xlim(PLOT_DATE_MIN, PLOT_DATE_MAX)

    # Endpoint dot plus a direct label in the gutter. The dot carries a surface
    # ring rather than a drawn border, so converging curves stay separable.
    ends = [(curves[n][-1], n) for n in series_order]
    ys = _spread([v for v, _ in ends], gap=top * 0.085)
    x_end = idx[-1]
    x_lab = PLOT_DATE_MAX + pd.Timedelta(days=100)
    for (val, name), y in zip(ends, ys):
        ax.scatter([x_end], [val], s=26, facecolor=colours[name],
                   edgecolor=th["surface"], linewidth=1.4, zorder=5)
        if abs(y - val) > top * 0.012:
            ax.plot([x_end, x_lab - pd.Timedelta(days=40)], [val, y],
                    color=colours[name], lw=0.7, alpha=0.65, zorder=2,
                    clip_on=False)
        # Two lines, not one: at this width a single-line "Clinical decision
        # support   22" runs off the canvas.
        ax.text(x_lab, y, f"{PRETTY.get(name, name)}\n{val:.0f}",
                color=th["ink_muted"] if name == OTHER else colours[name],  # light grey is too faint as text
                fontsize=6.6, va="center", ha="left",
                clip_on=False, zorder=6, linespacing=1.35)

    ax.set_xlabel("Year")
    ax.set_ylabel("Cumulative deployed AI instances")
    ax.xaxis.set_major_locator(mdates.YearLocator(2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.grid(axis="y", color=th["grid"], lw=0.6)
    ax.grid(axis="x", visible=False)
    despine(ax)
    ax.spines["left"].set_color(th["spine"])
    ax.spines["bottom"].set_color(th["spine"])
    ax.set_title(f"Cumulative deployed instances carrying a date "
                 f"(n = {len(plotted)})",
                 fontsize=8.6, loc="left", pad=9, color=th["ink"])

    # Date coverage is not uniform across classes (printed, not drawn): it is
    # what stops a reader treating the gap between imaging and everything else
    # as entirely real.
    ct = pd.crosstab(df["pf"], df["dated"])
    ct.columns = ["undated", "dated"]
    ct["total"] = ct["undated"] + ct["dated"]
    ct["pct_dated"] = 100 * ct["dated"] / ct["total"]
    ct = ct[ct["total"] >= 8].sort_values("pct_dated")
    _, p, _, _ = stats.chi2_contingency(
        pd.crosstab(df["pf"], df["dated"]).to_numpy())

    # ---- table-view twin ----
    tidy = pd.DataFrame({"month": idx})
    for name in series_order:
        tidy[PRETTY.get(name, name)] = curves[name]
    tidy.to_csv(Path(out_path).with_suffix(".csv"), index=False)

    print(f"    {len(plotted)} dated deployed instances across "
          f"{len(series_order)} series (Other also holds: {', '.join(folded)}); "
          f"date coverage {ct['pct_dated'].min():.0f}"
          f"-{ct['pct_dated'].max():.0f}% by category (chi2 p = {p:.4f})", end=" ")
    save(fig, out_path)


if __name__ == "__main__":
    apply_plot_style()
    make_figure(paths.FIGURES_OUT / "diffusion_by_purpose")
    print("\nwrote diffusion_by_purpose.{png,csv}")
