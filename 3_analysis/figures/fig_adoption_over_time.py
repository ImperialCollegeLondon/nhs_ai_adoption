"""The share of NHS organisations running deployed AI, 2016-2026.

Includes FOI responses and public-domain evidence across all 161 surveyed
organisations: those with at least one live system, those with none, and those
with no information.

Deployments dated only by year are stored as 1 July. Here each is instead
placed on a random day of its year, and the curve is the mean of DRAWS such
placements, so the month is spread evenly and July does not show a false step.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sys  # noqa: E402
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "paths.py").exists())))
import paths  # noqa: E402
from data_loading import (
    PLOT_DATE_MAX,
    PLOT_DATE_MIN,
    SYN_ORG_ALIASES,
    _bool_series,
    deployed_mask,
    impute_first_deploy,
    load_org_buckets,
    load_synthesis,
)
from plot_style import apply_plot_style, apply_theme, despine, save


def _mix(a: str, b: str, t: float) -> str:
    """Blend hex colour a toward b by t. Used for the pale 'no live AI' band,
    which has to sit a fixed distance from whichever surface is in play."""
    import matplotlib.colors as mcolors

    ca, cb = np.array(mcolors.to_rgb(a)), np.array(mcolors.to_rgb(b))
    return mcolors.to_hex(ca * (1 - t) + cb * t)


DRAWS = 1000
SEED = 20261216


def spread_year_only(syn: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Copy of syn with each year-only date on a random day of its year."""
    yo = (syn["clean_deployment_date"].astype(str).str.fullmatch(r"(19|20)\d\d(\.0)?")
          & syn["_dt"].notna())
    jan1 = pd.to_datetime(syn.loc[yo, "_dt"].dt.year.astype(str) + "-01-01")
    days = np.floor(rng.random(len(jan1)) * np.where(jan1.dt.is_leap_year, 366, 365))
    out = syn.copy()
    out.loc[yo, "_dt"] = jan1 + pd.to_timedelta(days, unit="D")
    return out


def build_frame() -> tuple[pd.DataFrame, dict]:
    b = load_org_buckets()
    org, resp = b["org"].copy(), b["resp"]
    syn = load_synthesis().copy()
    syn["_org_norm"] = syn["_org_norm"].replace(SYN_ORG_ALIASES)

    has_ai = _bool_series(org["has_ai"]) if "has_ai" in org else pd.Series(False, index=org.index)
    has_dev = _bool_series(org["has_dev_ai"]) if "has_dev_ai" in org else pd.Series(False, index=org.index)
    num_dep = pd.to_numeric(org.get("num_deployed_observed", 0), errors="coerce").fillna(0)
    num_dev = pd.to_numeric(org.get("num_dev_observed", 0), errors="coerce").fillna(0)

    has_data = resp | (num_dep >= 1) | has_ai | (num_dev >= 1) | has_dev

    norms = org["_org_norm"].dropna().unique().tolist()
    first = impute_first_deploy(syn, norms)
    dated = (syn[deployed_mask(syn) & syn["_dt"].notna()]
             .groupby("_org_norm")["_dt"].min())
    n_imputed = int(sum(1 for o in norms
                        if pd.notna(first.get(o)) and o not in dated.index))

    n_total = b["n_total"]
    n_known = int(has_data.sum())
    n_unknown = int((~has_data).sum())
    months = pd.period_range(PLOT_DATE_MIN.to_period("M"),
                             PLOT_DATE_MAX.to_period("M"), freq="M")
    rng = np.random.default_rng(SEED)
    ends = months.end_time
    counts = np.zeros(len(months))
    for _ in range(DRAWS):
        f = org["_org_norm"].map(impute_first_deploy(spread_year_only(syn, rng), norms))[has_data].dropna()
        counts += [(f <= e).sum() for e in ends]
    rows = []
    for per, using in zip(months, counts / DRAWS):
        no_live = n_known - using
        rows.append({
            "month": per.to_timestamp(how="start"),
            "n_using": using,
            "n_no_live": no_live,
            "n_no_data": n_unknown,
            "using_pct": 100 * using / n_total,
            "no_live_pct": 100 * no_live / n_total,
            "unknown_pct": 100 * n_unknown / n_total,
            "using_pct_known": 100 * using / n_known if n_known else 0.0,
        })
    meta = {
        "n_total": n_total,
        "n_known": n_known,
        "n_unknown": n_unknown,
        "n_imputed": n_imputed,
    }
    return pd.DataFrame(rows), meta


def make_figure(out_path: Path) -> None:
    th = apply_theme()
    ts, meta = build_frame()

    blue = th["categorical"][0]
    pale = _mix(blue, th["surface"], 0.72)
    grey = th["not_assessed"]

    fig = plt.figure(figsize=(7.6, 4.3), facecolor=th["surface"])
    ax = fig.add_axes([0.085, 0.155, 0.645, 0.735])
    ax.set_facecolor(th["surface"])

    x = ts["month"]
    ax.stackplot(x, ts["using_pct"], ts["no_live_pct"],
                 ts["unknown_pct"],
                 colors=[blue, pale, grey], linewidths=0, zorder=2)
    # Hatch the top band only: "no data" is unknowable, not zero.
    ax.fill_between(x, 100 - ts["unknown_pct"], 100, facecolor="none",
                    hatch="////", edgecolor=th["rule"],
                    linewidth=0.0, zorder=3)
    ax.plot(x, 100 - ts["unknown_pct"], color=th["rule"],
            lw=0.8, zorder=4)

    ax.set_ylim(0, 100)
    ax.set_xlim(PLOT_DATE_MIN, PLOT_DATE_MAX)
    ax.set_xlabel("Year")
    ax.set_ylabel(f"Share of the {meta['n_total']} organisations (%)")
    ax.xaxis.set_major_locator(mdates.YearLocator(2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.grid(axis="y", color=th["grid"], lw=0.6)
    ax.grid(axis="x", visible=False)
    despine(ax)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(th["spine"])
    ax.set_title("Organisations with at least one AI system live",
                 fontsize=9.0, loc="left", pad=9, color=th["ink"])

    # ---- endpoint labels, in the gutter ----
    last = ts.iloc[-1]
    x_lab = PLOT_DATE_MAX + pd.Timedelta(days=90)
    labels = [
        (last["using_pct"] / 2, blue,
         f"At least one\nsystem live\n{last['n_using']:.0f} orgs   "
         f"{last['using_pct']:.0f}%"),
        (last["using_pct"] + last["no_live_pct"] / 2,
         th["ink_secondary"],
         f"No live\nAI system\n"
         f"{last['n_no_live']:.0f} orgs   "
         f"{last['no_live_pct']:.0f}%"),
        (100 - last["unknown_pct"] / 2 + 1.5, th["ink_muted"],
         f"No data\n{meta['n_unknown']} orgs   "
         f"{last['unknown_pct']:.0f}%"),
    ]
    for y, colour, text in labels:
        ax.text(x_lab, y, text, color=colour, fontsize=7.0, va="center",
                ha="left", clip_on=False, linespacing=1.45)

    ts.to_csv(Path(out_path).with_suffix(".csv"), index=False)
    print(f"    {last['n_using']:.0f}/{meta['n_total']} orgs "
          f"({last['using_pct']:.0f}%) live by {x.iloc[-1]:%Y-%m}; "
          f"{meta['n_known']} with data ({last['using_pct_known']:.0f}% live); "
          f"{meta['n_imputed']} imputed first dates", end=" ")
    save(fig, out_path)


if __name__ == "__main__":
    apply_plot_style()
    make_figure(paths.FIGURES_OUT / "adoption_over_time")
    print("\nwrote adoption_over_time.{png,csv}")
