"""The Public-Source AI Adoption Index (PSAI) by integrated care system (England).

ICS is the DMA 2025 file's "ICS" column (42 systems, NHS England's own
assignment of each trust), not the April 2026 ICB boundaries (36 after
mergers), because it is the system each trust belonged to when it answered.

Steps:
1. ICS summary: trusts surveyed, responders, response share, mean index (and
   SD, range), the top organisation, and an empirical-Bayes (shrunken) mean,
   which pulls ICSs with few responders towards the England mean by how
   little their mean can be trusted.
2. How much ICSs differ: intraclass correlation (share of index variance
   between ICSs) from a random-intercept model, raw and after the
   organisation model (size, teaching, specialist), with a
   permutation p for the between-ICS F statistic (ICS labels shuffled).
3. Leave-top-out: drop each ICS's highest-scoring organisation and rerank,
   to see whether an ICS is high because of one organisation. Ranks are among
   ICSs with at least two responders (the ones with something left), and a
   full jackknife gives the range of each ICS's mean over every single
   organisation left out.
4. Sensitivity: the ICC of step 2 without London, and the same ICC across the
   seven NHS England regions, with and without London.

Writes 3_analysis/output/ics_adoption_index.csv and ics_variance_summary.csv.

    python 3_analysis/index/ics_adoption_index.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "paths.py").exists())))
import paths  # noqa: E402
ROOT = paths.ROOT
import data_loading as dl  # noqa: E402
import model_adoption_index as mai  # noqa: E402

OUT = paths.OUTPUT
SEED = 20261022
PERMUTATIONS = 9999
MIN_FOR_LOO = 2


def short_ics(name: str) -> str:
    return (name.removeprefix("NHS ").removesuffix(" INTEGRATED CARE BOARD").title()
            .replace(" And ", " and ").replace(" Of ", " of "))


def england() -> pd.DataFrame:
    """English organisations surveyed, with ICS, index and model predictors."""
    p = dl.attach_dma(dl.england_panel(), ["ICS", "Region"])[["_org_norm", "ICS", "Region"]]
    d = mai.frame()
    d = d[d["nation"] == "England"].merge(p.drop_duplicates("_org_norm"), on="_org_norm",
                                          how="left")
    if d["ICS"].isna().any():
        raise ValueError(f"no ICS for: {d.loc[d['ICS'].isna(), 'org_name'].tolist()}")
    d["ics"] = d["ICS"].map(short_ics)
    d["region"] = d["Region"].str.title()
    return d


def between_f(y: np.ndarray, codes: np.ndarray) -> np.ndarray:
    """One-way ANOVA F statistic of y across groups, for each row of codes.

    codes is (n,) or (permutations, n) integer group labels 0..k-1. Group sizes
    are the same in every row (rows are permutations of one labelling), so only
    the group sums change: F = (SSB/(k-1)) / ((SST-SSB)/(n-k)).
    """
    codes = np.atleast_2d(codes)
    r, n = codes.shape
    k = codes[0].max() + 1
    size = np.bincount(codes[0], minlength=k)
    flat = (codes + k * np.arange(r)[:, None]).ravel()
    sums = np.bincount(flat, weights=np.tile(y, r), minlength=r * k).reshape(r, k)
    ybar = y.mean()
    ssb = (sums ** 2 / size).sum(axis=1) - n * ybar ** 2
    sst = ((y - ybar) ** 2).sum()
    return (ssb / (k - 1)) / ((sst - ssb) / (n - k))


def icc(y: pd.Series, g: pd.Series, rng) -> dict:
    m = smf.mixedlm("y ~ 1", pd.DataFrame({"y": y.values, "g": g.values}),
                    groups="g").fit(reml=True)
    tau2, sigma2 = float(m.cov_re.iloc[0, 0]), float(m.scale)
    yv = y.to_numpy(dtype=float)
    codes = pd.factorize(g.to_numpy())[0]
    obs = between_f(yv, codes)[0]
    # Draw the permutations one at a time so the random stream is unchanged.
    null = between_f(yv, np.array([rng.permutation(codes) for _ in range(PERMUTATIONS)]))
    return {"icc": tau2 / (tau2 + sigma2), "tau2": tau2, "sigma2": sigma2, "F": obs,
            "p_perm": (1 + (null >= obs).sum()) / (1 + PERMUTATIONS)}


def main() -> None:
    rng = np.random.default_rng(SEED)
    d = england()
    r = d[d["ai_adoption_index"].notna()].copy()
    grand = r["ai_adoption_index"].mean()

    # 2. variance between ICSs, raw and net of organisation characteristics
    raw = icc(r["ai_adoption_index"], r["ics"], rng)
    cols = ["log_beds", "teaching", "specialist"]
    fit = sm.OLS(r["ai_adoption_index"], sm.add_constant(mai.standardise(r, cols, r))).fit()
    adj = icc(fit.resid, r["ics"], rng)
    r["resid"] = fit.resid

    # 2b. sensitivity and wider grouping: ICSs without London (is the variance
    # all London?), and NHS England regions (is there a broad regional pattern?).
    # Residuals are from the all-England model above, so "net of organisation
    # characteristics" means the same thing in every row.
    nl = r[r["region"] != "London"]
    var_rows = []
    for label, sub, grp in [("ICS", r, "ics"), ("ICS, excluding London", nl, "ics"),
                            ("NHS England region", r, "region"),
                            ("NHS England region, excluding London", nl, "region")]:
        for kind, y in [("raw", sub["ai_adoption_index"]), ("net of organisation model", sub["resid"])]:
            v = icc(y, sub[grp], rng)
            var_rows.append({"grouping": label, "outcome": kind, "n": len(sub),
                             "groups": sub[grp].nunique(), **v})
    var = pd.DataFrame(var_rows)
    var.to_csv(OUT / "ics_variance_summary.csv", index=False)

    # 1. ICS summary with empirical-Bayes shrinkage
    surveyed = d.groupby("ics").agg(region=("region", "first"), n_trusts=("org_name", "size"))
    g = r.groupby("ics")["ai_adoption_index"]
    top = r.loc[g.idxmax(), ["ics", "org_name", "ai_adoption_index"]].set_index("ics")
    s = surveyed.join(pd.DataFrame({
        "n_responders": g.size(), "mean_index": g.mean(), "sd_index": g.std(),
        "min_index": g.min(), "max_index": g.max()})).join(
        top.rename(columns={"org_name": "top_org", "ai_adoption_index": "top_org_index"}))
    s["n_responders"] = s["n_responders"].fillna(0).astype(int)
    s["response_share"] = s["n_responders"] / s["n_trusts"]
    weight = raw["tau2"] / (raw["tau2"] + raw["sigma2"] / s["n_responders"])
    s["shrinkage_weight"] = weight
    s["shrunken_mean"] = grand + weight * (s["mean_index"] - grand)
    s["rank_mean"] = s["mean_index"].rank(ascending=False, method="min")
    s["rank_shrunken"] = s["shrunken_mean"].rank(ascending=False, method="min")

    # 3. leave the top organisation out, and the full jackknife
    loo, lo, hi = {}, {}, {}
    for ics, grp in r.groupby("ics"):
        if len(grp) < MIN_FOR_LOO:
            continue
        x = grp["ai_adoption_index"]
        loo[ics] = x.drop(x.idxmax()).mean()
        jack = [(x.sum() - v) / (len(x) - 1) for v in x]
        lo[ics], hi[ics] = min(jack), max(jack)
    s["mean_without_top"] = pd.Series(loo)
    s["jackknife_min"], s["jackknife_max"] = pd.Series(lo), pd.Series(hi)
    eligible = s["mean_without_top"].notna()
    s.loc[eligible, "rank_mean_eligible"] = s.loc[eligible, "mean_index"].rank(
        ascending=False, method="min")
    s.loc[eligible, "rank_without_top"] = s.loc[eligible, "mean_without_top"].rank(
        ascending=False, method="min")
    s["rank_change"] = s["rank_mean_eligible"] - s["rank_without_top"]
    s = s.sort_values("mean_index", ascending=False).reset_index()
    s.to_csv(OUT / "ics_adoption_index.csv", index=False)

    pd.set_option("display.width", 250, "display.max_rows", 100,
                  "display.max_colwidth", 44)
    print(f"England: {len(d)} trusts in {d['ics'].nunique()} ICSs; {len(r)} responders in "
          f"{r['ics'].nunique()} ICSs; mean index {grand:.1f}")
    print(f"responders per ICS: {s['n_responders'].value_counts().sort_index().to_dict()}")
    print(f"\nICC raw {raw['icc']:.3f} (F {raw['F']:.2f}, permutation p {raw['p_perm']:.3f}); "
          f"net of organisation model {adj['icc']:.3f} (F {adj['F']:.2f}, "
          f"p {adj['p_perm']:.3f})")
    print("\n== variance between areas (ICC; permutation p of between-group F)")
    print(var[["grouping", "outcome", "n", "groups", "icc", "F", "p_perm"]].round(3).to_string(index=False))
    print(r.groupby("region")[["ai_adoption_index", "resid"]].agg(["mean", "size"]).round(1).to_string())
    show = ["ics", "n_trusts", "n_responders", "mean_index", "sd_index", "shrunken_mean",
            "rank_mean", "rank_shrunken", "top_org", "top_org_index"]
    print("\n== ICS mean index")
    print(s[show].round(1).to_string(index=False))
    e = s[s["mean_without_top"].notna()]
    print(f"\n== leave the top organisation out ({len(e)} ICSs with >= {MIN_FOR_LOO} responders)")
    print(e[["ics", "n_responders", "mean_index", "mean_without_top", "rank_mean_eligible",
             "rank_without_top", "rank_change", "jackknife_min", "jackknife_max",
             "top_org"]].round(1).to_string(index=False))
    rho = e[["mean_index", "mean_without_top"]].corr("spearman").iloc[0, 1]
    top5 = set(e.nsmallest(5, "rank_mean_eligible")["ics"])
    top5_loo = set(e.nsmallest(5, "rank_without_top")["ics"])
    print(f"\nSpearman, mean vs mean without top: {rho:.2f}; median |rank change| "
          f"{e['rank_change'].abs().median():.0f}; top 5 kept in top 5: "
          f"{len(top5 & top5_loo)}/5")


if __name__ == "__main__":
    main()
