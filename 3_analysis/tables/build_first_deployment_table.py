"""Organisational characteristics and AI adoption (Supplementary Table 1).

Six outcomes, because "adopting AI" is not one thing:

    deployed count            NB    how much deployed AI
    any deployed              logit whether it uses AI at all
    in-development count      NB    the pipeline: pilots and builds
    any in-house system       logit whether it builds AI itself (any status)
    categories deployed       Pois. breadth: distinct NICE ESF groups
    time to first deployment  Cox   how early it adopted (HR > 1 = earlier)

UK-wide (all four nations): log beds, teaching, specialist, deprivation and
population density from the mySociety UK composites, and nation fixed effects.
Devolved trust types are hand-coded in 4_external/compiled/devolved_org_types.csv.
Every predictor is reported alone, adjusted for size, and in the full model.
Supplementary Table 1 is the time-to-first-deployment rows.

An England-only tier adds latitude, league-table performance (flipped so +
is better) and the 2025 Digital Maturity Assessment, with robustness checks.

Run from anywhere:
    python 3_analysis/tables/build_first_deployment_table.py
Writes 3_analysis/tables/output/time_to_first_deployment.csv (Supplementary
Table 1); the England tier and the sensitivity checks are printed only.
"""
from __future__ import annotations

import warnings
from pathlib import Path

import sys  # noqa: E402
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "paths.py").exists())))
import paths  # noqa: E402
import data_loading as dl
import numpy as np
import pandas as pd
import statsmodels.api as sm
from model_adoption_index import _z

OUT = paths.PAPER_TABLES_OUT
DMA_DOMAINS = ["Well Led", "Ensure Smart Foundations", "Safe Practice",
               "Support Workforce", "Empower People", "Improve Care",
               "Healthy Populations"]
PREDICTORS = {
    "log_beds": "Size (log beds)",
    "teaching": "Teaching trust",
    "specialist": "Specialist trust",
    "deprivation_z": "Deprivation (per SD, more deprived)",
    "density_z": "Population density (per SD of log)",
    "latitude_z": "Latitude (per SD, further north)",
    "performance_z": "League-table performance (per SD, better)",
    "dma_z": "Digital maturity 2025 (per SD)",
}
PRED = list(PREDICTORS)

# The UK-wide tier: only what all four nations can be measured on. Deprivation
# and density come from the mySociety composites rather than England's IMD;
# league-table performance and digital maturity have no devolved equivalent and
# stay in the England tier. Nation enters as fixed effects, because the
# devolved bed counts and FOI answers are not like-for-like with England's.
# Latitude is left out: every Scottish board lies north of every English trust
# (55.1-60.2 against 50.3-54.9), so it cannot be told apart from the Scotland
# effect. It stays in the England tier, where it is a real north/south axis.
UK_PREDICTORS = {
    "log_beds": "Size (log beds)",
    "teaching": "Teaching trust",
    "specialist": "Specialist trust",
    "uk_deprivation_z": "Deprivation, UK composite (per SD, more deprived)",
    "uk_density_z": "Population density, UK (per SD of log)",
    "scotland": "Scotland (vs England)",
    "wales": "Wales (vs England)",
    "northern_ireland": "Northern Ireland (vs England)",
}
UK_PRED = list(UK_PREDICTORS)


def _responders_with_beds(d: pd.DataFrame) -> pd.DataFrame:
    return d[dl._bool_series(d["response_received"]) & (d["beds_available"] > 0)].copy()


def build_frame() -> pd.DataFrame:
    r = _responders_with_beds(dl.england_panel())
    r = _add_outcomes(dl.attach_dma(r, DMA_DOMAINS))

    r["log_beds"] = np.log(r["beds_available"])
    r["teaching"] = (r["trust_type"] == "Teaching").astype(float)
    r["specialist"] = (r["trust_type"] == "Specialist").astype(float)
    # IMD is a rank where 1 is most deprived; league score is lower-is-better.
    # Flip both so a positive coefficient reads the way the label says.
    r["deprivation_z"] = -_z(r["imd_mean_rank"])
    r["density_z"] = _z(np.log(r["pop_density"]))
    r["latitude_z"] = _z(r["lat"])
    r["performance_z"] = -_z(r["league_score"])
    r["dma_z"] = _z(r["dma_2025"])
    for dom in DMA_DOMAINS:
        r["dmaz_" + dom] = _z(r[dom])
    r.attrs["dma_sd"] = float(r["dma_2025"].std())
    return r.dropna(subset=PRED)


def build_uk_frame() -> pd.DataFrame:
    """Responders in all four nations with a bed count, on the UK-wide measures."""
    d = dl.attach_uk_la_context(dl.org_latlon(dl.assign_org_lads(dl.uk_bed_panel())))
    types = dl.load_devolved_types().set_index("_org_norm")
    untyped = d["trust_type"].isna() & d["_org_norm"].isin(types.index)
    d.loc[untyped, "trust_type"] = d.loc[untyped, "_org_norm"].map(types["trust_type"])
    d["type_borderline"] = d["_org_norm"].map(types["borderline"])
    r = _add_outcomes(_responders_with_beds(d))

    r["log_beds"] = np.log(r["beds_available"])
    r["teaching"] = (r["trust_type"] == "Teaching").astype(float)
    r["specialist"] = (r["trust_type"] == "Specialist").astype(float)
    r["uk_deprivation_z"] = _z(r["uk_deprivation"])   # already higher = more deprived
    r["uk_density_z"] = _z(np.log(r["uk_density"]))
    r["uk_urban_z"] = _z(r["uk_urban_share"])
    r["latitude_z"] = _z(r["lat"])
    r["scotland"] = (r["location"] == "Scotland").astype(float)
    r["wales"] = (r["location"] == "Wales").astype(float)
    r["northern_ireland"] = (r["location"] == "Northern Ireland").astype(float)
    return r.dropna(subset=UK_PRED)


def _add_outcomes(r: pd.DataFrame) -> pd.DataFrame:
    """The six adoption outcomes, from the organisation table and the census."""
    syn = dl.load_synthesis()
    cats = pd.read_csv(paths.TABLES_OUT / "ai_system_inventory.csv")[["canonical_ai_name",
                                                          "nice_esf_group"]]
    syn = syn.merge(cats, on="canonical_ai_name", how="left")
    dep = syn[dl.deployed_mask(syn)]
    inhouse = syn["creator_type"].astype(str).str.lower() == "in-house"
    foi = syn["source"].astype(str).isin(["FOI", "Both"])

    r["n_dep"] = r["num_deployed_observed"].astype(float)
    r["any_dep"] = (r["n_dep"] > 0).astype(float)
    r["n_dev"] = pd.to_numeric(r["num_dev_observed"], errors="coerce").fillna(0)
    r["n_dev_foi"] = r["_org_norm"].map(
        syn[dl.dev_mask(syn) & foi].groupby("_org_norm").size()).fillna(0)
    r["any_inhouse"] = r["_org_norm"].isin(syn.loc[inhouse, "_org_norm"]).astype(float)
    r["any_inhouse_foi"] = r["_org_norm"].isin(
        syn.loc[inhouse & foi, "_org_norm"]).astype(float)
    r["n_categories"] = r["_org_norm"].map(
        dep.groupby("_org_norm")["nice_esf_group"].nunique()).fillna(0)

    first = dl.impute_first_deploy(syn, r["_org_norm"].tolist())
    first_dt = r["_org_norm"].map(first)
    start, end = pd.Timestamp("2016-01-01"), syn["_dt"].max()
    r["adopted"] = first_dt.notna().astype(int)
    r["years_to_first"] = ((first_dt.fillna(end) - start).dt.days / 365.25).clip(lower=0.01)
    return r


def _nb(y, X):
    return sm.NegativeBinomial(y, sm.add_constant(X)).fit(disp=0, maxiter=500)


def _poisson(y, X):
    # For counts that are not overdispersed, where NB's alpha runs to zero and
    # its standard errors go with it.
    return sm.GLM(y, sm.add_constant(X), family=sm.families.Poisson()).fit()


def _logit(y, X):
    return sm.Logit(y, sm.add_constant(X)).fit(disp=0, maxiter=500)


def _cox(s, cols):
    m = sm.PHReg(s["years_to_first"], s[cols], status=s["adopted"]).fit()
    return pd.Series(m.params, index=cols), pd.DataFrame(m.conf_int(), index=cols), \
        pd.Series(m.pvalues, index=cols)


OUTCOMES = [
    ("n_dep", "Deployed systems", "IRR", _nb),
    ("any_dep", "Any deployed AI", "OR", _logit),
    ("n_dev", "Systems in development", "IRR", _nb),
    ("any_inhouse", "Any in-house system", "OR", _logit),
    ("n_categories", "NICE ESF groups deployed", "IRR", _poisson),
    ("cox", "Earlier first deployment", "HR", None),
]


def _estimate(s, ycol, fit, term, cols):
    if ycol == "cox":
        b, ci, p = _cox(s, cols)
        return b[term], ci.loc[term, 0], ci.loc[term, 1], p[term]
    m = fit(s[ycol], s[cols])
    ci = m.conf_int().loc[term]
    return m.params[term], ci[0], ci[1], m.pvalues[term]


def profile(s: pd.DataFrame, predictors: dict = PREDICTORS) -> pd.DataFrame:
    pred = list(predictors)
    rows = []
    for ycol, ylab, measure, fit in OUTCOMES:
        for term in pred:
            specs = {"unadjusted": [term],
                     "size-adjusted": [term] if term == "log_beds" else [term, "log_beds"],
                     "full model": pred}
            for spec, cols in specs.items():
                b, lo, hi, p = _estimate(s, ycol, fit, term, cols)
                rows.append({"outcome": ylab, "measure": measure,
                             "predictor": predictors[term], "model": spec,
                             "estimate": np.exp(b), "lo": np.exp(lo),
                             "hi": np.exp(hi), "p": p, "n": len(s)})
    return pd.DataFrame(rows)


def uk_sensitivity(s: pd.DataFrame) -> pd.DataFrame:
    """The UK deployed-count model re-fitted around each judgement call.

    The borderline teaching codes (new medical schools, Raigmore), the island
    boards, Powys (no acute hospital), Northern Ireland (its deprivation
    component is the least comparable), and density versus urban share.
    """
    def recode(frame, borderline):
        f = frame.copy()
        f.loc[f["type_borderline"].isin(borderline), "teaching"] = 1.0
        return f

    islands = s["type_borderline"] == "island board"
    powys = s["type_borderline"] == "no acute hospital"
    swap = [c if c != "uk_density_z" else "uk_urban_z" for c in UK_PRED]
    no_ni = [c for c in UK_PRED if c != "northern_ireland"]
    checks = [
        ("base model", s, UK_PRED),
        ("new medical schools coded teaching", recode(s, ["new medical school"]), UK_PRED),
        ("new schools and Raigmore coded teaching",
         recode(s, ["new medical school", "secondary teaching site"]), UK_PRED),
        ("excluding island boards", s[~islands], UK_PRED),
        ("excluding Powys", s[~powys], UK_PRED),
        ("excluding Northern Ireland", s[s["northern_ireland"] == 0], no_ni),
        ("urban share instead of density", s, swap),
    ]
    rows = []
    for label, frame, cols in checks:
        m = _nb(frame["n_dep"], frame[cols])
        ci = m.conf_int()
        for term in ["log_beds", "teaching", "uk_deprivation_z", "uk_density_z",
                     "uk_urban_z", "scotland"]:
            if term in cols:
                rows.append({"check": label, "term": term, "n": len(frame),
                             "estimate": np.exp(m.params[term]),
                             "lo": np.exp(ci.loc[term, 0]), "hi": np.exp(ci.loc[term, 1]),
                             "p": m.pvalues[term]})
    return pd.DataFrame(rows)


def dma_robustness(s: pd.DataFrame) -> pd.DataFrame:
    """The digital-maturity findings, re-fitted the ways a reviewer would ask."""
    imperial = s["org_name"].str.contains("Imperial College")
    checks = [
        ("Deployed systems", "full model", _nb, "n_dep", s),
        ("Deployed systems", "size-adjusted", _nb, "n_dep", s),
        ("Systems in development", "full model", _nb, "n_dev", s),
        ("Systems in development", "FOI evidence only", _nb, "n_dev_foi", s),
        ("Systems in development", "excluding Imperial", _nb, "n_dev", s[~imperial]),
        ("Any in development", "full model", _logit, "n_dev", s),
        ("Any in-house system", "full model", _logit, "any_inhouse", s),
        ("Any in-house system", "FOI evidence only", _logit, "any_inhouse_foi", s),
        ("Any in-house system", "excluding Imperial", _logit, "any_inhouse",
         s[~imperial]),
    ]
    rows = []
    for outcome, spec, fit, ycol, frame in checks:
        y = frame[ycol] if outcome != "Any in development" else (frame[ycol] > 0).astype(float)
        cols = ["dma_z", "log_beds"] if spec == "size-adjusted" else PRED
        m = fit(y, frame[cols])
        ci = m.conf_int().loc["dma_z"]
        rows.append({"outcome": outcome, "check": spec, "estimate": np.exp(m.params["dma_z"]),
                     "lo": np.exp(ci[0]), "hi": np.exp(ci[1]), "p": m.pvalues["dma_z"],
                     "n": len(frame)})
    # The single most influential organisation for each positive finding.
    for outcome, fit, ycol in (("Systems in development", _nb, "n_dev"),
                               ("Any in-house system", _logit, "any_inhouse")):
        worst = None
        for i in s.index:
            try:
                m = fit(s.drop(i)[ycol], s.drop(i)[PRED])
            except Exception:  # noqa: BLE001 -- a perfect-separation drop is skipped
                continue
            if worst is None or m.pvalues["dma_z"] > worst[1]:
                worst = (np.exp(m.params["dma_z"]), m.pvalues["dma_z"], s.at[i, "org_name"])
        rows.append({"outcome": outcome, "check": f"leave-one-out, worst case ({worst[2]})",
                     "estimate": worst[0], "lo": np.nan, "hi": np.nan, "p": worst[1],
                     "n": len(s) - 1})
    for dom in DMA_DOMAINS:
        m = _nb(s["n_dep"], s[["dmaz_" + dom, "log_beds"]].dropna())
        ci = m.conf_int().loc["dmaz_" + dom]
        rows.append({"outcome": "Deployed systems", "check": f"DMA domain: {dom}, size-adjusted",
                     "estimate": np.exp(m.params["dmaz_" + dom]), "lo": np.exp(ci[0]),
                     "hi": np.exp(ci[1]), "p": m.pvalues["dmaz_" + dom], "n": int(m.nobs)})
    return pd.DataFrame(rows)


def _print_full(prof: pd.DataFrame, predictors: dict) -> None:
    full = prof[prof["model"] == "full model"].copy()
    full["cell"] = full.apply(lambda x: f"{x.estimate:.2f} ({x.lo:.2f}-{x.hi:.2f})"
                              + ("*" if x.p < 0.05 else ""), axis=1)
    print("Full-model estimates (* p < 0.05):")
    print(full.pivot(index="predictor", columns="outcome", values="cell")
          .reindex(predictors.values())[[o for _, o, _, _ in OUTCOMES]].to_string())


def main() -> None:
    warnings.filterwarnings("ignore")  # NB/logit convergence chatter on small cells
    pd.set_option("display.width", 220, "display.max_colwidth", 70)
    OUT.mkdir(exist_ok=True)

    u = build_uk_frame()
    uk_prof, uk_sens = profile(u, UK_PREDICTORS), uk_sensitivity(u)
    uk_prof.round(4).to_csv(OUT / "time_to_first_deployment.csv", index=False)
    print(f"=== UK-wide tier: {len(u)} responders with beds "
          f"({u['location'].value_counts().to_dict()}; "
          f"{int(u['teaching'].sum())} teaching, {int(u['specialist'].sum())} specialist)\n")
    _print_full(uk_prof, UK_PREDICTORS)
    print("\nUK sensitivity, deployed systems (NB, full model):")
    for x in uk_sens.itertuples():
        print(f"  {x.check:42s} n={x.n:<4d} {x.term:17s} "
              f"{x.estimate:.2f} ({x.lo:.2f}-{x.hi:.2f})  p={x.p:.3f}")

    s = build_frame()
    prof, rob = profile(s), dma_robustness(s)
    print(f"\n=== England tier: {len(s)} English responders with beds and a DMA score "
          f"({int(s['teaching'].sum())} teaching, {int(s['specialist'].sum())} "
          f"specialist); DMA SD = {s.attrs.get('dma_sd', np.nan):.2f}\n")
    _print_full(prof, PREDICTORS)
    print("\nDigital maturity robustness:")
    for x in rob.itertuples():
        ci = f" ({x.lo:.2f}-{x.hi:.2f})" if pd.notna(x.lo) else ""
        print(f"  {x.outcome:24s} {x.check:55s} {x.estimate:.2f}{ci}  p={x.p:.3f}")
    print("\nwrote time_to_first_deployment.csv")


if __name__ == "__main__":
    main()
