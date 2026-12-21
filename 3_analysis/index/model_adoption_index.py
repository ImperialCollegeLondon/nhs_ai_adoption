"""Which organisational characteristics are associated with the Public-Source
AI Adoption Index (PSAI), and how well do they predict it?

Predictors are grouped by the Technology-Organisation-Environment (TOE)
framework and fixed here, before looking at results, so the models are not
tuned to the outcome:

    Organisation  size (log beds); teaching and specialist status (NHS
                  England typology); resources, log(2024/25 operating
                  income per bed) -- England only (build_finance.py), so in
                  the England tier
    Environment   catchment deprivation (mySociety composite UK IMD over the
                  OHID trust catchment in England, the health board / HSC
                  trust area elsewhere; build_catchment_deprivation.py);
                  population density of the local authority of the
                  registered address; nation. Sensitivity analysis:
                  deprivation of the registered-address local authority
    Technology    digital maturity (DMA 2025) -- England only, so in the
                  England tier

Steps:
1. Univariable association of each predictor with the index (OLS, HC3
   standard errors; continuous predictors standardised).
2. Multivariable TOE models: UK-wide (all four nations, nation fixed
   effects) and England (adding resources, DMA and league-table
   performance), each fitted to the index and, separately, to each of its
   three domains.
   A joint Wald test of the nation terms in the UK model (HC3, and the
   classical F-test for comparison) is written to ai_index_nation_test.csv.
3. Predictive performance by repeated 10-fold cross-validation (20 repeats):
   out-of-sample R^2 of nested models -- size only; + type; full TOE; DMA
   only (England) -- to show what each adds beyond size.
   (An earlier "AI readiness" score -- the model's predicted index -- was
   dropped: with out-of-sample R^2 near 0.1 it is not a meaningful construct,
   and for non-responders it amounted to imputing the outcome.)
4. Non-response. Responders may not be a random sample. A logistic model of
   responding (log beds, teaching, specialist, nation) gives each responder a
   stabilised inverse-probability weight; the
   index summaries and the size and organisation models are re-estimated
   with those weights and compared with the unweighted results.

Writes 3_analysis/output/ai_index_models.csv and 3_analysis/output/ai_index_cv.csv;
the non-response check is printed only.

    python 3_analysis/index/model_adoption_index.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "paths.py").exists())))
import paths  # noqa: E402
ROOT = paths.ROOT
import data_loading as dl  # noqa: E402

OUT = paths.OUTPUT
SEED = 20261022
FOLDS, REPEATS = 10, 20

ORGANISATION = ["log_beds", "teaching", "specialist"]
ENVIRONMENT = ["deprivation", "density"]
NATION = ["scotland", "wales", "northern_ireland"]
UK_TOE = ORGANISATION + ENVIRONMENT + NATION
ENGLAND_TOE = ORGANISATION + ["income_per_bed"] + ENVIRONMENT + ["dma", "performance"]
RESPONSE_MODEL = ["log_beds", "teaching", "specialist"] + NATION
BINARY = {"teaching", "specialist", *NATION}
LABELS = {
    "log_beds": "Size (log beds, per SD)", "teaching": "Teaching trust",
    "specialist": "Specialist trust",
    "deprivation": "Catchment deprivation (per SD, more deprived)",
    "density": "Population density (per SD)",
    "address_deprivation": "Registered-address deprivation (per SD, more deprived)",
    "dma": "Digital maturity 2025 (per SD)", "performance": "League-table performance (per SD, better)",
    "income_per_bed": "Resources (log income per bed, per SD)",
    "log_income": "Size by income (log operating income, per SD)",
    "scotland": "Scotland", "wales": "Wales", "northern_ireland": "Northern Ireland",
}


def _z(s: pd.Series) -> pd.Series:
    return (s - s.mean()) / s.std()


def frame() -> pd.DataFrame:
    t = pd.read_csv(OUT / "organisation_all_data.csv")
    s = pd.read_csv(OUT / "organisation_services.csv")[
        ["org_name", "n_services", "thrombectomy_centre", "radiotherapy"]]
    a = pd.read_csv(OUT / "ai_adoption_index.csv")[
        ["org_name", "ai_adoption_index", "domain_integration", "domain_development",
         "domain_governance", "imputed_domains"]]
    # A domain with no answered item is regression-imputed (from the other domains,
    # log beds and nation) for the index. Those imputed values are partly the
    # predictors themselves, so they are left out of the domain models.
    imp = a.pop("imputed_domains").fillna("")
    for dom in ["integration", "development", "governance"]:
        a.loc[imp.str.contains(dom), f"domain_{dom}"] = np.nan
    d = t.merge(s, on="org_name").merge(a, on="org_name", how="left")
    d["_org_norm"] = d["org_name"].map(dl.normalize_org_name)
    geo = dl.attach_uk_la_context(dl.org_latlon(dl.assign_org_lads(dl.uk_bed_panel())))
    d = d.merge(geo[["_org_norm", "uk_deprivation", "uk_density"]], on="_org_norm", how="left")
    cd = pd.read_csv(OUT / "catchment_deprivation.csv")[["org_name", "catchment_deprivation"]]
    cd["_org_norm"] = cd.pop("org_name").map(dl.normalize_org_name)
    d = d.merge(cd, on="_org_norm", how="left")   # build_catchment_deprivation.py
    fin = pd.read_csv(OUT / "organisation_finance.csv")[["org_name", "location", "income_2024_25_k"]]
    d = d.merge(fin[fin["location"] == "England"][["org_name", "income_2024_25_k"]],
                on="org_name", how="left")

    d["log_beds"] = np.log(d["beds"])
    d["log_income"] = np.log(d["income_2024_25_k"])
    d["income_per_bed"] = np.log(d["income_2024_25_k"] / d["beds"])
    d["teaching"] = (d["org_type"] == "Teaching").astype(float)
    d["specialist"] = (d["org_type"] == "Specialist").astype(float)
    d["deprivation"] = d["catchment_deprivation"]
    d["address_deprivation"] = d["uk_deprivation"]
    d["density"] = np.log(d["uk_density"])
    d["dma"] = d["dma_2025"]
    d["performance"] = -d["league_score"]          # lower league score is better
    for n, c in [("Scotland", "scotland"), ("Wales", "wales"), ("Northern Ireland", "northern_ireland")]:
        d[c] = (d["nation"] == n).astype(float)
    return d


def standardise(d: pd.DataFrame, cols: list[str], ref: pd.DataFrame) -> pd.DataFrame:
    x = d[cols].astype(float).copy()
    for c in cols:
        if c not in BINARY:
            x[c] = (x[c] - ref[c].mean()) / ref[c].std()
    return x


def ols(y, X):
    return sm.OLS(y, sm.add_constant(X, has_constant="add")).fit(cov_type="HC3")


def domain_table(data, dom, cols, model) -> list[dict]:
    """A domain model on organisations whose domain score was not imputed."""
    sub = data[data[dom].notna()]
    return table(ols(sub[dom], standardise(sub, cols, sub)), cols, model, len(sub))


def table(fit, cols, model, n) -> list[dict]:
    ci = fit.conf_int()
    return [{"model": model, "predictor": LABELS[c], "beta": fit.params[c], "lo": ci.loc[c, 0],
             "hi": ci.loc[c, 1], "p": fit.pvalues[c], "n": n, "r2": fit.rsquared} for c in cols]


def cv_r2(d: pd.DataFrame, cols: list[str], rng) -> tuple[float, float, np.ndarray]:
    """Repeated k-fold out-of-sample R^2 (pooled over folds), and the mean
    out-of-fold prediction for each organisation."""
    y = d["ai_adoption_index"].to_numpy()
    preds = np.zeros((REPEATS, len(d)))
    r2s = []
    for rep in range(REPEATS):
        fold = rng.permutation(np.arange(len(d)) % FOLDS)
        for k in range(FOLDS):
            tr, te = fold != k, fold == k
            X = standardise(d, cols, d[tr])
            fit = sm.OLS(y[tr], sm.add_constant(X[tr], has_constant="add")).fit()
            preds[rep, te] = fit.predict(sm.add_constant(X[te], has_constant="add"))
        r2s.append(1 - ((y - preds[rep]) ** 2).sum() / ((y - y.mean()) ** 2).sum())
    return float(np.mean(r2s)), float(np.std(r2s)), preds.mean(axis=0)


def main() -> None:
    d = frame()
    resp = d[d["ai_adoption_index"].notna()]
    uk = resp.dropna(subset=UK_TOE)
    eng = uk[uk["nation"] == "England"].dropna(subset=["dma", "performance", "income_per_bed"])
    rows = []

    # 1. univariable (nation fixed effects for the UK-wide predictors)
    for c in ORGANISATION + ENVIRONMENT:
        X = standardise(uk, [c] + NATION, uk)
        rows += table(ols(uk["ai_adoption_index"], X), [c], "univariable (+ nation)", len(uk))
    for c in ORGANISATION + ["income_per_bed"] + ENVIRONMENT + ["dma", "performance", "log_income"]:
        X = standardise(eng, [c], eng)
        rows += table(ols(eng["ai_adoption_index"], X), [c], "univariable (England)", len(eng))
    # Resources once size is held constant.
    X = standardise(eng, ["log_beds", "income_per_bed"], eng)
    rows += table(ols(eng["ai_adoption_index"], X), ["log_beds", "income_per_bed"],
                  "size + resources (England)", len(eng))

    # 2. multivariable TOE models
    uk_fit = ols(uk["ai_adoption_index"], standardise(uk, UK_TOE, uk))
    rows += table(uk_fit, UK_TOE, "TOE model (UK)", len(uk))
    joint = " = 0, ".join(NATION) + " = 0"
    classical = sm.OLS(uk["ai_adoption_index"],
                       sm.add_constant(standardise(uk, UK_TOE, uk), has_constant="add")).fit()
    pd.DataFrame([{"test": name, "F": float(t.fvalue), "df_num": int(t.df_num),
                   "df_denom": int(t.df_denom), "p": float(t.pvalue), "n": len(uk)}
                  for name, t in [("HC3 Wald", uk_fit.f_test(joint)),
                                  ("classical F", classical.f_test(joint))]]
                 ).to_csv(OUT / "ai_index_nation_test.csv", index=False)
    eng_fit = ols(eng["ai_adoption_index"], standardise(eng, ENGLAND_TOE, eng))
    rows += table(eng_fit, ENGLAND_TOE, "TOE model (England)", len(eng))

    # Each domain on the UK TOE model, to see which aspect each predictor drives.
    for dom in ["domain_integration", "domain_development", "domain_governance"]:
        rows += domain_table(uk, dom, UK_TOE, f"TOE model (UK): {dom}")
        rows += domain_table(eng, dom, ENGLAND_TOE, f"TOE model (England): {dom}")

    # Sensitivity: deprivation of the registered-address local authority instead of
    # health board / HSC trust areas elsewhere) instead of the registered address.
    swap = lambda cols: [("address_deprivation" if c == "deprivation" else c) for c in cols]
    X = standardise(uk, ["address_deprivation"] + NATION, uk)
    rows += table(ols(uk["ai_adoption_index"], X), ["address_deprivation"],
                  "sensitivity: univariable (+ nation)", len(uk))
    for name, data, cols in [("UK", uk, swap(UK_TOE)), ("England", eng, swap(ENGLAND_TOE))]:
        rows += table(ols(data["ai_adoption_index"], standardise(data, cols, data)), cols,
                      f"sensitivity: TOE address deprivation ({name})", len(data))
        for dom in ["domain_integration", "domain_development", "domain_governance"]:
            rows += domain_table(data, dom, cols,
                                 f"sensitivity: TOE address deprivation ({name}): {dom}")
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "ai_index_models.csv", index=False)

    # 3. cross-validated predictive performance. Each model gets a fresh
    # generator from the same seed, so models fitted to the same cohort are
    # scored on identical fold assignments.
    cv = {
        "UK: size only": (uk, ["log_beds"] + NATION),
        "UK: size + type": (uk, ["log_beds", "teaching", "specialist"] + NATION),
        "UK: full TOE": (uk, UK_TOE),
        "England: size only": (eng, ["log_beds"]),
        "England: size by income": (eng, ["log_income"]),
        "England: size + resources": (eng, ["log_beds", "income_per_bed"]),
        "England: DMA only": (eng, ["dma"]),
        "England: full TOE (with DMA)": (eng, ENGLAND_TOE),
        "England: full TOE without DMA": (eng, [c for c in ENGLAND_TOE if c != "dma"]),
        "UK: full TOE, address deprivation (sensitivity)": (uk, swap(UK_TOE)),
        "England: full TOE, address deprivation (sensitivity)": (eng, swap(ENGLAND_TOE)),
    }
    perf = []
    for name, (data, cols) in cv.items():
        m, s, _ = cv_r2(data.reset_index(drop=True), cols, np.random.default_rng(SEED))
        perf.append({"model": name, "n": len(data), "cv_r2": m, "cv_r2_sd": s})
    perf = pd.DataFrame(perf)
    perf.to_csv(OUT / "ai_index_cv.csv", index=False)

    pd.set_option("display.width", 220, "display.max_rows", 200)
    fmt = lambda r: f"{r.beta:6.1f} ({r.lo:6.1f} to {r.hi:5.1f})  p={r.p:.3f}"
    for model in ["univariable (+ nation)", "univariable (England)", "size + resources (England)",
                  "TOE model (UK)", "TOE model (England)",
                  "sensitivity: univariable (+ nation)", "sensitivity: TOE address deprivation (UK)",
                  "sensitivity: TOE address deprivation (England)"]:
        sub = res[res["model"] == model]
        print(f"\n== {model}  n={sub['n'].iloc[0]}" + (f"  R2={sub['r2'].iloc[0]:.2f}" if "TOE" in model else ""))
        for r in sub.itertuples():
            print(f"  {r.predictor:48s} {fmt(r)}")
    print("\n== TOE models by domain: coefficients with p < 0.05")
    sub = res[res["model"].str.contains(": domain_") & (res["p"] < 0.05)]
    for r in sub.itertuples():
        print(f"  {r.model.removeprefix('TOE model '):36s} {r.predictor:44s} {fmt(r)}")
    print("\n== cross-validated R^2 (10-fold x 20)")
    print(perf.round(3).to_string(index=False))

    nonresponse(d, uk)


def nonresponse(d: pd.DataFrame, uk: pd.DataFrame) -> None:
    """Stabilised inverse-probability-of-response weights, and what they change."""
    pop = d.dropna(subset=RESPONSE_MODEL).copy()
    X = standardise(pop, RESPONSE_MODEL, pop)
    logit = sm.Logit(pop["responded"], sm.add_constant(X)).fit(disp=0)
    pop["p_respond"] = logit.predict(sm.add_constant(X))
    pop["ipw"] = pop["responded"].mean() / pop["p_respond"]
    w = uk.merge(pop[["org_name", "p_respond", "ipw"]], on="org_name", how="left")

    rows = []
    for c in RESPONSE_MODEL:
        rows.append({"analysis": "response model (odds ratio)", "group": LABELS[c],
                     "unweighted": np.exp(logit.params[c]), "weighted": np.nan,
                     "lo": np.exp(logit.conf_int().loc[c, 0]), "hi": np.exp(logit.conf_int().loc[c, 1])})

    def wmean(g):
        return pd.Series({"unweighted": g["ai_adoption_index"].mean(),
                          "weighted": np.average(g["ai_adoption_index"], weights=g["ipw"])})
    for col in [None, "nation", "org_type"]:
        groups = [("All responders", w)] if col is None else list(w.groupby(col))
        for name, g in groups:
            m = wmean(g)
            rows.append({"analysis": "mean index", "group": name, **m.to_dict()})
    for label, cols in [("size only", ["log_beds"] + NATION), ("organisation", ORGANISATION + NATION)]:
        Xw = standardise(w, cols, w)
        u = ols(w["ai_adoption_index"], Xw)
        wt = sm.WLS(w["ai_adoption_index"], sm.add_constant(Xw), weights=w["ipw"]).fit(cov_type="HC3")
        for c in [c for c in cols if c not in NATION]:
            rows.append({"analysis": f"{label} model (index points)", "group": LABELS[c],
                         "unweighted": u.params[c], "weighted": wt.params[c],
                         "lo": wt.conf_int().loc[c, 0], "hi": wt.conf_int().loc[c, 1]})
    res = pd.DataFrame(rows)
    print("\n== non-response: response model, then weighted vs unweighted")
    print(f"weights: min {w['ipw'].min():.2f}, median {w['ipw'].median():.2f}, max {w['ipw'].max():.2f}")
    print(res.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
