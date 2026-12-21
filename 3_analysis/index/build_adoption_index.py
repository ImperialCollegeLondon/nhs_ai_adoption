"""Build the Public-Source AI Adoption Index (PSAI) for every organisation that answered the FOI.

A formative composite: three domains, each a separate aspect of adopting AI,
combined with equal weight. The domains are deliberately different things --
deploying, building and governing AI are only weakly correlated across
organisations -- so the index is a summary of all three, not a measure of one
underlying trait, and each domain is reported alongside it.

    Domain                  Indicators (FOI answers and the curated systems list)
    AI integration          deployed systems; share of the organisation's
                            services with deployed AI
    Development capability  systems in development; any in-house system; local
                            patient data used to train AI or collected for
                            training (items 4 or 5: 1 if either is yes)
    Governance and          number of the three AI policies (items 11a-c); a named
    engagement              person or team responsible (item 10); patient/public
                            engagement before deployment (item 8) and ongoing
                            (item 9)

Method (after the OECD/JRC Handbook on Constructing Composite Indicators):
each indicator is converted to a percentile rank among responders (0-100,
ties averaged), so counts, shares and yes/no items share a scale and no
outlier dominates. A domain is the mean of its indicators; the index is the
mean of the three domains.

Missing answers. Some responders left a question unanswered. An indicator
missing for an organisation is left out of its domain mean; a domain with
every indicator missing is imputed by linear regression on the other
domains, log beds and nation, and
flagged. The sensitivity "missing_as_no" instead scores an unanswered
question as no evidence (0).

Robustness. The index is recomputed under alternative choices -- min-max
instead of percentile scaling, weights from the first principal component,
a geometric instead of arithmetic mean, missing as no, and leaving out each
domain in turn -- and each organisation's rank range across them reported.

Service coverage. Services come from 3_analysis/output/organisation_services.csv
(build_service_profile.py). Each deployed system's curated departments are
mapped to those services (DEPARTMENT_TO_SERVICE); organisation-wide and
corporate uses are not services and do not count towards coverage (they
still count as deployed systems). A service with AI that the activity data
did not record is added to the organisation's services.

Writes 3_analysis/output/ai_adoption_index.csv and prints a summary.

    python 3_analysis/index/build_adoption_index.py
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
OUT_CSV = OUT / "ai_adoption_index.csv"
REFERENCE_DATE = pd.Timestamp("2025-10-01")   # end of the FOI fieldwork window

DEPARTMENT_TO_SERVICE = {
    "Radiology": "radiology", "Nuclear medicine": "radiology",
    "Pathology": "pathology", "Histology": "pathology", "Phlebotomy": "pathology",
    "Diagnostics": "pathology",
    "Stroke": "acute_stroke", "Emergency department": "emergency_department",
    "ICU": "critical_care", "Maternity": "maternity", "Endoscopy": "endoscopy",
    "Radiotherapy": "radiotherapy", "Oncology": "oncology", "Paediatrics": "paediatrics",
    "Neonatology": "paediatrics", "Cardiology": "cardiology", "Dermatology": "dermatology",
    "Ophthalmology": "ophthalmology", "Respiratory": "respiratory", "Urology": "urology",
    "Gastroenterology": "gastroenterology", "Neurology": "neurology",
    "Rheumatology": "rheumatology", "Gynaecology": "gynaecology",
    "Neurosurgery": "neurosurgery", "Orthopaedics": "trauma_orthopaedics",
    "Surgery": "general_surgery", "Dental": "oral_dental", "Haematology": "haematology",
    "Genetics": "clinical_genetics", "Anaesthetics": "anaesthetics",
}
# Thrombectomy is a flag in the service profile but not a service for
# coverage: no department maps to it, since stroke AI is
# credited to acute_stroke, so it could only ever add to the denominator
# (researcher decision, 17 Nov 2026).
NOT_IN_COVERAGE = {"thrombectomy_centre"}
NOT_A_SERVICE = {"Organisation-wide", "Administrative", "Outpatient services",
                 "Inpatient service", "Elective care", "Acute services", "Virtual wards",
                 "Research and development", "Education", "Human Resources",
                 "Clinical Administration", "Clinical coding", "Unknown", "Other", "Clinical"}

DOMAINS = {
    "integration": ["num_ai_deployed", "service_coverage"],
    "development": ["num_ai_in_development", "any_inhouse", "patient_data_for_training"],
    "governance": ["governance_score", "q10_named_responsibility_for_ai",
                   "q8_ppi_before_deployment", "q9_ppi_ongoing"],
}
DOMAIN_COLS = [f"domain_{d}" for d in DOMAINS]


def _ai_services(syn: pd.DataFrame) -> pd.DataFrame:
    dep = syn[dl.deployed_mask(syn)].copy()
    dep["_depts"] = dep["canonical_department"].map(
        lambda v: [d.strip() for d in str(v).split(",") if d.strip() and str(v) != "nan"])
    unmapped = {d for ds in dep["_depts"] for d in ds} - set(DEPARTMENT_TO_SERVICE) - NOT_A_SERVICE
    if unmapped:
        raise ValueError(f"departments with no service mapping: {sorted(unmapped)}")
    dep["_services"] = dep["_depts"].map(lambda ds: {DEPARTMENT_TO_SERVICE[d] for d in ds
                                                     if d in DEPARTMENT_TO_SERVICE})
    return dep.groupby("_org_norm")["_services"].agg(lambda s: set().union(*s))


def indicators() -> pd.DataFrame:
    t = pd.read_csv(OUT / "organisation_all_data.csv")
    s = pd.read_csv(OUT / "organisation_services.csv")[["org_name", "n_services", "services"]]
    r = t[t["responded"] == 1].merge(s, on="org_name", how="left").copy()
    r["_org_norm"] = r["org_name"].map(dl.normalize_org_name)

    syn = dl.load_synthesis()
    ai = r["_org_norm"].map(_ai_services(syn)).map(lambda x: x if isinstance(x, set) else set())
    provided = r["services"].fillna("").map(
        lambda x: set(filter(None, x.split(" | "))) - NOT_IN_COVERAGE)
    r["n_services_with_ai"] = ai.map(len)
    r["n_services_effective"] = [len(p | a) for p, a in zip(provided, ai)]
    r["service_coverage"] = r["n_services_with_ai"] / r["n_services_effective"]
    r["services_with_ai"] = ai.map(lambda x: " | ".join(sorted(x)))

    # Years since first deployment is kept for description only, not in the
    # index: a quarter of deployed systems have no date, 10 organisations'
    # first dates are imputed, and the earliest date depends on which systems
    # an organisation happened to date, so it is noisy.

    # Local patient data used to train AI (item 4) or collected for training
    # (item 5): yes if either is yes, no if answered and neither is, else missing.
    q = r[["q4_patient_data_used_for_training", "q5_patient_data_collected_for_training"]]
    r["patient_data_for_training"] = np.where(q.eq(1).any(axis=1), 1.0,
                                              np.where(q.notna().any(axis=1), 0.0, np.nan))

    inhouse = syn["creator_type"].astype(str).str.lower().isin(["in-house"])
    # CogStack was co-developed by King's College Hospital; Lewisham and Greenwich
    # only adopted it, so it earns no credit for in-house development there.
    inhouse &= ~(syn["canonical_ai_name"].eq("CogStack")
                 & syn["org_name"].str.strip().eq("Lewisham and Greenwich NHS Trust"))
    r["any_inhouse"] = r["_org_norm"].isin(syn.loc[inhouse, "_org_norm"]).astype(int)
    first = dl.impute_first_deploy(syn, r["_org_norm"].tolist())
    r["first_deployment"] = r["_org_norm"].map(first)
    r["years_since_first_deployment"] = (
        (REFERENCE_DATE - r["first_deployment"]).dt.days / 365.25).clip(lower=0).fillna(0)
    return r


def _pct(x: pd.Series) -> pd.Series:
    return 100 * (x.rank(method="average") - 1) / (x.notna().sum() - 1)


def _minmax(x: pd.Series) -> pd.Series:
    return 100 * (x - x.min()) / (x.max() - x.min())


def domains(r: pd.DataFrame, scale=_pct, missing_as_no: bool = False) -> pd.DataFrame:
    d = pd.DataFrame(index=r.index)
    for dom, items in DOMAINS.items():
        x = r[items].astype(float)
        if missing_as_no:
            x = x.fillna(0)
        d[f"domain_{dom}"] = x.apply(scale).mean(axis=1, skipna=True)
    d["imputed_domains"] = ""
    # Regression imputation of a domain with no answered indicator.
    covars = pd.get_dummies(r["nation"], drop_first=True, dtype=float)
    covars["log_beds"] = np.log(r["beds"].fillna(r["beds"].median()))
    for col in DOMAIN_COLS:
        miss = d[col].isna()
        if not miss.any():
            continue
        X = pd.concat([d[[c for c in DOMAIN_COLS if c != col]], covars], axis=1)
        ok = ~miss & X.notna().all(axis=1)
        fit = sm.OLS(d.loc[ok, col], sm.add_constant(X[ok])).fit()
        Xm = sm.add_constant(X, has_constant="add").loc[miss].fillna(X[ok].mean())
        d.loc[miss, col] = fit.predict(Xm).clip(0, 100)
        d.loc[miss, "imputed_domains"] += col.replace("domain_", "") + " "
    return d


def index(d: pd.DataFrame, weights=None, geometric=False, cols=DOMAIN_COLS) -> pd.Series:
    x = d[cols]
    w = np.ones(len(cols)) / len(cols) if weights is None else np.asarray(weights) / np.sum(weights)
    if geometric:
        return np.exp((np.log(x + 1) * w).sum(axis=1)) - 1
    return (x * w).sum(axis=1)


def build() -> tuple[pd.DataFrame, dict]:
    r = indicators()
    d = domains(r)
    out = pd.concat([r, d], axis=1)
    out["ai_adoption_index"] = index(d)

    variants = {"main": out["ai_adoption_index"]}
    variants["minmax_scaling"] = index(domains(r, scale=_minmax))
    variants["missing_as_no"] = index(domains(r, missing_as_no=True))
    variants["geometric_mean"] = index(d, geometric=True)
    z = (d[DOMAIN_COLS] - d[DOMAIN_COLS].mean()) / d[DOMAIN_COLS].std()
    ev, vec = np.linalg.eigh(np.corrcoef(z.T.values))
    pc1 = np.abs(vec[:, np.argmax(ev)])
    variants["pca_weights"] = index(d, weights=pc1)
    for c in DOMAIN_COLS:
        variants[f"without_{c.replace('domain_', '')}"] = index(
            d, cols=[x for x in DOMAIN_COLS if x != c])
    ranks = pd.DataFrame({k: v.rank(ascending=False) for k, v in variants.items()})
    out["rank"] = ranks["main"].astype(int)
    out["rank_best"] = ranks.min(axis=1).astype(int)
    out["rank_worst"] = ranks.max(axis=1).astype(int)

    stats = {
        "n": len(out),
        "pc1_weights": dict(zip(DOMAIN_COLS, (pc1 / pc1.sum()).round(3))),
        "pc1_share": float(ev.max() / ev.sum()),
        "domain_corr": d[DOMAIN_COLS].corr(method="spearman"),
        "variant_rho": {k: float(pd.Series(v).corr(out["ai_adoption_index"], method="spearman"))
                        for k, v in variants.items()},
        "cronbach_alpha": _alpha(d[DOMAIN_COLS]),
    }
    return out, stats


def _alpha(x: pd.DataFrame) -> float:
    k = x.shape[1]
    return float(k / (k - 1) * (1 - x.var().sum() / x.sum(axis=1).var()))


KEEP = ["org_name", "nation", "org_type", "beds", *[i for v in DOMAINS.values() for i in v],
        "n_services_with_ai", "n_services_effective", "services_with_ai",
        "first_deployment", "years_since_first_deployment", *DOMAIN_COLS, "imputed_domains", "ai_adoption_index",
        "rank", "rank_best", "rank_worst"]


def main() -> None:
    out, st = build()
    out[KEEP].sort_values("rank").to_csv(OUT_CSV, index=False)
    pd.set_option("display.width", 200)
    print(f"wrote {OUT_CSV.relative_to(ROOT)}: {st['n']} responders")
    print("\ndomain correlations (Spearman):")
    print(st["domain_corr"].round(2).to_string())
    print(f"\nCronbach's alpha across domains: {st['cronbach_alpha']:.2f} "
          "(low is expected for a formative index)")
    print(f"first principal component: {st['pc1_share']:.0%} of variance; weights {st['pc1_weights']}")
    print("\nSpearman correlation of each variant with the main index:")
    for k, v in st["variant_rho"].items():
        print(f"  {k:28s} {v:.3f}")
    print("\nimputed domains:", out["imputed_domains"].str.split().explode().value_counts().to_dict())
    print("\nindex by nation and type:")
    print(out.groupby("nation")["ai_adoption_index"].describe()[["count", "mean", "50%", "min", "max"]].round(1))
    print(out.groupby("org_type")["ai_adoption_index"].describe()[["count", "mean", "50%"]].round(1))
    print("\ntop 10:")
    print(out.sort_values("rank")[["rank", "rank_best", "rank_worst", "org_name", "ai_adoption_index",
                                   *DOMAIN_COLS]].head(10).round(1).to_string(index=False))


if __name__ == "__main__":
    main()
