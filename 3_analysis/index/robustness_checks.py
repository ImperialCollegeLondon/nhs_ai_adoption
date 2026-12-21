"""Robustness checks requested at co-author review (December 2026).

1. Index without its two raw counts. "Deployed AI systems" and "AI systems in
   development" are counts, which larger organisations will tend to have more
   of. The index is rebuilt (a) without both and (b) with both divided by beds,
   and the ranking, regression models, Moran's I and ICS variance recomputed.
   Also: without the patient-data indicator (17 responders answered neither
   question), and scoring unanswered questions as "no".
   Note on (b): beds is then in both the outcome (as a divisor) and the size
   predictor, which pulls the size coefficient down mechanically.
   Velindre has no bed count, so its per-bed indicators are missing and are
   left out of its domain means, as for any unanswered item.
2. Year-only dates. The main analysis places them at 1 July. Here each is
   drawn uniformly from the days of its year (DRAWS times), and, as bounds, all
   are placed on 1 January or 31 December. Imputed first dates, the month half
   of organisations had deployed AI, the growth rate and the Cox model are
   recomputed each time.
3. Bounds on the deployed share given the organisations with no information.
4. Deployed share at the end of 2019 and chest imaging AI in England by June
   2025, for comparison with two external reports.
5. Medical device registration of clinically deployed commercial products.

Writes 3_analysis/output/robustness_index.csv, robustness_dates.csv and
robustness_other.csv.

    python 3_analysis/index/robustness_checks.py
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "paths.py").exists())))
import paths  # noqa: E402
import ai_spread_analysis as spread  # noqa: E402
import build_adoption_index as bai  # noqa: E402
import data_loading as dl  # noqa: E402
import ics_adoption_index as ics  # noqa: E402
import model_adoption_index as mai  # noqa: E402
import build_first_deployment_table as prof  # noqa: E402

OUT = paths.OUTPUT
SEED = 20261216
DRAWS = 1000
COUNTS = ["num_ai_deployed", "num_ai_in_development"]


# ---------- 1. index variants ----------

def index_variants() -> pd.DataFrame:
    """One column per variant, indexed by organisation."""
    r = bai.indicators()
    for c in COUNTS:
        r[f"{c}_per_bed"] = r[c] / r["beds"]
    main = {k: list(v) for k, v in bai.DOMAINS.items()}
    without = {k: [i for i in v if i not in COUNTS] for k, v in main.items()}
    per_bed = {k: [f"{i}_per_bed" if i in COUNTS else i for i in v] for k, v in main.items()}
    no_data = {k: [i for i in v if i != "patient_data_for_training"] for k, v in main.items()}
    out = {}
    try:
        for name, dom, kw in [("main", main, {}), ("without counts", without, {}),
                              ("counts per bed", per_bed, {}),
                              ("without patient-data indicator", no_data, {}),
                              ("unanswered scored as no", main, {"missing_as_no": True})]:
            bai.DOMAINS.clear()
            bai.DOMAINS.update(dom)
            d = bai.domains(r, **kw)
            out[name] = bai.index(d)
            out[f"{name}|integration"] = d["domain_integration"]
    finally:
        bai.DOMAINS.clear()
        bai.DOMAINS.update(main)
    return pd.DataFrame(out).set_axis(r["org_name"])


def index_robustness() -> None:
    v = index_variants()
    names = [c for c in v if "|" not in c]
    base = spread.responders()
    region = ics.england().set_index("org_name")
    rows = []

    def add(variant, metric, value, lo=np.nan, hi=np.nan, p=np.nan, n=np.nan):
        rows.append({"variant": variant, "metric": metric, "value": value, "lo": lo, "hi": hi,
                     "p": p, "n": n})

    for name in [*names, "main|integration"]:
        rng = np.random.default_rng(SEED)
        y = v[name]
        add(name, "Spearman rho with main index", y.corr(v["main"], method="spearman"), n=len(y))
        top = v["main"].nlargest(10).index
        add(name, "of main top 10, still in top 10", len(set(top) & set(y.nlargest(10).index)))
        d = base.copy()
        d["ai_adoption_index"] = d["org_name"].map(y)
        uk = d.dropna(subset=mai.UK_TOE)
        eng = uk[uk["nation"] == "England"].dropna(subset=["dma", "performance", "income_per_bed"])
        for tier, data, cols in [("UK", uk, mai.UK_TOE), ("England", eng, mai.ENGLAND_TOE)]:
            fit = mai.ols(data["ai_adoption_index"], mai.standardise(data, cols, data))
            ci = fit.conf_int()
            for c in cols:
                add(name, f"{tier} model: {mai.LABELS[c]}", fit.params[c], ci.loc[c, 0],
                    ci.loc[c, 1], fit.pvalues[c], len(data))
            add(name, f"{tier} model: R2", fit.rsquared, n=len(data))
            if tier == "UK":
                t = fit.f_test(" = 0, ".join(mai.NATION) + " = 0")
                add(name, "UK model: joint nation test", float(t.fvalue), p=float(t.pvalue))
        r = spread.with_residual(d)
        for var, lab in [("ai_adoption_index", "index"), ("toe_residual", "model residual")]:
            s = r[r[var].notna()].reset_index(drop=True)
            W, _ = spread.knn_links(s)
            i, p = spread.morans_i(s[var].to_numpy(), W / W.sum(axis=1, keepdims=True), rng)
            add(name, f"Moran's I: {lab}", i, p=p, n=len(s))
        e = pd.DataFrame({"y": y}).join(region[["ics", "region"]], how="inner")
        loc = spread.local_morans(d, rng)
        hh = loc[(loc["variable"] == "ai_adoption_index") & (loc["p_perm"] < 0.05)]
        for quad in ["high-high", "low-low"]:
            orgs = sorted(hh.loc[hh["quadrant"] == quad, "org_name"])
            rows.append({"variant": name, "metric": f"local {quad} cluster", "value": len(orgs),
                         "organisations": "; ".join(orgs)})
            print(f"{name}: {quad}: {'; '.join(orgs)}")
        c = ics.icc(e["y"], e["ics"], rng)
        add(name, "ICS share of variance (England)", c["icc"], p=c["p_perm"], n=len(e))
        lon = e["region"] == "London"
        add(name, "mean, London minus rest of England", e.loc[lon, "y"].mean() - e.loc[~lon, "y"].mean())
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "robustness_index.csv", index=False)
    ranks = v[[*names, "main|integration"]].rank(ascending=False, method="min").astype(int)
    print("== index variants")
    show = res[~res["metric"].str.contains("Teaching|Specialist|eprivation|density")]
    for name, g in show.groupby("variant", sort=False):
        print(f"\n-- {name}")
        for x in g.itertuples():
            ci = f" ({x.lo:.2f} to {x.hi:.2f})" if pd.notna(x.lo) else ""
            print(f"  {x.metric:60s} {x.value:7.2f}{ci}" + (f" p={x.p:.4f}" if pd.notna(x.p) else ""))
    print(ranks.sort_values("main").head(12).to_string())


# ---------- 2. year-only dates ----------

def date_metrics(syn: pd.DataFrame, org: pd.DataFrame, uk: pd.DataFrame) -> tuple[dict, pd.Series]:
    first = dl.impute_first_deploy(syn, list(org["_org_norm"]))
    f = org["_org_norm"].map(first)
    out = {}
    for lab, mask, n in [("surveyed", org["deployed"], len(org)),
                         ("with information", org["deployed"], int(org["info"].sum()))]:
        out[f"half of organisations {lab}"] = f[mask].dropna().sort_values().iloc[int(np.ceil(n / 2)) - 1]
    # growth: same definition as adoption_growth.py
    c = f[org["deployed"] & org["resp"]].dropna().dt.to_period("M").value_counts().sort_index()
    c = c.reindex(pd.period_range(c.index.min(), c.index.max(), freq="M"), fill_value=0).iloc[:-1]
    nb = sm.NegativeBinomial(c.to_numpy(float), sm.add_constant(np.arange(len(c)) / 12)).fit(disp=0)
    out["growth rate ratio"], out["growth p"] = np.exp(nb.params[1]), nb.pvalues[1]
    # Cox: same definition as build_first_deployment_table.py
    u = uk.copy()
    dt = u["_org_norm"].map(first)
    start, end = pd.Timestamp("2016-01-01"), syn["_dt"].max()
    u["adopted"] = dt.notna().astype(int)
    u["years_to_first"] = ((dt.fillna(end) - start).dt.days / 365.25).clip(lower=0.01)
    b, _, p = prof._cox(u, prof.UK_PRED)
    for k in ["log_beds", "uk_deprivation_z", "wales"]:
        out[f"HR {k}"], out[f"HR p {k}"] = np.exp(b[k]), p[k]
    return out, f.where(org["deployed"])


def date_robustness() -> None:
    syn = dl.load_synthesis()
    org = pd.read_csv(paths.TABLES_OUT / "organisation_data.csv")
    org["_org_norm"] = org["org_name"].map(dl.normalize_org_name)
    org["resp"], org["info"] = dl.yes(org["response_received"]), org["has_ai"].notna()
    nd = pd.to_numeric(org["num_deployed_observed"], errors="coerce").fillna(0)
    org["deployed"] = org["info"] & ((nd >= 1) | dl.yes(org["has_ai"]))
    uk = prof.build_uk_frame()
    yo = syn["clean_deployment_date"].astype(str).str.fullmatch(r"(19|20)\d\d(\.0)?")
    dep = syn[dl.deployed_mask(syn)]
    print(f"\n== year-only dates: {int(yo[dep.index].sum())} of {int(dep['_dt'].notna().sum())} dated "
          "deployments")
    year = syn.loc[yo, "_dt"].dt.year
    jan1 = pd.to_datetime(year.astype(str) + "-01-01")

    def run(dates):
        s = syn.copy()
        if dates is not None:
            s.loc[yo, "_dt"] = dates
        return date_metrics(s, org, uk)[0]

    base = run(None)
    early = run(jan1)
    late = run(jan1 + pd.DateOffset(months=11, days=30))
    rng = np.random.default_rng(SEED)
    sims = []
    for _ in range(DRAWS):
        days = np.floor(rng.random(len(jan1)) * np.where(jan1.dt.is_leap_year, 366, 365))
        m = run(jan1 + pd.to_timedelta(days, unit="D"))
        sims.append(m)
    sims = pd.DataFrame(sims)

    rows = []
    for k in base:
        x = sims[k]
        q = x.quantile([.025, .5, .975], interpolation="nearest")
        rows.append({"metric": k, "main (1 July)": base[k], "random median": q[.5], "random 2.5%": q[.025],
                     "random 97.5%": q[.975], "all 1 January": early[k], "all 31 December": late[k],
                     "share of draws p<0.05": (x < .05).mean() if " p" in k else np.nan})
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "robustness_dates.csv", index=False)
    print(res.to_string(index=False))
    half = sims["half of organisations surveyed"].dt.to_period("M").value_counts(normalize=True).sort_index()
    print("month half had deployed, share of draws:", {str(k): round(v, 3) for k, v in half.items()})


# ---------- 3-5. bounds, external comparisons, registration ----------

def other() -> None:
    org = pd.read_csv(paths.TABLES_OUT / "organisation_data.csv")
    syn = dl.load_synthesis()
    syn["org_name"] = syn["org_name"].str.strip()
    resp, info = dl.yes(org["response_received"]), org["has_ai"].notna()
    nd = pd.to_numeric(org["num_deployed_observed"], errors="coerce").fillna(0)
    dep_org = info & ((nd >= 1) | dl.yes(org["has_ai"]))
    n, k, unk = len(org), int(dep_org.sum()), int((~info).sum())
    rows = []

    def add(metric, a, b):
        rows.append({"metric": metric, "n": a, "of": b, "pct": round(100 * a / b, 1)})

    add("deployed, organisations with information", k, int(info.sum()))
    add("deployed, responders only", int((dep_org & resp).sum()), int(resp.sum()))
    add("deployed, non-responders with public evidence", int((dep_org & ~resp).sum()), int((info & ~resp).sum()))
    add("deployed, lower bound (unknowns have none)", k, n)
    add("deployed, upper bound (unknowns all have)", k + unk, n)

    dep = syn[dl.deployed_mask(syn)]
    first = dl.impute_first_deploy(syn, syn["_org_norm"].unique().tolist())
    add("deployed by end of 2019", int((first < "2020-01-01").sum()), n)

    m = pd.read_csv(paths.EXTERNAL / "compiled" / "national_initiatives.csv", dtype=str)
    nation = org.set_index(org["org_name"].str.strip())["location"]
    r = set(org.loc[resp, "org_name"].str.strip())
    n_eng = int((org["location"] == "England").sum())
    for lab, groups in [("chest X-ray AI", ["aidf_cxr"]), ("chest X-ray or CT AI", ["aidf_cxr", "lung_ct"])]:
        s = dep[dep["canonical_ai_name"].isin(m.loc[m["group"].isin(groups), "canonical_ai_name"])]
        s = s[s["org_name"].map(nation) == "England"]
        add(f"{lab}, English trusts", s["org_name"].nunique(), n_eng)
        add(f"{lab}, English responders", len(set(s["org_name"]) & r), int((resp & (org["location"] == "England")).sum()))
        by = s[(s["_dt"] < "2025-07-01")]
        add(f"{lab}, English trusts, dated by June 2025", by["org_name"].nunique(), n_eng)
        add(f"{lab}, English trusts, dated by June 2025 or undated",
            s[(s["_dt"] < "2025-07-01") | s["_dt"].isna()]["org_name"].nunique(), n_eng)

    u = pd.read_csv(paths.TABLES_OUT / "ai_system_inventory.csv")
    # Commercial products whose vendor was named, so that registers could be searched.
    com = u[(u["creator_type"] == "commercial") & u["register_status"].notna()]
    reg = com["register_status"] == "registered"
    add("commercial products registered", int(reg.sum()), len(com))
    live = com["n_deployments"] > 0
    setting = com["setting"].astype(str).str.lower()
    clin = setting.str.startswith("clinical")
    add("commercial products deployed, registered", int((reg & live).sum()), int(live.sum()))
    add("commercial products deployed clinically, registered", int((reg & live & clin).sum()), int((live & clin).sum()))
    add("commercial products deployed operationally, registered", int((reg & live & ~clin).sum()),
        int((live & ~clin).sum()))
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "robustness_other.csv", index=False)
    print("\n== bounds, external comparisons, registration")
    print(res.to_string(index=False))


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    pd.set_option("display.width", 250, "display.max_columns", 20, "display.max_colwidth", 70)
    index_robustness()
    date_robustness()
    other()
