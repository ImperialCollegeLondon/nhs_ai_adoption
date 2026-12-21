"""Every number quoted in the manuscript's Results (and the Discussion numbers that
restate them), computed from one output folder, so old and new runs can be
compared side by side.

    python 3_analysis/manuscript_numbers.py [--csv out.csv]

reads 2_tables/inputs/census.xlsx and 3_analysis/output. To compare two runs:

    python 3_analysis/manuscript_numbers.py <census.xlsx> <output_dir> <output_dir2> <census2.xlsx>

which prints old | new | changed. Definitions follow the scripts that
produced the published numbers (data_loading.load_org_buckets for organisation
buckets; status/setting/creator on census rows for instances).
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "paths.py").exists())))
import paths  # noqa: E402
from date_utils import parse_clean_date  # noqa: E402

DEPLOYED ={"deployed", "live", "operational"}


def pct(a, b):
    return f"{a} ({round(100 * a / b)}%, n={b})" if b else str(a)


def numbers(sc_path: str, out: str, write_outputs: bool = True) -> dict:
    out = Path(out)
    r: dict[str, object] = {}
    syn = pd.read_excel(sc_path)
    if "exclude" in syn:
        syn = syn[syn["exclude"].fillna("").astype(str).str.strip().isin(["", "0", "False", "false"])]
    syn["st"] = syn["canonical_status"].astype(str).str.strip().str.lower()
    syn["set"] = syn["setting"].astype(str).str.strip().str.lower()
    syn["ct"] = syn["creator_type"].astype(str).str.strip().str.lower()
    dep = syn[syn["st"].isin(DEPLOYED)]
    dev = syn[~syn["st"].isin(DEPLOYED)]

    def _table(name: str) -> Path:
        cand = out / name
        return cand if cand.exists() else paths.TABLES_OUT / name

    # --- organisations
    org = pd.read_csv(_table("organisation_data.csv"))
    b = lambda s: s.map(lambda x: str(x).strip().lower() in ("true", "1", "yes"))
    resp = b(org["response_received"])
    nd = pd.to_numeric(org["num_deployed_observed"], errors="coerce").fillna(0)
    nv = pd.to_numeric(org["num_dev_observed"], errors="coerce").fillna(0)
    has_ai, has_dev = b(org["has_ai"]), b(org["has_dev_ai"])
    with_info = org["has_ai"].notna()
    r["orgs surveyed"] = len(org)
    r["orgs responded"] = int(resp.sum())
    r["orgs with information (FOI or public)"] = int(with_info.sum())
    using = with_info & ((nd >= 1) | has_ai)
    devonly = with_info & ~using & ((nv >= 1) | has_dev)
    r["orgs with >=1 deployed AI"] = pct(int(using.sum()), int(with_info.sum()))
    r["orgs dev/pilot only"] = pct(int(devonly.sum()), int(with_info.sum()))
    r["orgs no AI"] = pct(int((with_info & ~using & ~devonly).sum()), int(with_info.sum()))
    r["orgs public data only (non-responders)"] = int((with_info & ~resp).sum())

    key = syn["org_name"].astype(str).str.strip()
    dorg = dep.assign(k=key[dep.index])
    clin_orgs = set(dorg.loc[dorg["set"].str.startswith("clinical"), "k"])
    op_only = set(dorg["k"]) - clin_orgs
    cop_only = {o for o in op_only
                if set(dorg.loc[dorg["k"] == o, "canonical_ai_name"]) == {"Microsoft Copilot"}}
    n_info = int(with_info.sum())
    r["orgs only operational deployed AI"] = pct(len(op_only), n_info)
    r["... of which only Copilot"] = pct(len(cop_only), len(op_only))
    r["orgs >=1 clinical deployed AI"] = pct(len(clin_orgs), n_info)

    # --- instances
    r["deployed instances"] = len(dep)
    r["in development / pilot instances"] = len(dev)
    r["all instances"] = len(syn)
    r["deployed clinical"] = pct(int(dep["set"].str.startswith("clinical").sum()), len(dep))
    r["deployed operational"] = pct(int(dep["set"].str.startswith("operational").sum()), len(dep))
    r["deployed commercial instances"] = int((dep["ct"] == "commercial").sum())
    r["deployed in-house instances"] = int((dep["ct"] == "in-house").sum())
    gst = dep[(dep["ct"] == "in-house")]["org_name"].value_counts()
    r["top in-house deployer"] = f"{gst.index[0]} ({gst.iloc[0]})" if len(gst) else ""
    dt = syn["clean_deployment_date"].map(parse_clean_date)
    r["instances with parseable date"] = pct(int(dt.notna().sum()), len(syn))
    ddt = dt[dep.index]
    r["deployed instances with date"] = pct(int(ddt.notna().sum()), len(dep))
    r["latest deployment date"] = str(ddt.max())[:7]

    # departments (deployed instances; one count per department token)
    ex = dep.assign(d=dep["canonical_department"].astype(str).str.split(",")).explode("d")
    ex["d"] = ex["d"].str.strip()
    ex = ex[~ex["d"].isin(["", "nan"])]
    vc = ex["d"].value_counts()
    for d in vc.index[:9]:
        r[f"dept deployed: {d}"] = pct(int(vc[d]), len(dep))
    rad_orgs = ex.loc[ex["d"] == "Radiology", "org_name"].nunique()
    r["orgs with deployed radiology AI"] = pct(int(rad_orgs), int(using.sum()))

    # --- products and vendors
    u = pd.read_csv(_table("ai_system_inventory.csv"))
    r["unique products"] = len(u)
    r["unique products deployed"] = int((u["n_deployments"] > 0).sum())
    r["unique products dev only"] = int((u["n_deployments"] == 0).sum())
    for k, v in u["creator_type"].value_counts().items():
        r[f"unique products {k}"] = pct(int(v), len(u))
    top = u.sort_values("n_deployments", ascending=False).head(6)
    r["top deployed products"] = "; ".join(f"{a} {int(n)}" for a, n in zip(top.canonical_ai_name, top.n_deployments))
    v = pd.read_csv(_table("unique_vendors.csv"))
    r["unique vendors"] = len(v)
    cvc = v["country"].value_counts()
    eu = {"Netherlands", "Germany", "France", "Belgium", "Denmark", "Sweden", "Austria", "Ireland",
          "Italy", "Spain", "Finland", "Hungary", "Portugal", "Poland", "Estonia", "Czech Republic",
          "Lithuania", "Bulgaria", "Switzerland", "Norway"}
    r["vendors UK"] = pct(int(cvc.get("United Kingdom", 0)), len(v))
    r["vendors US"] = pct(int(cvc.get("United States", 0)), len(v))
    r["vendors Europe (EU+CH+NO, excl. UK)"] = pct(int(v["country"].isin(eu).sum()), len(v))

    depu = u[u["n_deployments"] > 0]
    # NICE ESF group and OECD model type (nice_oecd_classifications.csv), by unique
    # product and by deployed instance.
    dcls = dep.merge(u[["canonical_ai_name", "nice_esf_group", "oecd_model_type"]],
                     on="canonical_ai_name", how="left")
    for col, lab in [("nice_esf_group", "NICE group"), ("oecd_model_type", "model type")]:
        for k, n in u[col].value_counts().items():
            r[f"products {lab}: {k}"] = pct(int(n), len(u))
        for k, n in dcls[col].value_counts().items():
            r[f"deployed instances {lab}: {k}"] = pct(int(n), len(dcls))
    ct = pd.crosstab(dcls["nice_esf_group"], dcls["oecd_model_type"])
    for g in ct.index:
        tot = int(ct.loc[g].sum())
        r[f"deployed {g}: by model type"] = "; ".join(
            f"{m} {pct(int(ct.loc[g, m]), tot)}" for m in ct.columns if ct.loc[g, m])
    if write_outputs:
        ct.to_csv(out / "nice_by_model_type_deployed.csv")

    # --- regulation (commercial products)
    com = u[u["creator_type"] == "commercial"]
    r["commercial products"] = pct(len(com), len(u))
    if "register_status" in u:
        rs = com["register_status"].value_counts()
        for k in ["registered", "vendor_only", "abroad_only", "not_found"]:
            r[f"commercial register: {k}"] = pct(int(rs.get(k, 0)), len(com))
        r["commercial without register lookup"] = int(com["register_status"].isna().sum())
        reg = com[com["register_status"] == "registered"]
        for k, n in reg["register_class"].value_counts().items():
            r[f"register class: {k}"] = pct(int(n), len(reg))
        dc = depu[(depu["creator_type"] == "commercial")]
        r["deployed commercial products registered"] = pct(int((dc["register_status"] == "registered").sum()), len(dc))
        dcc = dc[dc["setting"].astype(str).str.lower().str.startswith("clinical")]
        r["deployed clinical commercial products not registered"] = int((dcc["register_status"] != "registered").sum())

    # --- discussion numbers that restate instances
    chest = dep[dep["canonical_ai_name"].isin(
        ["Annalise CXR", "Qure.ai qXR", "Lunit INSIGHT CXR", "Aidence Veye", "Behold.ai red dot",
         "Optellum", "Infervision", "Siemens AI-Rad Companion Chest CT", "Oxipit ChestEye"])]
    r["chest/lung imaging deployments (named products)"] = f"{len(chest)} across {chest.org_name.nunique()} orgs"

    # --- governance, data management and patient involvement (responders)
    oa = pd.read_csv(out / "organisation_all_data.csv")
    oa = oa[oa["responded"] == 1]
    yes = lambda col, rows=oa: pct(int((rows[col] == 1).sum()), int(rows[col].notna().sum()))
    gs = oa["governance_score"]
    r["governance: policy questions unanswered"] = f"{int(gs.isna().sum())} of {len(oa)}"
    r["governance: no policies"] = pct(int((gs == 0).sum()), int(gs.notna().sum()))
    r["governance: all three policies"] = pct(int((gs == 3).sum()), int(gs.notna().sum()))
    r["governance: policy on AI use"] = yes("q11a_policy_ai_use")
    r["governance: policy on performance evaluation"] = yes("q11b_policy_performance_evaluation")
    r["governance: policy on bias monitoring"] = yes("q11c_policy_bias_monitoring")
    r["governance: named responsibility for AI"] = yes("q10_named_responsibility_for_ai")
    r["patient data used for training"] = yes("q4_patient_data_used_for_training")
    r["patient data collected for training"] = yes("q5_patient_data_collected_for_training")
    r["patient data shared with third parties"] = yes("q6_patient_data_shared_with_third_parties")
    # PPI before deployment only applies to organisations that have deployed AI.
    deployers = oa[pd.to_numeric(oa["num_ai_deployed"], errors="coerce").fillna(0) >= 1]
    r["PPI before deployment (organisations with deployed AI)"] = yes("q8_ppi_before_deployment", deployers)
    r["PPI ongoing (organisations with deployed AI)"] = yes("q9_ppi_ongoing", deployers)
    r["PPI ongoing (all responders)"] = yes("q9_ppi_ongoing")

    # --- adoption index
    idx_path = out / "ai_adoption_index.csv"
    if idx_path.exists():
        a = pd.read_csv(idx_path)
        r["index n"] = int(a["ai_adoption_index"].notna().sum())
        r["index range"] = f"{a.ai_adoption_index.min():.0f}-{a.ai_adoption_index.max():.0f}"
        r["index median"] = f"{a.ai_adoption_index.median():.0f}"
        dom = a[["domain_integration", "domain_development", "domain_governance"]].corr("spearman")
        vals = [dom.iloc[i, j] for i in range(3) for j in range(i + 1, 3)]
        r["domain rho range"] = f"{min(vals):.2f}-{max(vals):.2f}"
        r["index top 5"] = "; ".join(a.sort_values("ai_adoption_index", ascending=False).org_name.head(5))
        for nat, g in a.groupby("nation"):
            r[f"index mean, {nat}"] = f"{g.ai_adoption_index.mean():.1f} (n={len(g)})"
    m_path = out / "ai_index_models.csv"
    if m_path.exists():
        m = pd.read_csv(m_path)
        for row in m.itertuples():
            r[f"model {row.model} | {row.predictor}"] = (
                f"{row.beta:+.1f} ({row.lo:.1f} to {row.hi:.1f}), p={row.p:.3f}, n={int(row.n)}"
                + (f", R2={row.r2:.2f}" if pd.notna(row.r2) else ""))
    cv_path = out / "ai_index_cv.csv"
    if cv_path.exists():
        for row in pd.read_csv(cv_path).itertuples(index=False):
            r[f"cv {row[0]}"] = ", ".join(f"{x}" for x in row[1:])
    nt_path = out / "ai_index_nation_test.csv"
    if nt_path.exists():
        for row in pd.read_csv(nt_path).itertuples():
            r[f"nation joint test (UK TOE model): {row.test}"] = (
                f"F({row.df_num},{row.df_denom})={row.F:.2f}, p={row.p:.3f}, n={row.n}")

    # --- geographic
    sp = out / "ai_spread_summary.csv"
    if sp.exists():
        for row in pd.read_csv(sp).itertuples():
            r[f"spread {row.analysis} [{row.null}]"] = f"{row.value:.3g}, p={row.p:.3g}" + (
                f", exp={row.expected:.3g}" if pd.notna(row.expected) else "")
    return r


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    csv = sys.argv[sys.argv.index("--csv") + 1] if "--csv" in sys.argv else None
    if csv:
        args.remove(csv)
    if not args:  # default: the curated table and the generated outputs
        args = [str(paths.CENSUS), str(paths.OUTPUT)]
    comparing = len(args) == 4
    a = numbers(args[0], args[1], write_outputs=not comparing)
    if comparing:
        b = numbers(args[3], args[2], write_outputs=False)
        df = pd.DataFrame({"old": pd.Series(a, dtype=object), "new": pd.Series(b, dtype=object)})
        df["changed"] = df["old"].astype(str) != df["new"].astype(str)
    else:
        df = pd.DataFrame({"value": pd.Series(a, dtype=object)})
    pd.set_option("display.width", 250, "display.max_rows", 500, "display.max_colwidth", 110)
    print(df.to_string())
    if csv:
        df.to_csv(csv)


if __name__ == "__main__":
    main()
