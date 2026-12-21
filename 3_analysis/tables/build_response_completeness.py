"""Completeness of the FOI responses, question by question (Extended Data Table 1).

Only the questions the paper uses are counted (Supplementary Table 5 numbering):
items 1 and 2 (systems in development and deployed), 3 and 3a-3d for each
system (setting, department, deployment date, creator), 4-6 (data
management), 8-9 (patient and public involvement), 10 (responsibility) and
11a-c (governance policies). Items 3e-3l and 7 are not used in the paper.

Each row is counted twice:

- As reported: the replies as received, from the extractions in
  1_extraction/json/ (per-system details) and the raw answers in
  organisation_data.csv (organisation questions, before the no-AI rule fills
  any in).
- Harmonised: the data the analysis uses. Organisation questions come from
  release/organisations.csv, counted as 3_analysis/manuscript_numbers.py
  counts them, so they match the denominators in the Results. Per-system
  details come from the curated census (census.xlsx, excluded rows dropped),
  restricted to systems reported in FOI replies; the caption gives the systems
  found only in public sources, which make up the Results' totals.

Rules:
- Organisation questions apply to every responder, except item 8 (engagement
  before deployment), which applies to responders with deployed AI, as in the
  Results. An answer counts unless it is absent: "N/A", "no" and "information
  not held" count as answered.
- Items 1-2 count as answered when either count or a list of systems was
  given. Item 3 applies to responders that reported AI.
- Per-system details: a name, setting, department or creator counts when one
  was given; "unknown" and withheld names do not. A deployment date counts
  only when it contains a year (Methods: "N/A", "unknown" and "TBC" are
  missing). The extraction records an empty answer and "N/A" alike as blank.
- WITHHELD lists replies that withheld items 1-3 but answered the rest (the
  extraction cannot tell this from "N/A"); they count as reporting AI and as
  not answering items 1-3.
- Per organisation (response_completeness_by_org.csv, used by the website,
  and the caption's count of complete replies): as reported; for a responder
  that reported no AI only items 1-2 apply, so a reply that reports no AI and
  nothing else is complete.

Writes 3_analysis/tables/output/response_completeness.csv (the table),
response_completeness_notes.csv (every number in its caption and footnote)
and response_completeness_by_org.csv. Run after build_release.py.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "paths.py").exists())))
import paths  # noqa: E402
import data_loading as dl  # noqa: E402
from build_org_response_tables import org_name_from_stem  # noqa: E402

OUT = paths.PAPER_TABLES_OUT / "response_completeness"
OUT_ORG = paths.PAPER_TABLES_OUT / "response_completeness_by_org.csv"
OUT_NOTES = paths.PAPER_TABLES_OUT / "response_completeness_notes.csv"   # numbers in the caption
ORG_DATA = paths.TABLES_OUT / "organisation_data.csv"
ORGS = paths.ANALYSIS / "release" / "organisations.csv"   # written by build_release.py
SURVEYED = paths.INPUTS / "surveyed_organisations.csv"
FOI_SOURCES = {"FOI", "Both"}

# (group, item, label, raw column of organisation_data.csv, column of organisations.csv)
ORG_ITEMS = [
    ("Data management", "4", "Local patient data used for training",
     "patient_data_used_for_training_raw", "q4_patient_data_used_for_training"),
    ("Data management", "5", "Patient data collected for training",
     "patient_data_collected_for_training_raw", "q5_patient_data_collected_for_training"),
    ("Data management", "6", "Patient data shared with third parties",
     "patient_data_shared_with_third_parties_raw", "q6_patient_data_shared_with_third_parties"),
    ("Patient and public involvement", "8", "Engagement before deployment (responders with deployed AI)",
     "public_engagement_before_deployment_raw", "q8_ppi_before_deployment"),
    ("Patient and public involvement", "9", "Ongoing engagement",
     "public_engagement_ongoing_raw", "q9_ppi_ongoing"),
    ("Governance", "10", "Named responsibility for AI",
     "ai_system_responsibility_raw", "q10_named_responsibility_for_ai"),
    ("Governance", "11a", "Policy on AI use", "ai_policy_use_raw", "q11a_policy_ai_use"),
    ("Governance", "11b", "Policy on performance evaluation", "ai_policy_evaluation_raw",
     "q11b_policy_performance_evaluation"),
    ("Governance", "11c", "Policy on bias monitoring", "ai_policy_bias_monitoring_raw",
     "q11c_policy_bias_monitoring"),
]
BEFORE_DEPLOYMENT = "8"


def _known(col: str):
    return lambda c: c[col].notna() & ~c[col].astype(str).str.strip().str.lower().isin(["unknown", "nan", ""])


# (item, label, extraction field, census test of a given value)
SYSTEM_ITEMS = [
    ("1--2", "Name", "model_name",
     lambda c: ~c["canonical_ai_name"].astype(str).str.contains("withheld", case=False)),
    ("3a", "Setting (clinical, operational or other)", "usage_type", _known("setting")),
    ("3b", "Department", "departments", _known("canonical_department")),
    ("3d", "Creator", "creator_organization", _known("creator_type")),
    ("3c", "Deployment date (deployed systems)", "deployment_date", lambda c: c["_dt"].notna()),
]
DATE = "deployment_date"
YEAR = re.compile(r"(19|20)\d\d|\b[a-z]{3}-\d\d\b", re.I)   # "2024", "Sep-24"

# Replies that withheld items 1-3 but answered the rest
WITHHELD = {
    "North Tees and Hartlepool NHS Foundation Trust": "items 1-3 withheld under section 31(3) of the FOI Act",
}


def given(v) -> bool:
    return v is not None and str(v).strip() != ""


def given_detail(field: str, v) -> bool:
    if not given(v):
        return False
    text = str(v).strip()
    if field == DATE:
        return bool(YEAR.search(text))
    return text.lower() not in {"unknown", "not known", "n/a", "na", "-"}


def is_deployed(status) -> bool:
    s = str(status or "").strip().lower()
    return s.startswith("deployed") or s in {"live", "in use"}


def load_replies(responders: set[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    org_rows, sys_rows = [], []
    for f in sorted(paths.JSON.glob("*.json")):
        name = org_name_from_stem(f.stem)
        if name not in responders:
            continue
        d = json.loads(f.read_text(encoding="utf-8"))
        systems = d.get("q1_3_ai_system_info") or []
        n_dev, n_dep = d.get("q1_1_how_many_ai_systems_in_development"), d.get("q1_2_how_many_ai_systems_deployed")
        withheld = name in WITHHELD
        org_rows.append({
            "org_name": name,
            "item12": not withheld and (n_dev is not None or n_dep is not None or bool(systems)
                                        or given(d.get("q1_1_how_many_ai_systems_in_development_extra"))
                                        or given(d.get("q1_2_how_many_ai_systems_deployed_extra"))),
            "reports_ai": withheld or bool(systems) or (n_dev or 0) > 0 or (n_dep or 0) > 0,
            "item3": bool(systems),
        })
        for s in systems:
            sys_rows.append({"org_name": name, "deployed": is_deployed(s.get("status")),
                             **{f: given_detail(f, s.get(f)) for _, _, f, _ in SYSTEM_ITEMS}})
    org = pd.DataFrame(org_rows)
    if set(WITHHELD) - set(org["org_name"]):
        raise ValueError(f"WITHHELD names no responder: {sorted(set(WITHHELD) - set(org['org_name']))}")
    if responders - set(org["org_name"]):
        raise ValueError(f"responders without an extraction: {sorted(responders - set(org['org_name']))}")
    return org, pd.DataFrame(sys_rows)


def build() -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    # keep_default_na=False: a raw answer of "N/A" is an answer, not a missing value
    od = pd.read_csv(ORG_DATA, keep_default_na=False).set_index("org_name")
    responders = set(od.index[od["response_received"].astype(str).str.lower() == "true"])
    fs = pd.read_csv(ORGS).set_index("org_name")
    if set(fs.index[fs["responded"] == 1]) != responders:
        raise ValueError("responders differ between organisation_data.csv and organisations.csv")
    org, replies = load_replies(responders)
    org["deployed_ai"] = pd.to_numeric(org["org_name"].map(fs["num_ai_deployed"]), errors="coerce").fillna(0) >= 1
    for _, item, _, raw, used in ORG_ITEMS:
        v = org["org_name"].map(od[raw])
        org[f"raw_{item}"] = v.notna() & (v.astype(str).str.strip() != "")
        org[f"used_{item}"] = org["org_name"].map(fs[used]).notna()

    census = dl.load_synthesis()
    foi = census[census["source"].isin(FOI_SOURCES)]
    public = census[~census["source"].isin(FOI_SOURCES)]

    ai = org[org["reports_ai"]]
    rows = [("Systems", "1--2", "Number in development and deployed", org["item12"].sum(), len(org), None, None),
            ("Systems", "3", "Systems listed one by one (responders reporting AI)", ai["item3"].sum(), len(ai),
             None, None)]
    rep = replies[replies["org_name"].isin(ai["org_name"])]
    for item, label, field, census_given in SYSTEM_ITEMS:
        r_sub = rep[rep["deployed"]] if field == DATE else rep
        c_sub = foi[dl.deployed_mask(foi)] if field == DATE else foi
        rows.append(("AI systems reported in FOI replies", item, label, r_sub[field].sum(), len(r_sub),
                     int(census_given(c_sub).sum()), len(c_sub)))
    for group, item, label, _, _ in ORG_ITEMS:
        base = org[org["deployed_ai"]] if item == BEFORE_DEPLOYMENT else org
        rows.append((group, item, label, base[f"raw_{item}"].sum(), len(base),
                     base[f"used_{item}"].sum(), len(base)))
    # Harmonised answers not in the reply: filled by the no-deployed-AI rule
    gains = {}
    for _, item, *_ in ORG_ITEMS:
        base = org[org["deployed_ai"]] if item == BEFORE_DEPLOYMENT else org
        gains[item] = int((base[f"used_{item}"] & ~base[f"raw_{item}"]).sum())
    t = pd.DataFrame(rows, columns=["group", "item", "question", "reported", "reported_of",
                                    "harmonised", "harmonised_of"])

    # Per organisation, as reported
    q = ["item12", "item3"] + [f"raw_{i}" for _, i, *_ in ORG_ITEMS]

    def applies(r) -> list[str]:
        if not r["reports_ai"]:
            return ["item12"]
        return [c for c in q if c != f"raw_{BEFORE_DEPLOYMENT}" or r["deployed_ai"]]
    org["questions_applicable"] = org.apply(lambda r: len(applies(r)), axis=1)
    org["questions_answered"] = org.apply(lambda r: int(r[applies(r)].sum()), axis=1)
    cells = rep.copy()
    cells["details_asked"] = (len(SYSTEM_ITEMS) - 1) + cells["deployed"].astype(int)
    cells["details_given"] = cells[[f for _, _, f, _ in SYSTEM_ITEMS if f != DATE]].sum(axis=1) + (
        cells["deployed"] & cells[DATE]).astype(int)
    per = cells.groupby("org_name").agg(systems_described=("org_name", "size"),
                                         system_details_asked=("details_asked", "sum"),
                                         system_details_given=("details_given", "sum"))
    by_org = org[["org_name", "reports_ai", "questions_applicable", "questions_answered"]].join(per, on="org_name")
    cols = ["systems_described", "system_details_asked", "system_details_given"]
    by_org[cols] = by_org[cols].fillna(0).astype(int)
    by_org["withheld"] = by_org["org_name"].map(WITHHELD)

    sv = pd.read_csv(SURVEYED).set_index("org_name")
    refused = sv.loc[~sv.index.isin(responders), "refusal_reason"].value_counts()
    if len(sv) - len(responders) != refused.sum():
        raise ValueError("non-responders without a refusal reason")
    complete = by_org["questions_answered"] == by_org["questions_applicable"]
    all_foi = pd.read_excel(paths.CENSUS)
    all_foi = all_foi[all_foi["source"].isin(FOI_SOURCES)]
    excluded = all_foi[all_foi["exclude"].notna()]
    # systems per organisation, replies vs census before exclusion: more = added, fewer = merged
    diff = all_foi.groupby("org_name").size().sub(rep.groupby("org_name").size(), fill_value=0)
    s = {
        "surveyed": len(sv), "responders": len(org), "reporting AI": len(ai),
        "reporting no AI": int((~org["reports_ai"]).sum()),
        "AI responders answering every question": int((complete & by_org["reports_ai"]).sum()),
        "refused: cost": int(refused.get("S12 (Cost Limit)", 0)),
        "refused: cybersecurity": int(refused.get("Cybersecurity", 0)),
        "no reply": int(refused.get("No response", 0)),
        "systems reported": len(rep), "reported as deployed": int(rep["deployed"].sum()),
        "added": int(diff[diff > 0].sum()), "merged": int(-diff[diff < 0].sum()),
        "excluded in harmonisation": len(excluded),
        "excluded: research only": int((excluded["exclude"] == "research only").sum()),
        "excluded: no clear AI": int((excluded["exclude"] == "no clear AI component").sum()),
        "harmonised FOI systems": len(foi), "harmonised FOI deployed": int(dl.deployed_mask(foi).sum()),
        "public-source systems": len(public), "public-source deployed": int(dl.deployed_mask(public).sum()),
        "public-source deployed dated": int(public.loc[dl.deployed_mask(public), "_dt"].notna().sum()),
        "all systems": len(census), "all deployed": int(dl.deployed_mask(census).sum()),
        "all deployed dated": int(census.loc[dl.deployed_mask(census), "_dt"].notna().sum()),
    }
    s["gains"] = gains
    return t, by_org, s


def notes(s: dict) -> pd.DataFrame:
    """The numbers quoted in the table's caption and footnote, one per row."""
    if s["public-source deployed dated"] != s["public-source deployed"]:
        raise ValueError("the caption says every public-source deployed system is dated; it is not")
    rows = [(k, v) for k, v in s.items() if k != "gains"]
    rows += [(f"item {item}: answers added by the no-AI rule", n) for item, n in s["gains"].items()]
    return pd.DataFrame(rows, columns=["quantity", "value"])


def main() -> None:
    t, by_org, s = build()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    t.to_csv(OUT.with_suffix(".csv"), index=False)
    by_org.to_csv(OUT_ORG, index=False)
    notes(s).to_csv(OUT_NOTES, index=False)
    print(t.to_string(index=False))
    for k, v in s.items():
        print(f"{k}: {v}")
    print(f"wrote {OUT.with_suffix('.csv').relative_to(paths.ROOT)}, {OUT_ORG.name} and {OUT_NOTES.name}")


if __name__ == "__main__":
    main()
