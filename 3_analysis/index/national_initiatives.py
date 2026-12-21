"""Deployments linked to national AI funding and procurement initiatives.

The product-to-initiative mapping is curated by hand in
4_external/compiled/national_initiatives.csv, one row per (initiative, product), with
the programme page each assignment rests on. Documented in
2_tables/guides/national_initiatives.md. This script only counts.

1. National-initiative share of deployments (Discussion). Deployed instances of
   the products in four groups, each instance counted once:
     stroke   Brainomix e-Stroke, RapidAI (England national rollout; Wales)
     aidf_cxr Annalise CXR, Qure.ai qXR, Lunit INSIGHT CXR (AI Diagnostic Fund)
     copilot  Microsoft Copilot (DHSC trial, NHS England rollout)
     award    AI in Health and Care Award products found in the census,
              Phases 3 and 4 (Brainomix already counted under stroke)
   Sensitivities: Phase 4 award products only; adding the two withheld stroke
   tools; clinical deployments only (no Copilot).
2. Chest and lung imaging (Discussion): deployed chest X-ray AI (aidf_cxr) plus
   lung CT nodule AI (lung_ct), instances and organisations.
3. AI Award Phase 4: awards made, and how many are deployed in the census.
4. Stroke rollout, England: English FOI responders with a routinely admitting
   stroke team in SSNAP (Jan-Mar 2026 portfolio), and how many report stroke
   imaging AI (named products plus two withheld stroke tools). Same responder
   set and SSNAP matching as ai_spread_analysis.stroke_networks.
5. Wales: health boards with a routinely admitting stroke team in SSNAP, how
   many responded, and how many of those report Brainomix e-Stroke.

Writes 3_analysis/output/national_initiatives_summary.csv,
national_initiative_deployments.csv and stroke_units_ssnap.csv.

    python 3_analysis/index/national_initiatives.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "paths.py").exists())))
import paths  # noqa: E402
ROOT = paths.ROOT
import ai_spread_analysis as spread  # noqa: E402
import build_service_profile as bsp  # noqa: E402
import data_loading as dl  # noqa: E402

OUT = paths.OUTPUT
MAP = paths.EXTERNAL / "compiled" / "national_initiatives.csv"
SSNAP = paths.EXTERNAL / "ssnap" / "SSNAP_clinical_FullResultsPortfolio_JanMar2026.xlsx"
COMBINED = ["stroke", "aidf_cxr", "copilot", "award", "award_phase3"]


def products(m: pd.DataFrame, groups) -> set[str]:
    return set(m.loc[m["group"].isin(groups), "canonical_ai_name"].dropna())


def tally(dep: pd.DataFrame, names: set[str], label: str, rows: list, total: int | None = None) -> pd.DataFrame:
    s = dep[dep["canonical_ai_name"].isin(names)]
    total = total or len(dep)
    rows.append({"metric": label, "deployments": len(s), "of": total,
                 "pct": round(100 * len(s) / total, 1), "organisations": s["org_name"].nunique(),
                 "products": s["canonical_ai_name"].nunique()})
    return s


def ssnap_teams() -> pd.DataFrame:
    t = pd.read_excel(SSNAP, "Scoring Summary", header=None, nrows=4).T.iloc[2:]
    t.columns = ["team_type", "isdn", "trust", "team"]
    return t.dropna(subset=["team"])


def main() -> None:
    m = pd.read_csv(MAP, dtype=str)
    syn = dl.load_synthesis()
    dep = syn[dl.deployed_mask(syn)].copy()
    missing = products(m, m["group"].unique()) - set(syn["canonical_ai_name"])
    if missing:
        raise ValueError(f"mapped products not in census: {sorted(missing)}")

    rows: list[dict] = []
    # 1. combined national-initiative share
    seen: set[str] = set()
    for g in ["stroke", "aidf_cxr", "copilot", "award"]:
        names = products(m, [g, "award_phase3"] if g == "award" else [g]) - seen
        tally(dep, names, f"group: {g}" + (" (excluding products counted above)" if g == "award" else ""), rows)
        seen |= names
    allp = products(m, COMBINED)
    s = tally(dep, allp, "national initiatives combined", rows)
    tally(dep, allp - products(m, ["award_phase3"]), "sensitivity: award Phase 4 only", rows)
    tally(dep, allp | products(m, ["stroke_withheld"]), "sensitivity: plus withheld stroke tools", rows)
    clin = dep[dep["setting"] == "clinical"]
    tally(clin, allp, "sensitivity: clinical deployments only", rows)
    grp = m[m["group"].isin(COMBINED)].drop_duplicates("canonical_ai_name").set_index("canonical_ai_name")["group"]
    det = s[["org_name", "canonical_ai_name", "canonical_department", "setting", "source"]].copy()
    det["group"] = det["canonical_ai_name"].map(grp)
    det.sort_values(["group", "canonical_ai_name", "org_name"]).to_csv(
        OUT / "national_initiative_deployments.csv", index=False)

    # 2. chest and lung imaging
    tally(dep, products(m, ["aidf_cxr"]), "chest X-ray AI (AIDF products)", rows)
    tally(dep, products(m, ["aidf_cxr", "lung_ct"]), "chest and lung imaging (chest X-ray + lung CT)", rows)

    # 3. AI Award Phase 4
    p4 = m[(m["initiative"] == "AI in Health and Care Award") & (m["phase"] == "4")]
    p4_dep = p4["canonical_ai_name"].dropna()
    p4_dep = p4_dep[p4_dep.isin(dep["canonical_ai_name"])]
    rows.append({"metric": "AI Award Phase 4 awards", "deployments": None, "of": len(p4),
                 "products": len(p4_dep), "pct": None, "organisations": None})
    rows.append({"metric": "AI Award Phase 4 awards out of scope (primary care)", "deployments": None,
                 "of": len(p4), "products": int((p4["group"] == "award_out_of_scope").sum()),
                 "pct": None, "organisations": None})
    tally(dep, set(p4_dep), "AI Award Phase 4 products found deployed", rows)

    # 4. England: SSNAP routinely admitting stroke teams among responders
    d = spread.responders()
    a = spread.adoptions(d)
    eng = d[["org_name"]].merge(spread.ssnap_isdn(d["org_name"]), on="org_name")
    users = a[a["canonical_ai_name"].isin(spread.STROKE_AI)].groupby("org_name")["canonical_ai_name"].agg(
        lambda x: "; ".join(sorted(set(x))))
    eng["stroke_ai"] = eng["org_name"].map(users).fillna("")
    eng["nation"] = "England"
    n_ai = int((eng["stroke_ai"] != "").sum())
    rows.append({"metric": "England: responders with a routinely admitting stroke team, with stroke AI",
                 "deployments": n_ai, "of": len(eng), "pct": round(100 * n_ai / len(eng), 1),
                 "organisations": n_ai, "products": None})

    # 5. Wales: boards with a routinely admitting stroke team
    t = ssnap_teams()
    t = t[(t["team_type"] == "Routinely admitting team") & (t["isdn"] == "Wales")]
    boards = pd.DataFrame({"trust": sorted(t["trust"].unique())})
    frame = pd.read_csv(OUT / "organisation_all_data.csv")["org_name"]  # all 161 organisations
    boards["org_name"] = bsp.match_names(boards["trust"], frame)
    if boards["org_name"].isna().any():
        raise ValueError(f"unmatched Welsh boards: {boards.loc[boards['org_name'].isna(), 'trust'].tolist()}")
    boards["responded"] = boards["org_name"].isin(d["org_name"])
    bx = set(dep.loc[dep["canonical_ai_name"] == "Brainomix e-Stroke", "org_name"])
    boards["stroke_ai"] = boards["org_name"].map(lambda o: "Brainomix e-Stroke" if o in bx else "")
    boards["nation"] = "Wales"
    r = boards[boards["responded"]]
    n_bx = int((r["stroke_ai"] != "").sum())
    rows.append({"metric": "Wales: responding boards with a routinely admitting stroke team, with e-Stroke",
                 "deployments": n_bx, "of": len(r), "pct": round(100 * n_bx / len(r), 1),
                 "organisations": n_bx, "products": None})
    rows.append({"metric": "Wales: boards with a routinely admitting stroke team (all)", "deployments": None,
                 "of": len(boards), "pct": None, "organisations": int(boards["responded"].sum()),
                 "products": None})

    units = pd.concat([eng[["nation", "org_name", "isdn", "stroke_ai"]].assign(responded=True),
                       boards[["nation", "org_name", "responded", "stroke_ai"]].assign(isdn="Wales")])
    units.sort_values(["nation", "isdn", "org_name"]).to_csv(OUT / "stroke_units_ssnap.csv", index=False)

    out = pd.DataFrame(rows)
    out.to_csv(OUT / "national_initiatives_summary.csv", index=False)
    pd.set_option("display.width", 200)
    print(out.to_string(index=False))
    print("\nWelsh boards:")
    print(boards[["trust", "responded", "stroke_ai"]].to_string(index=False))


if __name__ == "__main__":
    main()
