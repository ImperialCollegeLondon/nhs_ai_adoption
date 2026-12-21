"""Interactive companion website: map, AI systems, vendors and charts, as one HTML file.

Tabs
  Map         health system areas (same areas, organisation-to-area assignment and
              responder rule as fig_map_by_area.py), coloured by a chosen metric and
              summary (mean per responding organisation, or for AI system counts the
              total). A side panel ranks the areas; clicking an area shows its
              organisations in the panel: each one's AI systems, its index breakdown,
              or, for organisations that did not respond, the reason.
  AI systems  searchable, filterable inventory of unique AI systems; each opens a
              panel with its classification, registration and the organisations using it,
              and can be shown on the map.
  Vendors     searchable list of vendors with their products and organisations.
  Charts      interactive versions of the manuscript figures (adoption over time,
              departments, NICE group by model type, cumulative deployments by NICE
              group, most deployed systems, vendor country), filterable by nation and
              setting, each downloadable as SVG or PNG.

All aggregation happens in the browser from the organisation and instance rows
embedded in the page. The page markup lives in template.html, next to this script.

Writes docs/index.html (published by GitHub Pages), a single self-contained
file: D3 is built into the page from vendor/d3-7.9.0.min.js, with its licence.

    python 3_analysis/website/build_website.py
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "paths.py").exists())))
import paths  # noqa: E402
import fig_map_by_area as m  # noqa: E402  (3_analysis/figures, on sys.path via paths)
import data_loading as dl  # noqa: E402  (path set by fig_map_by_area)

OUT = paths.ROOT / "docs" / "index.html"
TEMPLATE = Path(__file__).with_name("template.html")
D3_JS = Path(__file__).with_name("vendor") / "d3-7.9.0.min.js"
D3_LICENSE = Path(__file__).with_name("vendor") / "d3-LICENSE.txt"
SIMPLIFY_M = 250  # metres, in British National Grid
MIN_PART_M2 = 200_000  # drop islets and slivers under 0.2 km2
# Date the census describes (manuscript: "As of January 2026"); requests were sent July-November 2025.
DATA_AS_OF = "January 2026"
REQUESTS_SENT = ("Requests were first sent between July and November 2025, with later requests "
                 "to organisations that did not initially respond.")

METRICS = {  # column: (label, kind)  kind "count" allows sum and share-with-any
    "num_ai_deployed": ("AI systems deployed", "count"),
    "num_ai_in_development": ("AI systems in development", "count"),
    "num_ai_total": ("AI systems deployed or in development", "count"),
    "ai_adoption_index": ("Public-Source AI Adoption Index (PSAI)", "score"),
    "domain_integration": ("PSAI domain: AI integration", "score"),
    "domain_development": ("PSAI domain: development capability", "score"),
    "domain_governance": ("PSAI domain: governance and engagement", "score"),
}

# organisation_data.csv refusal_reason -> (status code, explanation shown on the page)
NON_RESPONSE = {
    "S12 (Cost Limit)": ("cost", "Refused: finding the information would exceed the statutory cost limit "
                                 "(section 12 of the Freedom of Information Act)."),
    "Cybersecurity": ("cyber", "Refused on cybersecurity grounds: the organisation judged that naming its "
                               "AI systems could help cyber attackers."),
    "No response": ("noreply", "No reply was received to the request or to follow-up reminders."),
}


def completeness_note(c) -> str | None:
    """Explanation of the answers missing from a response (build_response_completeness.py), or None."""
    if c is None:
        return None
    if isinstance(c["withheld"], str):
        return "Some answers missing: the number and details of its AI systems were withheld."
    parts = []
    if c["questions_answered"] < c["questions_applicable"]:
        parts.append(f"{c['questions_applicable'] - c['questions_answered']} of {c['questions_applicable']} "
                     "questions unanswered")
    if c["system_details_given"] < c["system_details_asked"]:
        parts.append(f"{c['system_details_asked'] - c['system_details_given']} of {c['system_details_asked']} "
                     "system details missing (name, setting, department, creator, deployment date)")
    return ("Some answers missing: " + "; ".join(parts) + ".") if parts else None

def geometry(poly) -> dict:
    import shapely
    from shapely.geometry import MultiPolygon, mapping
    from shapely.geometry.polygon import orient

    def parts(geom):
        return [p for p in getattr(geom, "geoms", [geom]) if p.geom_type == "Polygon"]

    g = poly.to_crs(27700)
    g["geometry"] = g.geometry.simplify(SIMPLIFY_M, preserve_topology=True).map(  # drop islets and slivers
        lambda x: MultiPolygon([p for p in parts(x) if p.area >= MIN_PART_M2]))
    g = g.to_crs(4326)

    def clean(geom):
        # snap to the 4-dp grid written to the page, repair, and wind exterior rings clockwise
        # (d3-geo reads a counter-clockwise exterior as the whole sphere minus the shape)
        geom = shapely.make_valid(shapely.set_precision(geom, 1e-4))
        flat = []
        for p in getattr(geom, "geoms", [geom]):
            flat += parts(p) if p.geom_type in ("Polygon", "MultiPolygon") else []
        return MultiPolygon([orient(p, sign=-1.0) for p in flat if p.area > 0])

    feats = []
    for _, r in g.iterrows():
        feats.append({"type": "Feature", "properties": {"area": r["area"], "nation": r["nation"]},
                      "geometry": mapping(clean(r.geometry))})
    feats = json.loads(json.dumps(feats))  # tuples to lists
    return {"type": "FeatureCollection", "features": feats}


def short(area: str) -> str:
    s = area[4:] if area.startswith("NHS ") else area
    return s.replace(" Integrated Care Board", "").replace(" University Health Board", "") \
            .replace(" Teaching Health Board", "").replace(" Health and Social Care Trust", " HSC Trust")


def display_name(key: str, foi_names: pd.Series) -> str:
    """Readable product name. Placeholder keys (e.g. GSTT_DidNotAttend) take the FOI's own name."""
    if "_withheld_" in key:
        return "Name withheld"
    if "_" not in key:
        return key
    named = foi_names.dropna()
    if len(named):
        return str(named.mode().iloc[0])
    tail = key.split("_", 1)[1]
    tail = re.sub(r"(?<=[a-z])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])", " ", tail)
    return tail[0].upper() + tail[1:]


def none(v):
    return None if pd.isna(v) else v


def vendor_or_none(v):
    """Vendor name, or None when missing or recorded as 'unknown'."""
    v = none(v)
    return None if v is None or str(v).strip().lower() in ("", "unknown") else v


def main() -> None:
    poly = m.areas()
    d = m.organisations(poly)
    d["num_ai_total"] = d["num_ai_deployed"] + d["num_ai_in_development"]
    d = d.sort_values("org_name").reset_index(drop=True)

    # --- organisations: map metrics, FOI outcome, whether any data is held
    od = pd.read_csv(paths.TABLES_OUT / "organisation_data.csv")
    od["_n"] = od["org_name"].map(dl.normalize_org_name)
    od = od.set_index("_n")
    syn = dl.load_synthesis().copy()
    syn["_n"] = syn["_org_norm"].replace(dl.SYN_ORG_ALIASES)
    org_ix = {n: i for i, n in enumerate(d["_org_norm"])}
    missing = set(syn["_n"]) - set(org_ix)
    if missing:
        raise ValueError(f"census organisations not on the map: {sorted(missing)}")
    with_rows = set(syn["_n"])

    comp = pd.read_csv(paths.PAPER_TABLES_OUT / "response_completeness_by_org.csv")
    comp = {r["org_name"]: r for _, r in comp.iterrows()}
    orgs = []
    for _, r in d.iterrows():
        o = od.loc[r["_org_norm"]]
        received = bool(o["response_received"])
        if received:
            st, note = "full", completeness_note(comp.get(r["org_name"]))
        else:
            st, note = NON_RESPONSE[o["refusal_reason"]]
        row = {"o": r["org_name"], "a": r["area"], "nat": r["nation"], "r": bool(r["responder"]),
               "st": st, "note": note, "pub": (not received) and r["_org_norm"] in with_rows}
        for c in METRICS:
            v = r[c]
            row[c] = None if (not r["responder"] or pd.isna(v)) else round(float(v), 2)
        orgs.append(row)

    # --- products (unique AI systems) and vendors
    inv = pd.read_csv(paths.TABLES_OUT / "ai_system_inventory.csv")
    ven = pd.read_csv(paths.TABLES_OUT / "unique_vendors.csv")
    syn["_dt"] = pd.to_datetime(syn["_dt"])
    dep = syn[dl.deployed_mask(syn)]
    median_date = dep.groupby("canonical_ai_name")["_dt"].median()
    prods, prod_ix = [], {}
    for _, r in inv.sort_values("canonical_ai_name").iterrows():
        k = r["canonical_ai_name"]
        rows = syn[syn["canonical_ai_name"] == k]
        withheld = "_withheld_" in k
        md = median_date.get(k)
        prod_ix[k] = len(prods)
        prods.append({
            "n": display_name(k, rows["foi_ai_name"]), "w": withheld,
            "v": None if withheld else vendor_or_none(r["canonical_vendor"]),
            "c": none(r["creator_type"]), "g": none(r["nice_esf_group"]), "t": none(r["oecd_model_type"]),
            "reg": none(r["register_status"]), "cls": none(r["register_class"]),
            "md": None if md is None or pd.isna(md) else md.strftime("%Y-%m")})
    vendors = [{"v": r["canonical_vendor"], "co": none(r["country"])} for _, r in ven.iterrows()]

    # --- instances: one AI system at one organisation. Deployments dated only by year are
    # stored as 1 July; they are flagged so the charts spread them across the year, as the
    # manuscript figures do (fig_adoption_over_time.spread_year_only).
    setting = {"clinical": "c", "operational": "o"}
    year_only = syn["clean_deployment_date"].astype(str).str.fullmatch(r"(19|20)\d\d(\.0)?") & syn["_dt"].notna()
    inst = []
    for _, r in syn.sort_values(["_n", "canonical_ai_name"]).iterrows():
        depts = sorted({t.strip() for t in str(r["canonical_department"]).split(",")
                        if t.strip() not in ("", "nan", "None")})
        inst.append([org_ix[r["_n"]], prod_ix[r["canonical_ai_name"]],
                     0 if r["canonical_status"] == "deployed" else 1,
                     None if pd.isna(r["_dt"]) or r["canonical_status"] != "deployed" else r["_dt"].strftime("%Y-%m"),
                     depts, setting.get(r["setting"], "u"),
                     1 if r["source"] == "Public source" else 0,
                     1 if year_only[r.name] else 0])
    overall_median = dep["_dt"].median().strftime("%Y-%m")

    # --- index breakdown per responder
    ix = pd.read_csv(paths.OUTPUT / "ai_adoption_index.csv")

    def num(v, nd=1):
        return None if pd.isna(v) else round(float(v), nd)

    idx = {}
    for _, r in ix.iterrows():
        idx[r["org_name"]] = {
            "index": num(r["ai_adoption_index"]), "rank": int(r["rank"]),
            "rank_best": int(r["rank_best"]), "rank_worst": int(r["rank_worst"]),
            "integration": num(r["domain_integration"]), "development": num(r["domain_development"]),
            "governance": num(r["domain_governance"]),
            "imputed": None if pd.isna(r["imputed_domains"]) else str(r["imputed_domains"]),
            "deployed": num(r["num_ai_deployed"], 0), "svc_ai": num(r["n_services_with_ai"], 0),
            "svc_all": num(r["n_services_effective"], 0), "coverage": num(r["service_coverage"], 3),
            "dev": num(r["num_ai_in_development"], 0), "inhouse": num(r["any_inhouse"], 0),
            "train": num(r["patient_data_for_training"], 0), "policies": num(r["governance_score"], 0),
            "named": num(r["q10_named_responsibility_for_ai"], 0),
            "ppi_before": num(r["q8_ppi_before_deployment"], 0), "ppi_ongoing": num(r["q9_ppi_ongoing"], 0)}

    data = {
        "asof": DATA_AS_OF, "sent": REQUESTS_SENT, "idx": idx, "n_index": len(ix),
        "geo": geometry(poly), "orgs": orgs, "prods": prods, "vendors": vendors, "inst": inst,
        "median": overall_median,
        "dmin": dl.PLOT_DATE_MIN.strftime("%Y-%m"), "dmax": dl.PLOT_DATE_MAX.strftime("%Y-%m"),
        "metrics": [{"key": k, "label": v[0], "kind": v[1]} for k, v in METRICS.items()],
        "short": {a: short(a) for a in poly["area"]},
    }
    blob = json.dumps(data, separators=(",", ":")).replace("</", "<\\/")
    html = TEMPLATE.read_text(encoding="utf-8").replace("__DATA__", blob)
    licence = D3_LICENSE.read_text(encoding="utf-8").strip().replace("*/", "* /")
    html = html.replace("__D3_LICENSE__", licence).replace("__D3__", D3_JS.read_text(encoding="utf-8").strip())
    OUT.write_text(html, encoding="utf-8")
    print(f"wrote {OUT} ({OUT.stat().st_size / 1e6:.2f} MB), {len(orgs)} organisations, "
          f"{len(prods)} AI systems, {len(inst)} instances, {len(data['geo']['features'])} areas")


if __name__ == "__main__":
    main()
