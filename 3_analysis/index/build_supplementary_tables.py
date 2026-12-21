"""Supplementary Data 1: the Public-Source AI Adoption Index (PSAI) of every organisation.

3_analysis/output/supplementary_data_adoption_index.xlsx is the reader-facing
workbook: one row per responding organisation with its index, domain scores and
ranks and the FOI answers behind each domain, rows with an imputed domain
shaded; the organisations without an index and why; and notes defining every
column.

Inputs: ai_adoption_index.csv (build_adoption_index.py) and organisation_data.csv
(FOI outcome).

    python 3_analysis/index/build_supplementary_tables.py
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

import sys  # noqa: E402
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "paths.py").exists())))
import paths  # noqa: E402
ROOT = paths.ROOT
OUT = paths.OUTPUT
SUPP_XLSX = OUT / "supplementary_data_adoption_index.xlsx"

DOMAINS = [("integration", "AI integration"), ("development", "Development capability"),
           ("governance", "Governance and engagement")]



# --- Supplementary Data workbook ---------------------------------------------

NOT_ANSWERED = "Not answered"
NO_INDEX_REASON = {  # organisation_data.csv refusal_reason -> reason shown
    "S12 (Cost Limit)": "Refused: cost limit (FOI Act section 12)",
    "Cybersecurity": "Refused: cybersecurity",
    "No response": "No reply",
}
# (header, group, width, kind); kind: text, int, score, yesno, frac
SUPP_COLS = [
    ("Rank", "", 6, "int"),
    ("Organisation", "", 46, "text"),
    ("Nation", "", 13, "text"),
    ("Organisation type", "", 13, "text"),
    ("PSAI (0-100)", "PSAI", 11, "score"),
    ("Rank range across index variants", "PSAI", 11, "range"),
    ("Score", "AI integration", 8, "score"),
    ("Rank", "AI integration", 6, "int"),
    ("Score", "Development capability", 8, "score"),
    ("Rank", "Development capability", 6, "int"),
    ("Score", "Governance and engagement", 8, "score"),
    ("Rank", "Governance and engagement", 6, "int"),
    ("Deployed AI systems", "Integration indicators", 10, "int"),
    ("Services with deployed AI / services", "Integration indicators", 12, "frac"),
    ("AI systems in development", "Development indicators", 11, "int"),
    ("Any system built in-house", "Development indicators", 10, "yesno"),
    ("Patient data used or collected to train AI", "Development indicators", 12, "yesno"),
    ("AI policies in place (of 3)", "Governance indicators", 10, "int"),
    ("Named person or team responsible for AI", "Governance indicators", 12, "yesno"),
    ("Patient and public engagement before deployment", "Governance indicators", 13, "yesno"),
    ("Ongoing patient and public engagement", "Governance indicators", 12, "yesno"),
    ("Imputed domain", "", 13, "text"),
]


def supplementary_rows() -> tuple[list[list], list[bool]]:
    a = pd.read_csv(OUT / "ai_adoption_index.csv")
    a = a[a["ai_adoption_index"].notna()].sort_values("rank")
    drank = {k: a[f"domain_{k}"].rank(ascending=False, method="min").astype(int) for k, _ in DOMAINS}

    def yn(v):
        return NOT_ANSWERED if pd.isna(v) else ("Yes" if v >= 1 else "No")

    def cnt(v):
        return NOT_ANSWERED if pd.isna(v) else int(v)

    rows, imputed = [], []
    for i, r in a.iterrows():
        imp = "" if pd.isna(r["imputed_domains"]) else str(r["imputed_domains"]).strip()
        imp = ", ".join(w.capitalize() for w in imp.split())
        rows.append([
            int(r["rank"]), r["org_name"], r["nation"], r["org_type"],
            round(r["ai_adoption_index"], 1), f"{int(r['rank_best'])} to {int(r['rank_worst'])}",
            round(r["domain_integration"], 1), int(drank["integration"][i]),
            round(r["domain_development"], 1), int(drank["development"][i]),
            round(r["domain_governance"], 1), int(drank["governance"][i]),
            int(r["num_ai_deployed"]), f"{int(r['n_services_with_ai'])} / {int(r['n_services_effective'])}",
            int(r["num_ai_in_development"]), yn(r["any_inhouse"]), yn(r["patient_data_for_training"]),
            cnt(r["governance_score"]), yn(r["q10_named_responsibility_for_ai"]),
            yn(r["q8_ppi_before_deployment"]), yn(r["q9_ppi_ongoing"]), imp])
        imputed.append(bool(imp))
    return rows, imputed


def no_index_rows() -> list[list]:
    a = pd.read_csv(OUT / "ai_adoption_index.csv")
    od = pd.read_csv(paths.TABLES_OUT / "organisation_data.csv")
    od = od[~od["org_name"].isin(a.loc[a["ai_adoption_index"].notna(), "org_name"])]
    bad = set(od["refusal_reason"]) - set(NO_INDEX_REASON)
    if bad:
        raise ValueError(f"no reason mapped for {bad}")
    od = od.assign(reason=od["refusal_reason"].map(NO_INDEX_REASON)).sort_values(["reason", "org_name"])
    return [[r["org_name"], r["reason"]] for _, r in od.iterrows()]


SUPP_NOTES = [
    ("Supplementary Data 1. Public-Source AI Adoption Index (PSAI) of NHS acute care organisations in the UK", "title"),
    ("", ""),
    ("Sheet 'Index' gives every organisation that answered the Freedom of Information (FOI) request "
     "({n} organisations): its Public-Source AI Adoption Index (PSAI), its score and rank in each of the three domains, and "
     "the answers behind each domain. Sheet 'No index' lists the {m} organisations without an index and "
     "why. Deployments up to January 2026 are included; requests were first sent between July and November 2025, "
     "with later requests to organisations that did not initially respond.", ""),
    ("", ""),
    ("Shaded rows", "head"),
    ("Rows shaded amber are organisations with an imputed domain: they answered none of that domain's "
     "questions, so the domain score was imputed by linear regression on the other two domains, log beds "
     "and nation (Methods). Their index and ranks partly rest on that imputed value.", ""),
    (f"'{NOT_ANSWERED}' marks a question the organisation left unanswered. An unanswered indicator is "
     "left out of its domain mean; it is not scored as no.", ""),
    ("", ""),
    ("Construction", "head"),
    ("Each indicator is converted to a percentile rank among the {n} responding organisations (0-100, "
     "ties averaged). A domain score is the mean of its indicators, and the PSAI is the mean "
     "of the three domain scores (equal weights). Higher means more adoption. Rank 1 is the highest; tied "
     "organisations share a rank.", ""),
    ("", ""),
    ("Columns", "head"),
    ("Rank range across index variants: best and worst rank when the index is rebuilt with min-max "
     "scaling, weights from the first principal component, a geometric mean, unanswered questions scored "
     "as no, and each domain left out in turn.", ""),
    ("AI integration: deployed AI systems; share of the organisation's clinical services with at least "
     "one deployed system.", ""),
    ("Development capability: AI systems in development; any system built in-house; local patient data "
     "used to train AI or collected for training (yes if either).", ""),
    ("Governance and engagement: number of three AI policies in place (use, evaluation, bias "
     "monitoring); a named person or team responsible for AI; patient and public engagement before "
     "deployment; ongoing patient and public engagement.", ""),
    ("Deployed and in-development counts are of AI systems after curation (Methods).", ""),
]


def write_workbook(path: Path) -> tuple[int, int]:
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
    from openpyxl.utils import get_column_letter

    rows, imputed = supplementary_rows()
    none_rows = no_index_rows()
    f = "Arial"
    head_fill = PatternFill("solid", fgColor="1F3A5F")
    group_fill = PatternFill("solid", fgColor="DCE4EE")
    imp_fill = PatternFill("solid", fgColor="FBE3B8")
    head_font = Font(name=f, size=9, bold=True, color="FFFFFF")
    body = Font(name=f, size=9)
    bold = Font(name=f, size=9, bold=True)
    muted = Font(name=f, size=9, italic=True, color="7F7F7F")
    rule = Border(bottom=Side(style="thin", color="BFBFBF"))
    centre = Alignment(horizontal="center", vertical="center", wrap_text=True)

    wb = Workbook()
    ws = wb.active
    ws.title = "Notes"
    ws.column_dimensions["A"].width = 110
    for i, (text, kind) in enumerate(SUPP_NOTES, start=1):
        c = ws.cell(row=i, column=1, value=text.replace("{n}", str(len(rows))).replace("{m}", str(len(none_rows))))
        c.font = Font(name=f, size=12, bold=True) if kind == "title" else bold if kind == "head" else body
        c.alignment = Alignment(wrap_text=True, vertical="top")
    c = ws.cell(row=len(SUPP_NOTES) + 2, column=1, value="Shading used for a row with an imputed domain")
    c.font, c.fill = body, imp_fill

    ws = wb.create_sheet("Index")
    ncol = len(SUPP_COLS)
    j = 0
    while j < ncol:  # group header row, merged over each run of one group
        g, e = SUPP_COLS[j][1], j
        while e + 1 < ncol and SUPP_COLS[e + 1][1] == g:
            e += 1
        if g:
            for col in range(j + 1, e + 2):
                ws.cell(row=1, column=col).fill = group_fill
            c = ws.cell(row=1, column=j + 1, value=g)
            c.font, c.alignment = bold, centre
            if e > j:
                ws.merge_cells(start_row=1, start_column=j + 1, end_row=1, end_column=e + 1)
        j = e + 1
    for j, (h, _, w, _) in enumerate(SUPP_COLS, start=1):
        c = ws.cell(row=2, column=j, value=h)
        c.font, c.fill, c.alignment = head_font, head_fill, centre
        ws.column_dimensions[get_column_letter(j)].width = w
    ws.row_dimensions[1].height = 28
    ws.row_dimensions[2].height = 66
    for i, (row, imp) in enumerate(zip(rows, imputed), start=3):
        for j, (v, (_, _, _, kind)) in enumerate(zip(row, SUPP_COLS), start=1):
            c = ws.cell(row=i, column=j, value=v)
            c.font = muted if v == NOT_ANSWERED else body
            c.border = rule
            if kind == "score":
                c.number_format = "0.0"
            c.alignment = Alignment(horizontal="left" if kind == "text" else "center", vertical="center")
            if imp:
                c.fill = imp_fill
        if imp:
            ws.cell(row=i, column=ncol).font = bold
    ws.freeze_panes = "C3"
    ws.auto_filter.ref = f"A2:{get_column_letter(ncol)}{len(rows) + 2}"

    ws = wb.create_sheet("No index")
    for j, (h, w) in enumerate([("Organisation", 56), ("Reason no index was computed", 42)], start=1):
        c = ws.cell(row=1, column=j, value=h)
        c.font, c.fill = head_font, head_fill
        ws.column_dimensions[get_column_letter(j)].width = w
    for i, row in enumerate(none_rows, start=2):
        for j, v in enumerate(row, start=1):
            c = ws.cell(row=i, column=j, value=v)
            c.font, c.border = body, rule
    ws.freeze_panes = "A2"
    wb.active = 1
    wb.save(path)
    return len(rows), len(none_rows)


def main() -> None:
    n, m = write_workbook(SUPP_XLSX)
    print(f"wrote {SUPP_XLSX.relative_to(ROOT)} ({n} with an index, {m} without)")


if __name__ == "__main__":
    main()
