"""Score the automated pipeline against the 19 responses extracted by hand
(Extended Data Table 5).

These responses were extracted by hand into the pipeline's JSON schema (their
files in json/, which the analysis uses) and also run through the pipeline
(validation/pipeline_json/, which also defines the sample), giving a reference
standard for the pipeline's accuracy.

Two columns, as in the paper:

    as extracted      every pipeline record
    after exclusion   without the pipeline records the curation excludes from
                      the study (exclusion_reasons_manual.csv)

Systems are matched within each response, one to one: first on the product
from the curated list (canonical_ai_name, when both sources have one), then
the rest by name as written (name_similarity >= MATCH_THRESHOLD, greedy, best
first; vendor breaks ties); then leftovers on vendor/name crossover (mutually
unique only), and nameless, vendorless records on departments and year (see
_fallback). Every match is written to results/matches.csv and every unmatched
record to results/unmatched.csv.

Metrics:
    systems        recall, precision, F1 for finding the systems
    matched fields status, setting, creator type, deployment year; vendor,
                   product and departments on the curated lists
    counts         systems listed per response by status (exact, within 1);
                   stated Q1.1/Q1.2 counts where both sources give one
    yes/no items   per-item and pooled agreement and Cohen's kappa
    
    python 1_extraction/validation/score_manual.py
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "paths.py").exists())))
import paths  # noqa: E402, F401  (puts this folder on sys.path)
import common  # noqa: E402
from common import (  # noqa: E402
    MANUAL_DIR, OUT_DIR, PIPELINE_DIR, VALIDATION, YES_NO_ITEMS,
    load_extraction_dir, name_similarity, norm_text, year,
)

MATCH_THRESHOLD = 0.6
EXCLUSIONS_CSV = VALIDATION / "exclusion_reasons_manual.csv"


# ---------- matching ----------

def _names(row) -> list[str]:
    return [row["ai_name"]] if isinstance(row["ai_name"], str) and row["ai_name"] else []


# Words that say what kind of supplier something is, not which one.
_GENERIC = {"commercial", "entity", "vendor", "supplier", "company", "ltd", "limited",
            "inc", "plc", "llc", "uk", "the", "in", "house", "inhouse", "nhs", "trust",
            "provided", "by", "via", "under", "and", "of"}


def _ids(row) -> list[str]:
    """Name and vendor, minus generic supplier words: what identifies a system
    when the name field is missing or holds the vendor."""
    out = []
    for v in (*_names(row), row.get("vendor"), row.get("canonical_vendor")):
        t = " ".join(w for w in norm_text(v).split() if w not in _GENERIC)
        if len(t) >= 3:
            out.append(t)
    return out


def _depts(row) -> frozenset:
    v = row.get("departments")
    return frozenset(d for d in v.split(" | ") if d) if isinstance(v, str) else frozenset()


def _fallback(r: pd.DataFrame, t: pd.DataFrame, used_i: set, used_j: set) -> list[tuple]:
    """Pair records left over after name matching.

    1. Vendor/name crossover: one record's vendor (or name) is close to the
       other's name or vendor ("Annalise" named in one, only the vendor in the
       other). Accepted only when the pair is mutually unique within the
       response, so two Microsoft tools are never paired on "Microsoft" alone.
    2. Records with no name and no vendor in either source (withheld names):
       same set of departments and the same year, then same departments with a
       year missing on one side.
    """
    out = []
    changed = True
    while changed:
        changed = False
        ok = {}
        for i, rr in r.iterrows():
            if i in used_i:
                continue
            for j, tt in t.iterrows():
                if j in used_j:
                    continue
                s = max((name_similarity(a, b) for a in _ids(rr) for b in _ids(tt)), default=0.0)
                if s >= MATCH_THRESHOLD:
                    ok[(i, j)] = s
        for (i, j), s in ok.items():
            if sum(k[0] == i for k in ok) == 1 and sum(k[1] == j for k in ok) == 1:
                used_i.add(i)
                used_j.add(j)
                out.append((i, j, "vendor", s))
                changed = True
    for need_year in (True, False):
        for i, rr in r.iterrows():
            if i in used_i or _ids(rr) or not _depts(rr):
                continue
            yr = year(rr["deployment_date"])
            for j, tt in t.iterrows():
                if j in used_j or _ids(tt) or _depts(tt) != _depts(rr):
                    continue
                yt = year(tt["deployment_date"])
                if (yr == yt and pd.notna(yr)) if need_year else (pd.isna(yr) or pd.isna(yt)):
                    used_i.add(i)
                    used_j.add(j)
                    out.append((i, j, "department+year" if need_year else "department", 0.0))
                    break
    return out


def match(ref: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for sid in sorted(set(ref["sample_id"]) | set(test["sample_id"])):
        r = ref[ref["sample_id"] == sid].reset_index()
        t = test[test["sample_id"] == sid].reset_index()
        cand = []
        for i, rr in r.iterrows():
            for j, tt in t.iterrows():
                s = max((name_similarity(a, b) for a in _names(rr) for b in _names(tt)), default=0.0)
                v = name_similarity(rr["vendor"], tt["vendor"])
                same = bool(rr["canonical_ai_name"]) and rr["canonical_ai_name"] == tt["canonical_ai_name"]
                cand.append((same, s + 0.01 * v, s, i, j))
        used_i, used_j = set(), set()
        # Same listed product first, then names as written.
        for same, _key, s, i, j in sorted(cand, reverse=True):
            if (not same and s < MATCH_THRESHOLD) or i in used_i or j in used_j:
                continue
            used_i.add(i)
            used_j.add(j)
            rows.append({"sample_id": sid, "ref_index": int(r.at[i, "index"]),
                         "test_index": int(t.at[j, "index"]),
                         "manual_name": r.at[i, "ai_name"], "pipeline_name": t.at[j, "ai_name"],
                         "matched_on": "product" if same else "name",
                         "product": r.at[i, "canonical_ai_name"] if same else "",
                         "similarity": round(s, 2)})
        for i, j, how, s in _fallback(r, t, used_i, used_j):
            rows.append({"sample_id": sid, "ref_index": int(r.at[i, "index"]),
                         "test_index": int(t.at[j, "index"]),
                         "manual_name": r.at[i, "ai_name"], "pipeline_name": t.at[j, "ai_name"],
                         "matched_on": how, "product": "", "similarity": round(s, 2)})
    return pd.DataFrame(rows, columns=["sample_id", "ref_index", "test_index", "manual_name",
                                       "pipeline_name", "matched_on", "product", "similarity"])


# ---------- metrics ----------

def kappa(a: pd.Series, b: pd.Series) -> float:
    a, b = a.astype(str), b.astype(str)
    cats = sorted(set(a) | set(b))
    po = (a == b).mean()
    pe = sum((a == c).mean() * (b == c).mean() for c in cats)
    return float("nan") if pe == 1 else (po - pe) / (1 - pe)


def _pct(x: pd.Series) -> float:
    return float(100 * x.mean()) if len(x) else float("nan")


def compare(ref, test, column: str) -> tuple[list[dict], pd.DataFrame, pd.DataFrame]:
    """Metrics for one column of the table, plus the matches and the
    unmatched records."""
    (ro, rs), (to, ts) = ref, test
    sids = sorted(set(ro["sample_id"]) & set(to["sample_id"]))
    rs, ts = rs[rs["sample_id"].isin(sids)], ts[ts["sample_id"].isin(sids)]
    m = match(rs, ts)
    out = []

    def add(domain, metric, value, n):
        out.append({"column": column, "domain": domain, "metric": metric,
                    "value": round(value, 3) if pd.notna(value) else np.nan, "n": n})

    tp, fn, fp = len(m), len(rs) - len(m), len(ts) - len(m)
    prec = tp / (tp + fp) if tp + fp else np.nan
    rec = tp / (tp + fn) if tp + fn else np.nan
    add("systems", "systems in hand extraction", len(rs), len(rs))
    add("systems", "systems in pipeline", len(ts), len(ts))
    add("systems", "recall (%)", 100 * rec, tp + fn)
    add("systems", "precision (%)", 100 * prec, tp + fp)
    add("systems", "F1 (%)", 100 * 2 * prec * rec / (prec + rec) if tp else np.nan, tp + fn + fp)

    if len(m):
        a, b = rs.loc[m["ref_index"]].reset_index(drop=True), ts.loc[m["test_index"]].reset_index(drop=True)
        add("matched fields", "status agrees (%)", _pct(a["status"] == b["status"]), len(m))
        both = a["setting"].astype(bool) & b["setting"].astype(bool)
        add("matched fields", "setting agrees, both stated (%)",
            _pct(a.loc[both, "setting"] == b.loc[both, "setting"]), int(both.sum()))
        add("matched fields", "creator type agrees (%)",
            _pct(a["creator_type"] == b["creator_type"]), len(m))
        ya, yb = a["deployment_date"].map(year), b["deployment_date"].map(year)
        both = ya.notna() & yb.notna()
        add("matched fields", "deployment year exact, both dated (%)",
            _pct(ya[both] == yb[both]), int(both.sum()))
        da = a["departments"].map(lambda s: set(s.split(" | ")) - {""})
        db = b["departments"].map(lambda s: set(s.split(" | ")) - {""})
        both = da.map(bool) & db.map(bool)
        add("matched fields", "departments identical, both given (%)",
            _pct(pd.Series([x == y for x, y in zip(da[both], db[both])])), int(both.sum()))
        add("matched fields", "departments overlap, both given (%)",
            _pct(pd.Series([bool(x & y) for x, y in zip(da[both], db[both])])), int(both.sum()))
        both = a["canonical_vendor"].astype(bool) & b["canonical_vendor"].astype(bool)
        add("matched fields", "vendor agrees, both on list (%)",
            _pct(a.loc[both, "canonical_vendor"] == b.loc[both, "canonical_vendor"]),
            int(both.sum()))
        both = a["canonical_ai_name"].astype(bool) & b["canonical_ai_name"].astype(bool)
        add("matched fields", "product agrees, both on list (%)",
            _pct(a.loc[both, "canonical_ai_name"] == b.loc[both, "canonical_ai_name"]),
            int(both.sum()))

    for st in ["deployed", "in-development"]:
        ca = rs[rs["status"] == st].groupby("sample_id").size().reindex(sids, fill_value=0)
        cb = ts[ts["status"] == st].groupby("sample_id").size().reindex(sids, fill_value=0)
        add("counts", f"{st} systems listed: exact (%)", _pct(ca == cb), len(sids))
        add("counts", f"{st} systems listed: within 1 (%)", _pct((ca - cb).abs() <= 1), len(sids))
    o = ro.set_index("sample_id").loc[sids].join(to.set_index("sample_id").loc[sids],
                                                 lsuffix="_r", rsuffix="_t")
    for c, label in [("n_deployed_stated", "stated number deployed"),
                     ("n_dev_stated", "stated number in development")]:
        both = o[f"{c}_r"].notna() & o[f"{c}_t"].notna()
        add("counts", f"{label}: exact, both given (%)",
            _pct(o.loc[both, f"{c}_r"] == o.loc[both, f"{c}_t"]), int(both.sum()))

    pooled_a, pooled_b = [], []
    for item in YES_NO_ITEMS:
        a, b = o[f"{item}_r"], o[f"{item}_t"]
        add("yes/no items", f"{item}: agreement (%)", _pct(a == b), len(o))
        add("yes/no items", f"{item}: kappa", kappa(a, b), len(o))
        pooled_a += list(a)
        pooled_b += list(b)
    pa, pb = pd.Series(pooled_a), pd.Series(pooled_b)
    add("yes/no items", "all eight items: agreement (%)", _pct(pa == pb), len(pa))
    add("yes/no items", "all eight items: kappa", kappa(pa, pb), len(pa))

    unmatched = pd.concat([
        rs.drop(index=m["ref_index"], errors="ignore").assign(missing_from="pipeline"),
        ts.drop(index=m["test_index"], errors="ignore").assign(missing_from="manual"),
    ])
    return out, m, unmatched


# ---------- run ----------

def build_sample() -> pd.DataFrame:
    rows = []
    for i, f in enumerate(sorted(PIPELINE_DIR.glob("*.json"), key=lambda p: int(p.name.split(".")[0])), 1):
        rows.append({"sample_id": f"M{i:02d}", "stem": f.stem,
                     "org_name": re.sub(r"^\d+[a-z]?\.\s*", "", f.stem)})
    return pd.DataFrame(rows)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    OUT_DIR.mkdir(exist_ok=True)
    sample = build_sample()
    common.hold_out(sample["org_name"])

    missing = [s for s in sample["stem"] if not (MANUAL_DIR / f"{s}.json").exists()]
    if missing:
        print("No hand extraction in json/ for:", *missing, sep="\n  ")
    manual = load_extraction_dir(MANUAL_DIR, sample)
    pipeline = load_extraction_dir(PIPELINE_DIR, sample)

    rows, matches, unmatched = compare(manual, pipeline, "as extracted")
    matches.to_csv(OUT_DIR / "matches.csv", index=False)

    # Every pipeline record without a counterpart in the hand extraction must
    # have a documented exclusion reason; the second column drops them.
    reasons = pd.read_csv(EXCLUSIONS_CSV)
    extra = unmatched[unmatched["missing_from"] == "manual"].merge(
        reasons[["sample_id", "ai_name", "category", "reason"]], on=["sample_id", "ai_name"], how="left")
    unmatched = pd.concat([unmatched[unmatched["missing_from"] == "pipeline"], extra])
    unmatched.to_csv(OUT_DIR / "unmatched.csv", index=False)
    no_reason = extra[extra["category"].isna()]
    keys = set(zip(reasons["sample_id"], reasons["ai_name"]))
    po, ps = pipeline
    kept = ps[[k not in keys for k in zip(ps["sample_id"], ps["ai_name"])]]
    rows += compare(manual, (po, kept), "after exclusion")[0]

    res = pd.DataFrame(rows)
    res.to_csv(OUT_DIR / "summary.csv", index=False)
    per = sample[["sample_id", "stem"]].copy()
    for k, s in [("manual", manual[1]), ("pipeline", ps), ("pipeline_after_exclusion", kept)]:
        per[f"n_{k}"] = per["sample_id"].map(s.groupby("sample_id").size()).fillna(0).astype(int)
    per.to_csv(OUT_DIR / "per_response.csv", index=False)

    pd.set_option("display.width", 220, "display.max_rows", 500)
    print(res.pivot_table(index=["domain", "metric"], columns="column", values="value",
                          sort=False).round(1).to_string())
    print()
    print(per.to_string(index=False))
    print(f"\npipeline records not in the hand extraction: {len(extra)}")
    print(extra["category"].fillna("NO REASON RECORDED").value_counts().to_string())
    if len(no_reason):
        print("\nWARNING: no exclusion reason for:", *no_reason["ai_name"], sep="\n  ")
    print("\nwrote results/summary.csv, per_response.csv, matches.csv, unmatched.csv")


if __name__ == "__main__":
    main()
