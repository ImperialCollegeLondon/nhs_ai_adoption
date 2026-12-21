"""Shared definitions for the extraction-accuracy check (score_manual.py).

Two sources describe the same 19 FOI responses, and each is reduced here to
the same two tables so they can be scored against each other:

    organisation  one row per response: stated counts, eight yes/no items
    systems       one row per AI system named in the response, in the base
                  extraction columns of the census: ai_name, vendor,
                  creator_type, deployment_date, setting, status; plus the
                  product, vendor and departments on the census's own lists
                  (canonical_ai_name, canonical_vendor, departments)

    manual    hand extractions (the 19 responses' files in json/), the reference
    pipeline  the automated extraction run on the converted responses
              (validation/pipeline_json)

Only fields the paper uses are compared: which systems exist and those
columns, the stated counts, and the data-management, patient-involvement and
governance yes/no answers.

Product, vendor and department are compared on the curated dataset's lists
(VOCAB). Both sources' free text is mapped onto them by the same rule
(to_product, to_vendor, to_departments), so neither is cleaned by hand.
In-house products, and withheld ones, are left off the lists: the curators
named them after the trust (e.g. "CW_OcciAI", "SEHSCT_withheld_Scribe"), so
those systems are matched on the names as written instead.
"""
from __future__ import annotations

import json
import re
from difflib import SequenceMatcher
from functools import lru_cache
from pathlib import Path

import pandas as pd

import sys  # noqa: E402
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "paths.py").exists())))
import paths  # noqa: E402
ROOT = paths.ROOT
VALIDATION = paths.VALIDATION
MANUAL_DIR = paths.JSON
PIPELINE_DIR = paths.PIPELINE_JSON
CENSUS_XLSX = paths.CENSUS
OUT_DIR = VALIDATION / "results"

# Organisations whose own curation must not inform the name mapping (the
# responses being scored); set with hold_out() before anything is mapped.
HELD_OUT: set[str] = set()

# The eight trust-level yes/no items, with the questionnaire field each comes
# from and the organisation_data label the paper uses.
YES_NO_ITEMS = {
    "patient_data_used_for_training": (
        "q2_1_was_any_local_patient_data_used_for_training",
        "patient_data_used_for_training_label"),
    "patient_data_collected_for_training": (
        "q2_2_is_any_patient_data_collected_specifically_for_training",
        "patient_data_collected_for_training_label"),
    "data_shared_with_third_parties": (
        "q2_3_do_you_share_or_plan_to_share_any_patient_data_with_third_party_developers",
        "patient_data_shared_with_third_parties_label"),
    "ppi_before_deployment": (
        "q4_1_was_any_patient_public_engagement_undertaken_before_deployment_of_the_ai_system",
        "public_engagement_before_deployment_label"),
    "ppi_ongoing": (
        "q4_2_is_there_any_ongoing_patient_public_engagement_input_into_the_use_of_ai_within_your_organisation",
        "public_engagement_ongoing_label"),
    "policy_ai_use": ("q5_2_governance_policy_for_use_of_ai", "ai_policy_use_label"),
    "policy_performance_evaluation": (
        "q5_3_governance_policy_for_ongoing_evaluation_of_ai_model_performance",
        "ai_policy_evaluation_label"),
    "policy_bias_monitoring": (
        "q5_4_governance_policy_for_monitoring_for_bias_in_ai_system",
        "ai_policy_bias_monitoring_label"),
}

ORG_COLUMNS = ["sample_id", "org_name", "n_deployed_stated", "n_dev_stated",
               *YES_NO_ITEMS]
# The base extraction columns of the census that feed the analysis
# (foi_ai_name, foi_vendor, creator_type, deployment_date, setting, status),
# on the vocabularies the analysis uses, then product, vendor and departments
# on the curated lists. ai_name and vendor are as written; canonical_ai_name
# and canonical_vendor are '' when the system is not on the list.
# departments is a ' | '-joined, sorted set of list entries.
SYSTEM_COLUMNS = ["sample_id", "org_name", "ai_name", "vendor", "creator_type",
                  "deployment_date", "setting", "status",
                  "canonical_ai_name", "canonical_vendor", "departments"]

YES_NO_VALUES = ["yes", "no", "not stated"]


def _split_departments(value: object) -> list[str]:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return []
    return [p.strip() for p in re.split(r"\s*[,|;/]\s*", str(value)) if p.strip()]


def is_listed(name: object, creator: object) -> bool:
    """Whether a curated product goes on the shared list. Not in-house ones,
    and not those the curators named after the trust ("CW_OcciAI",
    "SEHSCT_withheld_Scribe"), which free text cannot match."""
    return (str(creator).strip().lower() not in {"in-house", "university"}
            and isinstance(name, str) and "_" not in name)


def load_vocab() -> dict:
    """The curated lists, alphabetical: listed products and their vendors, and
    every department category except 'Unknown' (a blank means unknown). Also
    each product's vendor and how many systems it accounts for, used by
    to_product."""
    syn = pd.read_excel(CENSUS_XLSX)
    listed = syn[[is_listed(n, c) for n, c in zip(syn["canonical_ai_name"], syn["creator_type"])]]

    def sort(values):
        return sorted({str(v).strip() for v in values if pd.notna(v) and str(v).strip()},
                      key=str.casefold)

    depts = sort(d for v in syn["canonical_department"] for d in _split_departments(v))
    vendor_of = (listed.dropna(subset=["canonical_vendor"])
                 .groupby("canonical_ai_name")["canonical_vendor"].agg(lambda s: s.mode()[0]))
    return {"names": sort(listed["canonical_ai_name"]),
            "vendors": [v for v in sort(listed["canonical_vendor"]) if v.lower() != "unknown"],
            "departments": [d for d in depts if d.lower() != "unknown"],
            "vendor_of": vendor_of.to_dict(),
            "n_systems": listed["canonical_ai_name"].value_counts().to_dict()}


VOCAB = load_vocab()


# ---------- normalisation (applied identically to every source) ----------

def norm_text(s: object) -> str:
    s = "" if s is None or (isinstance(s, float) and pd.isna(s)) else str(s)
    s = s.lower().replace("&", " and ")
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9]+", " ", s)).strip()


def norm_org(s: object) -> str:
    return norm_text(re.sub(r"^\d+[a-z]?\.\s*", "", str(s)))


# Kept identical to not_yet in build_org_response_tables.derive_label_from_raw.
_NOT_YET = ["draft", "in development", "being developed", "being drafted",
            "being ratified", "being finalised", "being finalized", "planned",
            "not yet", "awaiting"]


def yes_no(value: object) -> str:
    """yes / no / not stated, on the paper's definition, applied by word.

    'yes' only for an answer that exists now; drafts and anything in
    development are 'no', as is anything that is not clearly yes ("unknown",
    "varies", "N/A"). The same rule as derive_label_from_raw in
    build_org_response_tables.py, which builds the paper's labels.
    """
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return "not stated"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, (int, float)):
        return "yes" if int(value) == 1 else "no"
    text = str(value).strip().lower()
    if not text:
        return "not stated"
    if text in YES_NO_VALUES:
        return text
    if re.match(r"^(yes|true|y)\b", text):
        return "no" if any(k in text for k in _NOT_YET) else "yes"
    return "no"


def status(value: object, date: object = None) -> str:
    """deployed / in-development, on the paper's keywords ('' if neither)."""
    text = f"{value or ''} {date or ''}".lower()
    if re.search(r"develop|\bdev\b|pilot|proof of concept|\bpoc\b|trial|testing|planned"
                 r"|pre-deployment|research", text):
        return "in-development"
    if re.search(r"deployed|\blive\b|operational|in use|production|rolled out", text):
        return "deployed"
    return ""


def setting(value: object) -> str:
    """clinical / operational ('' if the source does not say)."""
    text = norm_text(value)
    if text.startswith("clinical") or text in {"imaging"}:
        return "clinical"
    if text.startswith(("operational", "non clinical", "administrative")):
        return "operational"
    return ""


def creator_type(vendor: object) -> str:
    """commercial / in-house / university / unknown, from a free-text developer.

    The census assigned creator_type during curation; the model extractions have
    only the developer's name, so the same four values are derived from it here,
    identically for every model.
    """
    text = norm_text(vendor)
    # "Commercial (not in-house)" names a supplier type, not an in-house build.
    text = re.sub(r"\bnot in ?house\b", " ", text).strip()
    if not text or text in {"none", "unknown", "not stated", "n a"}:
        return "unknown"
    if re.search(r"\bin house\b|\binternal(ly)?\b|\bdeveloped by the trust\b|\bour own\b", text):
        return "in-house"
    if re.search(r"\buniversity\b|\bacademic\b|\bcollege\b", text):
        return "university"
    return "commercial"


def date_value(value: object, stat: str = "") -> str:
    """The clean_deployment_date vocabulary: YYYY-MM, YYYY, 'dev' or 'unknown'."""
    if stat == "in-development":
        return "dev"
    y = year(value)
    if y is None:
        return "unknown"
    months = {m: i for i, m in enumerate(["jan", "feb", "mar", "apr", "may", "jun", "jul",
                                         "aug", "sep", "oct", "nov", "dec"], start=1)}
    text = str(value).lower()
    m = re.search(r"\b(20\d\d)-(\d{2})\b", text)
    if m:
        return f"{m.group(1)}-{m.group(2)}"
    for k, i in months.items():
        if k in text:
            return f"{y}-{i:02d}"
    return str(y)


def year(value: object) -> int | None:
    m = re.search(r"\b(20[0-2]\d|201\d)\b", str(value or ""))
    return int(m.group(1)) if m else None


def count(value: object) -> float | None:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    m = re.search(r"\d+", str(value))
    return float(m.group()) if m else None


def name_similarity(a: str, b: str, min_compact: int = 4) -> float:
    """Best of character similarity and token containment, on normalised names."""
    a, b = norm_text(a), norm_text(b)
    if not a or not b:
        return 0.0
    ta, tb = set(a.split()), set(b.split())
    contain = len(ta & tb) / min(len(ta), len(tb))
    # Spacing and hyphenation vary ("Co-Pilot", "CoPilot", "Microsoft Copilot"),
    # so also test whether one name, run together, sits inside the other.
    ca, cb = a.replace(" ", ""), b.replace(" ", "")
    short, long_ = sorted((ca, cb), key=len)
    compact = 0.9 if len(short) >= min_compact and short in long_ else 0.0
    return max(SequenceMatcher(None, a, b).ratio(), contain, compact)


VOCAB_THRESHOLD = 0.85


def to_vocab(text: object, vocab: list[str], threshold: float = VOCAB_THRESHOLD) -> str:
    """The closest list entry to a free-text name, or '' if none is close.

    Ties (e.g. "Aidoc" against several Aidoc products) go to the entry with the
    higher character similarity, then to the first alphabetically. Across a
    whole list a short name too easily sits inside a longer one ("AIRE" in
    "Mediaire"), so run-together containment needs five letters here.
    """
    if not norm_text(text):
        return ""
    scored = [(name_similarity(text, v, min_compact=5),
               SequenceMatcher(None, norm_text(text), norm_text(v)).ratio(), v)
              for v in vocab]
    best = max(scored, key=lambda x: (x[0], x[1]), default=(0, 0, ""))
    return best[2] if best[0] >= threshold else ""


# Common ways of writing a department that share no word with its list entry.
# Applied to every model's text alike; anything else goes through to_vocab.
DEPARTMENT_SYNONYMS = {
    "a and e": "Emergency department", "a e": "Emergency department",
    "ae": "Emergency department", "ed": "Emergency department",
    "emergency": "Emergency department", "urgent care": "Emergency department",
    "imaging": "Radiology", "diagnostic imaging": "Radiology", "x ray": "Radiology",
    "medical imaging": "Radiology",
    "trust wide": "Organisation-wide", "organization wide": "Organisation-wide",
    "enterprise wide": "Organisation-wide", "all": "Organisation-wide",
    "all departments": "Organisation-wide", "all staff": "Organisation-wide",
    "corporate": "Administrative", "corporate services": "Administrative",
    "administration": "Administrative", "admin": "Administrative",
    "back office": "Administrative",
    "outpatients": "Outpatient services", "outpatient": "Outpatient services",
    "inpatients": "Inpatient service", "inpatient": "Inpatient service",
    "cancer": "Oncology", "cancer services": "Oncology",
    "r and d": "Research and development", "research": "Research and development",
    "hr": "Human Resources", "workforce": "Human Resources",
}


def hold_out(org_names) -> None:
    """Learn the aliases below from every organisation except these."""
    HELD_OUT.clear()
    HELD_OUT.update(norm_org(o) for o in org_names)
    aliases.cache_clear()


@lru_cache(maxsize=1)
def aliases() -> dict[str, dict[str, str]]:
    """Text as extracted -> curated entry, learned from the trusts OUTSIDE
    HELD_OUT, so no scored response's curation informs its own scoring.

    From the census's paired columns (foi_ai_name -> canonical_ai_name,
    foi_vendor -> canonical_vendor, original_department -> canonical
    departments), keyed on normalised text, and kept only where the text
    always received the same entry. These texts are the pipeline's output,
    mostly the trust's own wording copied across.
    """
    syn = pd.read_excel(CENSUS_XLSX)
    syn = syn[~syn["org_name"].map(norm_org).isin(HELD_OUT)]
    syn = syn.assign(
        _listed=[is_listed(n, c) for n, c in zip(syn["canonical_ai_name"], syn["creator_type"])],
        _d=[" | ".join(sorted(d for d in _split_departments(v) if d.lower() != "unknown"))
            for v in syn["canonical_department"]])

    def table(raw, target, keep):
        d = syn.loc[keep, [raw, target]].dropna()
        d = d.assign(_k=d[raw].map(norm_text))
        d = d[d["_k"] != ""]
        one = d.groupby("_k")[target].nunique() == 1
        return d[d["_k"].isin(one[one].index)].groupby("_k")[target].first().to_dict()

    return {"names": table("foi_ai_name", "canonical_ai_name", syn["_listed"]),
            "vendors": table("foi_vendor", "canonical_vendor",
                             syn["_listed"] & syn["canonical_vendor"].astype(str).str.lower().ne("unknown")),
            "departments": table("original_department", "_d", syn["_d"] != "")}


_VENDOR_FILLER = {"commercial", "entity", "company", "supplier", "vendor", "ltd",
                  "limited", "inc", "plc", "the"}


def to_vendor(text: object) -> str:
    """A free-text developer as a listed vendor, or ''. Words that describe
    rather than name it ("Commercial - Heidi") are dropped first."""
    hit = aliases()["vendors"].get(norm_text(text))
    if hit:
        return hit
    core = " ".join(t for t in norm_text(text).split() if t not in _VENDOR_FILLER)
    return to_vocab(core, VOCAB["vendors"])


def to_product(name: object, vendor: object = None) -> str:
    """A free-text system name as a listed product, or ''.

    In order: the name as curated for the trusts outside HELD_OUT; the
    closest listed product, preferring the vendor's own products, then the
    more common product ("Co-Pilot" is far more often Microsoft Copilot than
    GitHub Copilot); and if the name matches nothing but the vendor has a
    single listed product, that one. (Comparing against product names with
    the vendor's name taken off was tried and dropped: the fragments left,
    such as "CXR" or "Pilot", matched unrelated systems.)
    """
    key = norm_text(name)
    if not key:
        return ""
    hit = aliases()["names"].get(key)
    if hit:
        return hit
    v = to_vendor(vendor)
    scored = []
    for p in VOCAB["names"]:
        pv = VOCAB["vendor_of"].get(p, "")
        scored.append((name_similarity(name, p, min_compact=5), bool(v) and pv == v,
                       VOCAB["n_systems"].get(p, 0),
                       SequenceMatcher(None, key, norm_text(p)).ratio(), p))
    best = max(scored)
    if best[0] >= VOCAB_THRESHOLD:
        return best[-1]
    own = [p for p, pv in VOCAB["vendor_of"].items() if v and pv == v]
    return own[0] if len(own) == 1 else ""


def to_departments(text: object) -> str:
    """Free-text departments as a ' | '-joined, sorted set of list entries:
    the text as curated outside HELD_OUT, else each part by synonym or
    closest entry."""
    hit = aliases()["departments"].get(norm_text(text))
    if hit:
        return hit
    out = set()
    for part in _split_departments(text):
        key = norm_text(part)
        hit = DEPARTMENT_SYNONYMS.get(key) or to_vocab(part, VOCAB["departments"])
        if hit:
            out.add(hit)
    return " | ".join(sorted(out))


# ---------- sources -> the two common tables ----------

def _merge_duplicates(systems: list[dict]) -> list[dict]:
    """One record per listed product and vendor within a response (R1): the
    same product from the same vendor entered several times (e.g. Copilot Chat
    and Copilot for Microsoft 365) is one system. The first record is kept,
    with the departments of all of them. Unlisted systems, and the same
    product name from different vendors, are never merged."""
    out, seen = [], {}
    for s in systems:
        key = (s["canonical_ai_name"], s["canonical_vendor"] or norm_text(s["vendor"]), s["status"])
        if not s["canonical_ai_name"]:
            out.append(s)
        elif key in seen:
            kept = seen[key]
            depts = {d for v in (kept["departments"], s["departments"]) for d in v.split(" | ") if d}
            kept["departments"] = " | ".join(sorted(depts))
        else:
            seen[key] = s
            out.append(s)
    return out


def tables_from_extraction(extraction: dict, sample_id: str, org_name: str
                           ) -> tuple[dict, list[dict]]:
    """A pipeline-schema JSON (automated or hand extraction) as the two
    tables. Repeated entries of one listed product from
    one vendor are merged, identically for every source; nothing else is
    filtered, so systems a trust lists as ended are scored as extracted."""
    org = {"sample_id": sample_id, "org_name": org_name,
           "n_deployed_stated": count(extraction.get("q1_2_how_many_ai_systems_deployed")),
           "n_dev_stated": count(extraction.get("q1_1_how_many_ai_systems_in_development"))}
    for item, (field, _label) in YES_NO_ITEMS.items():
        org[item] = yes_no(extraction.get(field))
    systems = []
    for s in extraction.get("q1_3_ai_system_info") or []:
        st = status(s.get("status"), s.get("deployment_date"))
        ct = creator_type(s.get("creator_organization"))
        external = ct in {"commercial", "unknown"}
        systems.append({
            "sample_id": sample_id, "org_name": org_name,
            "ai_name": s.get("model_name") or "",
            "vendor": s.get("creator_organization") or "",
            "creator_type": ct,
            "deployment_date": date_value(s.get("deployment_date"), st),
            "setting": setting(s.get("usage_type")),
            "status": st,
            "canonical_ai_name": to_product(s.get("model_name"), s.get("creator_organization"))
                                 if external else "",
            "canonical_vendor": to_vendor(s.get("creator_organization")) if external else "",
            "departments": to_departments(s.get("departments")),
        })
    return org, _merge_duplicates(systems)


def load_extraction_dir(folder: Path, sample: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    orgs, systems = [], []
    for row in sample.itertuples():
        path = folder / f"{row.stem}.json"
        if not path.exists():
            continue
        o, s = tables_from_extraction(json.loads(path.read_text(encoding="utf-8")),
                                      row.sample_id, row.org_name)
        orgs.append(o)
        systems += s
    return (pd.DataFrame(orgs, columns=ORG_COLUMNS),
            pd.DataFrame(systems, columns=SYSTEM_COLUMNS))

