"""Build organisation_data: one row per surveyed organisation.

Joins, on organisation name:

* the FOI outcome (2_tables/inputs/surveyed_organisations.csv): reply
  received, refused and the reason;
* counts of deployed and in-development systems from the census
  (2_tables/inputs/census.xlsx), from the organisation's own reply
  (num_*_foi), public sources only (num_*_public) and both (num_*_observed),
  with first deployment date, departments, NICE and OECD groups;
* the answers to items 4-11 from 1_extraction/json/, each as raw text and as a
  yes/no label (derive_label_from_raw, classify_responsibility).

One rule then fills labels: a responder with no deployed AI in its reply that
left the responsibility and policy items blank is coded 0 (apply_no_ai_rule).

Writes 2_tables/output/organisation_data.csv.

    python 2_tables/build_org_response_tables.py
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd

import sys  # noqa: E402
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "paths.py").exists())))
import paths  # noqa: E402
from date_utils import parse_clean_date
import data_loading as dl  # noqa: E402
from data_loading import normalize_org_name  # noqa: E402


ROOT = paths.ROOT
RESULTS_DIR = paths.JSON
TRUSTS_CSV = paths.SURVEYED_ORGANISATIONS
CENSUS_XLSX = paths.CENSUS
INVENTORY_CSV = paths.TABLES_OUT / "ai_system_inventory.csv"

ORGANISATION_DATA_CSV = paths.TABLES_OUT / "organisation_data.csv"
# Answers to the responsibility and policy questions. A responder whose FOI reply
# reported no deployed AI system and left these blank is scored 0 (no named
# responsibility, no policy); see apply_no_ai_rule().
NO_AI_RULE_LABELS = [
    "ai_system_responsibility_label",
    "ai_policy_use_label",
    "ai_policy_evaluation_label",
    "ai_policy_bias_monitoring_label",
]
# Census sources that come from the organisation's own reply.
REPLY_SOURCES = {"FOI", "Both"}


def org_name_from_stem(stem: str) -> str:
    return re.sub(r"^\d+[a-z]?\.\s*", "", stem, flags=re.IGNORECASE).strip()


def int_from_any(value: object) -> int:
    if value is None:
        return 0
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, (int, float)):
        try:
            return int(value)
        except Exception:
            return 0
    text = str(value).strip()
    m = re.search(r"\d+", text)
    return int(m.group()) if m else 0


def pick_column(df: pd.DataFrame, candidates: list[str], required: bool = False) -> str | None:
    def norm(text: str) -> str:
        return re.sub(r"[^a-z0-9]+", "", text.strip().lower())

    normalized = {norm(col): col for col in df.columns}
    for candidate in candidates:
        match = normalized.get(norm(candidate))
        if match is not None:
            return match

    if required:
        raise KeyError(f"Could not find required column. Tried: {candidates}")
    return None


def classify_status(status: object, deployment_date: object) -> tuple[bool, bool]:
    """Return (is_deployed, is_dev_or_pilot)."""
    status_text = str(status or "").strip().lower()
    date_text = str(deployment_date or "").strip().lower()
    combined = f"{status_text} {date_text}".strip()

    deployed_kw = [
        "deployed",
        "deploy",
        "live",
        "operational",
        "in use",
        "production",
        "rolled out",
    ]
    dev_kw = [
        "development",
        "in development",
        "dev",
        "pilot",
        "poc",
        "proof of concept",
        "trial",
        "testing",
        "planned",
        "plan",
        "commence",
    ]

    is_deployed = any(k in combined for k in deployed_kw)
    is_dev = any(k in combined for k in dev_kw)

    # If status is empty, infer minimally from deployment_date semantics.
    if not combined:
        return False, False

    return is_deployed, is_dev


def load_trusts_table() -> pd.DataFrame:
    return pd.read_csv(TRUSTS_CSV)


def build_synthesis_aggregates() -> pd.DataFrame:
    """Aggregate census rows per org_name to enrich the organisation table."""
    if not CENSUS_XLSX.exists():
        return pd.DataFrame(columns=["_org_norm"])

    syn = pd.read_excel(CENSUS_XLSX)
    if "exclude" in syn.columns:
        syn = syn[syn["exclude"].fillna("").astype(str).str.strip().isin(["", "0", "False", "false"])]

    for col in ["org_name", "canonical_ai_name", "canonical_status", "canonical_department", "clean_deployment_date", "source"]:
        if col not in syn.columns:
            syn[col] = pd.NA

    syn["org_name"] = syn["org_name"].astype(str).str.strip()
    syn["_org_norm"] = syn["org_name"].map(normalize_org_name)
    syn["canonical_status"] = syn["canonical_status"].astype(str).str.strip().str.lower()
    syn["source"] = syn["source"].fillna("FOI").astype(str).str.strip().str.lower()

    deployed_mask = syn["canonical_status"].isin(["deployed", "live", "operational"])
    dev_mask = syn["canonical_status"].isin(["in-development", "in development", "dev", "pilot", "trial", "planned"])
    
    # Organisation evidence = the FOI return, and records confirmed by both the
    # FOI return and public sources. "public source" = public-domain evidence only. Anything else
    # is a curation error.
    survey_sources = {"foi", "both"}
    unknown = set(syn["source"]) - survey_sources - {"public source"}
    if unknown:
        raise ValueError(f"Unrecognised source values in {CENSUS_XLSX.name}: {sorted(unknown)}")
    public_mask = syn["source"] == "public source"
    foi_mask = syn["source"].isin(survey_sources)

    def join_uniq(values: pd.Series) -> str:
        seen = sorted({str(v).strip() for v in values if pd.notna(v) and str(v).strip()})
        return " | ".join(seen)

    def join_uniq_split(values: pd.Series) -> str:
        items: set[str] = set()
        for v in values:
            if pd.isna(v):
                continue
            text = str(v).strip()
            if not text:
                continue
            parts = [part.strip() for part in text.split(",")]
            items.update(part for part in parts if part)
        return " | ".join(sorted(items))

    def first_date(values: pd.Series) -> str:
        dates = []
        for v in values:
            s = str(v).strip() if pd.notna(v) else ""
            if not s or s.lower() in {"nan", "none", "n/a", "dev"}:
                continue
            parsed = parse_clean_date(s)
            if pd.notna(parsed):
                dates.append(parsed)
        return min(dates).strftime("%Y-%m") if dates else ""

    groups = syn.groupby("_org_norm", as_index=False)
    agg_df = pd.DataFrame({"_org_norm": syn["_org_norm"].unique()})

    # Deployed counts
    d_foi = syn[deployed_mask & foi_mask].groupby("_org_norm").size().rename("num_deployed_foi")
    d_public = syn[deployed_mask & public_mask].groupby("_org_norm").size().rename("num_deployed_public")
    
    # Dev counts
    v_foi = syn[dev_mask & foi_mask].groupby("_org_norm").size().rename("num_dev_foi")
    v_public = syn[dev_mask & public_mask].groupby("_org_norm").size().rename("num_dev_public")

    departments = groups["canonical_department"].agg(join_uniq_split).rename(columns={"canonical_department": "departments_using_ai"})
    first_dates = (
        syn[deployed_mask]
        .groupby("_org_norm")["clean_deployment_date"]
        .agg(first_date)
        .rename("first_deployment_date_org")
    )

    out = agg_df.merge(d_foi, on="_org_norm", how="left")
    out = out.merge(d_public, on="_org_norm", how="left")
    out = out.merge(v_foi, on="_org_norm", how="left")
    out = out.merge(v_public, on="_org_norm", how="left")
    
    out = out.merge(departments, on="_org_norm", how="left")
    out = out.merge(first_dates, on="_org_norm", how="left")
    
    # Fill sub-counts with 0 to calculate totals
    for c in ["num_deployed_foi", "num_deployed_public", "num_dev_foi", "num_dev_public"]:
        out[c] = out[c].fillna(0).astype(int)
        
    out["num_deployed_observed"] = out["num_deployed_foi"] + out["num_deployed_public"]
    out["num_dev_observed"] = out["num_dev_foi"] + out["num_dev_public"]

    out["departments_using_ai"] = out["departments_using_ai"].fillna("")
    out["first_deployment_date_org"] = out["first_deployment_date_org"].fillna("")

    if INVENTORY_CSV.exists():
        cls = pd.read_csv(INVENTORY_CSV)
        merged = syn[["_org_norm", "canonical_ai_name"]].merge(
            cls[["canonical_ai_name", "nice_esf_group", "oecd_model_type"]],
            on="canonical_ai_name",
            how="left",
        )
        for col, name in [("nice_esf_group", "nice_esf_groups_present"),
                          ("oecd_model_type", "oecd_model_types_present")]:
            present = merged.groupby("_org_norm")[col].agg(join_uniq).rename(name)
            out = out.merge(present, on="_org_norm", how="left")
            out[name] = out[name].fillna("")
    return out


def build_response_rows() -> list[dict]:
    rows: list[dict] = []
    for json_path in sorted(RESULTS_DIR.glob("*.json")):
        data = json.loads(json_path.read_text(encoding="utf-8"))

        org_name = org_name_from_stem(json_path.stem)

        systems = data.get("q1_3_ai_system_info")
        num_deployed_table = 0
        num_dev_table = 0

        if isinstance(systems, list) and systems:
            for system in systems:
                if not isinstance(system, dict):
                    continue
                deployed, dev = classify_status(
                    system.get("status"),
                    system.get("deployment_date"),
                )
                num_deployed_table += int(deployed)
                num_dev_table += int(dev)

        foi_deployed_raw = data.get("q1_2_how_many_ai_systems_deployed")
        foi_in_dev_raw = data.get("q1_1_how_many_ai_systems_in_development")

        foi_deployed = int_from_any(foi_deployed_raw) if foi_deployed_raw is not None else None
        if foi_deployed is None or (isinstance(foi_deployed_raw, str) and not foi_deployed_raw.strip()):
            foi_deployed = num_deployed_table

        foi_in_dev = int_from_any(foi_in_dev_raw) if foi_in_dev_raw is not None else None
        if foi_in_dev is None or (isinstance(foi_in_dev_raw, str) and not foi_in_dev_raw.strip()):
            foi_in_dev = num_dev_table

        row = {
            "org_name": org_name,
            "foi_deployed": foi_deployed,
            "foi_in_dev": foi_in_dev,
            "patient_data_used_for_training_raw": data.get(
                "q2_1_was_any_local_patient_data_used_for_training"
            ),
            "patient_data_used_for_training_text": data.get(
                "q2_1_was_any_local_patient_data_used_for_training_extra"
            ),
            "patient_data_collected_for_training_raw": data.get(
                "q2_2_is_any_patient_data_collected_specifically_for_training"
            ),
            "patient_data_collected_for_training_text": data.get(
                "q2_2_is_any_patient_data_collected_specifically_for_training_extra"
            ),
            "patient_data_shared_with_third_parties_raw": data.get(
                "q2_3_do_you_share_or_plan_to_share_any_patient_data_with_third_party_developers"
            ),
            "patient_data_shared_with_third_parties_text": data.get(
                "q2_3_do_you_share_or_plan_to_share_any_patient_data_with_third_party_developers_extra"
            ),
            "public_engagement_before_deployment_raw": data.get(
                "q4_1_was_any_patient_public_engagement_undertaken_before_deployment_of_the_ai_system"
            ),
            "public_engagement_before_deployment_text": data.get(
                "q4_1_was_any_patient_public_engagement_undertaken_before_deployment_of_the_ai_system_extra"
            ),
            "public_engagement_ongoing_raw": data.get(
                "q4_2_is_there_any_ongoing_patient_public_engagement_input_into_the_use_of_ai_within_your_organisation"
            ),
            "public_engagement_ongoing_text": data.get(
                "q4_2_is_there_any_ongoing_patient_public_engagement_input_into_the_use_of_ai_within_your_organisation_extra"
            ),
            "ai_system_responsibility_raw": data.get(
                "q5_1_who_has_responsibility_for_the_ai_systems_being_using"
            ),
            "ai_policy_use_raw": data.get("q5_2_governance_policy_for_use_of_ai"),
            "ai_policy_use_text": data.get("q5_2_governance_policy_for_use_of_ai_extra"),
            "ai_policy_evaluation_raw": data.get(
                "q5_3_governance_policy_for_ongoing_evaluation_of_ai_model_performance"
            ),
            "ai_policy_evaluation_text": data.get(
                "q5_3_governance_policy_for_ongoing_evaluation_of_ai_model_performance_extra"
            ),
            "ai_policy_bias_monitoring_raw": data.get(
                "q5_4_governance_policy_for_monitoring_for_bias_in_ai_system"
            ),
            "ai_policy_bias_monitoring_text": data.get(
                "q5_4_governance_policy_for_monitoring_for_bias_in_ai_system_extra"
            ),
        }
        rows.append(row)

    return rows


_RESPONSIBILITY_PATTERNS = [
    # CCIO / CMIO
    r"\bccio\b|\bcmio\b|chief\s+clinical\s+information\s+officer"
    r"|chief\s+medical\s+information\s+officer",
    # CIO / CDO
    r"\bcio\b|\bcdio\b|\bcdo\b"
    r"|chief\s+(digital\s+)?information\s+officer"
    r"|chief\s+digital\s+(information\s+|innovation\s+)?officer"
    r"|chief\s+digital\s+officer"
    r"|chief\s+\w[\w,\s]*\s+digital\s+\w+\s+officer"
    r"|chief\s+strategy.*digital.*officer",
    # clinical or information-asset role
    r"clinical\s+(lead|director|specialist|team\b)|specialty\s+lead"
    r"|service\s+lead|departmental\s+lead|lead\s+clinician"
    r"|lead\s+radiolog|medical\s+director|chief\s+medical\s+officer|\bcmo\b"
    r"|caldicott\s+guardian|\bsiro\b"
    r"|information\s+asset\s+(owner|administrator)|\biao\b"
    r"|clinical\s+imaging|radiology\s+(clinical\s+)?director"
    r"|radiology\s+(department|service|&)|radiology\s+and\s+lung"
    r"|lung\s+screening\s+service|stroke\s+service"
    r"|head\s+of\s+radiotherapy|deputy\s+head\s+of"
    r"|head\s+of\s+information\s+governance"
    r"|care\s+group\s+lead|group\s+lead",
    # digital / IT function
    r"digital\s+(services|team|function|department|health\s+&|health\s+and)"
    r"|it\s+(team|department|director|systems?\s+manager)"
    r"|systems?\s+manager\b|data\s+science\s+team"
    r"|informatics|health\s+informatics"
    r"|digital\s+and\s+(estates|information)"
    r"|information\s+security\s+officer|director\s+of\s+(it|digital)"
    r"|deputy\s+director.*digital|director.*digital\s+health"
    r"|information\s+governance\s+department|\big\s+department"
    r"|digital\s+function",
    # committee or board
    r"steering\s+group|ai\s+(committee|group|steering|oversight|ethics|strategy)"
    r"|governance\s+(committee|group|board)|ethics\s+committee"
    r"|\bigsg\b|digital\s+(board|senior\s+leadership)"
    r"|management\s+board|ai\s+oversight\s+group"
    r"|ai\s+evaluation\s+panel|data\s+security.*group"
    r"|digital.*initiatives.*governance\s+group"
    r"|digital.*technology\s+board|programme\s+board"
    r"|ai\s+(&|and)\s+automation\s+(steering|group)"
    r"|health.*care\s+strategy\s+board|strategy\s+board",
    # vendor or national body
    r"\bvendor\b|\bsupplier\b"
    r"|national\s+services\s+scotland|\bnss\b"
    r"|nhse\s+(responsible|leads|manages|managed)"
    r"|3rd\s+party\s+provider|third.party\s+provider"
    r"|^\s*nhse\s*\.?\s*$",
    # end users
    r"\bend.users?\b|individual\s+clinician|\busers?\b",
]
_WITHHELD = (
    r"section\s+\d+|s\s*\.\s*\d+\s*\(|foia\s+exemption"
    r"|commercially\s+sensitive|personal\s+data.*exempt"
    r"|exempt.*personal\s+data|information.*exempt.*foia"
    r"|\bconfidential\b"
)


def classify_responsibility(value: object) -> str:
    """1 if the free-text answer to "who is responsible for AI systems" names a
    role, team, committee, vendor or the end users; 0 if it is withheld,
    "not held"/"unknown", or names none of these; NA if blank (unanswered)."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return pd.NA
    text = str(value).strip()
    if not text:
        return pd.NA
    if re.search(_WITHHELD, text, re.IGNORECASE):
        return "0"
    if re.search(r"\bunknown\b|information\s+not\s+held|not\s+held", text, re.IGNORECASE):
        return "0"
    return "1" if any(re.search(pat, text, re.IGNORECASE) for pat in _RESPONSIBILITY_PATTERNS) else "0"


def apply_no_ai_rule(df: pd.DataFrame) -> pd.DataFrame:
    """Score blank responsibility and policy answers 0 for responders whose FOI
    reply reported no deployed AI system: with no AI in use there is no named
    responsibility and no AI policy. PPI answers are left blank, since
    engagement before deployment does not apply to an organisation that has
    not deployed."""
    syn = pd.read_excel(CENSUS_XLSX)
    syn = syn[syn["exclude"].fillna("").astype(str).str.strip().isin(["", "0", "False", "false"])]
    reported = syn[syn["canonical_status"].eq("deployed") & syn["source"].isin(REPLY_SOURCES)]
    deployers = set(reported["org_name"].map(normalize_org_name))
    no_ai = df["response_received"] & ~df["_org_norm"].isin(deployers)
    for col in NO_AI_RULE_LABELS:
        df[col] = df[col].where(df[col].notna() | ~no_ai, "0")
    return df


def main() -> None:
    response_rows = build_response_rows()
    response_df = pd.DataFrame(response_rows).sort_values("org_name").reset_index(drop=True)
    response_df["org_name"] = response_df["org_name"].astype(str).str.strip()

    response_df["_org_norm"] = response_df["org_name"].map(normalize_org_name)
    # Keep one row per organisation name after normalization.
    response_df = response_df.drop_duplicates(subset=["_org_norm"], keep="first")

    response_cols = [
        "_org_norm",
        "foi_deployed",
        "foi_in_dev",
        "patient_data_used_for_training_raw",
        "patient_data_used_for_training_text",
        "patient_data_collected_for_training_raw",
        "patient_data_collected_for_training_text",
        "patient_data_shared_with_third_parties_raw",
        "patient_data_shared_with_third_parties_text",
        "public_engagement_before_deployment_raw",
        "public_engagement_before_deployment_text",
        "public_engagement_ongoing_raw",
        "public_engagement_ongoing_text",
        "ai_system_responsibility_raw",
        "ai_policy_use_raw",
        "ai_policy_use_text",
        "ai_policy_evaluation_raw",
        "ai_policy_evaluation_text",
        "ai_policy_bias_monitoring_raw",
        "ai_policy_bias_monitoring_text",
    ]

    trusts_df = load_trusts_table()
    trusts_df = trusts_df.copy()

    full_col = pick_column(trusts_df, ["org_name", "Full trust list"], required=True)
    location_col = pick_column(trusts_df, ["location", "Location"])
    trust_type_col = pick_column(trusts_df, ["trust_type", "trust type", "Hospital type"])
    trust_rank_col = pick_column(trusts_df, ["trust_rank", "trust rank"])

    org_base_df = pd.DataFrame(
        {
            "org_name": trusts_df[full_col].astype(str).str.strip(),
            "location": trusts_df[location_col] if location_col else pd.NA,
            "trust_type": trusts_df[trust_type_col] if trust_type_col else pd.NA,
            "trust_rank": trusts_df[trust_rank_col] if trust_rank_col else pd.NA,
            "postcode": trusts_df["postcode"].astype(str).str.strip().str.upper(),
        }
    )
    org_base_df["_org_norm"] = org_base_df["org_name"].map(normalize_org_name)
    # England trusts take the postcode in the ODS etr/ect extracts (column 9);
    # surveyed_organisations.csv supplies it where there is no ODS code (devolved nations).
    ods = dl.load_ods().drop_duplicates("ods_code").set_index("ods_code")["ods_postcode"]
    ods_pc = dl.build_ods_crosswalk(org_base_df)["ods_code"].map(ods).str.strip().str.upper()
    org_base_df["postcode"] = ods_pc.fillna(org_base_df["postcode"])
    # Analyses read coordinates from the shipped cache only. A postcode not in it
    # stops the build here; --online fetches it from postcodes.io into the cache.
    coords = dl.postcodes_to_latlon(org_base_df["postcode"].tolist(), offline_only="--online" not in sys.argv)
    missing = sorted(set(org_base_df["postcode"].map(dl._normalise_pc)) - set(coords) - {""})
    if missing:
        raise SystemExit(f"postcodes not in {dl.POSTCODE_CACHE.name}: {missing}; "
                         "rerun with --online to fetch them from postcodes.io")
    left_join_df = org_base_df.merge(response_df[response_cols], on="_org_norm", how="left")
    left_join_df["response_received"] = left_join_df["_org_norm"].isin(set(response_df["_org_norm"]))

    # A "yes" that is not in place yet counts as no.
    not_yet = ["draft", "in development", "being developed", "being drafted",
               "being ratified", "being finalised", "being finalized", "planned",
               "not yet", "awaiting"]

    def derive_label_from_raw(value: object) -> str | pd.NA:
        """Derive a 0/1 label from a raw questionnaire answer.

        1 only for an answer that is yes now: True, or text that begins "yes"
        without a not-yet qualifier ("Yes (in draft)", "being ratified").
        Anything else that was answered -- no, unknown, in development, or free
        text that is not a clear yes -- is 0. Unanswered is NA.

        The answer is read from its start. An earlier version matched markers
        such as "n" anywhere in the text, which labelled any answer containing
        that letter 0, e.g. "Yes (clinical only)". "N/A" stays 0, as before.
        """
        if value is None or value is pd.NA or (isinstance(value, float) and pd.isna(value)):
            return pd.NA
        if isinstance(value, bool):
            return "1" if value else "0"
        if isinstance(value, (int, float)):
            try:
                return "1" if int(value) == 1 else "0"
            except Exception:
                return "0"
        text = str(value).strip().lower()
        if not text or text in {"<na>", "nan"}:
            return pd.NA
        if re.match(r"^(yes|true|y)\b", text) or text == "1":
            return "0" if any(k in text for k in not_yet) else "1"
        return "0"

    label_sources = {
        "patient_data_used_for_training_raw": "patient_data_used_for_training_label",
        "patient_data_collected_for_training_raw": "patient_data_collected_for_training_label",
        "patient_data_shared_with_third_parties_raw": "patient_data_shared_with_third_parties_label",
        "public_engagement_before_deployment_raw": "public_engagement_before_deployment_label",
        "public_engagement_ongoing_raw": "public_engagement_ongoing_label",
        "ai_policy_use_raw": "ai_policy_use_label",
        "ai_policy_evaluation_raw": "ai_policy_evaluation_label",
        "ai_policy_bias_monitoring_raw": "ai_policy_bias_monitoring_label",
    }
    for raw_col, label_col in label_sources.items():
        if raw_col in left_join_df.columns:
            # Always recalculate labels to ensure they are binary 0/1
            left_join_df[label_col] = left_join_df[raw_col].map(derive_label_from_raw)
    left_join_df["ai_system_responsibility_label"] = (
        left_join_df["ai_system_responsibility_raw"].map(classify_responsibility)
        .where(left_join_df["response_received"], pd.NA)
    )

    left_join_df = apply_no_ai_rule(left_join_df)

    def has_policy_label(value: object) -> bool:
        if pd.isna(value):
            value = ""
        text = str(value).strip().lower()
        return text == "1"

    left_join_df["governance_score"] = (
        left_join_df["ai_policy_use_label"].map(has_policy_label).astype(int)
        + left_join_df["ai_policy_evaluation_label"].map(has_policy_label).astype(int)
        + left_join_df["ai_policy_bias_monitoring_label"].map(has_policy_label).astype(int)
    )
    # A responder that answered none of the three policy questions is blank, not 0.
    policy_labels = left_join_df[["ai_policy_use_label", "ai_policy_evaluation_label",
                                  "ai_policy_bias_monitoring_label"]]
    unanswered = policy_labels.apply(
        lambda col: col.isna() | col.astype(str).str.strip().isin(["", "<NA>", "nan"])).all(axis=1)
    left_join_df["governance_score"] = left_join_df["governance_score"].astype("Int64").mask(
        unanswered & left_join_df["response_received"])

    syn_agg = build_synthesis_aggregates()
    if not syn_agg.empty:
        left_join_df = left_join_df.merge(syn_agg, on="_org_norm", how="left")
        
        observed_cols = [
            "num_deployed_foi", "num_deployed_public", "num_deployed_observed",
            "num_dev_foi", "num_dev_public", "num_dev_observed"
        ]
        
        for col in observed_cols:
            if col in left_join_df.columns:
                left_join_df[col] = left_join_df[col].fillna(0).astype(int)

        # Blank out observed counts if no response and no observations
        mask_blank = (
            (left_join_df["response_received"] == False) & 
            (left_join_df["num_deployed_observed"] == 0) & 
            (left_join_df["num_dev_observed"] == 0)
        )
        for col in observed_cols:
            if col in left_join_df.columns:
                left_join_df.loc[mask_blank, col] = pd.NA

        for col, fill in [
            ("departments_using_ai", ""),
            ("first_deployment_date_org", ""),
            ("nice_esf_groups_present", ""),
            ("oecd_model_types_present", ""),
        ]:
            if col in left_join_df.columns:
                left_join_df[col] = left_join_df[col].fillna(fill)

    def count_to_bool_na(val: object) -> bool | pd.NA:
        if pd.isna(val):
            return pd.NA
        try:
            return bool(int(float(val)) >= 1)
        except (ValueError, TypeError):
            return pd.NA

    left_join_df["has_ai"] = left_join_df["num_deployed_observed"].map(count_to_bool_na)
    left_join_df["has_dev_ai"] = left_join_df["num_dev_observed"].map(count_to_bool_na)

    # FOI outcome per organisation (2_tables/inputs/surveyed_organisations.csv):
    # refused (Y) and the coded reason; no reply is a refusal with reason "No response".
    foi = load_trusts_table()
    foi["_org_norm"] = foi["org_name"].map(normalize_org_name)
    left_join_df = left_join_df.merge(
        foi[["_org_norm", "foi_reply_received", "foi_refused", "refusal_reason"]],
        on="_org_norm", how="left", validate="one_to_one",
    )

    ordered_cols = [
        "org_name",
        "location",
        "postcode",
        "trust_type",
        "trust_rank",
        "foi_reply_received",
        "response_received",
        "foi_refused",
        "refusal_reason",
        "governance_score",
        "has_ai",
        "has_dev_ai",
        "foi_deployed",
        "foi_in_dev",
        "num_deployed_foi",
        "num_deployed_public",
        "num_deployed_observed",
        "num_dev_foi",
        "num_dev_public",
        "num_dev_observed",
        "first_deployment_date_org",
        "departments_using_ai",
        "nice_esf_groups_present",
        "oecd_model_types_present",
        "patient_data_used_for_training_raw",
        "patient_data_used_for_training_text",
        "patient_data_used_for_training_label",
        "patient_data_collected_for_training_raw",
        "patient_data_collected_for_training_text",
        "patient_data_collected_for_training_label",
        "patient_data_shared_with_third_parties_raw",
        "patient_data_shared_with_third_parties_text",
        "patient_data_shared_with_third_parties_label",
        "public_engagement_before_deployment_raw",
        "public_engagement_before_deployment_text",
        "public_engagement_before_deployment_label",
        "public_engagement_ongoing_raw",
        "public_engagement_ongoing_text",
        "public_engagement_ongoing_label",
        "ai_system_responsibility_raw",
        "ai_system_responsibility_label",
        "ai_policy_use_raw",
        "ai_policy_use_text",
        "ai_policy_use_label",
        "ai_policy_evaluation_raw",
        "ai_policy_evaluation_text",
        "ai_policy_evaluation_label",
        "ai_policy_bias_monitoring_raw",
        "ai_policy_bias_monitoring_text",
        "ai_policy_bias_monitoring_label",
    ]
    for col in ordered_cols:
        if col not in left_join_df.columns:
            left_join_df[col] = pd.NA
    left_join_df = left_join_df[ordered_cols]

    int_cols = [
        "trust_rank",
        "governance_score",
        "foi_deployed",
        "foi_in_dev",
        "num_deployed_foi",
        "num_deployed_public",
        "num_deployed_observed",
        "num_dev_foi",
        "num_dev_public",
        "num_dev_observed",
        "patient_data_used_for_training_label",
        "patient_data_collected_for_training_label",
        "patient_data_shared_with_third_parties_label",
        "public_engagement_before_deployment_label",
        "public_engagement_ongoing_label",
        "ai_system_responsibility_label",
        "ai_policy_use_label",
        "ai_policy_evaluation_label",
        "ai_policy_bias_monitoring_label",
    ]
    for col in int_cols:
        if col in left_join_df.columns:
            left_join_df[col] = pd.to_numeric(left_join_df[col], errors="coerce").astype("Int64")

    left_join_df.to_csv(ORGANISATION_DATA_CSV, index=False)

    print("Responded organisations rows:", len(response_df))
    print("Surveyed organisations rows:", len(trusts_df))
    print("Left-join rows:", len(left_join_df))
    print("Wrote:")
    print(" -", ORGANISATION_DATA_CSV)


if __name__ == "__main__":
    main()
