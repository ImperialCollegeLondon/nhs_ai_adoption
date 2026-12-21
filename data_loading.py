"""Shared data loading and derived tables for the analysis and figure scripts.

Loads the census and organisation tables, and adds helpers for vendor,
department and trust-type analysis, plus a cached postcode to latitude and
longitude lookup.
"""
from __future__ import annotations

import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd

import sys  # noqa: E402
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "paths.py").exists())))
import paths  # noqa: E402
OUT = paths.OUTPUT
ORG_CSV = paths.TABLES_OUT / "organisation_data.csv"
SYN_XLSX = paths.CENSUS
# Reference datasets from outside this project, all under 4_external/.
EXTERNAL_DIR = paths.EXTERNAL
POSTCODE_CACHE = paths.EXTERNAL / "postcodes" / "postcode_latlon_cache.json"

PLOT_DATE_MIN = pd.Timestamp("2016-01-01")
PLOT_DATE_MAX = pd.Timestamp("2026-01-01")


# ---------- disk cache for slow, fixed inputs ----------

CACHE_DIR = paths.ROOT / ".cache" / "data_loading"


def disk_cache(*inputs: Path):
    """Cache a function's DataFrame result on disk until its inputs change.

    For slow reads of external files that rarely change (boundary overlays,
    large workbooks). The key covers each input file's size and modification
    time, the call's arguments, and the source of the module that defines the
    function, so editing the code or replacing a file rebuilds the result.
    Set NO_DISK_CACHE=1 to bypass. The cache lives in .cache/ (not in git).
    """
    import functools
    import hashlib
    import inspect
    import os

    def deco(fn):
        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            if os.environ.get("NO_DISK_CACHE"):
                return fn(*args, **kwargs)
            files = [Path(p) for p in inputs] + [Path(a) for a in args if isinstance(a, Path)]
            stamp = [(p.as_posix(), p.stat().st_size, p.stat().st_mtime_ns) for p in files]
            src = Path(inspect.getsourcefile(fn)).read_bytes()
            key = hashlib.sha1(repr((stamp, args, sorted(kwargs.items()))).encode() + src).hexdigest()[:16]
            f = CACHE_DIR / f"{fn.__module__}.{fn.__name__}-{key}.pkl"
            if f.exists():
                return pd.read_pickle(f)
            out = fn(*args, **kwargs)
            CACHE_DIR.mkdir(parents=True, exist_ok=True)
            for old in CACHE_DIR.glob(f"{fn.__module__}.{fn.__name__}-*.pkl"):
                old.unlink()
            out.to_pickle(f)
            return out
        return wrapper
    return deco


# ---------- name / date normalisation ----------

def normalize_org_name(value: object) -> str:
    text = str(value or "").strip().lower()
    text = text.replace("&", " and ")
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


from date_utils import parse_clean_date  # noqa: E402

# Year-only dates are placed at 1 July; see 2_tables/date_utils.py.
parse_date_value = parse_clean_date


# ---------- loaders ----------

def load_synthesis(path: Path = SYN_XLSX) -> pd.DataFrame:
    syn = pd.read_excel(path)
    if "exclude" in syn.columns:
        syn = syn[syn["exclude"].fillna("").astype(str).str.strip().isin(["", "0", "False", "false"])]
    for col in ["org_name", "canonical_status", "clean_deployment_date",
                "canonical_vendor", "canonical_ai_name", "canonical_department",
                "creator_type", "setting"]:
        if col not in syn.columns:
            syn[col] = pd.NA
    syn["org_name"] = syn["org_name"].astype(str).str.strip()
    syn["_org_norm"] = syn["org_name"].map(normalize_org_name)
    syn["canonical_status"] = syn["canonical_status"].astype(str).str.strip().str.lower()
    syn["setting"] = syn["setting"].astype(str).str.strip().str.lower()
    syn["_dt"] = syn["clean_deployment_date"].apply(parse_date_value)
    return syn


def deployed_mask(syn: pd.DataFrame) -> pd.Series:
    return syn["canonical_status"].isin(["deployed", "live", "operational"])


def dev_mask(syn: pd.DataFrame) -> pd.Series:
    return syn["canonical_status"].isin(
        ["in-development", "in development", "dev", "pilot", "trial", "planned"]
    )


def _bool_series(s: pd.Series) -> pd.Series:
    if s.dtype == object:
        return s.map(lambda x: str(x).strip().lower() in ("true", "1", "yes"))
    return s.fillna(False).astype(bool)


def yes(s: pd.Series) -> pd.Series:
    """True where a yes/no column reads true, 1 or yes."""
    return s.astype(str).str.strip().str.lower().isin(["true", "1", "yes"])


def load_org_buckets(path: Path = ORG_CSV) -> dict:
    org = pd.read_csv(path)
    resp = _bool_series(org["response_received"])
    has_ai = _bool_series(org["has_ai"]) if "has_ai" in org else pd.Series(False, index=org.index)
    has_dev = _bool_series(org["has_dev_ai"]) if "has_dev_ai" in org else pd.Series(False, index=org.index)
    dep_col = next((c for c in ("num_deployed_observed", "num_deployed_ai", "num_deployed_foi") if c in org), None)
    dev_col = next((c for c in ("num_dev_observed", "num_dev_ai", "num_dev_foi") if c in org), None)
    num_dep = (pd.to_numeric(org[dep_col], errors="coerce").fillna(0)
               if dep_col else pd.Series(0, index=org.index))
    num_dev = (pd.to_numeric(org[dev_col], errors="coerce").fillna(0)
               if dev_col else pd.Series(0, index=org.index))

    using_deployed = resp & ((num_dep >= 1) | has_ai)
    using_dev_only = resp & ~using_deployed & ((num_dev >= 1) | has_dev)
    not_using = resp & ~using_deployed & ~using_dev_only
    unknown_nr = ~resp

    org["_org_norm"] = org["org_name"].map(normalize_org_name)
    return {
        "org": org,
        "resp": resp,
        "using_deployed": using_deployed,
        "using_dev_only": using_dev_only,
        "not_using": not_using,
        "unknown_nr": unknown_nr,
        "n_total": len(org),
    }


# ---------- derived tables ----------

def explode_departments(syn: pd.DataFrame, col: str = "canonical_department") -> pd.DataFrame:
    """Return syn rows duplicated per department token. Drops NaN / blank."""
    s = syn[col].astype(str).str.split(",")
    out = syn.assign(_dept=s).explode("_dept")
    out["_dept"] = out["_dept"].astype(str).str.strip()
    out = out[~out["_dept"].isin(["", "nan", "None"])]
    return out


# ---------- postcode → lat/lon cache ----------

def _load_cache() -> dict:
    if POSTCODE_CACHE.exists():
        try:
            return json.loads(POSTCODE_CACHE.read_text())
        except Exception:
            return {}
    return {}


def _save_cache(cache: dict) -> None:
    POSTCODE_CACHE.write_text(json.dumps(cache))


def _normalise_pc(pc: str) -> str:
    if not pc or pd.isna(pc):
        return ""
    pc = str(pc).strip().upper().replace(" ", "")
    if len(pc) >= 4:
        pc = pc[:-3] + " " + pc[-3:]
    return pc


def _terminated_postcode(requests, pc: str) -> dict | None:
    """Coordinates of a retired postcode from postcodes.io, or None."""
    try:
        r = requests.get(f"https://api.postcodes.io/terminated_postcodes/{pc}",
                         timeout=15)
        return r.json().get("result") if r.status_code == 200 else None
    except Exception:  # noqa: BLE001 -- a failed fallback is just a miss
        return None


def postcodes_to_latlon(postcodes: list[str], offline_only: bool = True) -> dict[str, tuple[float, float]]:
    """Resolve UK postcodes via postcodes.io bulk endpoint, with on-disk cache.

    Offline by default: missing entries return no coords. With
    offline_only=False the misses are fetched from postcodes.io and cached
    (build_org_response_tables.py --online).
    """
    cache = _load_cache()
    out: dict[str, tuple[float, float]] = {}
    todo: list[str] = []
    for raw in postcodes:
        pc = _normalise_pc(raw)
        if not pc:
            continue
        if pc in cache and cache[pc] is not None:
            out[pc] = tuple(cache[pc])
        elif pc in cache and cache[pc] is None:
            continue  # known miss
        else:
            todo.append(pc)
    if todo and not offline_only:
        import requests
        for i in range(0, len(todo), 100):
            batch = todo[i:i+100]
            try:
                r = requests.post(
                    "https://api.postcodes.io/postcodes",
                    json={"postcodes": batch}, timeout=15,
                )
                if r.status_code == 200:
                    for entry in r.json().get("result", []):
                        q = entry.get("query")
                        res = entry.get("result")
                        if not (res and res.get("latitude") is not None):
                            # Retired postcodes drop out of the live lookup but
                            # keep their coordinates in the terminated one, and
                            # FOI-era head-office addresses are often retired.
                            res = _terminated_postcode(requests, q)
                        if res and res.get("latitude") is not None:
                            cache[q] = [res["latitude"], res["longitude"]]
                            out[q] = (res["latitude"], res["longitude"])
                        else:
                            cache[q] = None
            except Exception as e:
                print(f"postcode lookup failed: {e}")
                break
            time.sleep(0.05)
        _save_cache(cache)
    return out


# ---------- England acute league table ----------

# The league table (Q2 2025/26, published 11 Dec 2025: the edition closest to,
# and before, the January 2026 FOI cut-off) uses current trust names; several orgs in the FOI
# frame were named differently at the time of the request. Each of these resolves
# 1:1, so the alias map loses no rows.
LEAGUE_ALIASES = {
    "east and north hertfordshire nhs trust": "east and north hertfordshire teaching nhs trust",
    "homerton university hospital nhs foundation trust": "homerton healthcare nhs foundation trust",
    "kingston hospital nhs foundation trust": "kingston and richmond nhs foundation trust",
    "mid yorkshire hospitals nhs trust": "mid yorkshire teaching nhs trust",
    "royal surrey county hospital nhs foundation trust": "royal surrey nhs foundation trust",
    "south warwickshire nhs foundation trust": "south warwickshire university nhs foundation trust",
    "torbay and south devon health care nhs foundation trust": "torbay and south devon nhs foundation trust",
    "united lincolnshire hospitals nhs trust": "united lincolnshire teaching hospitals nhs trust",
    "west hertfordshire hospitals nhs trust": "west hertfordshire teaching hospitals nhs trust",
}

LEAGUE_XLSX = EXTERNAL_DIR / "league_table" / "england_acute_league_table_Q2_202526.xlsx"


def load_league_table(path: Path = LEAGUE_XLSX) -> pd.DataFrame:
    """England acute league table, keyed on the normalised trust name.

    `Score` is the composite NHS oversight score where LOWER is better
    (rank 1 == best). `Segment` is the 1-5 oversight segment.
    """
    lg = pd.read_excel(path)
    lg = lg.rename(columns={
        "Trust": "league_trust", "Trust type": "league_trust_type",
        "Segment": "segment", "Score": "league_score", "Rank": "league_rank",
    })
    lg["_org_norm"] = lg["league_trust"].map(normalize_org_name)
    return lg[["_org_norm", "league_trust", "league_trust_type",
               "segment", "league_score", "league_rank"]]


def attach_league_scores(org: pd.DataFrame) -> pd.DataFrame:
    """Left-join league-table score/segment onto the organisation frame."""
    lg = load_league_table()
    org = org.copy()
    if "_org_norm" not in org.columns:
        org["_org_norm"] = org["org_name"].map(normalize_org_name)
    org["_league_key"] = org["_org_norm"].replace(LEAGUE_ALIASES)
    return org.merge(lg, left_on="_league_key", right_on="_org_norm",
                     how="left", suffixes=("", "_lg")).drop(columns=["_org_norm_lg"],
                                                            errors="ignore")


INVENTORY_CSV = paths.TABLES_OUT / "ai_system_inventory.csv"


# ---------- per-region deployment time series ----------

# census carries a handful of organisation names that predate (or
# postdate) the spelling in organisation_data.csv. Without these the join drops
# their deployments silently. Each resolves 1:1.
#   St Helens and Knowsley merged into Mersey and West Lancashire in July 2023.
SYN_ORG_ALIASES = {
    "dudley group nhs foundation trust": "the dudley group nhs foundation trust",
    "newcastle upon tyne hospitals nhs foundation trust":
        "the newcastle upon tyne hospitals nhs foundation trust",
    "sandwell and west birmingham nhs trust":
        "sandwell and west birmingham hospitals nhs trust",
    "shrewsbury and telford hospital nhs trust":
        "the shrewsbury and telford hospital nhs trust",
    "south health and social care trust": "southern health and social care trust",
    "st helens and knowsley teaching hospitals nhs trust":
        "mersey and west lancashire teaching hospitals nhs trust",
    "west hertfordshire teaching hospitals nhs trust":
        "west hertfordshire hospitals nhs trust",
}

GEOJSON_DIR = EXTERNAL_DIR / "geojsons"


# ---------- adoption timing ----------

def impute_first_deploy(syn: pd.DataFrame, org_norms) -> pd.Series:
    """First deployment date per organisation, imputed where none is parseable.

    An organisation that reports deployed AI but
    gives no parseable date for any of it still adopted at some point, so
    dropping it would bias the curve toward late adoption. The stand-in is the
    earliest median deployment date across the models that organisation runs
    -- other trusts running the same tool are the best available evidence of
    when it became available -- and the median date over all deployments where
    even that is unavailable.

    Imputation is a real assumption, so the count is returned to the caller and
    the figures print it on the chart rather than hiding it.
    """
    dep = syn[deployed_mask(syn)]
    # Drop the undated rows BEFORE taking any median. groupby().median() on a
    # datetime column does not skip NaT: on an even-sized group it averages the
    # NaT sentinel into the answer and returns a perfectly valid-looking
    # timestamp in the 1850s. Two models hit this, and the organisation that
    # imputed off one of them was being plotted as adopting AI in 1851.
    dated = dep[dep["_dt"].notna()]
    known = dated.groupby("_org_norm")["_dt"].min()
    out = pd.Series(org_norms, index=org_norms).map(known)

    missing = [o for o in org_norms if pd.isna(out.get(o))
               and (dep["_org_norm"] == o).any()]
    if missing:
        overall = dated["_dt"].median()
        per_model = dated.groupby("canonical_ai_name")["_dt"].median()
        for o in missing:
            models = dep.loc[dep["_org_norm"] == o, "canonical_ai_name"].dropna()
            dts = [per_model[m] for m in models.unique()
                   if m in per_model.index and pd.notna(per_model[m])]
            out[o] = min(dts) if dts else overall
    # Nothing imputed should land outside the observed window; if it does, the
    # medians above went wrong again and the caller should not paper over it.
    imputed = out[out.index.isin(missing)]
    if len(imputed) and imputed.min() < dated["_dt"].min():
        raise ValueError(
            f"imputed first-deployment date {imputed.min():%Y-%m-%d} predates "
            f"every observed one ({dated['_dt'].min():%Y-%m-%d})")
    return out


# ---------- ODS codes, and the England-only reference data keyed on them ----------

ETR_CSV = EXTERNAL_DIR / "ods" / "etr.csv"          # NHS trusts
ECT_CSV = EXTERNAL_DIR / "ods" / "ect.csv"          # care trusts
BEDS_XLSX = EXTERNAL_DIR / "beds" / "Beds-Open-Overnight-Web_File-Q3-2025-26.xlsx"
DMA_XLSX = EXTERNAL_DIR / "digital_maturity" / "Digital+Maturity+Assessment+Results+Data+File+v2.xlsx"
IMD_LOOKUP = GEOJSON_DIR / "Index_of_Multiple_Deprivation_(Dec_2019)_Lookup_in_England.geojson"
LAD_GEOJSON = GEOJSON_DIR / "uk_local_authorities.geojson"

# The ODS extract is a snapshot; our FOI request used whatever each organisation
# called itself at the time. These 13 are the same body under a different name --
# mergers, "Teaching"/"University" gained or lost, or a successor code. Each was
# checked by hand against the ODS row rather than fuzzy-matched, because a
# wrong code here silently attaches another trust's beds and deprivation.
# Keys are ALREADY NORMALISED (normalize_org_name strips punctuation), so no
# commas or ampersands here -- an unnormalised key silently never matches.
ODS_ALIASES = {
    "east and north hertfordshire nhs trust": "RWH",
    "homerton university hospital nhs foundation trust": "RQX",
    # Kingston merged with Richmond in 2024; the FOI predates the merger.
    "kingston hospital nhs foundation trust": "RAX",
    "mid yorkshire hospitals nhs trust": "RXF",
    "royal surrey county hospital nhs foundation trust": "RA2",
    "south warwickshire nhs foundation trust": "RJC",
    "torbay and south devon health care nhs foundation trust": "RA9",
    "united lincolnshire hospitals nhs trust": "RWD",
    "university hospitals bristol and weston nhs foundation trust": "RA7",
    # RWW was Warrington and Halton's code before the rename.
    "warrington and halton teaching hospitals nhs foundation trust": "RWW",
    "west hertfordshire hospitals nhs trust": "RWG",
    "wrightington wigan and leigh nhs foundation trust": "RRF",
    "velindre university nhs trust": "RQF",
}

_ODS_COLS = ["ods_code", "ods_name", "national_grouping", "ha", "addr1", "addr2",
             "addr3", "town", "county", "ods_postcode", "open_date", "close_date",
             *[f"_c{i}" for i in range(15)]]


def load_ods() -> pd.DataFrame:
    """NHS trusts and care trusts from the ODS extracts, with normalised names."""
    frames = []
    for path in (ETR_CSV, ECT_CSV):
        d = pd.read_csv(path, header=None, names=_ODS_COLS, dtype=str)
        frames.append(d.assign(_src=path.stem))
    ods = pd.concat(frames, ignore_index=True)
    ods["_norm"] = ods["ods_name"].map(normalize_org_name)
    ods["_open"] = ods["close_date"].isna()
    return ods


def build_ods_crosswalk(org: pd.DataFrame | None = None) -> pd.DataFrame:
    """Attach an ODS code to every organisation we can.

    Two passes and no fuzzy matching: an exact normalised-name match, then the
    hand-checked ODS_ALIASES above. Devolved-nation organisations mostly have no
    ODS trust code at all -- Scottish boards, Welsh LHBs and NI trusts are not in
    these extracts -- so they come back unmatched by design, and every England-only
    analysis downstream has to drop them rather than pretend otherwise.

    Returns org with `ods_code` and `ods_match` ("name", "alias" or "" ).
    """
    bad = [k for k in ODS_ALIASES if normalize_org_name(k) != k]
    if bad:
        # An unnormalised key matches nothing and fails silently, which is how
        # Wrightington sat unmatched with a correct code already written down.
        raise ValueError(f"ODS_ALIASES keys must already be normalised: {bad}")
    if org is None:
        org = load_org_buckets()["org"]
    ods = load_ods()
    # An ODS code can appear once per file; prefer the open record if both.
    by_name = (ods.sort_values("_open", ascending=False)
                  .drop_duplicates("_norm").set_index("_norm")["ods_code"])

    out = org.copy()
    out["ods_code"] = out["_org_norm"].map(by_name)
    out["ods_match"] = np.where(out["ods_code"].notna(), "name", "")
    alias = out["_org_norm"].map(ODS_ALIASES)
    take = out["ods_code"].isna() & alias.notna()
    out.loc[take, "ods_code"] = alias[take]
    out.loc[take, "ods_match"] = "alias"

    dupes = out.loc[out["ods_code"].notna(), "ods_code"]
    if dupes.duplicated().any():
        bad = sorted(dupes[dupes.duplicated(keep=False)].unique())
        raise ValueError(f"ODS code assigned to more than one organisation: {bad}")
    return out


def load_beds(path: Path = BEDS_XLSX) -> pd.DataFrame:
    """Average daily available and occupied overnight beds, by trust (KH03).

    England only, and providers only -- the England total row and the blank
    spacer rows in the published sheet are dropped.
    """
    raw = pd.read_excel(path, sheet_name="NHS Trust by Sector", header=14)
    raw = raw.loc[:, ~raw.columns.astype(str).str.startswith("Unnamed")]
    raw.columns = [str(c).strip() for c in raw.columns]
    d = raw[raw["Org Code"].notna()].copy()
    cols = list(d.columns)
    # The sheet repeats Total / General & Acute / ... once for Available and
    # again for Occupied; pandas suffixes the second block ".1".
    avail = cols[cols.index("Total")]
    occ = next((c for c in cols if c.startswith("Total.")), None)
    out = pd.DataFrame({
        "ods_code": d["Org Code"].astype(str).str.strip(),
        "ods_name_beds": d["Org Name"].astype(str).str.strip(),
        "beds_available": pd.to_numeric(d[avail], errors="coerce"),
        "beds_general_acute": pd.to_numeric(d["General & Acute"], errors="coerce"),
    })
    if occ:
        out["beds_occupied"] = pd.to_numeric(d[occ], errors="coerce")
        out["occupancy_rate"] = out["beds_occupied"] / out["beds_available"]
    return out.dropna(subset=["beds_available"]).reset_index(drop=True)


def load_dma(path: Path = DMA_XLSX) -> pd.DataFrame:
    """2025 Digital Maturity Assessment, secondary-care providers.

    Pillar scores from the 2025 sheet, plus the 2024/2025 comparable overall
    scores. Keyed on provider NAME -- the published file carries no ODS code --
    so the caller joins it through the crosswalk.
    """
    pillars = pd.read_excel(path, sheet_name="SC - 2025 Pillar Summary", header=10)
    pillars = pillars.loc[:, ~pillars.columns.astype(str).str.startswith("Unnamed")]
    pillars = pillars[pillars["Provider"].notna()].copy()
    pillars.columns = [str(c).strip() for c in pillars.columns]

    overall = pd.read_excel(path, sheet_name="SC - 24 vs 25 Overall DMA", header=10)
    overall = overall.loc[:, ~overall.columns.astype(str).str.startswith("Unnamed")]
    overall = overall[overall["Provider"].notna()].copy()
    overall.columns = [str(c).strip() for c in overall.columns]
    overall = overall.rename(columns={"2025 Average": "dma_2025",
                                      "2024 Average": "dma_2024"})

    keep = ["Provider", "Region", "ICS", "Care Setting"]
    score_cols = [c for c in pillars.columns if c not in keep]
    # A provider assessed for more than one care setting (acute and community,
    # say) has a row per setting in BOTH sheets, so the join has to be on
    # provider AND setting; on provider alone it pairs every setting's pillars
    # with every setting's overall score.
    d = pillars[keep + score_cols].merge(
        overall[["Provider", "Care Setting", "dma_2025", "dma_2024"]],
        on=["Provider", "Care Setting"], how="outer")
    for c in [*score_cols, "dma_2025", "dma_2024"]:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d["_norm"] = d["Provider"].map(_dma_name)
    d["dma_pillar_mean"] = d[score_cols].mean(axis=1)
    d["dma_delta"] = d["dma_2025"] - d["dma_2024"]
    # One row per provider: the acute assessment where there is one, as every
    # organisation we surveyed is an acute provider.
    d["_acute"] = d["Care Setting"].astype(str).str.strip().eq("Acute")
    d = (d.sort_values("_acute", ascending=False).drop_duplicates("_norm")
          .drop(columns="_acute").rename(columns={"Care Setting": "dma_care_setting"}))
    return d.reset_index(drop=True)


def _dma_name(name: object) -> str:
    # One provider is written out as "... NATIONAL HEALTH SERVICE TRUST".
    return normalize_org_name(re.sub(r"(?i)national health service", "NHS", str(name)))


def attach_dma(d: pd.DataFrame, cols: list[str] | None = None) -> pd.DataFrame:
    """Left-join the DMA scores onto a frame with `ods_code` and `_org_norm`.

    DMA carries no ODS code, so it joins on name: the ODS extract's current
    name first, which usually matches DMA's, then our FOI-era name, which
    catches trusts whose ODS record has since been renamed ("Teaching" added)
    or reused by a successor body.
    """
    dma = load_dma()
    cols = cols or ["dma_2025", "dma_2024", "dma_delta", "dma_pillar_mean", "dma_care_setting"]
    table = dma.set_index("_norm")[cols]
    ods_names = load_ods().drop_duplicates("ods_code").set_index("ods_code")["_norm"]
    d = d.copy()
    d["_ods_norm"] = d["ods_code"].map(ods_names)
    key = d["_ods_norm"].where(d["_ods_norm"].isin(table.index), d["_org_norm"])
    key = key.where(key.isin(table.index))
    for c in cols:
        d[c] = key.map(table[c])
    d["dma_match"] = np.where(key.isna(), "",
                              np.where(key == d["_ods_norm"], "ods name", "foi name"))
    return d


@disk_cache(IMD_LOOKUP)
def load_imd_by_lad(path: Path = IMD_LOOKUP) -> pd.DataFrame:
    """IMD 2019 summarised from LSOA to Local Authority District.

    IMD19 in the lookup is the LSOA's national rank, 1 = most deprived of 32,844.
    Two LAD summaries come out of it, because they answer different questions:

      imd_mean_rank    the average rank of the LAD's LSOAs -- "how deprived is
                       this district overall";
      pct_most_deprived  the share of its LSOAs in the national most-deprived
                       decile -- "how much concentrated deprivation is in it".

    A district can be middling on the first and high on the second, which is
    exactly the case an equity analysis cares about.
    """
    import geopandas as gpd

    lsoa = gpd.read_file(path, ignore_geometry=True)
    lsoa["IMD19"] = pd.to_numeric(lsoa["IMD19"], errors="coerce")
    n = lsoa["IMD19"].max()
    cut = n / 10.0
    g = lsoa.groupby(["LAD19CD", "LAD19NM"])["IMD19"]
    out = pd.DataFrame({
        "imd_mean_rank": g.mean(),
        "n_lsoa": g.size(),
        "pct_most_deprived": 100 * g.apply(lambda s: (s <= cut).mean()),
    }).reset_index()
    # Decile of the LAD itself: 1 = the tenth of districts with the lowest mean
    # rank, i.e. the most deprived.
    out["imd_lad_decile"] = pd.qcut(out["imd_mean_rank"], 10, labels=range(1, 11)
                                    ).astype(int)
    return out


# LAD polygon names that the 2019 IMD lookup spells differently. The polygon
# file predates the 2019 district mergers in Dorset, Suffolk and Somerset.
LAD_NAME_ALIASES = {
    "Bournemouth": "Bournemouth, Christchurch and Poole",
    "Poole": "Bournemouth, Christchurch and Poole",
    "Christchurch": "Bournemouth, Christchurch and Poole",
    "East Dorset": "Dorset", "North Dorset": "Dorset",
    "West Dorset": "Dorset", "Weymouth and Portland": "Dorset",
    "Purbeck": "Dorset",
    "Suffolk Coastal": "East Suffolk", "Waveney": "East Suffolk",
    "Forest Heath": "West Suffolk", "St Edmundsbury": "West Suffolk",
    "Shepway": "Folkestone and Hythe",
    "Taunton Deane": "Somerset West and Taunton",
    "West Somerset": "Somerset West and Taunton",
}


@disk_cache(LAD_GEOJSON)
def lad_polygons():
    """Local Authority District polygons (name, geometry), WGS84."""
    import geopandas as gpd
    return gpd.read_file(LAD_GEOJSON)[["name", "geometry"]]


def assign_org_lads(org: pd.DataFrame | None = None) -> pd.DataFrame:
    """Point-in-polygon each organisation's main site into a Local Authority District.

    This is the organisation's REGISTERED ADDRESS, not its catchment. A trust
    serves an area far wider than the district its head office sits in, and two
    trusts in the same district can serve quite different populations. Every
    deprivation number downstream inherits that limitation, and none of it
    should be read as "the deprivation of this trust's patients".

    Coordinates come from the postcode cache built for the choropleths; nothing
    is geocoded here, so this works with no network.
    """
    import geopandas as gpd
    from shapely.geometry import Point

    if org is None:
        org = load_org_buckets()["org"]
    coords = postcodes_to_latlon(org["postcode"].dropna().astype(str).tolist(),
                                 offline_only=True)
    pcs = org["postcode"].astype(str).map(_normalise_pc)
    latlon = pcs.map(lambda p: coords.get(p))

    lad = lad_polygons()
    pts = gpd.GeoDataFrame(
        {"_i": org.index},
        geometry=[Point(ll[1], ll[0]) if isinstance(ll, (list, tuple)) else None
                  for ll in latlon],
        crs="EPSG:4326")
    hit = gpd.sjoin(pts[pts.geometry.notna()], lad, how="left",
                    predicate="within")[["_i", "name"]]

    out = org.copy()
    out["lad_name_raw"] = out.index.map(hit.set_index("_i")["name"].to_dict())
    out["lad_name"] = out["lad_name_raw"].replace(LAD_NAME_ALIASES)
    return out


def england_panel() -> pd.DataFrame:
    """One row per English NHS trust, with everything the England analyses need.

    Adoption, ODS code, beds, Local-Authority deprivation and digital maturity,
    joined and counted once so the figures downstream cannot disagree about a
    denominator. Rows are trusts that (a) carry an ODS code and (b) appear in
    the KH03 bed return -- which is what "an English trust" means operationally
    here. Devolved-nation organisations are dropped, and the count of what was
    dropped travels with the frame in `.attrs`.
    """
    org = build_ods_crosswalk()
    org = assign_org_lads(org)
    org = org_latlon(org)
    org = attach_league_scores(org)
    n_all = len(org)

    beds = load_beds()
    imd = load_imd_by_lad()

    d = org[org["ods_code"].notna()].merge(beds, on="ods_code", how="left")
    d = d.merge(imd.rename(columns={"LAD19NM": "lad_name"}), on="lad_name",
                how="left")
    # ICB-average deprivation as well, as a sensitivity on the geography choice.
    d = d.merge(lad_to_icb()[["lad_name", "ICB26CD", "ICB26NM"]], on="lad_name",
                how="left")
    d = d.merge(load_imd_by_icb().drop(columns="ICB26NM"), on="ICB26CD", how="left")
    d = d.merge(lad_density()[["lad_name", "pop_density"]], on="lad_name",
                how="left")
    d = attach_dma(d)

    d["num_deployed_observed"] = pd.to_numeric(
        d["num_deployed_observed"], errors="coerce").fillna(0)
    d["deployed_per_1000_beds"] = np.where(
        d["beds_available"] > 0,
        1000 * d["num_deployed_observed"] / d["beds_available"], np.nan)

    d.attrs["n_all_orgs"] = n_all
    d.attrs["n_with_ods"] = len(d)
    d.attrs["n_with_beds"] = int(d["beds_available"].notna().sum())
    d.attrs["n_with_imd"] = int(d["imd_mean_rank"].notna().sum())
    d.attrs["n_with_dma"] = int(d["dma_2025"].notna().sum())
    d.attrs["n_with_icb_imd"] = int(d["icb_imd_mean"].notna().sum())
    return d


ICB_GEOJSON = GEOJSON_DIR / "England_ICB_April_2026_Boundaries.geojson"


@disk_cache(LAD_GEOJSON, ICB_GEOJSON)
def lad_to_icb() -> pd.DataFrame:
    """Assign each Local Authority District to the ICB holding most of its area.

    There is no LSOA-to-ICB lookup in the repo and no LSOA boundary file, so the
    chain runs LSOA -> LAD (the IMD lookup) -> ICB (this overlay). That is sound
    because LADs nest into ICBs almost exactly: the median district has 99.8 %
    of its area inside its assigned ICB, and the handful that do not are Welsh
    and Scottish districts touching the border, which carry no English IMD and
    drop out anyway.
    """
    import geopandas as gpd

    lad = gpd.read_file(LAD_GEOJSON)[["name", "geometry"]].to_crs(27700)
    icb = gpd.read_file(ICB_GEOJSON)[["ICB26CD", "ICB26NM", "geometry"]].to_crs(27700)
    lad["lad_area"] = lad.area
    ov = gpd.overlay(lad, icb, how="intersection")
    ov["part"] = ov.area
    ov["lad_name"] = ov["name"].replace(LAD_NAME_ALIASES)
    # Sum by the MERGED district name before picking a winner: several pre-2019
    # districts share one post-2019 name, and merging after this step fans the
    # LSOA join out and double-counts them.
    agg = ov.groupby(["lad_name", "ICB26CD", "ICB26NM"], as_index=False)["part"].sum()
    return (agg.sort_values("part", ascending=False)
               .drop_duplicates("lad_name")
               .reset_index(drop=True))


@disk_cache(IMD_LOOKUP, LAD_GEOJSON, ICB_GEOJSON)
def load_imd_by_icb(path: Path = IMD_LOOKUP) -> pd.DataFrame:
    """IMD 2019 averaged over every LSOA in an ICB.

    LSOAs are built to hold roughly equal populations (~1,500), so an unweighted
    mean over them is already close to population-weighted -- which is the one
    thing this measure has over the LAD-of-registered-address version.

    It is NOT a better predictor, and the sensitivity row in E2 says so. Pooling
    to 36 ICBs throws away about a third of the spread across trusts (SD 5218
    -> 3384) and collapses 100 distinct trust values to 33. Conceptually it is
    closer to a catchment; statistically it discriminates less.
    """
    import geopandas as gpd

    lsoa = gpd.read_file(path, ignore_geometry=True)
    lsoa["IMD19"] = pd.to_numeric(lsoa["IMD19"], errors="coerce")
    m = lsoa.merge(lad_to_icb()[["lad_name", "ICB26CD", "ICB26NM"]],
                   left_on="LAD19NM", right_on="lad_name", how="left",
                   validate="many_to_one")
    g = m.dropna(subset=["ICB26CD"]).groupby(["ICB26CD", "ICB26NM"])["IMD19"]
    return pd.DataFrame({"icb_imd_mean": g.mean(), "icb_n_lsoa": g.size()}).reset_index()


@disk_cache(LAD_GEOJSON, IMD_LOOKUP)
def lad_density() -> pd.DataFrame:
    """Population density per Local Authority District, from LSOA counts.

    No population file is needed. LSOAs are constructed to hold roughly equal
    populations (about 1,500 people), so the number of LSOAs in a district
    divided by its area is a direct proxy for how densely populated it is --
    and it is the standard ONS building block, not a guess.

    This is what stands in for a rural/urban classification here: the ONS
    Rural-Urban Classification is a separate download we do not have, and
    density is the variable underneath it in any case. Returned as people per
    square kilometre, logged by the caller (density spans three orders of
    magnitude, from the Highlands to Islington).
    """
    import geopandas as gpd

    lad = gpd.read_file(LAD_GEOJSON)[["name", "geometry"]].to_crs(27700)
    lad["lad_name"] = lad["name"].replace(LAD_NAME_ALIASES)
    area = lad.dissolve("lad_name").area.rename("area_km2") / 1e6

    lsoa = gpd.read_file(IMD_LOOKUP, ignore_geometry=True)
    n = lsoa.groupby("LAD19NM").size().rename("n_lsoa")
    d = pd.concat([area, n], axis=1).dropna()
    d["pop_density"] = 1500 * d["n_lsoa"] / d["area_km2"]
    return d.reset_index(names="lad_name")


def org_latlon(org: pd.DataFrame | None = None) -> pd.DataFrame:
    """Latitude and longitude of each organisation's registered address.

    Straight from the postcode cache the choropleths built, so this needs no
    network. Latitude is the north/south axis used in the geography model --
    a continuous measure, rather than a line drawn across England at whatever
    parallel happens to suit the result.
    """
    if org is None:
        org = load_org_buckets()["org"]
    coords = postcodes_to_latlon(org["postcode"].dropna().astype(str).tolist(),
                                 offline_only=True)
    pcs = org["postcode"].astype(str).map(_normalise_pc)
    ll = pcs.map(lambda p: coords.get(p))
    out = org.copy()
    out["lat"] = [x[0] if isinstance(x, (list, tuple)) else np.nan for x in ll]
    out["lon"] = [x[1] if isinstance(x, (list, tuple)) else np.nan for x in ll]
    return out


DEVOLVED_BEDS = EXTERNAL_DIR / "beds" / "devolved_nations_beds.csv"

# How each devolved nation's organisations name themselves, used to
# disambiguate a bed row whose stem is not unique on its own: "Northern" and
# "Western" each match an English trust, an NI trust and a Scottish board.
_NATION_MARK = {
    "Northern Ireland": "health and social care",
    "Scotland": "nhs ",
    "Wales": None,          # health boards plus Velindre; the stem is enough
}


def load_devolved_beds(path: Path = DEVOLVED_BEDS) -> pd.DataFrame:
    """Bed counts for the Scottish boards, Welsh LHBs and NI trusts.

    Matched to our organisations by distinctive stem within the nation, and
    every row must resolve to exactly one organisation or this raises -- a
    silent mis-match here would attach one board's beds to another.

    Built by 4_external/beds/prepare_devolved_beds.py from each nation's own
    publication: the average daily number of available beds, all specialties,
    for the latest period each publishes in full (Scotland Oct-Dec 2025, Wales
    2023-24, Northern Ireland 2022-23; see the `period` and `source` columns).
    England's KH03 is the same kind of measure for Q3 2025/26, but the periods
    and each nation's counting rules differ, so `beds_source` marks which is which.
    """
    d = pd.read_csv(path)
    org = load_org_buckets()["org"]
    rows = []
    for _, r in d.iterrows():
        stem = normalize_org_name(r["org_name"])
        cand = org[org["_org_norm"].str.contains(stem, regex=False)]
        mark = _NATION_MARK.get(r["nation"])
        if mark and len(cand) > 1:
            cand = cand[cand["_org_norm"].str.contains(mark, regex=False)]
        if len(cand) != 1:
            raise ValueError(
                f"devolved bed row {r['org_name']!r} ({r['nation']}) matched "
                f"{len(cand)} organisations: {list(cand['org_name'])}")
        rows.append({"_org_norm": cand.iloc[0]["_org_norm"],
                     "nation": r["nation"], "beds_available": float(r["beds"])})
    return pd.DataFrame(rows)


def uk_bed_panel() -> pd.DataFrame:
    """Every organisation we hold a bed count for, England and devolved.

    England's come from KH03 via the ODS crosswalk; the rest from each nation's
    own publication. `beds_source` says which, because the two are not the same
    measurement and no analysis should pool them without saying so.
    """
    org = build_ods_crosswalk()
    beds = load_beds()
    d = org.merge(beds[["ods_code", "beds_available"]], on="ods_code", how="left")
    d["beds_source"] = np.where(d["beds_available"].notna(), "England KH03", "")
    d["nation"] = np.where(d["beds_available"].notna(), "England", "")

    dev = load_devolved_beds().set_index("_org_norm")
    take = d["beds_available"].isna() & d["_org_norm"].isin(dev.index)
    d.loc[take, "beds_available"] = d.loc[take, "_org_norm"].map(dev["beds_available"])
    d.loc[take, "nation"] = d.loc[take, "_org_norm"].map(dev["nation"])
    d.loc[take, "beds_source"] = "Devolved, national publication"

    d["num_deployed_observed"] = pd.to_numeric(
        d["num_deployed_observed"], errors="coerce").fillna(0)
    d["deployed_per_1000_beds"] = np.where(
        d["beds_available"] > 0,
        1000 * d["num_deployed_observed"] / d["beds_available"], np.nan)
    return d


DEVOLVED_TYPES = EXTERNAL_DIR / "compiled" / "devolved_org_types.csv"


def load_devolved_types(path: Path = DEVOLVED_TYPES) -> pd.DataFrame:
    """Trust type for the Scottish boards, Welsh LHBs/trusts and NI trusts.

    England's types come from NHS England's acute trust typology, which does
    not cover the devolved nations, so these were assigned by hand on the same
    scheme. Teaching means the organisation is the main clinical base of a
    medical school -- not "University" in the name, which six of the seven
    Welsh boards carry. `borderline` names the judgement calls (new medical
    schools, a secondary teaching site, the island boards) so they can be
    flipped in a sensitivity analysis; the evidence for each row is in the file.
    """
    d = pd.read_csv(path)
    d["_org_norm"] = d["org_name"].map(normalize_org_name)
    return d


# ---------- UK-wide deprivation, density and rurality (mySociety) ----------

MYSOCIETY_DIR = EXTERNAL_DIR / "mysociety"

# mySociety keys councils by current 3-4 letter code and current name; our
# district names come from an older ONS boundary file. These are the districts
# merged or renamed since, mapped to the council that now covers them. A merged
# district takes the whole new council's score (Harrogate carries North
# Yorkshire's), which is coarser but not wrong.
MYSOCIETY_LA_ALIASES = {
    "Chiltern": "BUC",
    "Harrogate": "NYE",
    "Kingston upon Hull, City of": "KHL",
    "Kettering": "NNT",
    "Northampton": "WNT",
    "Carlisle": "CBD",
    "South Lakeland": "WAF",
    "Somerset West and Taunton": "SMT",
    "Newcastle upon Tyne": "NET",
    "King's Lynn and West Norfolk": "KIN",
    "Highland": "HLD",
    "Eilean Siar": "ELS",
}


def _council_key(name: object) -> str:
    """Reduce a council or district name to the place it names."""
    s = str(name).lower().replace("&", " and ")
    s = re.sub(r"\(.*?\)", " ", s)
    s = re.sub(r",\s*(city|county) of$", "", s)
    s = re.sub(r"^(the )?(london borough|royal borough|city and county|city|"
               r"county borough|metropolitan borough|borough|district|county) of ",
               "", s)
    s = re.sub(r"\b(city|county|borough|district|metropolitan|council|"
               r"corporation|comhairle nan)\b", " ", s)
    s = re.sub(r"[^a-z]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def load_uk_la_context() -> pd.DataFrame:
    """Composite UK deprivation, population density and rurality per council.

    England's IMD cannot be set against WIMD, SIMD or NIMDM directly; these
    mySociety composites put all four nations on one scale (see the README in
    4_external/mysociety). `uk_deprivation` is the England-anchored
    composite score, higher = more deprived; `uk_density` is people per km^2;
    `uk_urban_share` is the share of the council's population in urban areas.
    """
    imd = pd.read_csv(MYSOCIETY_DIR / "uk_imd_la.csv")
    ruc = pd.read_csv(MYSOCIETY_DIR / "uk_ruc_la.csv")
    d = imd[["local-authority-code", "official-name", "la-deprivation-score",
             "density"]].merge(ruc[["local-authority-code", "urban"]],
                               on="local-authority-code", how="left")
    d.columns = ["la_code", "la_official_name", "uk_deprivation", "uk_density",
                 "uk_urban_share"]
    d["_la_key"] = d["la_official_name"].map(_council_key)
    if d["_la_key"].duplicated().any():
        raise ValueError("council names collide after normalising: "
                         f"{d.loc[d['_la_key'].duplicated(), 'la_official_name'].tolist()}")
    return d


def attach_uk_la_context(org: pd.DataFrame) -> pd.DataFrame:
    """Join the mySociety composites onto organisations by their `lad_name`.

    Every organisation with a district must resolve to a council, or this
    raises: a silent miss would drop it from the UK-wide model without a word.
    """
    ctx = load_uk_la_context()
    code_by_key = ctx.set_index("_la_key")["la_code"]
    codes = org["lad_name"].map(
        lambda n: MYSOCIETY_LA_ALIASES.get(n, code_by_key.get(_council_key(n)))
        if pd.notna(n) else None)
    missing = org.loc[org["lad_name"].notna() & codes.isna(), "lad_name"]
    if len(missing):
        raise ValueError(f"districts with no mySociety council: {sorted(set(missing))}")
    out = org.copy()
    out["la_code"] = codes
    return out.merge(ctx.drop(columns=["_la_key"]), on="la_code", how="left")
