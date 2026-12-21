"""Build a measured service profile for every organisation surveyed.

The question it answers: which clinical services does each organisation provide?

Two parts, both defined the same way in all four nations:

1. SPECIALTY GROUPS from hospital activity in 2024/25. A group counts as
   provided when the organisation recorded at least MIN_EPISODES admitted
   episodes in it (inpatient and day case, elective and emergency) OR at
   least MIN_OUTPATIENT outpatient attendances (England: completed
   non-admitted RTT pathways; Wales: outpatient referrals; sources in
   outpatient/prepare_outpatient_extracts.py). Outpatient activity catches services run
   mainly in clinic, such as dermatology and rheumatology, that admitted
   activity misses. Each nation codes specialties differently -- England 87 consultant
   main specialties, Wales the same codes but fewer of them, Scotland 42
   codes, Northern Ireland specialty names -- so every code is mapped onto
   SPECIALTY_GROUPS, which only distinguishes what all four can distinguish
   (e.g. medical and clinical oncology are one group because Wales codes
   only clinical oncology). Endocrinology and diabetes is its own group:
   Welsh admitted activity files it under general medicine, but Welsh
   outpatient referrals code it separately, so it is identifiable in all
   four nations (researcher decision, 18 Nov 2026). Services that admitted-patient data
   records badly are left out of the groups and taken from (2).

       England   HES Admitted Patient Care 2024-25, provider-level CSV
       Scotland  PHS inpatient and day case activity by location and specialty
       Wales     DHCW main specialty by LHB provider 2024/25
       N Ireland DoH inpatient and day case activity 2024/25 (legacy and
                 encompass files combined; 2023/24 also used because the
                 Northern Trust's 2024/25 inpatient data are incomplete)

2. SERVICE FLAGS from service-specific sources:

       emergency_department, critical_care, maternity
                 England: CQC latest ratings (a rated core service at any
                 site of the trust). Devolved: activity data where coded,
                 otherwise DEVOLVED_FLAGS (hand-coded, with reasons).
       acute_stroke, thrombectomy_centre
                 SSNAP Jan-Mar 2026 clinical portfolio (any acute team,
                 routinely admitting or not; teams performing thrombectomy)
                 for England, Wales and NI; Scottish Stroke Improvement
                 Programme 2026 for Scotland. Where stroke care is centralised
                 (London's eight hyperacute units, South Yorkshire, Kent) a
                 trust can have an acute stroke ward without routinely
                 admitting; that counts. Rehabilitation-only teams do not.
       endoscopy JAG participating services register (any status).
       radiotherapy
                 NHS England's 2019 radiotherapy network specification
                 (external-beam providers, mapped to current trusts) and the
                 devolved cancer centres.
       radiology, pathology
                 Every acute organisation; counted so that AI in them has a
                 denominator.

n_services = specialty groups + flags. Writes
3_analysis/output/organisation_services.csv.

    python 3_analysis/profiles/build_service_profile.py
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "paths.py").exists())))
import paths  # noqa: E402
ROOT = paths.ROOT
import data_loading as dl  # noqa: E402

EXT = paths.EXTERNAL
OUT_CSV = paths.OUTPUT / "organisation_services.csv"
CQC_LOCATIONS = EXT / "cqc" / "01_October_2026_Latest_ratings_Locations.csv"
MIN_EPISODES = 50
# Outpatient counts (attendances, completed pathways or referrals; see
# outpatient/prepare_outpatient_extracts.py) per organisation and group fall into two
# clusters: a handful from miscoding or one-off clinics (median under 100)
# and running clinics (thousands). 500 sits between them.
MIN_OUTPATIENT = 500

FLAGS = ["emergency_department", "critical_care", "maternity", "acute_stroke",
         "thrombectomy_centre", "endoscopy", "radiotherapy", "radiology", "pathology"]

# England and Wales: consultant main specialty code -> group. Codes not listed
# (A&E, critical care, radiology, obstetrics, mental health, pathology,
# palliative medicine, GP, nursing/AHP episodes) are not specialty groups.
MAIN_SPECIALTY = {
    "300": "general_medicine", "326": "general_medicine", "302": "endocrinology", "307": "endocrinology",
    "304": "general_medicine", "305": "general_medicine", "320": "cardiology",
    "311": "clinical_genetics", "350": "infectious_diseases", "352": "infectious_diseases",
    "330": "dermatology", "301": "gastroenterology", "306": "gastroenterology",
    "430": "geriatric_medicine", "370": "oncology", "800": "oncology",
    "420": "paediatrics", "421": "paediatrics", "321": "paediatrics", "171": "paediatrics",
    "361": "renal", "400": "neurology", "401": "neurology", "314": "rehabilitation",
    "340": "respiratory", "410": "rheumatology", "313": "immunology_allergy",
    "317": "immunology_allergy", "303": "haematology", "823": "haematology",
    "100": "general_surgery", "107": "general_surgery", "190": "anaesthetics",
    "191": "anaesthetics", "170": "cardiothoracic_surgery", "120": "ent",
    "150": "neurosurgery", "130": "ophthalmology", "460": "ophthalmology",
    "110": "trauma_orthopaedics", "160": "plastic_surgery", "101": "urology",
    "140": "oral_dental", "141": "oral_dental", "142": "oral_dental", "143": "oral_dental",
    "144": "oral_dental", "145": "oral_dental", "502": "gynaecology",
}
# Scotland: PHS specialty code -> group.
SCOTLAND_SPECIALTY = {
    "A1": "general_medicine", "A8": "endocrinology", "A2": "cardiology",
    "A3": "clinical_genetics", "A6": "infectious_diseases", "A7": "dermatology",
    "A9": "gastroenterology", "AB": "geriatric_medicine", "AD": "oncology",
    "H2": "oncology", "AF": "paediatrics", "CA": "paediatrics", "AG": "renal",
    "AH": "neurology", "AV": "neurology", "AP": "rehabilitation", "AQ": "respiratory",
    "AR": "rheumatology", "AW": "immunology_allergy", "J5": "immunology_allergy",
    "J4": "haematology", "C1": "general_surgery", "C3": "anaesthetics",
    "C4": "cardiothoracic_surgery", "C5": "ent", "C6": "neurosurgery",
    "C7": "ophthalmology", "C8": "trauma_orthopaedics", "C9": "plastic_surgery",
    "CB": "urology", "D1": "oral_dental", "D3": "oral_dental", "D5": "oral_dental",
    "D8": "oral_dental", "F2": "gynaecology",
}
SCOTLAND_BOARDS = {
    "S08000015": "NHS Ayrshire and Arran", "S08000016": "NHS Borders",
    "S08000017": "NHS Dumfries and Galloway", "S08000019": "NHS Forth Valley",
    "S08000020": "NHS Grampian", "S08000022": "NHS Highland", "S08000024": "NHS Lothian",
    "S08000025": "NHS Orkney", "S08000026": "NHS Shetland", "S08000028": "NHS Western Isles",
    "S08000029": "NHS Fife", "S08000030": "NHS Tayside",
    "S08000031": "NHS Greater Glasgow and Clyde", "S08000032": "NHS Lanarkshire",
}
WALES_SHEETS = {
    "Aneurin Bevan ULHB": "Aneurin Bevan Health Board",
    "Betsi Cadwaladr ULHB": "Betsi Cadwaladr University Health Board",
    "Cardiff & Vale ULHB": "Cardiff & Vale University Health Board",
    "Cwm Taf Morgannwg ULHB": "Cwm Taf Morgannwg University Health Board",
    "Hywel Dda ULHB": "Hywel Dda Health Board",
    "Powys Teaching LHB": "Powys Teaching Health Board",
    "Swansea Bay ULHB": "Swansea Bay University Health Board",
}
NI_TRUSTS = {
    "Belfast": "Belfast Health and Social Care Trust",
    "Northern": "Northern Health and Social Care Trust",
    "South Eastern": "South Eastern Health and Social Care Trust",
    "Southern": "Southern Health and Social Care Trust",
    "Western": "Western Health and Social Care Trust",
}
# Northern Ireland: specialty name (legacy or encompass TFC) -> group, by
# keyword, first match wins. Paediatric anything is paediatrics, except
# paediatric dentistry, which is dental as in England (code 142) and Scotland
# (D8) (researcher decision, 17 Nov 2026).
NI_RULES = [
    (r"paediatric dent", "oral_dental"),
    (r"paediatric|well bab", "paediatrics"),
    (r"cardiac surgery|cardiothoracic|thoracic surgery", "cardiothoracic_surgery"),
    (r"^cardiology$", "cardiology"),
    (r"genetic", "clinical_genetics"),
    (r"infectious", "infectious_diseases"),
    (r"dermatology", "dermatology"),
    (r"gastroenterology|hepatology", "gastroenterology"),
    (r"geriatric|elderly", "geriatric_medicine"),
    (r"oncology", "oncology"),
    (r"nephrology|renal", "renal"),
    (r"neurosurg", "neurosurgery"),
    (r"neurology|neuro-?physiology", "neurology"),
    (r"rehabilitation", "rehabilitation"),
    (r"respiratory|thoracic medicine|cystic fibrosis", "respiratory"),
    (r"rheumatology", "rheumatology"),
    (r"immunology|allergy", "immunology_allergy"),
    (r"haematology|haemophilia", "haematology"),
    (r"endocrinology|diabet", "endocrinology"),   # not endocrine surgery
    (r"^general medicine$|general internal medicine|acute (internal )?medicine|clinical pharmacology|clinical physiology", "general_medicine"),
    (r"breast surgery|colorectal|upper gastro|hepatobiliary|endocrine surgery|vascular|transplant|^general surgery$|trauma surgery", "general_surgery"),
    (r"anaesthe|pain management", "anaesthetics"),
    (r"ear,? nose|^ent$", "ent"),
    (r"ophthalmology", "ophthalmology"),
    (r"orthopa?edic", "trauma_orthopaedics"),  # not orthoptics
    (r"plastic|burns", "plastic_surgery"),
    (r"urology", "urology"),
    (r"oral|dental|dentistry|orthodont", "oral_dental"),
    (r"gynaecolog", "gynaecology"),
]

# Flags for devolved organisations the activity data cannot settle. The
# activity data are used where they can (paediatrics, obstetrics in Wales and
# NI); these cover emergency departments, critical care and Scottish
# maternity, which Scotland records in a separate dataset (SMR02).
DEVOLVED_FLAGS = {
    # (emergency_department, critical_care, maternity)
    "NHS Ayrshire and Arran": (1, 1, 1), "NHS Borders": (1, 1, 1),
    "NHS Dumfries and Galloway": (1, 1, 1), "NHS Fife": (1, 1, 1),
    "NHS Forth Valley": (1, 1, 1), "NHS Grampian": (1, 1, 1),
    "NHS Greater Glasgow and Clyde": (1, 1, 1), "NHS Highland": (1, 1, 1),
    "NHS Lanarkshire": (1, 1, 1), "NHS Lothian": (1, 1, 1), "NHS Tayside": (1, 1, 1),
    # Island boards: emergency departments and obstetric/midwife-led units at
    # the Balfour, Gilbert Bain and Western Isles hospitals. Critical care here
    # means any ICU or HDU, as in CQC's core service. None has an ICU (island
    # patients needing intensive care are retrieved to the mainland:
    # pressandjournal.co.uk/fp/politics/scottish-politics/2081899), but each
    # has high dependency beds: Western Isles Hospital HDU and Balfour are in
    # PHS's critical care audit (publichealthscotland.scot/media/16832/22-09-06-sicsag-report.pdf;
    # .../media/7000/2020-12-09_sicsag_report.pdf); Shetland (Gilbert Bain) has
    # about 2 HDU beds (researcher, 16 Nov 2026).
    "NHS Orkney": (1, 1, 1), "NHS Shetland": (1, 1, 1), "NHS Western Isles": (1, 1, 1),
    "Aneurin Bevan Health Board": (1, 1, None), "Betsi Cadwaladr University Health Board": (1, 1, None),
    "Cardiff & Vale University Health Board": (1, 1, None),
    "Cwm Taf Morgannwg University Health Board": (1, 1, None),
    "Hywel Dda Health Board": (1, 1, None), "Swansea Bay University Health Board": (1, 1, None),
    # Powys has community hospitals and minor injuries units only; Velindre is
    # a cancer centre.
    # Sources: Powys has no ED, only minor injury units, and no DGH
    # (pthb.nhs.wales/services/urgent-care-services/choose-minor-injury-unit;
    # HIW Brecon MIU report, hiw.org.uk/system/files/2023-06/20220715BreconMIU-E.pdf).
    # Velindre: cancer centre and Welsh Blood Service (velindre.nhs.wales).
    "Powys Teaching Health Board": (0, 0, None), "Velindre University NHS Trust": (0, 0, 0),
    "Belfast Health and Social Care Trust": (1, 1, None),
    "Northern Health and Social Care Trust": (1, 1, None),
    "South Eastern Health and Social Care Trust": (1, 1, None),
    "Southern Health and Social Care Trust": (1, 1, None),
    "Western Health and Social Care Trust": (1, 1, None),
    # Not in CQC's current ratings (the trust merged in April 2026, and
    # Southmead Hospital has no rating in the October 2026 file). CQC's
    # archived provider page (web.archive.org/web/20260614034213/
    # https://www.cqc.org.uk/provider/RVJ/services) lists rated core services
    # at Southmead for urgent and emergency services (2019), critical care
    # (2016) and maternity (2024).
    "North Bristol NHS Trust": (1, 1, 1),
}
# Velindre has no admitted-patient sheet in the Welsh tables; it is a
# specialist cancer centre (inpatient oncology and haematology).
VELINDRE_GROUPS = ["oncology", "haematology"]

# Thrombectomy hubs: Scottish Stroke Improvement Programme 2026 report (link in SOURCES.md).
SCOTLAND_THROMBECTOMY = {"NHS Greater Glasgow and Clyde", "NHS Lothian", "NHS Tayside"}
SCOTLAND_RADIOTHERAPY = {"NHS Greater Glasgow and Clyde", "NHS Lothian", "NHS Grampian",
                         "NHS Tayside", "NHS Highland"}
# Radiotherapy centres, by the organisation that runs them (as for England).
# Scotland: the five regional cancer centres, Glasgow (Beatson), Edinburgh,
# Aberdeen, Dundee, Inverness (gov.scot/publications/national-radiotherapy-plan-scotland;
# nn.nhs.scot/shpbn/about-us/our-centres). The Lanarkshire Beatson at
# Monklands (open 2015) is an NHS GGC satellite, so Lanarkshire is not coded
# (beatsoncancercharity.org/the-latest/2015/december/the-lanarkshire-beatson-opens-to-patients).
# Wales: Velindre Cancer Centre (velindre.nhs.wales); South West Wales Cancer
# Centre, Singleton, Swansea Bay (sbuhb.nhs.wales, South West Wales Cancer
# Centre strategic programme case); North Wales Cancer Treatment Centre, Betsi
# Cadwaladr (bcuhb.nhs.wales/services/hospital-services/cancer/cancer/radiotherapy).
# Velindre's satellite at Nevill Hall (Aneurin Bevan site) is Velindre's and
# its opening is not confirmed (velindre.nhs.wales/new-velindre-cancer-centre/satellite-radiotherapy-centre-development).
# NI: Cancer Centre, Belfast City Hospital, and North West Cancer Centre,
# Altnagelvin, Western Trust, opened 2017
# (northerntrust.hscni.net/service/cancer-services/cancer-treatment).
DEVOLVED_RADIOTHERAPY = {"Velindre University NHS Trust", "Swansea Bay University Health Board",
                         "Betsi Cadwaladr University Health Board",
                         "Belfast Health and Social Care Trust",
                         "Western Health and Social Care Trust"}
# NHS England, Operational Delivery Networks for External Beam Radiotherapy
# Services (2019), providers by their current organisation.
ENGLAND_RADIOTHERAPY = [
    "University Hospitals Sussex NHS Foundation Trust", "Imperial College Healthcare NHS Trust",
    "Royal Surrey County Hospital NHS Foundation Trust", "The Royal Marsden NHS Foundation Trust",
    "Barking, Havering and Redbridge University Hospitals NHS Trust", "Barts Health NHS Trust",
    "East and North Hertfordshire NHS Trust", "Royal Free London NHS Foundation Trust",
    "University College London Hospitals NHS Foundation Trust",
    "Guy's and St Thomas' NHS Foundation Trust", "Maidstone and Tunbridge Wells NHS Trust",
    "Gloucestershire Hospitals NHS Foundation Trust", "University Hospitals Plymouth NHS Trust",
    "Royal Devon University Healthcare NHS Foundation Trust", "Royal Cornwall Hospitals NHS Trust",
    "Royal United Hospitals Bath NHS Foundation Trust", "Somerset NHS Foundation Trust",
    "Torbay and South Devon Health Care NHS Foundation Trust",
    "University Hospitals Bristol and Weston NHS Foundation Trust",
    "Hampshire Hospitals NHS Foundation Trust", "Oxford University Hospitals NHS Foundation Trust",
    "Royal Berkshire NHS Foundation Trust", "University Hospitals Dorset NHS Foundation Trust",
    "Portsmouth Hospitals University NHS Trust", "University Hospital Southampton NHS Foundation Trust",
    "Cambridge University Hospitals NHS Foundation Trust",
    "East Suffolk and North Essex NHS Foundation Trust",
    "Norfolk and Norwich University Hospitals NHS Foundation Trust",
    "North West Anglia NHS Foundation Trust", "Mid and South Essex NHS Foundation Trust",
    "University Hospitals of Derby and Burton NHS Foundation Trust",
    "Northampton General Hospital NHS Trust", "Nottingham University Hospitals NHS Trust",
    "United Lincolnshire Hospitals NHS Trust", "University Hospitals of Leicester NHS Trust",
    "The Royal Wolverhampton NHS Trust", "The Shrewsbury and Telford Hospital NHS Trust",
    "University Hospitals Birmingham NHS Foundation Trust",
    "University Hospitals Coventry and Warwickshire NHS Trust",
    "University Hospitals of North Midlands NHS Trust", "Worcestershire Acute Hospitals NHS Trust",
    "Lancashire Teaching Hospitals NHS Foundation Trust", "The Christie NHS Foundation Trust",
    "The Clatterbridge Cancer Centre NHS Foundation Trust",
    "Hull University Teaching Hospitals NHS Trust", "Leeds Teaching Hospitals NHS Trust",
    "Sheffield Teaching Hospitals NHS Foundation Trust",
    "North Cumbria Integrated Care NHS Foundation Trust",
    "South Tees Hospitals NHS Foundation Trust",
    "The Newcastle Upon Tyne Hospitals NHS Foundation Trust",
]

# Words dropped when matching an external list's organisation names to ours.
_FILLER = r"\b(the|nhs|national health service|foundation|trust|teaching|university|" \
          r"hospitals?|healthcare|health care|local|health board|lhb|ulhb|and|of|group)\b"
# Organisations listed under a newer name than the one we surveyed.
NAME_ALIASES = {
    "Kingston And Richmond NHS Foundation Trust": "Kingston Hospital NHS Foundation Trust",
    "Kingston and Richmond NHS Foundation Trust": "Kingston Hospital NHS Foundation Trust",  # SSNAP
    "Royal Surrey NHS Foundation Trust": "Royal Surrey County Hospital NHS Foundation Trust",
}
# JAG lists North Bristol and UH Bristol and Weston as one merged "Bristol NHS
# Foundation Trust"; its sites say which of the two trusts we surveyed.
JAG_SITE_ALIASES = {
    "Southmead Hospital": "North Bristol NHS Trust",
    "Bristol Royal Infirmary": "University Hospitals Bristol and Weston NHS Foundation Trust",
    "Bristol Royal Hospital For Children": "University Hospitals Bristol and Weston NHS Foundation Trust",
    "Weston General Hospital": "University Hospitals Bristol and Weston NHS Foundation Trust",
}
# Thrombectomy teams that appear only on SSNAP's thrombectomy sheet.
SSNAP_TEAM_ALIASES = {"Walton Centre Stroke Team": "The Walton Centre NHS Foundation Trust"}


def _key(name: object) -> str:
    s = str(name).lower().replace("&", " and ")
    s = re.sub(r"[^a-z ]", " ", s)
    s = re.sub(_FILLER, " ", s)
    return re.sub(r"\s+", " ", s).strip()


def match_names(names: pd.Series, orgs: pd.Series) -> pd.Series:
    """External organisation name -> our org_name, on a key without generic
    words; raises if two of ours share a key, so a match is never ambiguous."""
    ours = pd.Series(orgs.values, index=orgs.map(_key))
    dup = ours.index[ours.index.duplicated()]
    if len(dup):
        raise ValueError(f"organisation names collide on key: {list(dup)}")
    return names.replace(NAME_ALIASES).map(_key).map(ours)


# ---------- specialty groups ----------

def _rule_group(name: object) -> str | None:
    """Specialty name -> group by NI_RULES (Northern Ireland, and Welsh
    outpatient referrals, which are published by name only)."""
    n = str(name).lower().strip()
    return next((g for pat, g in NI_RULES if re.search(pat, n)), None)


def _england(orgs: pd.DataFrame) -> pd.DataFrame:
    h = pd.read_csv(EXT / "hes_apc" / "hosp-epis-stat-admi-pla-2024-25.csv", dtype=str)
    h = h[(h["MEASURE_TYPE"] == "FCE main specialty consultant") & (h["ORG_LEVEL"] == "PROVIDER")]
    # "-X" marks providers published with values rounded to 5; same trust.
    h = h.assign(ods_code=h["ORG_CODE"].str.replace("-X", "", regex=False),
                 group=h["MEASURE"].map(MAIN_SPECIALTY),
                 # "*" is a suppressed count of 1-7, below any threshold used here.
                 episodes=pd.to_numeric(h["MEASURE_VALUE"].replace("*", "0"), errors="coerce"))
    code_to_org = orgs.dropna(subset=["ods_code"]).set_index("ods_code")["org_name"]
    h["org_name"] = h["ods_code"].map(code_to_org)
    return h.dropna(subset=["org_name", "group"])[["org_name", "group", "episodes"]]


def _scotland() -> pd.DataFrame:
    s = pd.read_csv(EXT / "phs" / "inpatient_and_day_case_by_location_of_treatment_specialty.csv",
                    dtype=str)
    s = s[(s["FinancialYear"] == "2024/25")
          & (s["AdmissionType"] == "All Inpatients and Day cases") & s["Specialty"].notna()]
    s = s.assign(org_name=s["HB"].map(SCOTLAND_BOARDS), group=s["Specialty"].map(SCOTLAND_SPECIALTY),
                 episodes=pd.to_numeric(s["Episodes"], errors="coerce"))
    return s.dropna(subset=["org_name", "group"])[["org_name", "group", "episodes"]]


def _wales() -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    path = EXT / "wales" / "main-specialty-by-lhb-provider-202425.xlsx"
    for sheet, org in WALES_SHEETS.items():
        d = pd.read_excel(path, sheet, header=4)
        d = d[d["Name"].astype(str).str.match(r"^\d{3} - ")]
        code = d["Name"].str[:3]
        eps = pd.to_numeric(d.iloc[:, 1].astype(str).str.replace("*", "0", regex=False), errors="coerce")
        rows.append(pd.DataFrame({"org_name": org, "code": code.values, "episodes": eps.values}))
    w = pd.concat(rows)
    obstetrics = w[w["code"].isin(["501", "560"])].groupby("org_name")["episodes"].sum()
    w = w.assign(group=w["code"].map(MAIN_SPECIALTY)).dropna(subset=["group"])
    return w[["org_name", "group", "episodes"]], obstetrics


def _northern_ireland() -> tuple[pd.DataFrame, pd.DataFrame]:
    a = pd.read_excel(EXT / "ni" / "hs-inpatient-pre-encompass-hts-tables-24-25.xlsx",
                      "hs-inpatient-hts-tables-24-25")
    b = pd.read_excel(EXT / "ni" / "hs-inpatient-tfc-hts-tables-24-25.xlsx",
                      "hs-TFC-inpatient-hts-tables-24-")
    cols = ["Financial Year", "HSC Trust", "Specialty", "Total Inpatients"]
    d = pd.concat([a.rename(columns={"Total Day Case": "Total Day Cases"}),
                   b])[cols + ["Total Day Cases"]]
    d = d[d["Financial Year"].isin(["2023-2024", "2024-2025"])]
    d["episodes"] = (pd.to_numeric(d["Total Inpatients"], errors="coerce").fillna(0)
                     + pd.to_numeric(d["Total Day Cases"], errors="coerce").fillna(0))
    d["org_name"] = d["HSC Trust"].map(NI_TRUSTS)

    d["group"] = d["Specialty"].map(_rule_group)
    obstetrics = (d[d["Specialty"].str.contains("Obstetric|Midwifery|GP Maternity", na=False)]
                  .groupby(["org_name", "Financial Year"])["episodes"].sum()
                  .groupby("org_name").max())
    # Present if over the threshold in either year (Northern's 2024/25 is incomplete).
    g = d.dropna(subset=["group"]).groupby(["org_name", "group", "Financial Year"])["episodes"].sum()
    g = g.groupby(["org_name", "group"]).max().reset_index()
    return g, obstetrics


def _outpatient(orgs: pd.DataFrame) -> pd.DataFrame:
    """Outpatient activity 2024/25 by organisation and specialty group, from
    the extracts made by outpatient/prepare_outpatient_extracts.py (see its docstring
    for the source and measure in each nation)."""
    op = EXT / "outpatient"
    read = lambda n: pd.read_csv(op / f"outpatient_{n}_2024-25.csv", dtype={"specialty_code": str})
    code_to_org = orgs.dropna(subset=["ods_code"]).set_index("ods_code")["org_name"]
    e = read("england")
    e = e.assign(org_name=e["org_code_or_name"].map(code_to_org),
                 group=e["specialty_code"].map({**MAIN_SPECIALTY, "X04": "paediatrics"}))
    s = read("scotland")
    s = s.assign(org_name=s["org_code_or_name"].map(SCOTLAND_BOARDS),
                 group=s["specialty_code"].map(SCOTLAND_SPECIALTY))
    w = read("wales")
    w = w.assign(org_name=w["org_code_or_name"].map(
                     {k.replace(" ULHB", "").replace(" Teaching LHB", ""): v
                      for k, v in WALES_SHEETS.items()}),
                 group=w["specialty_name"].map(_rule_group))
    n = read("ni")
    n = n.assign(org_name=n["org_code_or_name"].map(NI_TRUSTS),
                 group=n["specialty_name"].map(_rule_group))
    d = pd.concat([e, s, w, n]).dropna(subset=["org_name", "group"])
    return d.groupby(["org_name", "group"], as_index=False)["count"].sum()


# ---------- flags ----------

def _cqc(orgs: pd.DataFrame) -> pd.DataFrame:
    d = pd.read_csv(CQC_LOCATIONS, dtype=str)
    d = d[d["Location Primary Inspection Category"].str.startswith("Acute hospital - NHS", na=False)]
    svc = {
        "emergency_department": ["Urgent and emergency services"],
        "critical_care": ["Critical care"],
        "maternity": ["Maternity", "Maternity and gynaecology", "Maternity (inpatient services)"],
    }
    eng = orgs[orgs["nation"] == "England"]
    out = pd.DataFrame({"org_name": eng["org_name"].values})
    for flag, names in svc.items():
        providers = set(d.loc[d["Service / Population Group"].isin(names), "Provider ID"])
        out[flag] = eng["ods_code"].isin(providers).astype(int).values
    return out


def _ssnap(orgs: pd.DataFrame) -> pd.DataFrame:
    p = EXT / "ssnap" / "SSNAP_clinical_FullResultsPortfolio_JanMar2026.xlsx"
    teams = pd.read_excel(p, "Scoring Summary", header=None, nrows=4).T.iloc[2:]
    teams.columns = ["team_type", "isdn", "trust", "team"]
    teams = teams.dropna(subset=["team"])
    t = pd.read_excel(p, "H. Thrombectomy", header=None, nrows=4)
    thromb = set(t.iloc[2, 5:].dropna()[pd.to_numeric(t.iloc[3, 5:], errors="coerce") > 0])
    teams["org_name"] = match_names(teams["trust"], orgs["org_name"])
    # Any acute stroke team: routinely admitting (hyperacute or acute stroke
    # unit) or non-routinely admitting acute (a stroke ward taking patients
    # after the hyperacute phase, e.g. St Thomas' in London's centralised
    # model). Non-acute inpatient (rehabilitation-only) teams do not count.
    rat = teams[teams["team_type"].isin(["Routinely admitting team",
                                          "Non-routinely admitting acute team"])]
    out = pd.DataFrame({"org_name": orgs["org_name"]})
    out["acute_stroke"] = out["org_name"].isin(rat["org_name"]).astype(int)
    team_org = teams.set_index("team")["org_name"].to_dict() | SSNAP_TEAM_ALIASES
    missing = {t for t in thromb if t not in team_org}
    if missing:
        raise ValueError(f"thrombectomy teams with no trust: {missing}")
    out["thrombectomy_centre"] = out["org_name"].isin({team_org[t] for t in thromb}).astype(int)
    unmatched = sorted(set(rat.loc[rat["org_name"].isna(), "trust"]))
    return out, unmatched


def _jag(orgs: pd.DataFrame) -> tuple[pd.Series, list]:
    # The table of JAG's "Participating services" page, saved as CSV (SOURCES.md)
    t = pd.read_csv(EXT / "jag" / "registered_units.csv").dropna(subset=["Organisation"])
    t["org_name"] = match_names(t["Organisation"], orgs["org_name"])
    t["org_name"] = t["Service"].map(JAG_SITE_ALIASES).fillna(t["org_name"])
    return orgs["org_name"].isin(t["org_name"]).astype(int), t


def build() -> pd.DataFrame:
    org = pd.read_csv(dl.ORG_CSV)
    cw = dl.build_ods_crosswalk()[["org_name", "ods_code"]]
    orgs = org[["org_name", "location"]].rename(columns={"location": "nation"}).merge(
        cw, on="org_name", how="left")

    w, w_obs = _wales()
    ni, ni_obs = _northern_ireland()
    act = pd.concat([_england(orgs), _scotland(), w, ni])
    act = act.groupby(["org_name", "group"], as_index=False)["episodes"].sum()
    admitted = act.loc[act["episodes"] >= MIN_EPISODES, ["org_name", "group"]]
    op = _outpatient(orgs)
    outpatient = op.loc[op["count"] >= MIN_OUTPATIENT, ["org_name", "group"]]
    present = pd.concat([admitted, outpatient]).drop_duplicates()
    groups = present.groupby("org_name")["group"].apply(lambda s: sorted(set(s)))
    groups["Velindre University NHS Trust"] = VELINDRE_GROUPS
    adm_groups = admitted.groupby("org_name")["group"].apply(set)

    out = orgs.copy()
    out["specialty_groups"] = out["org_name"].map(groups).apply(
        lambda g: g if isinstance(g, list) else [])
    out["n_specialty_groups"] = out["specialty_groups"].map(len)
    # Groups that come from outpatient activity alone (no admitted threshold).
    out["outpatient_only_groups"] = [
        " | ".join(sorted(set(g) - adm_groups.get(o, set()))) if o != "Velindre University NHS Trust" else ""
        for o, g in zip(out["org_name"], out["specialty_groups"])]

    cqc = _cqc(orgs).set_index("org_name")
    for flag in ["emergency_department", "critical_care", "maternity"]:
        out[flag] = out["org_name"].map(cqc[flag])
    for name, (ed, cc, mat) in DEVOLVED_FLAGS.items():
        i = out["org_name"] == name
        out.loc[i, "emergency_department"] = ed
        out.loc[i, "critical_care"] = cc
        if mat is not None:
            out.loc[i, "maternity"] = mat
    for name, eps in pd.concat([w_obs, ni_obs]).items():
        out.loc[out["org_name"] == name, "maternity"] = int(eps >= MIN_EPISODES)

    ssnap, ssnap_unmatched = _ssnap(orgs)
    out = out.merge(ssnap, on="org_name", how="left")
    scot = out["nation"] == "Scotland"
    out.loc[scot, "acute_stroke"] = 1   # every board, islands included (SSIP 2026)
    out.loc[scot, "thrombectomy_centre"] = out.loc[scot, "org_name"].isin(
        SCOTLAND_THROMBECTOMY).astype(int)
    out["endoscopy"], _ = _jag(orgs)
    out["radiotherapy"] = out["org_name"].isin(
        set(ENGLAND_RADIOTHERAPY) | SCOTLAND_RADIOTHERAPY | DEVOLVED_RADIOTHERAPY).astype(int)
    out["radiology"] = 1
    out["pathology"] = 1

    missing = set(ENGLAND_RADIOTHERAPY) - set(out["org_name"])
    if missing:
        raise ValueError(f"radiotherapy providers not among our organisations: {missing}")
    out[FLAGS] = out[FLAGS].astype("Int64")
    out["n_services"] = out["n_specialty_groups"] + out[FLAGS].sum(axis=1)
    out["services"] = [" | ".join(g + [f for f in FLAGS if r[f] == 1])
                       for g, (_, r) in zip(out["specialty_groups"], out.iterrows())]
    out = out.drop(columns="specialty_groups")
    out.attrs["ssnap_unmatched"] = ssnap_unmatched
    return out


def main() -> None:
    out = build()
    out.to_csv(OUT_CSV, index=False)
    print(f"wrote {OUT_CSV.relative_to(ROOT)}: {len(out)} organisations")
    print("SSNAP routinely admitting trusts not matched (outside our 161 or a name to alias):",
          out.attrs["ssnap_unmatched"])
    print(out[FLAGS].sum().to_string())
    print(out.groupby("nation")[["n_specialty_groups", "n_services"]].describe()
          .loc[:, (slice(None), ["min", "50%", "max"])].to_string())


if __name__ == "__main__":
    main()
