"""Every location the pipeline reads from or writes to, in one place.

Scripts find this file by walking up from their own location, so they run
from any working directory:

    import sys; from pathlib import Path
    sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "paths.py").exists())))
    import paths

Importing it also puts every code folder on sys.path, so scripts can import
shared helpers (date_utils, data_loading, plot_style, ...) and each other.

Stages run in order 1 -> 2 -> 3; 4_external is read-only input to stage 3.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent

# 1. Extraction: raw FOI responses -> markdown -> structured JSON
EXTRACTION = ROOT / "1_extraction"
JSON = EXTRACTION / "json"                       # one .json per responding organisation
VALIDATION = EXTRACTION / "validation"
PIPELINE_JSON = VALIDATION / "pipeline_json"    # automated extraction of the 19 responses that were
                                                 # extracted by hand (their files in JSON), scored against them

# 2. Tables: JSON + curated inputs -> organisation and product tables
TABLES = ROOT / "2_tables"
INPUTS = TABLES / "inputs"                       # edited by hand, never written by the pipeline
CENSUS = INPUTS / "census.xlsx"                  # one row per AI system per organisation
REGULATION = INPUTS / "regulation.csv"            # regulatory status and HARI register evidence per product
NICE_OECD_CLASSIFICATIONS = INPUTS / "nice_oecd_classifications.csv"  # NICE ESF group, OECD model type and task per system
SURVEYED_ORGANISATIONS = INPUTS / "surveyed_organisations.csv"  # the 161 organisations: postcode, type, FOI outcome
VENDOR_COUNTRIES = INPUTS / "vendor_countries.csv"
PROVENANCE = TABLES / "provenance"
TABLES_OUT = TABLES / "output"

# 3. Analysis: trust profiles, adoption index, figures, tables, manuscript numbers
ANALYSIS = ROOT / "3_analysis"
PROFILES = ANALYSIS / "profiles"
INDEX = ANALYSIS / "index"
FIGURES = ANALYSIS / "figures"
FIGURES_OUT = FIGURES / "output"
PAPER_TABLES = ANALYSIS / "tables"
PAPER_TABLES_OUT = PAPER_TABLES / "output"
OUTPUT = ANALYSIS / "output"                     # every generated analysis table

# 4. External open data (sources and licences in SOURCES.md)
EXTERNAL = ROOT / "4_external"

# Only folders that hold code (data folders named json/, tables/ ... would
# otherwise be importable as namespace packages).
for _p in (ROOT, PAPER_TABLES, FIGURES, INDEX, PROFILES, TABLES, VALIDATION):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
