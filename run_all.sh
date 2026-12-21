#!/usr/bin/env bash
# Rebuild every table, figure and manuscript number from the extracted JSON,
# the curated inputs and the external data. Runs from any directory.
#
#   ./run_all.sh            # stages 2 and 3, the extraction-accuracy check, then the website
#   ./run_all.sh tables     # stage 2 only
#   ./run_all.sh analysis   # stage 3 only (needs stage 2 outputs)
#   ./run_all.sh website    # rebuild the website into docs/ (also the last step of 'all')
#
# Stage 1 (raw responses -> markdown -> JSON) calls the OpenAI API and is run
# separately: see README.md.
set -euo pipefail
cd "$(dirname "$0")"
# the environment made by `uv sync`, unless PYTHON says otherwise
if [ -z "${PYTHON:-}" ] && [ -x .venv/bin/python ]; then PYTHON=.venv/bin/python; fi
PY="${PYTHON:-python}"
export MPLBACKEND=Agg PYTHONIOENCODING=utf-8
# $PY is left unquoted so that it can be a command such as "uv run python" (see Makefile)
run() { echo "== $*"; $PY "$@"; }

tables() {
    run 2_tables/regulation.py check
    run 2_tables/build_unique_vendors.py
    run 2_tables/build_ai_system_inventory.py
    run 2_tables/build_org_response_tables.py
}

analysis() {
    # trust profiles from the external data
    run 4_external/cqc/slim_cqc_ratings.py
    run 4_external/catchment/slim_dz_population.py
    run 4_external/beds/prepare_devolved_beds.py
    for s in build_service_profile build_finance build_catchment_deprivation; do
        run 3_analysis/profiles/$s.py
    done
    # adoption index, models, geography and spread
    for s in build_organisation_all_data build_adoption_index model_adoption_index \
             build_supplementary_tables ics_adoption_index ai_spread_analysis national_initiatives adoption_growth robustness_checks; do
        run 3_analysis/index/$s.py
    done
    # paper tables, figures and numbers
    for s in build_department_table build_device_registration_table build_first_deployment_table; do run 3_analysis/tables/$s.py; done
    run 3_analysis/figures/make_figures.py
    run 3_analysis/manuscript_numbers.py
    run 3_analysis/build_release.py
    run 3_analysis/tables/build_response_completeness.py   # reads the released organisation table
}

website() {
    # interactive website, published from docs/ by GitHub Pages
    run 3_analysis/website/build_website.py
}

case "${1:-all}" in
    tables) tables ;;
    analysis) analysis ;;
    website) website ;;
    all) tables; analysis; run 1_extraction/validation/score_manual.py; website ;;
    *) echo "usage: $0 [all|tables|analysis|website]"; exit 1 ;;
esac
