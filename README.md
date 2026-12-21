# A Nationwide Census of Artificial Intelligence Adoption in UK Acute Care

Data and code for the paper *A Nationwide Census of Artificial Intelligence
Adoption in UK Acute Care*, a Freedom of Information census of artificial
intelligence in NHS acute trusts and health boards across the UK.

**Authors:** Alfred J. Balston†\*, Jacob N. R. Walker†, Noura Ezaz-Nikpay†,
Amy P. K. Nelson, Mohamad Zeina, Ioanna Tzoulaki, A. Aldo Faisal\*
(† equal contribution; \* corresponding authors)

**Interactive dashboard:** https://imperialcollegelondon.github.io/nhs_ai_adoption/

**Paper:** preprint link to follow.

**Data:** https://doi.org/10.6084/m9.figshare.35367010

## Citation

The preprint is not yet available; full citation details will be added here
and in [`CITATION.cff`](CITATION.cff) when it is. Until then, please cite:

> Balston AJ, Walker JNR, Ezaz-Nikpay N, Nelson APK, Zeina M, Tzoulaki I,
> Faisal AA. A Nationwide Census of Artificial Intelligence Adoption in UK
> Acute Care. 2026.

## Layout

The repository follows the data from the FOI responses to the paper, in four parts.

```
1_extraction/            FOI responses -> markdown -> JSON
  json/                  one .json per responding organisation, extracted by GPT-5, or by
                         hand for the 19 responses in the validation sample; and Royal Surrey's published
                         reply to another FOI request ("not our request"), the source of its
                         added systems and corrected answers
  extract.py             the extraction code (markitdown + OpenAI structured output)
  validation/            extraction accuracy: those 19 hand extractions scored against
                         the pipeline's output for the same responses (pipeline_json/);
                         see validation/README.md

2_tables/                JSON + curated inputs -> organisation and product tables
  inputs/                hand-curated inputs, never written by the pipeline:
                         census.xlsx (one row per AI system per organisation),
                         surveyed_organisations.csv (the 161 organisations and their
                         postcode and FOI outcome), regulation.csv,
                         nice_oecd_classifications.csv (NICE ESF group, OECD model type),
                         vendor_countries.csv
  *.py                   build the tables in output/ (fetch_hari_registers.py instead
                         downloads the register records behind regulation.csv)
  output/                organisation_data.csv (one row per organisation),
                         ai_system_inventory (one row per AI system: classification,
                         deployments, regulation), unique_vendors (one row per vendor)
  guides/                the rules the curation followed
  provenance/            source records behind the curated inputs, and
                         census_december_recheck.csv, the changes made when every
                         reply was checked again against census.xlsx (December 2026)

3_analysis/              plots and other analyses
  profiles/              trust profiles from the external data (services, finance,
                         deprivation, ODS crosswalk)
  index/                 adoption index, regression models, regional variation, spread,
                         national initiatives, growth
  tables/, figures/      paper tables and figures (each writes to its own output/)
  website/               the interactive website: build script, page template and D3
  manuscript_numbers.py  every number quoted in the manuscript
  output/                generated analysis tables
  release/               the data release deposited on figshare (built by
                         build_release.py), with its own README and data dictionary

4_external/              open data from NHS England, ONS, CQC, PHS, the Welsh and NI
                         governments and others, one folder per dataset; compiled/
                         holds two tables put together from public sources. Four
                         folders (beds, catchment, cqc, outpatient) include the
                         script that cut their download down to what is shipped

docs/                    the interactive website (built by
                         3_analysis/website/build_website.py)
```

`paths.py` defines every location; scripts import it, so they run from any
working directory. `data_loading.py`, beside it, holds the loaders shared by
stage 3.

### What is not included

* **The original FOI responses.** We do not publish the letters, spreadsheets and
  documents the organisations sent us, or their text conversions, to protect the
  privacy of the people who wrote and are named in them. A response typically
  names the FOI officer who answered it and gives their contact details, and many
  name the staff responsible for particular AI systems or for AI governance.
  Those individuals answered on behalf of their organisation and did not agree to
  be named in a public research dataset. The organisations also hold the
  copyright in their responses.

  The analysis starts from the structured extractions in `1_extraction/json/`,
  which keep every answer the paper uses. Where an answer named an individual,
  the name has been replaced by their role (for example "Chief Information
  Officer"). The study is about organisations, and no result depends on who
  answered. A specific response can be requested from the organisation that
  issued it.

  `2_tables/provenance/census_december_recheck.csv` cites the unpublished files
  (`1_extraction/raw_responses/`, `1_extraction/markdown/`) as the source of
  each change it records.
* **Raw device-register records.** `2_tables/inputs/regulation.csv` holds the
  register evidence used in the paper. The raw records behind it, retrieved from
  [HARI](https://hari.hardianhealth.com), are not redistributed;
  `make registers` (`2_tables/fetch_hari_registers.py`) downloads them
  again into `2_tables/provenance/registers/hari_raw/`.

## Paper figures and tables

| In the paper | Script | Output |
|---|---|---|
| Fig. 1, study flow | `3_analysis/figures/fig_study_flow.py` | `3_analysis/figures/output/study_flow.*` |
| Fig. 2, adoption over time | `fig_adoption_over_time.py` | `adoption_over_time.*` |
| Fig. 3, departments | `fig_departments.py` | `departments.*` |
| Fig. 4, NICE group and model type; diffusion by purpose | `fig_nice_group_by_model_type.py`, `fig_diffusion_by_purpose.py` | `nice_group_by_model_type.*`, `diffusion_by_purpose.*` |
| Fig. 5, characteristics associated with the PSAI | `fig_psai_predictors.py` | `psai_predictors.*` |
| Fig. 6, map by health system area | `fig_map_by_area.py` (website: `3_analysis/website/build_website.py`) | `map_by_area.*`, `3_analysis/output/area_adoption_map.csv` |
| Extended Data Fig. 1, deployments by creator | `fig_deployments_by_creator.py` | `deployments_by_creator.*` |
| Extended Data Fig. 2, vendor country | `fig_vendor_countries.py` | `vendor_countries.*` |
| Extended Data Table 1, response completeness | `3_analysis/tables/build_response_completeness.py` | `3_analysis/tables/output/response_completeness.csv`, `response_completeness_notes.csv` (numbers in the caption) |
| Extended Data Table 2, NICE group by model type | `3_analysis/manuscript_numbers.py` | `3_analysis/output/nice_by_model_type_deployed.csv` |
| Extended Data Table 4, PSAI models | `3_analysis/index/model_adoption_index.py` | `3_analysis/output/ai_index_models.csv`, `ai_index_cv.csv` |
| Extended Data Table 5, extraction accuracy | `1_extraction/validation/score_manual.py` | `1_extraction/validation/results/summary.csv` |
| Extended Data Table 6, department categories | `3_analysis/tables/build_department_table.py` | `3_analysis/tables/output/department_categories.csv` |
| Supplementary Table 1, time to first deployment | `3_analysis/tables/build_first_deployment_table.py` | `3_analysis/tables/output/time_to_first_deployment.csv` |
| Supplementary Table 2, device registration | `3_analysis/tables/build_device_registration_table.py` | `3_analysis/tables/output/device_registration.csv` |
| Supplementary Table 3, PSAI sensitivity | `3_analysis/index/robustness_checks.py` | `3_analysis/output/robustness_index.csv` |
| Supplementary Table 4, clustering | `3_analysis/index/ai_spread_analysis.py`, `ics_adoption_index.py` | `3_analysis/output/ai_spread_summary.csv`, `ics_variance_summary.csv` |
| Supplementary Data 1, PSAI of every organisation | `3_analysis/index/build_supplementary_tables.py` | `3_analysis/output/supplementary_data_adoption_index.xlsx` |
| Every number quoted in the text | `3_analysis/manuscript_numbers.py` | printed |

Extended Data Tables 3, 7 and 8 and Supplementary Table 5 (the FOI questionnaire)
describe sources and methods and are not computed. Figure scripts are in
`3_analysis/figures/`, and `make_figures.py` draws them all. Figures are saved
as PNG; `.venv/bin/python 3_analysis/figures/make_figures.py --formats png,pdf`
also writes the vector PDFs used in the manuscript (not kept in the repository).
Tables are written as CSV and typeset by hand in the manuscript.

## Running

Python 3.13 and [uv](https://docs.astral.sh/uv/):

```
uv sync
./run_all.sh            # stages 2 and 3, the accuracy check, then the website (about 4 minutes)
./run_all.sh tables     # stage 2 only
./run_all.sh analysis   # stage 3 only
./run_all.sh website    # rebuild the website into docs/
```

`run_all.sh` uses the environment that `uv sync` creates (`.venv/`); set
`PYTHON` to use another interpreter. `make all`, `make tables` and
`make analysis` do the same through `uv run`. A full run reproduces every
number in the paper.

Stage 1 calls the OpenAI API and needs the FOI responses, which are not
included (see above). It runs as:

```
uv run python 1_extraction/extract.py
```

reading `1_extraction/raw_responses/`, writing markdown to `markdown/` and JSON to `json/`,
and skipping organisations that already have a JSON.

### Notes

* Stage 2 starts from the hand-curated `2_tables/inputs/census.xlsx`,
  one row per AI system per organisation, built from the JSON extractions and
  checked against public sources. No script rebuilds it. How it was built is in
  `2_tables/guides/census_changes.md`; the changes from a final
  re-check of every reply and public source (December 2026) are in
  `2_tables/provenance/census_december_recheck.csv`.
* `nice_oecd_classifications.csv`, `regulation.csv` and `vendor_countries.csv`
  were compiled by a Claude agent (Anthropic) from public sources. NICE ESF
  group, OECD model type and vendor country come from vendor and product
  documentation. Device registration comes from the HARI register aggregator,
  following the brief in `2_tables/guides/hari_search_guide.md`, with the
  register fields then filled by `2_tables/fetch_hari_registers.py`.
  The authors reviewed every entry; `classification_note` and `hari_note` give
  the reasoning for each, and the files were checked again in December 2026.
* The yes/no survey items in `organisation_data.csv` are derived from the
  extracted answers by fixed rules in `build_org_response_tables.py`. Answers
  the extraction missed or misread were corrected by hand in the reply's JSON.
* The outpatient extracts in `4_external/outpatient/` are the ones used in the
  paper, and `run_all.sh` reads them as shipped. `outpatient/prepare_outpatient_extracts.py`
  records how they were made from the 2024/25 publications; it is not part of
  the pipeline, because the publishers have since revised these tables.
  Download links for every external file are in `SOURCES.md`.
* Postcodes (from `surveyed_organisations.csv`) are geocoded from
  `4_external/postcodes/postcode_latlon_cache.json`.

## Licences

* **Code** (all `.py`, `.sh`, `Makefile` and the website template): BSD 3-Clause
  licence, see [`LICENSE`](LICENSE).
* **Data compiled by the authors** (`1_extraction/json/`, `1_extraction/validation/`,
  `2_tables/`, `3_analysis/` outputs, `4_external/compiled/`): [Creative Commons Attribution 4.0
  International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/), see
  [`LICENSE-DATA`](LICENSE-DATA).
* **Third-party data** in `4_external/` keeps its original terms; sources and
  links are listed in [`SOURCES.md`](SOURCES.md). Most of it is published under
  the Open Government Licence; the exceptions (mySociety, SSNAP, JAG, postcode
  lookups, flags) are listed there. The map boundaries need the attribution given in
  `SOURCES.md`:

  > Map boundaries: England and Wales: Source: Office for National Statistics licensed under the Open Government Licence v.3.0. Contains OS data © Crown copyright and database right 2023. Scotland: Copyright Scottish Government, contains Ordnance Survey data © Crown copyright and database right 2018. Northern Ireland: Department of Health trust boundaries, from OpenDataNI, licensed under the Open Government Licence v3.0.

  Country flags are from
  [lipis/flag-icons](https://github.com/lipis/flag-icons) (MIT). The website
  includes [D3](https://d3js.org) (ISC licence).
