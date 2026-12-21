# External data sources

Every file under `4_external/` is listed here with its publisher and where to
get it. Public datasets are shipped as downloaded unless noted. The two files
marked **compiled** (in `compiled/`) were put together from public sources by a
Claude agent (Anthropic), and every row was checked by one of the authors; each
row carries its own evidence or source URL. They are the authors' data, under
CC BY 4.0 like the rest of the study data.

## Activity

| File | Publisher / dataset | URL |
|---|---|---|
| `hes_apc/hosp-epis-stat-admi-pla-2024-25.csv` | NHS England, Hospital Admitted Patient Care Activity 2024-25 (provider-level) | https://digital.nhs.uk/data-and-information/publications/statistical/hospital-admitted-patient-care-activity/2024-25 |
| `phs/inpatient_and_day_case_by_location_of_treatment_specialty.csv` | Public Health Scotland, Annual inpatient and day case activity | https://www.opendata.nhs.scot/dataset/annual-inpatient-and-daycase-activity/resource/0b1007b1-ce39-434a-807a-2d7555f9ef27 |
| `wales/main-specialty-by-lhb-provider-202425.xlsx` | Digital Health and Care Wales, Annual PEDW data tables | https://dhcw.nhs.wales/information-services/information-delivery/annual-pedw-data-tables/hospital-admissions-publications-tables |
| `ni/hs-inpatient-*-hts-tables-24-25.xlsx` | Department of Health NI, Inpatient and day case activity 2024/25 | https://www.health-ni.gov.uk/publications/hospital-statistics-inpatient-and-day-case-activity-202425 |
| `outpatient/outpatient_england_2024-25.csv` | Built by `outpatient/prepare_outpatient_extracts.py` from NHS England RTT monthly files 2024-25 | https://www.england.nhs.uk/statistics/statistical-work-areas/rtt-waiting-times/rtt-data-2024-25/ |
| `outpatient/outpatient_scotland_2024-25.csv` | Built from Public Health Scotland, Outpatient activity | https://www.opendata.nhs.scot/dataset/outpatient-activity |
| `outpatient/outpatient_wales_2024-25.csv` | Built from StatsWales outpatient activity | https://stats.gov.wales/en-GB/9e8f6f1d-d4aa-457a-a675-cc0e2caef3a5/start |
| `outpatient/outpatient_ni_2024-25.csv` | Built from Department of Health NI, Outpatient activity statistics 2024/25 | https://www.health-ni.gov.uk/publications/hospital-statistics-outpatient-activity-statistics-202425 |

The raw outpatient files are not shipped. The extracts were made from them by
`outpatient/prepare_outpatient_extracts.py`, which is not part of `run_all.sh`: the
publishers have since revised these tables, so a fresh download would not
reproduce the extracts used in the paper.

## Beds, finance, performance and quality

| File | Publisher / dataset | URL |
|---|---|---|
| `beds/Beds-Open-Overnight-Web_File-Q3-2025-26.xlsx` | NHS England, KH03 bed availability and occupancy (overnight) | https://www.england.nhs.uk/statistics/statistical-work-areas/bed-availability-and-occupancy/bed-data-overnight/ |
| `beds/devolved_nations_beds.csv` | built by `beds/prepare_devolved_beds.py`: average daily available beds, all specialties | see the three rows below |
| `phs/beds/` | Public Health Scotland, NHS Beds information in Scotland (quarterly), Beds by Board of Treatment and Specialty; quarter ending Dec 2025 used; resource modified 26 May 2026 | https://www.opendata.nhs.scot/dataset/hospital-beds-information |
| `wales/beds/HLTH0310.zip` | StatsWales HLTH0310, NHS beds by measure, specialty, organisation and month (figures revised January 2025; series ends March 2024, now published by DHCW); 2023-24 used. Retrieved from the Internet Archive copy of 4 April 2025 because the legacy StatsWales site has closed | https://web.archive.org/web/20250404215517/https://statswales.gov.wales/Download/File?fileName=HLTH0310.zip |
| `ni/hs-inpatient-pre-encompass-hts-tables-24-25.xlsx` | Department of Health NI, Hospital Statistics: inpatient and day case activity 2024/25, pre-encompass tables; 2022/23 used | https://www.health-ni.gov.uk/publications/hospital-statistics-inpatient-and-day-case-activity-202425 |
| `finance/TAC-data-published-in-NHS-*-accounts-for-2024-25.xlsx`, `finance/r100t_24_25.xlsx` | NHS England, NHS providers TAC data publications 2024-25 | https://www.england.nhs.uk/financial-accounting-and-reporting/nhs-providers-tac-data-publications/ |
| `league_table/england_acute_league_table_Q2_202526.xlsx` | NHS England, Acute trust league table Q2 2025-26 | https://www.england.nhs.uk/long-read/acute-trust-league-table-q2-2025-26/ |
| `cqc/01_October_2026_Latest_ratings.ods` | Care Quality Commission, Latest ratings (not shipped; `cqc/slim_cqc_ratings.py` writes the `_Locations.csv` extract) | https://www.cqc.org.uk/about-us/transparency/using-cqc-data |
| `digital_maturity/Digital+Maturity+Assessment+Results+Data+File+v2.xlsx` | NHS England, Digital Maturity Assessment 2024 and 2025 results | https://digital.nhs.uk/data-and-information/digital-maturity-assessment-report-2024-and-2025-results |
| `ssnap/SSNAP_clinical_FullResultsPortfolio_JanMar2026.xlsx` | Sentinel Stroke National Audit Programme, national results Jan-Mar 2026 | https://www.strokeaudit.org/results/Clinical-audit/National-Results.aspx |
| (no file; figures typed into `build_service_profile.py`) | Public Health Scotland, Scottish Stroke Improvement Programme annual report 2026 | https://publichealthscotland.scot/publications/scottish-stroke-improvement-programme/scottish-stroke-improvement-programme-annual-report-2026/ |
| `jag/registered_units.csv` | Joint Advisory Group on GI Endoscopy (Royal College of Physicians), participating services: the table of the page, saved as CSV | https://app.thejag.org.uk/RegisteredUnits.aspx |

## Organisations, geography and deprivation

| File | Publisher / dataset | URL |
|---|---|---|
| `ods/etr.csv`, `ods/ect.csv` | NHS England Organisation Data Service, NHS trusts (etr) and care trusts (ect) | https://digital.nhs.uk/services/organisation-data-service/export-data-files/csv-downloads/other-nhs-organisations |
| `compiled/devolved_org_types.csv` | **compiled**: trust-type assignment for Scottish, Welsh and NI boards, with evidence | (per row) |
| `postcodes/postcode_latlon_cache.json` | postcodes.io lookups (ONS Postcode Directory) of the organisation postcodes in `2_tables/inputs/surveyed_organisations.csv`, cached so the pipeline runs offline | https://postcodes.io/ |
| `catchment/ohid/*.csv` | Office for Health Improvement and Disparities, NHS acute hospital trust catchment populations | https://www.gov.uk/government/statistics/nhs-acute-hospital-trust-catchment-populations-april-2026 |
| `catchment/geo/lsoa*.csv`, `catchment/geo/imd2019_file7.csv` | ONS Open Geography Portal lookups; MHCLG English indices of deprivation 2019 (file 7) | https://geoportal.statistics.gov.uk/ ; https://www.gov.uk/government/statistics/english-indices-of-deprivation-2019 |
| `catchment/geo/dz2011_*.csv` | Public Health Scotland, data zone codes and population estimates (population file cut to 2019, all sexes, by `catchment/slim_dz_population.py`; the full 107 MB download is not shipped) | https://www.opendata.nhs.scot/dataset/population-estimates |
| `mysociety/*.csv` | mySociety, composite UK IMD and rural-urban classification | https://github.com/mysociety/composite_uk_imd |
| `geojsons/England_ICB_April_2023_Boundaries.geojson` | ONS, Integrated Care Boards (April 2023) Boundaries EN BGC (matched on GlobalID) | https://www.arcgis.com/home/item.html?id=9a49e4d6f9b148b4b6173c638a10971c |
| `geojsons/England_ICB_April_2026_Boundaries.geojson` | ONS, Integrated Care Boards (April 2026) Boundaries EN BFC, simplified (matched on GlobalID) | https://www.arcgis.com/home/item.html?id=56ea2366d7274cefb33dd2d83e9f6a10 |
| `geojsons/Wales_LHB_December_2023.geojson` | ONS, Local Health Boards (December 2023) Boundaries WA BFC, simplified (matched on GlobalID) | https://www.arcgis.com/home/item.html?id=73a5bf52650244edbd5dd33522042c84 |
| `geojsons/Index_of_Multiple_Deprivation_(Dec_2019)_Lookup_in_England.geojson` | ONS, Index of Multiple Deprivation (December 2019) Lookup in EN (same 32,844 rows) | https://www.arcgis.com/home/item.html?id=ad50773cd40e4907a450c5d8954a9d26 |
| `geojsons/uk_local_authorities.geojson` | 391 council outlines, original download not recorded. Equivalent to ONS, Local Authority Districts (December 2016) Boundaries UK BGC: outlines overlap by at least 98% and all 161 organisations fall in the same council. Ards and North Down is mislabelled 'East Coast'; no organisation is in it | https://www.arcgis.com/home/item.html?id=7c34f405ad78487eb5172158a4c2b82b |
| `geojsons/Scotland_NHSB_2014.geojson` | Scottish Government, NHS Health Boards - Scotland, simplified (boundaries in force from April 2014, 2019 codes; matched on code and area) | https://spatialdata.gov.scot/geonetwork/srv/api/records/f12c3826-4b4b-40e6-bf4f-77b9ed01dc14 |
| `geojsons/NI_Trusts.geojson` | OpenDataNI, Department of Health trust boundaries, simplified | https://admin.opendatani.gov.uk/dataset/0b04b46c-49af-45d5-b277-91b10937a01b |
| `flags/` | lipis/flag-icons (MIT) | https://github.com/lipis/flag-icons |

Attribution for the boundary files above, as each publisher requires. Use it with the
maps (the paper map and the interactive website) and any reuse of the files:

> Map boundaries: England and Wales: Source: Office for National Statistics licensed under the Open Government Licence v.3.0. Contains OS data © Crown copyright and database right 2023. Scotland: Copyright Scottish Government, contains Ordnance Survey data © Crown copyright and database right 2018. Northern Ireland: Department of Health trust boundaries, from OpenDataNI, licensed under the Open Government Licence v3.0.

## Licences

Unless listed here, the files above are public sector information published under
the [Open Government Licence v3.0](https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/).
Credit the publisher named in the table when reusing them.

- `mysociety/*.csv`: mySociety composite indices, CC BY 4.0 (the national
  indices they combine are OGL v3.0).
- `ssnap/`: Sentinel Stroke National Audit Programme, published by the Healthcare
  Quality Improvement Partnership (HQIP) under a Creative Commons Attribution licence
  (data.gov.uk listing).
- `postcodes/postcode_latlon_cache.json`: Contains OS data © Crown copyright and
  database right; Contains Royal Mail data © Royal Mail copyright and database
  right; Source: Office for National Statistics licensed under the Open Government
  Licence v3.0.
- `flags/`: MIT, see `flags/README.md`.
- `jag/registered_units.csv`: the list of participating services published on
  the Joint Advisory Group on GI Endoscopy website (Royal College of Physicians).
  It is publicly available, but the site states no open licence, so it is not
  covered by the Open Government Licence; it is included, with credit to JAG,
  only so the analysis can be reproduced. Copyright remains with the Royal
  College of Physicians.

## National programmes

| File | Publisher / dataset | URL |
|---|---|---|
| `compiled/national_initiatives.csv` | **compiled**: AI Diagnostic Fund, AI Award and similar national programmes, with a source URL per row | (per row) |

## Not shipped (typed into code or text)

- SICSAG report: https://publichealthscotland.scot/media/16832/22-09-06-sicsag-report.pdf
- Radiotherapy networks, England: https://www.england.nhs.uk/wp-content/uploads/2019/01/Operational-Delivery-Networks-for-External-Beam-Radiotherapy-Services-adults.pdf
- National radiotherapy plan, Scotland: https://www.gov.scot/publications/national-radiotherapy-plan-scotland/pages/1/
- NHS AI Award: https://www.england.nhs.uk/aac/what-we-do/how-can-the-aac-help-me/ai-award/
