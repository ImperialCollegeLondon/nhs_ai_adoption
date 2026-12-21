# Extraction accuracy

How accurately did the pipeline turn FOI responses into data? Measured against
hand extractions of 19 responses (Extended Data Table 5).

## Design

* **Reference:** 19 responses were extracted by hand into the
  pipeline's JSON schema. These are their files in `1_extraction/json/`,
  which the analysis uses.
* **Pipeline:** the same responses run through the pipeline extraction,
  giving `pipeline_json/`. The raw responses and their conversions are
  not published, because they reproduce the letters (see the main README).
* **Fields:** only those the paper uses. For each system: AI name, vendor,
  creator type, deployment date, setting and status, on the vocabularies of
  `census.xlsx`, plus product, vendor and department on its
  curated lists. For each response: the stated counts and the eight data,
  patient-involvement and governance yes/no items.
* **Mapping to the curated lists:** both sources' free text goes through one
  fixed rule (`to_product`, `to_vendor`, `to_departments` in `common.py`):
  the curated raw-to-canonical pairs learned only from the organisations outside the
  19, else the closest list entry. Neither source is cleaned by hand.
* **Yes/no rule:** answers are turned into yes / no / not stated with the
  paper's own rule (`derive_label_from_raw` in
  `2_tables/build_org_response_tables.py`).
* **Duplicates:** repeated entries of one listed product from one vendor in a
  response are merged, in both sources alike.

Two columns are reported:

* *As extracted:* every pipeline record.
* *After exclusion:* without the pipeline records that the curation excludes
  from the study, each with its reason in `exclusion_reasons_manual.csv`.

## Running

```
python 1_extraction/validation/score_manual.py
```

About 20 seconds. Writes to `results/`:

| File | Contents |
|---|---|
| `summary.csv` | every metric in the table, for both columns, with its n |
| `per_response.csv` | systems per response in each source |
| `matches.csv` | how each hand-extracted system was paired with a pipeline record |
| `unmatched.csv` | records with no counterpart, with the exclusion reason for pipeline extras |

The script warns if a pipeline record missing from the hand extraction has no
recorded exclusion reason.
