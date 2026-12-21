# How census.xlsx was built

`2_tables/inputs/census.xlsx` holds one row per AI system per
organisation. It is hand-curated. No script rebuilds it from the JSON, and
`run_all.sh` only reads it.

1. The systems in `1_extraction/json/` were merged with the public-source search
   (`2_tables/provenance/public_source_collection.xlsx`) into one table (March 2026).
2. That table was tidied by hand: product, vendor, creator type and department names were harmonised.
3. Blank `canonical_status` and `clean_deployment_date` cells were first
   filled from the reply's wording by a helper script, then checked by hand.
   A date whose source gave only a year (for example "2020",
   "Approx. 2023", or a range such as "2023-2024", which keeps the earliest
   year) is recorded as `YYYY`, not `YYYY-01`, so that it is not mistaken
   for a January.
4. Before submission, every reply and every public source was checked
   against the census (16-20 December 2026).
   `2_tables/provenance/census_december_recheck.csv` lists each change that
   check led to, with its basis, so that the last corrections before submission
   can be traced.
