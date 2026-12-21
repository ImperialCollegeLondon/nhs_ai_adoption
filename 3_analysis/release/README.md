# NHS AI census: data

Data behind "A Nationwide Census of Artificial Intelligence Adoption in UK Acute Care"
(Balston AJ†, Walker JNR†, Ezaz-Nikpay N†, Nelson APK, Zeina M, Tzoulaki I, Faisal AA; †equal contribution).

A census of AI systems deployed or in development in all 161 NHS acute trusts and health boards in
the UK, from Freedom of Information (FOI) requests and public sources. Requests were first sent
between July and November 2025, with later requests to organisations that did not initially respond.
Deployments up to January 2026 are included.

## Files

| File | Rows | Contents |
|---|---|---|
| `final_census.csv` | 549 | One row per AI system per organisation: 343 deployed, 206 in development |
| `ai_products.csv` | 229 | One row per unique AI system: vendor, NICE and OECD classification, UK device registration, counts |
| `vendors.csv` | 141 | One row per vendor: country, systems, counts |
| `organisations.csv` | 161 | One row per surveyed organisation: FOI outcome, yes/no answers, characteristics, and the Public-Source AI Adoption Index (PSAI) with its three domain scores for the 137 responders |
| `data_dictionary.csv` | | Every column in these files |

## Notes

- System counts in `organisations.csv` are blank for organisations that did not respond. Systems found
  for them in public sources are in `final_census.csv`.
- `foi_outcome` in `organisations.csv` gives the result of each FOI request: 137 responded, 14 refused on cost,
  5 refused on cybersecurity grounds and 5 did not reply.
- Columns starting `q4_` to `q11c_` are yes/no answers, numbered as in the questionnaire (Supplementary Table 5
  of the paper).
- Blank yes/no answers were not answered; they are not "no".
- Where an organisation withheld a system's name, the name contains "withheld".
- The original FOI responses are not included. Free-text answers, with individuals' names replaced by
  their role, are in the code repository (`1_extraction/json/`).
- UK device registration was looked up through HARI (Hardian Health, https://hari.hardianhealth.com/) on
  18-19 September 2026.
- Code: https://github.com/ImperialCollegeLondon/nhs_ai_adoption

## Licence

The authors' data: CC BY 4.0. Organisation characteristics in `organisations.csv` (beds, league table,
digital maturity, organisation codes and types) are public sector information from NHS England and the
devolved administrations, licensed under the Open Government Licence v3.0.
