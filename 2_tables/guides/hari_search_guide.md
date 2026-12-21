# HARI register search: (Claude agent brief)

One task: for every row of `2_tables/inputs/regulation.csv`, find the product on
HARI (https://hari.hardianhealth.com, Hardian Health's aggregator of the MHRA, FDA, EUDAMED,
Health Canada and TGA registers) and fill the four hand columns. A script then pulls the
register entries and fills the rest.

## Hand columns (you fill these, nothing else)

| Column | What to write |
| --- | --- |
| `hari_uuid` | The HARI device UUID(s) for this product, `;`-separated. For `vendor_only`, the UUID(s) that hold the vendor's UK records. Blank for `not_found`. The device page is `https://hari.hardianhealth.com/device/<uuid>/`. |
| `hari_register_match` | Only when HARI's device page says "showing all MHRA registrations for this manufacturer": a string that appears in the brand name or GMDN term of the MHRA records that are this product (`GI Genius`, `da Vinci Xi`, `Robotic surgical navigation system`). Otherwise blank. |
| `register_status` | `registered` (an MHRA record is this product), `vendor_only` (the vendor holds UK records, none for this product), `abroad_only` (named on FDA, EUDAMED, Health Canada or TGA, not on the MHRA register), `not_found`. |
| `hari_note` | One or two sentences: why this record is the trust's product, or what you searched and did not find. Cite the FOI file where its wording decided it. |

## Procedure per row

1. Search `https://hari.hardianhealth.com/search/?q=<term>` for, in order: the canonical
   product name; the vendor; the product name with spaces removed (registers write
   "LesionID", trusts write "Lesion ID"); any legal entity you know (Human Digital Twin Ltd
   for Sanome, Linkverse for GI Genius, Nuance for Dragon).
2. Read every result page. An early pass read only the first 12 hits and missed Qure.ai's
   UK entries at positions 13 and 14.
3. Open the device page. Read the MHRA section: which brand names, which class, since when.
4. Fill the four columns. A record counts as this product when it carries the name the trust
   used, or the vendor confirms it (Sanome's email confirmed MEMORI under Human Digital
   Twin Ltd). "Not found" is a failure to find, not evidence of non-registration.

## Traps

- Registers index legal entities and SKUs; trusts write nicknames. Always search the vendor.
- One canonical name can cover two products (Dragon Medical One and DAX Copilot).
- HARI retires device UUIDs occasionally (Koios DS and Epro moved between 4 and 18
  September 2026). The fetch script reports these as `moved`; update the UUID and note the old
  one in `hari_note`.
- Search results are not saved; the row is the record.

## Then

```
make registers   # pulls 2_tables/provenance/registers/hari_raw/<uuid>.<register>.json, fills the register_* columns
make tables      # validates regulation.csv and joins it into ai_system_inventory
```
