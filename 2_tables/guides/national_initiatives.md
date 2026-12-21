# National initiatives: product mapping

Which deployed AI systems count as linked to a national funding or procurement
initiative. The mapping is `4_external/compiled/national_initiatives.csv` (one row per
initiative and product, with the programme page). `3_analysis/index/national_initiatives.py`
counts from it. Nothing is matched by regular expression; a product counts only if
it is named in the CSV.

```
python 3_analysis/index/national_initiatives.py
```

Outputs, in `3_analysis/output/`:

- `national_initiatives_summary.csv`: every count, with its sensitivities.
- `national_initiative_deployments.csv`: the deployed instances behind the combined total, one row each.
- `stroke_units_ssnap.csv`: SSNAP routinely admitting responders (England) and Welsh boards, with any stroke AI.

## Groups (`group` column)

| Group | Products | Source |
|---|---|---|
| `stroke` | Brainomix e-Stroke, RapidAI | NHS England stroke AI rollout (`nhse_stroke_ai_2025`). Wales: national e-Stroke deployment (`brainomix_2024`). |
| `stroke_withheld` | Hull_withheld_Stroke, EastSussex_withheld_Stroke | The FOI describes a stroke CT tool but withholds the name. Used in the SSNAP analysis; in the combined total only as a sensitivity. |
| `aidf_cxr` | Annalise CXR, Qure.ai qXR, Lunit INSIGHT CXR | AI Diagnostic Fund, 2023: chest X-ray AI for suspected lung cancer (`dhsc_ai_diagnostic_fund_2023`). |
| `lung_ct` | Aidence Veye, Qure.ai qCT, Deephealth, Hull_withheld_LungScreening, HLH Lung Cancer Screening Programme | Lung CT nodule AI. Used only for the chest and lung imaging total. |
| `copilot` | Microsoft Copilot | DHSC trial in 90 organisations, then the NHS England rollout. GitHub Copilot and Dragon Copilot are excluded. |
| `award` | AI in Health and Care Award Phase 4 products found in the census | The AAC round pages (`nhse_ai_award_round1_2020`, `nhse_ai_award_round2_2021`, `nhse_ai_award_round3_2023`) and the award landing page with its site map (`nhse_ai_award`). |
| `award_phase3` | CogStack, OSAIRIS (deployed); Optellum VNC, ARTIQ (in development only) | Round 2 Phase 3 (real-world evaluation). |
| `award_not_found` | EchoGo Pro, RITA, Zio, Optos AI, DLCExpert, Zebra bone health | Phase 4 awards that do not appear in the census. |
| `award_out_of_scope` | Healthy.io, eHub | Phase 4 awards that are primary care tools. |

The AI Award made 16 Phase 4 awards: 10 in Round 1, 4 in Round 2 and 2 in Round 3.
- **Round 1:** the Round 1 page lists nine; DLCExpert is on the site map, and EchoGo Pro is in the landing page count.
- **Ibex Galen:** the award went to Galen Breast. The census records "Ibex Galen", and two sites use Galen Prostate.
- **Brainomix e-Stroke:** a Round 1 award product, but counted under `stroke`.

## Counting rules

- **Unit:** deployed instances (`canonical_status == deployed`) in `census.xlsx`.
- **Combined total:** each instance counts once, in the order stroke, AIDF, Copilot, award. Phases 3 and 4 are included; Phase 4 only is a sensitivity.
- **SSNAP stroke units:** responders are those with an adoption index (`ai_spread_analysis.responders`). English trusts are kept when SSNAP (Jan–Mar 2026 clinical portfolio, Scoring Summary) lists a routinely admitting team, matched by trust name (`ai_spread_analysis.ssnap_isdn`). A trust counts as having stroke AI if it reports a deployed `stroke` or `stroke_withheld` product.
- **Wales:** health boards with a routinely admitting team in SSNAP's Wales ISDN. Powys has none.
