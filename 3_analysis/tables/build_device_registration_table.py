"""Supplementary Table 2: UK medical device registration of the commercial AI
systems reported only in clinical use, overall and by NICE ESF group.

Registered systems are counted under the highest UK class held. Systems are
those of 2_tables/output/ai_system_inventory.csv with a commercial creator, a
register lookup, at least one deployment and a clinical setting.

Writes 3_analysis/tables/output/device_registration.csv, one cell per table
cell as "n (%)".
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

import sys  # noqa: E402
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "paths.py").exists())))
import paths  # noqa: E402

OUT = paths.PAPER_TABLES_OUT / "device_registration.csv"

GROUPS = ["Tier C: drive clinical management", "Tier C: diagnose",
          "Tier A: system service", "Outside ESF scope"]
ROWS = [  # (label, column, value)
    ("Registered in the UK", "register_status", "registered"),
    ("Class I", "register_class", "I"),
    ("Class IIa", "register_class", "IIa"),
    ("Class IIb", "register_class", "IIb"),
    ("Class III", "register_class", "III"),
    ("In vitro diagnostic or procedure pack", "register_class", "other"),
    ("Vendor registered for other products only", "register_status", "vendor_only"),
    ("Registered outside the UK only", "register_status", "abroad_only"),
    ("Not found on any register", "register_status", "not_found"),
]


def clinical_commercial() -> pd.DataFrame:
    u = pd.read_csv(paths.TABLES_OUT / "ai_system_inventory.csv")
    return u[(u["creator_type"] == "commercial") & u["register_status"].notna()
             & (u["n_deployments"] > 0)
             & u["setting"].astype(str).str.lower().str.startswith("clinical")]


def main() -> None:
    d = clinical_commercial()
    other = set(d["nice_esf_group"]) - set(GROUPS)
    if other:
        raise SystemExit(f"NICE groups not in the table: {sorted(other)}")
    cols = {f"All (n={len(d)})": d}
    for g in GROUPS:
        s = d[d["nice_esf_group"] == g]
        cols[f"{g} (n={len(s)})"] = s
    table = pd.DataFrame({
        "": [label for label, _, _ in ROWS],
        **{name: [f"{(s[c] == v).sum()} ({100 * (s[c] == v).mean():.0f}%)" if len(s) else ""
                  for _, c, v in ROWS]
           for name, s in cols.items()},
    })
    OUT.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT, index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
