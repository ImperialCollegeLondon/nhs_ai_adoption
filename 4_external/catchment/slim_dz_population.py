"""Cut Public Health Scotland's data zone population estimates down to the rows
build_catchment_deprivation.py uses.

The source is PHS "Data Zone (2011) Population Estimates" (107 MB, every year
2001 onwards, by sex), from https://www.opendata.nhs.scot/dataset/population-estimates.
It is over GitHub's 100 MB file limit, so only this slice is kept in git:

    rows      Year == 2019 and Sex == "All" (one row per 2011 data zone)
    columns   all, unchanged
    input     4_external/catchment/geo/dz2011_pop_est_full.csv (not in git)
    output    4_external/catchment/geo/dz2011_pop_est.csv

    python 4_external/catchment/slim_dz_population.py

Keeps the existing slice when the full download is not there.
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "paths.py").exists())))
import paths  # noqa: E402

GEO = paths.EXTERNAL / "catchment" / "geo"
SRC = GEO / "dz2011_pop_est_full.csv"
OUT = GEO / "dz2011_pop_est.csv"


def main() -> None:
    if not SRC.exists():
        print(f"{SRC.relative_to(paths.ROOT)} not found; keeping existing {OUT.relative_to(paths.ROOT)}")
        return
    with SRC.open(newline="", encoding="utf-8-sig") as f, OUT.open("w", newline="", encoding="utf-8") as g:
        r = csv.reader(f)
        w = csv.writer(g, lineterminator="\n")
        head = next(r)
        w.writerow(head)
        year, sex = head.index("Year"), head.index("Sex")
        n = 0
        for row in r:
            if row[year] == "2019" and row[sex] == "All":
                w.writerow(row)
                n += 1
    print(f"wrote {OUT.relative_to(paths.ROOT)}: {n} data zones")


if __name__ == "__main__":
    main()
