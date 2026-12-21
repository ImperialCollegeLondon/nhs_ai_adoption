"""Cut CQC's latest-ratings workbook down to the NHS acute hospital locations.

The source is CQC's "Latest ratings" file (4_external/cqc/
01_October_2026_Latest_ratings.ods, 27 MB, from
https://www.cqc.org.uk/about-us/transparency/using-cqc-data). It is not kept
in git; this script reads it and writes the slice the service profile uses,
which is:

    sheet     Locations
    rows      Location Type == "NHS Healthcare Organisation" and Location
              Primary Inspection Category starts "Acute hospital - NHS"
              (non-specialist and specialist)
    output    4_external/cqc/01_October_2026_Latest_ratings_Locations.csv

Standard library only for the read (the project venv has no ODS reader): the
workbook is streamed from its content.xml.

    python 4_external/cqc/slim_cqc_ratings.py [--force]

Skips the 100 s read when the slice is newer than the workbook and this script.
"""
from __future__ import annotations

import csv
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import sys  # noqa: E402
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "paths.py").exists())))
import paths  # noqa: E402
ROOT = paths.ROOT
CQC = paths.EXTERNAL / "cqc"
SRC = CQC / "01_October_2026_Latest_ratings.ods"
OUT = CQC / "01_October_2026_Latest_ratings_Locations.csv"
SHEET = "Locations"

T = "{urn:oasis:names:tc:opendocument:xmlns:table:1.0}"
TX = "{urn:oasis:names:tc:opendocument:xmlns:text:1.0}"
OFF = "{urn:oasis:names:tc:opendocument:xmlns:office:1.0}"


def _cell(c: ET.Element) -> str:
    v = c.get(OFF + "value")
    if v is not None and c.get(OFF + "value-type") in {"float", "percentage", "currency"}:
        return v
    if c.get(OFF + "date-value") is not None:
        return c.get(OFF + "date-value")
    return "\n".join("".join(p.itertext()) for p in c.findall(TX + "p"))


def rows(src: Path, sheet: str):
    """Yield the rows of one sheet as lists of strings, trailing blanks dropped."""
    with zipfile.ZipFile(src) as z, z.open("content.xml") as f:
        inside = False
        for event, el in ET.iterparse(f, events=("start", "end")):
            if el.tag == T + "table":
                if event == "start":
                    inside = el.get(T + "name") == sheet
                else:
                    if inside:
                        return
                    el.clear()
            elif event == "end" and el.tag == T + "table-row":
                if inside:
                    row = []
                    for c in el:
                        if c.tag in (T + "table-cell", T + "covered-table-cell"):
                            rep = min(int(c.get(T + "number-columns-repeated", "1")), 200)
                            row.extend([_cell(c)] * rep)
                    while row and row[-1] == "":
                        row.pop()
                    if row:
                        yield row
                el.clear()


def main() -> None:
    if not SRC.exists():
        if OUT.exists():
            print(f"{SRC.relative_to(ROOT)} not found; keeping existing {OUT.relative_to(ROOT)}")
            return
        raise SystemExit(
            f"CQC ratings data not found: {SRC.relative_to(ROOT)}\n"
            "Download the 'Latest ratings' ODS file manually from:\n"
            "  https://www.cqc.org.uk/about-us/transparency/using-cqc-data\n"
            f"and place it at {SRC.relative_to(ROOT)}"
        )
    if (OUT.exists() and "--force" not in sys.argv
            and OUT.stat().st_mtime >= max(SRC.stat().st_mtime, Path(__file__).stat().st_mtime)):
        print(f"{OUT.relative_to(ROOT)} is newer than {SRC.name} and this script; "
              "skipping (--force to rebuild)")
        return
    it = rows(SRC, SHEET)
    header = next(it)
    kind = header.index("Location Type")
    category = header.index("Location Primary Inspection Category")
    n = 0
    with open(OUT, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        for row in it:
            row += [""] * (len(header) - len(row))
            if row[kind] == "NHS Healthcare Organisation" and row[category].startswith(
                    "Acute hospital - NHS"):
                w.writerow(row)
                n += 1
    print(f"wrote {OUT.relative_to(ROOT)}: {n} rows")


if __name__ == "__main__":
    main()
