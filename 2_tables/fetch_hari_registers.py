#!/usr/bin/env python3
"""Register evidence for the products in 2_tables/inputs/regulation.csv, from HARI.

HARI (https://hari.hardianhealth.com) aggregates the MHRA, FDA, EUDAMED, Health Canada
and TGA registers. The search is manual (2_tables/guides/hari_search_guide.md) and
leaves four hand columns in the working CSV: hari_uuid, hari_register_match,
register_status, hari_note. This script does the rest:

  --fetch   pull GET /api/devices/<uuid>/<register>/ for every UUID in hari_uuid into
            2_tables/provenance/registers/hari_raw/<uuid>.<register>.json (skips files already there;
            --refresh re-pulls). Logs every attempt. robots.txt allows /api/ at 1 s.
  --fill    from those files, write register_class, register_first_registered and
            named_us/eu/ca/au back into the working CSV, and check each row's
            register_status against what the files hold.

Default is both. No network in --fill.
"""
import argparse
import csv
import json
import re
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone

from pathlib import Path  # noqa: E402
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "paths.py").exists())))
import paths  # noqa: E402
ROOT = paths.ROOT
WORKING_CSV = paths.REGULATION
RAW_DIR = paths.PROVENANCE / "registers/hari_raw"
LOG_CSV = paths.PROVENANCE / "registers/hari_fetch_log.csv"

BASE = "https://hari.hardianhealth.com"
UA = "nhs_ai_adoption register check (research; contact via repository)"
REGISTERS = ["mhra", "fda", "eudamed", "health-canada", "tga"]
NAMED = {"named_us": "fda", "named_eu": "eudamed", "named_ca": "health-canada", "named_au": "tga"}
CLASS_RANK = {"Class III": 4, "Class IIb": 3, "Class IIa": 2, "Class I": 1}
CLASS_OUT = {"Class III": "III", "Class IIb": "IIb", "Class IIa": "IIa", "Class I": "I"}
FILLED = ["register_class", "register_first_registered", *NAMED]


# --------------------------------------------------------------------- fetch

def get_json(url, attempts=4):
    delay = 2.0
    for i in range(1, attempts + 1):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": UA}), timeout=60) as r:
                return json.loads(r.read().decode()), r.status, "ok"
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None, 404, "not_found"
            if e.code in (429, 500, 502, 503, 504) and i < attempts:
                time.sleep(delay)
                delay *= 2
                continue
            return None, e.code, f"http_{e.code}"
        except Exception as e:
            if i < attempts:
                time.sleep(delay)
                delay *= 2
                continue
            return None, None, f"error_{type(e).__name__}"
    return None, None, "exhausted"


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *a, **k):
        return None


def moved_to(uuid):
    """New UUID if HARI retired this one (the old device page 302s to the new), else None."""
    try:
        urllib.request.build_opener(_NoRedirect).open(
            urllib.request.Request(f"{BASE}/device/{uuid}/", headers={"User-Agent": UA}), timeout=30)
    except urllib.error.HTTPError as e:
        m = re.search(r"/device/([0-9a-f-]{36})/", e.headers.get("Location", ""))
        return m.group(1) if m and m.group(1) != uuid else None
    except Exception:
        return None
    return None


def fetch(rows, refresh=False):
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    uuids = sorted({u for r in rows for u in split(r["hari_uuid"])})
    new_log = not LOG_CSV.exists()
    n_ok = n_bad = 0
    moved = {}
    with open(LOG_CSV, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["hari_uuid", "register", "url", "http_status", "state", "retrieved_at"])
        if new_log:
            w.writeheader()
        for uuid in uuids:
            statuses = []
            for reg in REGISTERS:
                dest = RAW_DIR / f"{uuid}.{reg}.json"
                if dest.exists() and not refresh:
                    continue
                url = f"{BASE}/api/devices/{uuid}/{reg}/"
                payload, status, state = get_json(url)
                statuses.append(status)
                if state in ("ok", "not_found"):
                    tmp = dest.with_suffix(".json.part")
                    tmp.write_text(json.dumps(payload, indent=1))
                    tmp.replace(dest)
                    n_ok += 1
                else:
                    n_bad += 1
                    print(f"  ! {uuid} {reg}: {state}", file=sys.stderr)
                w.writerow(dict(hari_uuid=uuid, register=reg, url=url, http_status=status or "", state=state,
                                retrieved_at=datetime.now(timezone.utc).isoformat(timespec="seconds")))
                f.flush()
                time.sleep(1)
            if statuses and all(s == 404 for s in statuses):
                new = moved_to(uuid)
                if new:
                    moved[uuid] = new
                    w.writerow(dict(hari_uuid=uuid, register="device", url=f"{BASE}/device/{new}/",
                                    http_status=302, state="moved", retrieved_at=datetime.now(timezone.utc).isoformat(timespec="seconds")))
    for old, new in moved.items():
        print(f"MOVED {old} -> {new}: put the new UUID in hari_uuid, note the old one in hari_note, re-run", file=sys.stderr)
    print(f"{len(uuids)} devices: {n_ok} responses fetched, {n_bad} failed (failures are not written)", file=sys.stderr)


# ---------------------------------------------------------------------- fill

def split(s):
    return [x.strip() for x in (s or "").split(";") if x.strip()]


def load(uuid, reg):
    p = RAW_DIR / f"{uuid}.{reg}.json"
    return json.loads(p.read_text()) if p.exists() else None


def mhra_records(uuid, match):
    """MHRA registrations that are this product. HARI groups records per device; when it
    could not, it returns every record of the manufacturer (manufacturer_only) and the
    hand column hari_register_match says which of them count. A match string also
    narrows a grouped device whose records span several products (Stryker Mako)."""
    d = load(uuid, "mhra") or {}
    recs = d.get("registrations", [])
    if not match:
        return [] if d.get("manufacturer_only") else recs
    m = match.lower()
    out = []
    for r in recs:
        names = list(r.get("brand_trade_names") or []) + [p.get("brand_trade_name") or "" for p in r.get("products", [])]
        names.append(r.get("gmdn_term_name") or "")
        if any(m in n.lower() for n in names if n):
            out.append(r)
    return out


def named_on(uuid, reg):
    d = load(uuid, reg) or {}
    if d.get("manufacturer_only"):
        return False
    return bool(d.get("registrations") or d.get("devices"))


def fill(rows):
    errors = []
    for r in rows:
        uuids = split(r["hari_uuid"])
        status = r["register_status"].strip()
        for c in FILLED:
            r[c] = "not_applicable"
        if status == "not_found":
            if uuids:
                errors.append(f"{r['canonical_ai_name']}: not_found but hari_uuid set")
            continue
        if not uuids:
            errors.append(f"{r['canonical_ai_name']}: {status} but no hari_uuid")
            continue
        for u in uuids:
            if load(u, "mhra") is None:
                errors.append(f"{r['canonical_ai_name']}: no files for {u}; run --fetch")
        recs = [x for u in uuids for x in mhra_records(u, r["hari_register_match"])]
        if status == "registered":
            if not recs:
                errors.append(f"{r['canonical_ai_name']}: registered but no MHRA record matches (set hari_register_match?)")
                continue
            best = max((CLASS_RANK.get(x.get("device_sub_type_desc"), 0) for x in recs), default=0)
            r["register_class"] = next((v for k, v in CLASS_OUT.items() if CLASS_RANK[k] == best), "other") if best else "other"
            dates = sorted(x["first_registered_date"][:10] for x in recs if x.get("first_registered_date"))
            r["register_first_registered"] = dates[0] if dates else ""
        elif status == "abroad_only" and recs:
            errors.append(f"{r['canonical_ai_name']}: abroad_only but an MHRA record matches")
        if status in ("registered", "abroad_only"):
            for col, reg in NAMED.items():
                r[col] = "Y" if any(named_on(u, reg) for u in uuids) else "N"
    return errors


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fetch", action="store_true")
    ap.add_argument("--fill", action="store_true")
    ap.add_argument("--refresh", action="store_true", help="re-pull files already on disk")
    a = ap.parse_args()
    if not (a.fetch or a.fill):
        a.fetch = a.fill = True
    with open(WORKING_CSV, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        cols, rows = reader.fieldnames, list(reader)
    missing = [c for c in ("hari_uuid", "hari_register_match", "register_status", "hari_note", *FILLED) if c not in cols]
    if missing:
        sys.exit(f"{WORKING_CSV.name} lacks columns {missing}; run `make regulation-prepare`")
    if a.fetch:
        fetch(rows, a.refresh)
    if a.fill:
        errors = fill(rows)
        with open(WORKING_CSV, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            w.writerows(rows)
        counts = {}
        for r in rows:
            counts[r["register_status"]] = counts.get(r["register_status"], 0) + 1
        cls = {}
        for r in rows:
            if r["register_status"] == "registered":
                cls[r["register_class"]] = cls.get(r["register_class"], 0) + 1
        print(f"{len(rows)} products | " + " | ".join(f"{k} {counts.get(k, 0)}" for k in ("registered", "vendor_only", "abroad_only", "not_found")))
        print("class of registered products (highest MHRA class held): " + ", ".join(f"{k} {cls[k]}" for k in ("I", "IIa", "IIb", "III", "other") if k in cls))
        if errors:
            print("\n".join(errors), file=sys.stderr)
            sys.exit(1)


if __name__ == "__main__":
    main()
