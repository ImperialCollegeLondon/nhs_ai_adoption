"""Extended Data Fig. 2: where the vendors behind NHS AI are based.

One wedge per distinct vendor country with at least MIN_OWN_WEDGE vendors;
smaller countries are grouped into one wedge per bloc. Colour shows the bloc
and the flag the country; "Unknown" is a hatched neutral wedge.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.image as mpimg
import matplotlib.pyplot as plt
import pandas as pd
import sys  # noqa: E402
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "paths.py").exists())))
import paths  # noqa: E402
from matplotlib.offsetbox import AnnotationBbox, OffsetImage
from matplotlib.patches import Wedge
from plot_style import apply_plot_style, apply_theme, save

VENDORS_CSV = paths.TABLES_OUT / "unique_vendors.csv"

MIN_OWN_WEDGE = 3     # vendors; below this a country joins its bloc's tail
UNKNOWN = "Unknown"

# Flags (4_external/flags, lipis/flag-icons) for the countries with their own
# wedge, rasterised once into .flagcache/.
FLAG_DIR = paths.EXTERNAL / "flags"
FLAG_CACHE = Path(__file__).parent / ".flagcache"
FLAG_WIDTH = 160  # px
ISO = {"United Kingdom": "gb", "United States": "us", "Australia": "au",
       "Netherlands": "nl", "Germany": "de", "France": "fr", "Belgium": "be",
       "Denmark": "dk", "Israel": "il"}
GAP_DEG = 0.6  # surface gap between adjacent wedges

# Countries outside the UK, US and EU-27 are "Rest of world".
EU_27 = {
    "Austria", "Belgium", "Bulgaria", "Croatia", "Cyprus", "Czechia",
    "Czech Republic", "Denmark", "Estonia", "Finland", "France", "Germany",
    "Greece", "Hungary", "Ireland", "Italy", "Latvia", "Lithuania",
    "Luxembourg", "Malta", "Netherlands", "Poland", "Portugal", "Romania",
    "Slovakia", "Slovenia", "Spain", "Sweden",
}
BLOC_ORDER = ["United Kingdom", "United States", "European Union", "Rest of world"]

R_HOLE, R_OUT = 0.50, 1.00

FLAG_ZOOM_IN = 0.115   # flags sitting inside a wedge
FLAG_ZOOM_OUT = 0.100  # flags sitting out in the label gutter
# A wedge narrower than this cannot hold a flag without it spilling into the
# neighbours, so its flag goes out to the label instead.
INSIDE_MIN_DEG = 26.0


def bloc_of(country: str) -> str:
    if country in ("United Kingdom", "United States"):
        return country
    return "European Union" if country in EU_27 else "Rest of world"


def build_frame() -> tuple[pd.DataFrame, dict]:
    v = pd.read_csv(VENDORS_CSV)
    v["country"] = v["country"].astype(str).str.strip()
    counts = v["country"].value_counts()

    rows = []
    tails: dict[str, list[tuple[str, int]]] = {}
    for country, n in counts.items():
        if country == UNKNOWN:
            continue
        bloc = bloc_of(country)
        if n >= MIN_OWN_WEDGE:
            rows.append({"label": country, "country": country, "bloc": bloc,
                         "n": int(n), "kind": "country"})
        else:
            tails.setdefault(bloc, []).append((country, int(n)))

    for bloc in BLOC_ORDER:
        tail = tails.get(bloc, [])
        if not tail:
            continue
        total = sum(n for _, n in tail)
        where = "in the EU" if bloc == "European Union" else "elsewhere"
        rows.append({
            "label": f"{len(tail)} more {where}", "country": None,
            "bloc": bloc, "n": total, "kind": "tail",
            "members": ", ".join(f"{c} ({n})" for c, n in sorted(tail)),
        })

    n_unknown = int(counts.get(UNKNOWN, 0))
    if n_unknown:
        rows.append({"label": UNKNOWN, "country": None, "bloc": UNKNOWN,
                     "n": n_unknown, "kind": "unknown"})

    df = pd.DataFrame(rows)
    # Ordered by bloc, then by size within it, so the blocs form contiguous
    # arcs and the ring reads outward from the largest.
    order = {b: i for i, b in enumerate([*BLOC_ORDER, UNKNOWN])}
    df["_bloc_rank"] = df["bloc"].map(order)
    # Tails sit at the end of their own bloc whatever their size.
    df["_tail"] = (df["kind"] != "country").astype(int)
    df = df.sort_values(["_bloc_rank", "_tail", "n"],
                        ascending=[True, True, False]).reset_index(drop=True)

    meta = {"n_vendors": int(counts.sum()), "n_countries": int(
        (counts.index != UNKNOWN).sum()), "n_unknown": n_unknown,
        "n_wedges": len(df)}
    return df, meta


def make_figure(out_path: Path) -> None:
    th = apply_theme()
    df, meta = build_frame()
    total = meta["n_vendors"]

    colours = {**th["bloc"], UNKNOWN: th["not_assessed"]}
    segments, start = [], 90.0   # (theta1, theta2, colour), clockwise from the top
    for _, r in df.iterrows():
        span = 360.0 * r["n"] / total
        segments.append((start - span, start, colours[r["bloc"]]))
        start -= span

    fig = plt.figure(figsize=(7.9, 4.75), facecolor=th["surface"])
    ax = fig.add_axes([0.0, 0.01, 0.70, 0.92])
    fig.text(0.035, 0.965, "Where the vendors behind NHS AI are based",
             fontsize=9.4, color=th["ink"], va="top", ha="left")
    for t1, t2, colour in segments:
        pad = min(GAP_DEG / 2, max((t2 - t1) / 6, 0.0))
        ax.add_patch(Wedge((0, 0), R_OUT, t1 + pad, t2 - pad, width=R_OUT - R_HOLE,
                           facecolor=colour, edgecolor=th["surface"], linewidth=0.8,
                           antialiased=True))
    for i in df.index[df["kind"] == "unknown"]:
        t1, t2, _ = segments[i]
        ax.add_patch(Wedge((0, 0), R_OUT, t1, t2,
                           width=R_OUT - R_HOLE, facecolor="none",
                           hatch="////", edgecolor=th["rule"],
                           linewidth=0.0, zorder=4))

    # Limits before labelling: _label_ring measures each label to place its
    # flag. The ring sits right of centre; the leader labels go on the left.
    ax.set_aspect("equal")
    ax.set_xlim(-2.05, 1.18)
    ax.set_ylim(-1.22, 1.22)
    ax.axis("off")
    ax.grid(False)

    _label_ring(ax, segments, df, th, total)

    ax.text(0, 0.10, f"{total}", ha="center", va="center", fontsize=20,
            color=th["ink"])
    ax.text(0, -0.12, "distinct\nvendors", ha="center", va="center",
            fontsize=7.2, color=th["ink_secondary"], linespacing=1.3)

    _legend(fig, df, th, total)

    tidy = df[["label", "country", "bloc", "n", "kind"]].copy()
    tidy["pct"] = (100 * tidy["n"] / total).round(1)
    tidy["members"] = df.get("members")
    tidy.to_csv(Path(out_path).with_suffix(".csv"), index=False)

    by_bloc = df.groupby("bloc")["n"].sum()
    print(f"    {total} vendors from {meta['n_countries']} countries in "
          f"{meta['n_wedges']} wedges; UK {by_bloc.get('United Kingdom', 0)}, "
          f"US {by_bloc.get('United States', 0)}, "
          f"EU {by_bloc.get('European Union', 0)}, "
          f"rest {by_bloc.get('Rest of world', 0)}, "
          f"unknown {meta['n_unknown']}", end=" ")
    save(fig, out_path)


def _flag_image(country):
    cc = ISO.get(country)
    if cc is None:
        return None
    png = FLAG_CACHE / f"{cc}_{FLAG_WIDTH}.png"
    if not png.exists():
        import cairosvg  # only needed to add a flag
        FLAG_CACHE.mkdir(exist_ok=True)
        cairosvg.svg2png(url=str(FLAG_DIR / f"{cc}.svg"), write_to=str(png), output_width=FLAG_WIDTH)
    return mpimg.imread(png)


def _flag(ax, country, x, y, zoom, th):
    img = _flag_image(country) if country else None
    if img is None:
        return
    box = OffsetImage(img, zoom=zoom, interpolation="antialiased")
    ab = AnnotationBbox(box, (x, y), frameon=True, pad=0.0,
                        bboxprops={"edgecolor": th["rule"],
                                   "linewidth": 0.4, "facecolor": "none"})
    ab.set_zorder(8)
    ax.add_artist(ab)


def _label_ring(ax, segments, df, th, total) -> None:
    """Flag plus count on each wedge; wide wedges keep theirs inside."""
    import numpy as np

    outside = []
    for (t1, t2, _), (_, r) in zip(segments, df.iterrows()):
        mid = np.deg2rad((t1 + t2) / 2)
        span = t2 - t1
        pct = 100 * r["n"] / total
        if span >= INSIDE_MIN_DEG and r["kind"] == "country":
            rad = (R_HOLE + R_OUT) / 2
            _flag(ax, r["country"], rad * np.cos(mid), rad * np.sin(mid) + 0.10,
                  FLAG_ZOOM_IN, th)
            ax.text(rad * np.cos(mid), rad * np.sin(mid) - 0.085,
                    f"{r['n']}\n{pct:.0f}%", ha="center", va="center",
                    fontsize=7.6,
                    color="#ffffff", linespacing=1.25, zorder=9)
        else:
            outside.append((r, mid, pct))

    # The rest get a leader to a right-aligned label left of the ring, each
    # flag placed from its label's measured extent.
    rows = sorted(outside, key=lambda o: -np.sin(o[1]))
    want = [np.sin(o[1]) * 1.10 for o in rows]
    ys = _spread(want, 0.155)
    ax.figure.canvas.draw()
    for (r, mid, pct), y in zip(rows, ys):
        x0, y0 = R_OUT * np.cos(mid), R_OUT * np.sin(mid)
        text_x = -1.20
        ax.plot([x0 * 1.015, text_x + 0.035], [y0 * 1.015, y],
                color=th["rule"], lw=0.5, zorder=2)
        label = f"{r['label']}   {r['n']}   {pct:.0f}%"
        t = ax.text(text_x, y, label, ha="right", va="center", fontsize=7.0,
                    color=th["ink_secondary"], zorder=9)
        if r["kind"] != "country":
            continue
        bb = t.get_window_extent(ax.figure.canvas.get_renderer())
        left = ax.transData.inverted().transform((bb.x0, bb.y0))[0]
        _flag(ax, r["country"], left - 0.105, y, FLAG_ZOOM_OUT, th)


def _spread(values, gap):
    """Push labels apart vertically, preserving order."""
    out = list(values)
    for i in range(1, len(out)):
        if out[i - 1] - out[i] < gap:
            out[i] = out[i - 1] - gap
    return out


def _legend(fig, df, th, total) -> None:
    import matplotlib.patches as mpatches

    by_bloc = df.groupby("bloc")["n"].sum()
    keys = [b for b in [*BLOC_ORDER, UNKNOWN] if b in by_bloc.index]
    colours = {**th["bloc"], UNKNOWN: th["not_assessed"]}
    handles = [
        mpatches.Patch(facecolor=colours[k], edgecolor=th["surface"],
                       hatch="////" if k == UNKNOWN else None,
                       label=f"{k}   {by_bloc[k]}   "
                             f"{100 * by_bloc[k] / total:.0f}%")
        for k in keys
    ]
    leg = fig.legend(handles=handles, title="Vendor base",
                     loc="upper left", bbox_to_anchor=(0.705, 0.90),
                     fontsize=7.2, title_fontsize=7.6, frameon=False,
                     handlelength=1.0, handleheight=1.0, labelspacing=0.5,
                     borderpad=0)
    leg._legend_box.align = "left"
    for t in leg.get_texts():
        t.set_color(th["ink_secondary"])
    leg.get_title().set_color(th["ink"])


if __name__ == "__main__":
    apply_plot_style()
    make_figure(paths.FIGURES_OUT / "vendor_countries")
    print("\nwrote vendor_countries.{png,csv}")
