"""AI adoption by health system area, UK, on 2023 boundaries.

Two panels on the same areas:
  a  deployed AI systems per responding organisation
  b  mean Public-Source AI Adoption Index (PSAI) of responding organisations

Areas: England, the 42 Integrated Care Boards of April 2023 (ONS
ICB23, the systems trusts belonged to when they answered; a trust's ICB is the
DMA 2025 "ICS" column, the same assignment as ics_adoption_index.py);
Wales, the 7 local health boards; Scotland, the 14 NHS boards; Northern Ireland,
the 5 HSC trusts. Organisations outside England are placed by the point of
their registered address, so national bodies (e.g. Velindre, the Golden Jubilee)
count in the area that hosts them.

Responders are organisations with an adoption index (as in the model and the
ICS analysis). Areas with no responder are grey; areas resting on one responder
in England are hatched, because their value is one organisation's (outside
England almost every board has one acute organisation, so hatching there would
mark nearly every area and is left off). London is shown again
in an inset.

Writes map_by_area.png and 3_analysis/output/area_adoption_map.csv.

    python 3_analysis/figures/fig_map_by_area.py
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "paths.py").exists())))
import paths  # noqa: E402
ROOT = paths.ROOT
import data_loading as dl  # noqa: E402
import ics_adoption_index as ics  # noqa: E402
import model_adoption_index as mai  # noqa: E402
from plot_style import SEQUENTIAL_BLUE, WIDE, apply_plot_style, apply_theme, save  # noqa: E402

GEO = paths.EXTERNAL / "geojsons"
OUT_CSV = paths.OUTPUT / "area_adoption_map.csv"
NO_DATA = "#e3e3e3"
EDGE = "#ffffff"
HATCH_EDGE = "#52514e"
CMAP = LinearSegmentedColormap.from_list("seq_blue", SEQUENTIAL_BLUE[1:], N=256)
LONDON = (-0.56, 0.36, 51.27, 51.71)  # lon0, lon1, lat0, lat1
# Colour scale capped near the 95th percentile so one area (Cwm Taf Morgannwg, 15 from a single
# responder) does not wash out the rest; the colourbar shows an arrow for values above it.
CAP = {"deployed_per_responder": 6}


def icb_key(name: str) -> str:
    s = str(name).strip()
    s = s[4:] if s.upper().startswith("NHS ") else s
    for suf in (" INTEGRATED CARE BOARD", " ICB"):
        if s.upper().endswith(suf):
            s = s[: -len(suf)]
    return s.lower().replace("&", "and")


@dl.disk_cache(*(GEO / f for f in ("England_ICB_April_2023_Boundaries.geojson", "Wales_LHB_December_2023.geojson",
                                    "Scotland_NHSB_2014.geojson", "NI_Trusts.geojson")))
def areas():
    import geopandas as gpd

    def load(f, col, nation):
        g = gpd.read_file(GEO / f).to_crs("EPSG:4326")
        return g.assign(area=g[col], nation=nation)[["area", "nation", "geometry"]]

    return pd.concat([
        load("England_ICB_April_2023_Boundaries.geojson", "ICB23NM", "England"),
        load("Wales_LHB_December_2023.geojson", "LHB23NM", "Wales"),
        load("Scotland_NHSB_2014.geojson", "hbname", "Scotland"),
        load("NI_Trusts.geojson", "TrustName", "Northern Ireland"),
    ], ignore_index=True)


def organisations(poly) -> pd.DataFrame:
    """Every surveyed organisation with its area, responder flag, deployments and index."""
    import geopandas as gpd

    d = mai.frame()
    d["responder"] = d["ai_adoption_index"].notna()
    eng = ics.england()[["org_name", "ICS"]]
    d = d.merge(eng, on="org_name", how="left")
    keys = {icb_key(a): a for a in poly.loc[poly["nation"] == "England", "area"]}
    d["area"] = d["ICS"].map(lambda x: keys.get(icb_key(x)) if pd.notna(x) else None)
    bad = d[(d["nation"] == "England") & d["area"].isna()]
    if len(bad):
        raise ValueError(f"English organisations with no 2023 ICB: {bad['org_name'].tolist()}")

    geo = dl.org_latlon(dl.assign_org_lads(dl.uk_bed_panel()))[["_org_norm", "lat", "lon"]]
    dev = d[d["nation"] != "England"].merge(geo.drop_duplicates("_org_norm"), on="_org_norm", how="left")
    if dev[["lat", "lon"]].isna().any().any():
        raise ValueError(f"no coordinates: {dev.loc[dev['lat'].isna(), 'org_name'].tolist()}")
    pts = gpd.GeoDataFrame(dev[["org_name"]], geometry=gpd.points_from_xy(dev["lon"], dev["lat"]),
                           crs="EPSG:4326")
    j = gpd.sjoin(pts, poly[poly["nation"] != "England"], how="left", predicate="within")
    miss = j["area"].isna()
    if miss.any():  # coastal addresses just outside a generalised boundary
        near = gpd.sjoin_nearest(pts[miss.values].to_crs(27700),
                                 poly[poly["nation"] != "England"].to_crs(27700), how="left")
        j.loc[miss, "area"] = near["area"].values
    # A territorial board or trust is its own area: match it by name, because a
    # registered address can sit outside its own boundary (South Eastern HSC
    # Trust's HQ, the Ulster Hospital in Dundonald, falls inside Belfast on the
    # trust boundary file). The address is used only for bodies without an area
    # of their own, such as Velindre.
    own = {devolved_key(a): a for a in poly.loc[poly["nation"] != "England", "area"]}
    spatial = j.drop_duplicates("org_name").set_index("org_name")["area"]
    dv = d["nation"] != "England"
    d.loc[dv, "area"] = d.loc[dv, "org_name"].map(lambda o: own.get(devolved_key(o), spatial.get(o)))
    return d


def devolved_key(name: str) -> str:
    """'NHS Ayrshire and Arran', 'Ayrshire and Arran' -> 'ayrshire arran'."""
    drop = {"nhs", "university", "teaching", "health", "board", "and", "social", "care", "trust", "hsc"}
    words = re.sub(r"[^a-z ]", " ", name.lower().replace("&", " and ")).split()
    return " ".join(w for w in words if w not in drop)


def summarise(d: pd.DataFrame, poly) -> pd.DataFrame:
    r = d[d["responder"]]
    s = pd.DataFrame({
        "organisations": d.groupby("area").size(),
        "responders": r.groupby("area").size(),
        "deployed": r.groupby("area")["num_ai_deployed"].sum(),
        "mean_index": r.groupby("area")["ai_adoption_index"].mean(),
    })
    s = poly[["area", "nation"]].merge(s, left_on="area", right_index=True, how="left")
    s[["organisations", "responders", "deployed"]] = s[["organisations", "responders", "deployed"]].fillna(0)
    s["deployed_per_responder"] = s["deployed"] / s["responders"].where(s["responders"] > 0)
    return s


def simplified(g, tolerance_m=100, min_part_m2=200_000):
    """Outlines for drawing only: 100 m is far below one printed line width, and
    without it the vector map is about 10 MB. Assignment uses the full outlines."""
    import geopandas as gpd
    import shapely

    p = gpd.GeoDataFrame(g, geometry="geometry", crs="EPSG:4326").to_crs(27700)
    p["geometry"] = p.geometry.simplify(tolerance_m).make_valid()
    p["geometry"] = [shapely.multipolygons([q for q in shapely.get_parts(x) if q.area > min_part_m2])
                     if x.geom_type == "MultiPolygon" else x for x in p.geometry]
    return p.to_crs(4326)


def draw(ax, g, col, norm, lims=None):
    g[g[col].isna()].plot(ax=ax, color=NO_DATA, edgecolor=EDGE, linewidth=0.25)
    has = g[g[col].notna()]
    has.plot(ax=ax, column=col, cmap=CMAP, norm=norm, edgecolor=EDGE, linewidth=0.25)
    one = has[(has["responders"] == 1) & (has["nation"] == "England")]
    if len(one):
        one.plot(ax=ax, facecolor="none", edgecolor=HATCH_EDGE, hatch="//////", linewidth=0)
    ax.set_axis_off()
    if lims:
        ax.set_xlim(lims[0], lims[1]); ax.set_ylim(lims[2], lims[3])
    ax.set_aspect(1.6)


def make_figure(out_path: Path) -> None:
    apply_theme()
    poly = areas()
    d = organisations(poly)
    s = summarise(d, poly)
    s.drop(columns="geometry", errors="ignore").sort_values(["nation", "area"]).to_csv(OUT_CSV, index=False)
    g = simplified(poly).merge(s.drop(columns=["nation"]), on="area")  # keeps poly["nation"] for the hatch rule

    panels = [("deployed_per_responder", "Deployed AI systems per\nresponding organisation", "a"),
              ("mean_index", "Mean Public-Source AI\nAdoption Index (PSAI)", "b")]
    fig, axes = plt.subplots(1, 2, figsize=(WIDE, WIDE * 0.78))
    for ax, (col, label, tag) in zip(axes, panels):
        v = g[col].dropna()
        vmax = CAP.get(col, v.max())
        norm = mpl.colors.Normalize(vmin=v.min(), vmax=vmax)
        draw(ax, g, col, norm)
        ax.set_xlim(-8.7, 4.0); ax.set_ylim(49.8, 60.9)
        ax.text(0.0, 1.0, tag, transform=ax.transAxes, fontsize=9, fontweight="bold", va="top")
        ins = ax.inset_axes([0.72, 0.335, 0.26, 0.185])  # North Sea, clear of land
        draw(ins, g, col, norm, LONDON)
        ins.set_axis_on(); ins.set_xticks([]); ins.set_yticks([])
        for sp in ins.spines.values():
            sp.set_visible(True); sp.set_linewidth(0.4); sp.set_edgecolor("#898781")  # style hides top/right
        ins.set_title("London", fontsize=6.5, pad=2)
        cb = fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=CMAP), ax=ax, orientation="horizontal",
                          fraction=0.035, pad=0.01, aspect=30,
                          extend="max" if v.max() > vmax else "neither")
        cb.set_label(label, fontsize=7)
        cb.ax.tick_params(labelsize=6.5, length=2)
        cb.outline.set_visible(False)

    handles = [mpatches.Patch(facecolor=NO_DATA, edgecolor="none", label="No responding organisation"),
               mpatches.Patch(facecolor="white", edgecolor=HATCH_EDGE, hatch="//////", linewidth=0.4,
                              label="One responding organisation (England)")]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, fontsize=7,
               bbox_to_anchor=(0.5, -0.01))
    fig.subplots_adjust(wspace=0.02, bottom=0.10)
    save(fig, out_path)


if __name__ == "__main__":
    apply_plot_style()
    make_figure(paths.FIGURES_OUT / "map_by_area")
    s = pd.read_csv(OUT_CSV)
    print(s.groupby("nation").agg(areas=("area", "size"), with_responder=("responders", lambda x: (x > 0).sum()),
                                  single=("responders", lambda x: (x == 1).sum())))
    print(s.sort_values("mean_index", ascending=False).head(8)[
        ["area", "responders", "deployed_per_responder", "mean_index"]].to_string(index=False))
