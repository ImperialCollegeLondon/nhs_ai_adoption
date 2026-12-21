"""Does AI spread between neighbouring organisations?

If adoption spreads like a contagion -- through shared networks, procurement,
staff moving, neighbours copying -- the same product should turn up in
organisations that are close to one another, and adoption overall should be
spatially clustered. Three checks, all among FOI responders, all with
permutation nulls so nothing rests on distributional assumptions:

1. Product clustering. For each product deployed at 3 or more responders:
   (a) adopter pairs in the same ICS (England; DMA 2025 ICS) and (b) mean
   distance from each adopter to its nearest fellow adopter (UK, km between
   registered addresses), against the same number of organisations drawn at
   random. Two nulls: uniform (any responder equally likely), and weighted by
   each organisation's number of other deployed systems, so that clustering
   is not just keen adopters sitting near each other. Products are combined
   as the mean observed/expected ratio, each product weighted equally.
2. Stroke AI and stroke networks. Among English responders with a routinely
   admitting stroke team (SSNAP), whether stroke imaging AI (Brainomix
   e-Stroke, RapidAI, two withheld names) is concentrated in some Integrated
   Stroke Delivery Networks, and whether users in the same ISDN use the same
   product more than chance.
3. Spatial autocorrelation. Moran's I of the index and each domain across UK
   responders (5 nearest neighbours, row-standardised; and a 50 km band),
   and of the UK TOE model residuals, i.e. net of size, type, tertiary
   services, deprivation, density and nation.
4. Where it clusters. Local Moran's I for each responder (same 5-nearest
   weights; conditional permutation), classed high-high / low-low /
   high-low / low-high. Exploratory: one test per organisation, unadjusted.
5. Is it all London? Moran's I repeated without London trusts.

Depth within an organisation is the AI integration domain (systems deployed,
share of services covered) and is summarised descriptively.

This is cross-sectional: clustering is consistent with spread but also with
shared funding (e.g. the 2023 AI Diagnostic Fund went to imaging networks) or
regional procurement. Dates of deployment would be needed to show direction.

Writes 3_analysis/output/ai_spread_summary.csv (Supplementary Table 4); the
per-product and local results are printed only.

    python 3_analysis/index/ai_spread_analysis.py
"""
from __future__ import annotations

import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "paths.py").exists())))
import paths  # noqa: E402
ROOT = paths.ROOT
import build_service_profile as bsp  # noqa: E402
import data_loading as dl  # noqa: E402
import ics_adoption_index as ics  # noqa: E402
import model_adoption_index as mai  # noqa: E402

OUT = paths.OUTPUT
SEED = 20261022
PERMUTATIONS = 4999
MIN_ADOPTERS = 3
KNN = 5
BAND_KM = 50
STROKE_AI = {"Brainomix e-Stroke", "RapidAI", "EastSussex_withheld_Stroke", "Hull_withheld_Stroke"}
DEVOLVED_ISDNS = {"Wales", "Northern Ireland", "Islands"}


def haversine(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    la, lo = np.radians(lat), np.radians(lon)
    dla, dlo = la[:, None] - la[None, :], lo[:, None] - lo[None, :]
    a = np.sin(dla / 2) ** 2 + np.cos(la[:, None]) * np.cos(la[None, :]) * np.sin(dlo / 2) ** 2
    return 2 * 6371 * np.arcsin(np.sqrt(a))


def responders() -> pd.DataFrame:
    d = mai.frame()
    d = d[d["ai_adoption_index"].notna()].reset_index(drop=True)
    geo = dl.org_latlon(dl.assign_org_lads(dl.uk_bed_panel()))[["_org_norm", "lat", "lon"]]
    d = d.merge(geo.drop_duplicates("_org_norm"), on="_org_norm", how="left")
    e = ics.england()[["org_name", "ics", "region"]]
    d = d.merge(e, on="org_name", how="left")
    if d[["lat", "lon"]].isna().any().any():
        raise ValueError("responders without coordinates")
    return d


def adoptions(d: pd.DataFrame) -> pd.DataFrame:
    """One row per (responder, deployed product); withheld names dropped
    except where named in STROKE_AI."""
    syn = dl.load_synthesis()
    syn = syn[dl.deployed_mask(syn)]
    syn = syn[syn["_org_norm"].isin(d["_org_norm"])]
    keep = ~syn["canonical_ai_name"].astype(str).str.contains("withheld") | \
        syn["canonical_ai_name"].isin(STROKE_AI)
    a = syn[keep][["_org_norm", "canonical_ai_name"]].drop_duplicates()
    return a.merge(d[["_org_norm", "org_name"]], on="_org_norm")


def same_group_pairs(groups: np.ndarray) -> int:
    _, n = np.unique(groups, return_counts=True)
    return int((n * (n - 1) // 2).sum())


def mean_nn(dist: np.ndarray, idx: np.ndarray) -> float:
    sub = dist[np.ix_(idx, idx)].copy()
    np.fill_diagonal(sub, np.inf)
    return float(sub.min(axis=1).mean())


def product_clustering(d: pd.DataFrame, a: pd.DataFrame, rng) -> tuple[pd.DataFrame, dict]:
    dist = haversine(d["lat"].to_numpy(), d["lon"].to_numpy())
    pos = {o: i for i, o in enumerate(d["org_name"])}
    eng = d.index[d["ics"].notna()].to_numpy()
    n_dep = d["num_ai_deployed"].fillna(0).to_numpy()
    ics_code = pd.factorize(d["ics"])[0]  # -1 outside England, never drawn
    n_ics = ics_code.max() + 1
    rows, nulls = [], {}
    for product, g in a.groupby("canonical_ai_name"):
        idx = np.array([pos[o] for o in g["org_name"]])
        if len(idx) < MIN_ADOPTERS:
            continue
        idx_eng = idx[np.isin(idx, eng)]
        row = {"product": product, "adopters": len(idx), "adopters_england": len(idx_eng),
               "obs_nn_km": mean_nn(dist, idx)}
        if len(idx_eng) >= MIN_ADOPTERS:
            row["obs_same_ics_pairs"] = same_group_pairs(d.loc[idx_eng, "ics"].to_numpy())
        for null in ["uniform", "weighted"]:
            # Weight by the organisation's other deployed systems (+1 so none
            # is impossible).
            w = n_dep + 1.0
            nn, pairs = np.empty(PERMUTATIONS), np.full(PERMUTATIONS, np.nan)
            for r in range(PERMUTATIONS):
                if null == "uniform":
                    s = rng.choice(len(d), len(idx), replace=False)
                    se = rng.choice(eng, len(idx_eng), replace=False)
                else:
                    ww = w.copy()
                    ww[idx] -= 1
                    s = rng.choice(len(d), len(idx), replace=False, p=ww / ww.sum())
                    we = ww[eng]
                    se = rng.choice(eng, len(idx_eng), replace=False, p=we / we.sum())
                nn[r] = mean_nn(dist, s)
                if "obs_same_ics_pairs" in row:
                    c = np.bincount(ics_code[se], minlength=n_ics)
                    pairs[r] = (c * (c - 1) // 2).sum()
            nulls[(product, null, "nn")] = nn
            row[f"{null}_exp_nn_km"] = nn.mean()
            row[f"{null}_p_nn"] = (1 + (nn <= row["obs_nn_km"]).sum()) / (1 + PERMUTATIONS)
            if "obs_same_ics_pairs" in row:
                nulls[(product, null, "ics")] = pairs
                row[f"{null}_exp_same_ics_pairs"] = pairs.mean()
                row[f"{null}_p_ics"] = ((1 + (pairs >= row["obs_same_ics_pairs"]).sum())
                                        / (1 + PERMUTATIONS))
        rows.append(row)
    res = pd.DataFrame(rows).sort_values("adopters", ascending=False)

    # Combine products: mean observed/expected ratio, each product weighted equally.
    summary = {}
    for null in ["uniform", "weighted"]:
        for stat, obs_col, more in [("nn", "obs_nn_km", False), ("ics", "obs_same_ics_pairs", True)]:
            for label, sub in [("all", res), ("excluding Microsoft Copilot",
                                              res[res["product"] != "Microsoft Copilot"])]:
                sub = sub.dropna(subset=[obs_col])
                exp = sub[f"{null}_exp_{'nn_km' if stat == 'nn' else 'same_ics_pairs'}"].to_numpy()
                obs = (sub[obs_col].to_numpy() / exp).mean()
                null_mat = np.vstack([nulls[(p, null, stat)] for p in sub["product"]]) / exp[:, None]
                agg = null_mat.mean(axis=0)
                p = (1 + ((agg >= obs) if more else (agg <= obs)).sum()) / (1 + PERMUTATIONS)
                summary[(f"products ({label}): {'same-ICS pairs' if stat == 'ics' else 'nearest adopter km'}"
                         f" obs/exp", null)] = (obs, p, len(sub))
    return res, summary


def ssnap_isdn(orgs: pd.Series) -> pd.DataFrame:
    p = bsp.EXT / "ssnap" / "SSNAP_clinical_FullResultsPortfolio_JanMar2026.xlsx"
    t = pd.read_excel(p, "Scoring Summary", header=None, nrows=4).T.iloc[2:]
    t.columns = ["team_type", "isdn", "trust", "team"]
    t = t.dropna(subset=["team"])
    t["org_name"] = bsp.match_names(t["trust"], orgs)
    t = t[(t["team_type"] == "Routinely admitting team") & t["org_name"].notna()
          & ~t["isdn"].isin(DEVOLVED_ISDNS)]
    # A trust with admitting teams in two networks goes to its first listed.
    return t.drop_duplicates("org_name")[["org_name", "isdn"]]


def stroke_networks(d: pd.DataFrame, a: pd.DataFrame, rng) -> dict:
    s = d[["org_name"]].merge(ssnap_isdn(d["org_name"]), on="org_name")
    users = a[a["canonical_ai_name"].isin(STROKE_AI)].groupby("org_name")["canonical_ai_name"].agg(set)
    s["stroke_ai"] = s["org_name"].isin(users.index).astype(int)
    out = {"stroke-admitting English responders": len(s), "with stroke AI": int(s["stroke_ai"].sum()),
           "ISDNs": s["isdn"].nunique()}

    # (a) adopters concentrated in some ISDNs: same-ISDN adopter pairs
    isdn_code = pd.factorize(s["isdn"])[0]
    k = isdn_code.max() + 1

    def pairs(labs):  # labs: (rows, n) adopter indicators
        c = np.stack([np.bincount(isdn_code, weights=row, minlength=k) for row in labs])
        return (c * (c - 1) / 2).sum(axis=1)
    lab = s["stroke_ai"].to_numpy()
    obs = int(pairs(lab[None])[0])
    null = pairs(np.array([rng.permutation(lab) for _ in range(PERMUTATIONS)]))
    out["adopter pairs in same ISDN: obs / exp / p"] = (obs, null.mean(),
                                                         (1 + (null >= obs).sum()) / (1 + PERMUTATIONS))
    by = s.groupby("isdn")["stroke_ai"].agg(["size", "sum"])
    out["ISDNs where all / none / some admitting responders use stroke AI"] = (
        int((by["sum"] == by["size"]).sum()), int((by["sum"] == 0).sum()),
        int(((by["sum"] > 0) & (by["sum"] < by["size"])).sum()))

    # (b) same product within an ISDN, among users with a named product
    u = s[s["stroke_ai"] == 1].copy()
    u["products"] = u["org_name"].map(users).map(lambda x: x & {"Brainomix e-Stroke", "RapidAI"})
    u = u[u["products"].map(len) > 0].reset_index(drop=True)
    prods, isdn = u["products"].tolist(), u["isdn"].to_numpy()

    # Products as bit masks; pairs of users in the same ISDN are fixed by
    # position, and a permutation reassigns products to positions.
    bits = np.array([("Brainomix e-Stroke" in p) | 2 * ("RapidAI" in p) for p in prods])
    pi, pj = np.array([(i, j) for i, j in combinations(range(len(prods)), 2) if isdn[i] == isdn[j]]).T

    def concord(perms):  # perms: (rows, n) indices into prods
        b = bits[perms]
        return ((b[:, pi] & b[:, pj]) > 0).mean(axis=1)
    obs = concord(np.arange(len(prods))[None])[0]
    null = concord(np.array([rng.permutation(len(prods)) for _ in range(PERMUTATIONS)]))
    out["same product, same-ISDN user pairs: obs / exp / p"] = (
        obs, null.mean(), (1 + (null >= obs).sum()) / (1 + PERMUTATIONS))
    out["users by product"] = {"Brainomix only": sum(p == {"Brainomix e-Stroke"} for p in prods),
                               "RapidAI only": sum(p == {"RapidAI"} for p in prods),
                               "both": sum(len(p) == 2 for p in prods)}
    return out


def morans_i(x: np.ndarray, W: np.ndarray, rng) -> tuple[float, float]:
    z = x - x.mean()
    def stat(v):  # v: (rows, n)
        return len(z) / W.sum() * ((v @ W) * v).sum(axis=1) / (v * v).sum(axis=1)
    obs = stat(z[None])[0]
    null = stat(np.array([rng.permutation(z) for _ in range(PERMUTATIONS)]))
    return obs, (1 + (null >= obs).sum()) / (1 + PERMUTATIONS)


def knn_links(d: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Binary 5-nearest-neighbour links and the distance matrix (diagonal inf)."""
    dist = haversine(d["lat"].to_numpy(), d["lon"].to_numpy())
    np.fill_diagonal(dist, np.inf)
    knn = np.zeros_like(dist)
    for i, row in enumerate(np.argsort(dist, axis=1)[:, :KNN]):
        knn[i, row] = 1
    return knn, dist


def with_residual(d: pd.DataFrame) -> pd.DataFrame:
    """Add the UK TOE model residual (index net of organisation characteristics)."""
    m = d.dropna(subset=mai.UK_TOE).index
    fit = sm.OLS(d.loc[m, "ai_adoption_index"],
                 sm.add_constant(mai.standardise(d.loc[m], mai.UK_TOE, d.loc[m]))).fit()
    d = d.assign(toe_residual=np.nan)
    d.loc[m, "toe_residual"] = fit.resid
    return d


def local_morans(d: pd.DataFrame, rng, permutations: int = 9999) -> pd.DataFrame:
    """Local Moran's I of the index and the TOE residual for each responder.

    I_i = z_i * (sum_j w_ij z_j), z standardised, w row-standardised 5 nearest.
    p is a two-sided-by-sign conditional permutation: organisation i stays put,
    its neighbours are redrawn from the other organisations.
    """
    d = with_residual(d)
    rows = []
    for var in ["ai_adoption_index", "toe_residual"]:
        sub = d[d[var].notna()].reset_index(drop=True)
        W, _ = knn_links(sub)  # neighbours among organisations with a value
        W = W / W.sum(axis=1, keepdims=True)
        x = sub[var].to_numpy()
        z = (x - x.mean()) / x.std()
        lag = W @ z
        ii = z * lag
        for i in range(len(z)):
            others = np.delete(z, i)
            w = W[i][W[i] > 0]
            draws = np.array([rng.choice(others, len(w), replace=False)
                              for _ in range(permutations)])
            sims = (draws @ w) * z[i]
            extreme = (sims >= ii[i]) if ii[i] >= 0 else (sims <= ii[i])
            quad = ("high" if z[i] > 0 else "low") + "-" + ("high" if lag[i] > 0 else "low")
            rows.append({"variable": var, "org_name": sub.at[i, "org_name"],
                         "nation": sub.at[i, "nation"], "region": sub.at[i, "region"],
                         "ics": sub.at[i, "ics"], "value": x[i], "z": z[i],
                         "neighbour_mean_z": lag[i], "local_i": ii[i],
                         "p_perm": (1 + extreme.sum()) / (1 + permutations), "quadrant": quad})
    return pd.DataFrame(rows)


def london_sensitivity(d: pd.DataFrame, rng) -> pd.DataFrame:
    """Moran's I (5 nearest) of the index and TOE residual, UK and England, without London."""
    d = with_residual(d)
    rows = []
    for scope, sub in [("UK", d), ("England", d[d["nation"] == "England"])]:
        for london, s in [("all", sub), ("excluding London", sub[sub["region"] != "London"])]:
            for var in ["ai_adoption_index", "toe_residual"]:
                s2 = s[s[var].notna()].reset_index(drop=True)
                W, _ = knn_links(s2)
                W = W / W.sum(axis=1, keepdims=True)
                i, p = morans_i(s2[var].to_numpy(), W, rng)
                rows.append({"variable": var, "scope": scope, "london": london, "n": len(s2),
                             "morans_i": i, "expected": -1 / (len(s2) - 1), "p_perm": p})
    return pd.DataFrame(rows)


def autocorrelation(d: pd.DataFrame, rng) -> pd.DataFrame:
    knn, dist = knn_links(d)
    links = {f"{KNN} nearest": knn, f"{BAND_KM} km band": (dist <= BAND_KM).astype(float)}
    d = with_residual(d)
    rows = []
    for var in ["ai_adoption_index", "domain_integration", "domain_development",
                "domain_governance", "toe_residual"]:
        for wname, L in links.items():
            # Organisations with a value and at least one neighbour (the band
            # leaves remote ones with none); weights row-standardised.
            sel = np.where(d[var].notna().to_numpy())[0]
            Ls = L[np.ix_(sel, sel)]
            has = Ls.sum(axis=1) > 0
            sel, Ls = sel[has], Ls[np.ix_(has, has)]
            has = Ls.sum(axis=1) > 0
            sel, Ls = sel[has], Ls[np.ix_(has, has)]
            W = Ls / Ls.sum(axis=1, keepdims=True)
            i, p = morans_i(d[var].to_numpy()[sel], W, rng)
            rows.append({"variable": var, "weights": wname, "n": len(sel), "morans_i": i,
                         "expected": -1 / (len(sel) - 1), "p_perm": p})
    return pd.DataFrame(rows)


def main() -> None:
    rng = np.random.default_rng(SEED)
    d = responders()
    a = adoptions(d)

    depth = d["num_ai_deployed"]
    print(f"== depth within organisations ({len(d)} responders)")
    print(f"deployed systems: median {depth.median():.0f} (IQR {depth.quantile(.25):.0f}-"
          f"{depth.quantile(.75):.0f}); none {(depth == 0).mean():.0%}, one {(depth == 1).mean():.0%},"
          f" 5+ {(depth >= 5).mean():.0%}; max {depth.max():.0f}")

    res, summary = product_clustering(d, a, rng)
    pd.set_option("display.width", 250, "display.max_rows", 100)
    print(f"\n== product clustering ({len(res)} products at >= {MIN_ADOPTERS} responders; "
          f"{PERMUTATIONS} draws)")
    cols = ["product", "adopters", "adopters_england", "obs_same_ics_pairs",
            "uniform_exp_same_ics_pairs", "uniform_p_ics", "weighted_p_ics", "obs_nn_km",
            "uniform_exp_nn_km", "uniform_p_nn", "weighted_p_nn"]
    print(res[cols].round(3).to_string(index=False))
    print("\ncombined (mean observed/expected; <1 for distance or >1 for pairs = clustered):")
    for (k, null), (obs, p, n) in summary.items():
        print(f"  {k:72s} {null:8s} {obs:5.2f}  p={p:.3f}  ({n} products)")

    st = stroke_networks(d, a, rng)
    print("\n== stroke AI and Integrated Stroke Delivery Networks (England)")
    for k, v in st.items():
        print(f"  {k}: {tuple(round(float(x), 3) for x in v) if isinstance(v, tuple) else v}")

    mor = autocorrelation(d, rng)
    print("\n== Moran's I (UK responders)")
    print(mor.round(3).to_string(index=False))

    lon = london_sensitivity(d, rng)
    print("\n== Moran's I without London (5 nearest)")
    print(lon.round(3).to_string(index=False))

    loc = local_morans(d, rng)
    sig = loc[loc["p_perm"] < 0.05]
    print(f"\n== local Moran's I (p<0.05; {loc['org_name'].nunique()} organisations, "
          f"~{0.05 * loc['org_name'].nunique():.0f} expected by chance per variable)")
    print(sig.groupby(["variable", "quadrant"]).size().to_string())
    print(sig.sort_values(["variable", "quadrant", "p_perm"])[
        ["variable", "quadrant", "org_name", "region", "ics", "value", "p_perm"]]
        .round(3).to_string(index=False))

    summ = [{"analysis": k, "null": n, "value": o, "p": p, "n": c}
            for (k, n), (o, p, c) in summary.items()]
    summ += [{"analysis": f"stroke: {k}", "null": "permutation", "value": v[0], "expected": v[1],
              "p": v[2]} for k, v in st.items() if isinstance(v, tuple) and len(v) == 3
             and "obs" in k]
    summ += [{"analysis": f"Moran's I: {r.variable} ({r.weights})", "null": "permutation",
              "value": r.morans_i, "expected": r.expected, "p": r.p_perm, "n": r.n}
             for r in mor.itertuples()]
    summ += [{"analysis": f"Moran's I: {r.variable} (5 nearest, {r.scope}, {r.london})",
              "null": "permutation", "value": r.morans_i, "expected": r.expected,
              "p": r.p_perm, "n": r.n} for r in lon.itertuples()]
    for (var, quad), g in sig.groupby(["variable", "quadrant"]):
        summ.append({"analysis": f"local Moran's I: {var} {quad} (p<0.05)", "null": "permutation",
                     "value": len(g), "p": np.nan, "n": loc["org_name"].nunique()})
    pd.DataFrame(summ).to_csv(OUT / "ai_spread_summary.csv", index=False)


if __name__ == "__main__":
    main()
