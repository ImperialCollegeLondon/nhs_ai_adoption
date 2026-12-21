"""Growth in AI adoption over time (Results, "Adoption over time").

Uses the shared loaders in data_loading.py, so dates and imputed
first-deployment dates match fig_adoption_over_time.py.

* New adopting organisations per calendar month (responders with >=1 deployed
  system), zero-filled, final (possibly incomplete) month dropped.
* Negative binomial regression of the monthly count on calendar time; the rate
  ratio per year is the multiplicative change in the monthly adoption rate.
* The month by which half of organisations had deployed AI, on three
  denominators: responders, organisations with information (FOI or public),
  and all organisations surveyed.

    python 3_analysis/index/adoption_growth.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "paths.py").exists())))
import paths  # noqa: E402
ROOT = paths.ROOT
import data_loading as dl  # noqa: E402

OUT = paths.OUTPUT


def main() -> None:
    syn = dl.load_synthesis()
    org = pd.read_csv(paths.TABLES_OUT / "organisation_data.csv")
    org["_org_norm"] = org["org_name"].map(dl.normalize_org_name)
    resp, info = dl.yes(org["response_received"]), org["has_ai"].notna()
    nd = pd.to_numeric(org["num_deployed_observed"], errors="coerce").fillna(0)
    deployed = info & ((nd >= 1) | dl.yes(org["has_ai"]))

    first = dl.impute_first_deploy(syn, list(org["_org_norm"]))
    org["_first"] = org["_org_norm"].map(first)
    dep = syn[dl.deployed_mask(syn)]
    dated = set(dep.loc[dep["_dt"].notna(), "_org_norm"])
    n_imp = int((deployed & ~org["_org_norm"].isin(dated)).sum())
    n_imp_resp = int((deployed & resp & ~org["_org_norm"].isin(dated)).sum())
    print(f"deployed organisations: {int(deployed.sum())} ({int((deployed & resp).sum())} responders); "
          f"first date imputed for {n_imp} ({n_imp_resp} responders)")

    f = org.loc[deployed & resp, "_first"].dropna()
    counts = f.dt.to_period("M").value_counts().sort_index()
    months = pd.period_range(counts.index.min(), counts.index.max(), freq="M")
    counts = counts.reindex(months, fill_value=0).iloc[:-1]
    y = counts.to_numpy(dtype=float)
    years = np.arange(len(y)) / 12
    nb = sm.NegativeBinomial(y, sm.add_constant(years)).fit(disp=0)
    rr, (lo, hi) = np.exp(nb.params[1]), np.exp(nb.conf_int()[1])
    print(f"{len(y)} months ({counts.index.min()} to {counts.index.max()}), {int((y == 0).sum())} with none")
    print(f"rate ratio per year {rr:.2f} (95% CI {lo:.2f}-{hi:.2f}), p={nb.pvalues[1]:.1e}")
    print("new adopting responders per year:", counts.groupby(counts.index.year).sum().to_dict())

    for label, mask, denom in (("responders", deployed & resp, int(resp.sum())),
                               ("organisations with information", deployed, int(info.sum())),
                               ("all organisations surveyed", deployed, len(org))):
        d = org.loc[mask, "_first"].dropna().sort_values()
        k = int(np.ceil(denom / 2))
        when = d.iloc[k - 1].strftime("%B %Y") if len(d) >= k else "not yet"
        print(f"half of {label} (n={denom}) had deployed AI by {when}")


if __name__ == "__main__":
    main()
