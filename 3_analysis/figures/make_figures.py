"""Draw every figure in the paper into ./output, as PNG.

    python make_figures.py                     # all figures
    python make_figures.py map vendor          # just these, by name prefix
    python make_figures.py --formats png,pdf   # also vector PDFs, for the manuscript

Run after the analysis (run_all.sh does this): the figures read its outputs.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "paths.py").exists())))
import paths  # noqa: E402
from fig_adoption_over_time import make_figure as adoption_over_time
from fig_departments import make_figure as departments
from fig_deployments_by_creator import make_figure as deployments_by_creator
from fig_diffusion_by_purpose import make_figure as diffusion_by_purpose
from fig_map_by_area import make_figure as map_by_area
from fig_nice_group_by_model_type import make_figure as nice_group_by_model_type
from fig_psai_predictors import make_figure as psai_predictors
from fig_study_flow import make_figure as study_flow
from fig_vendor_countries import make_figure as vendor_countries
import plot_style
from plot_style import apply_plot_style

FIGURES = [
    ("study_flow", study_flow),                              # Fig. 1
    ("adoption_over_time", adoption_over_time),              # Fig. 2
    ("departments", departments),                            # Fig. 3
    ("nice_group_by_model_type", nice_group_by_model_type),  # Fig. 4a
    ("diffusion_by_purpose", diffusion_by_purpose),          # Fig. 4b
    ("psai_predictors", psai_predictors),                    # Fig. 5
    ("map_by_area", map_by_area),                            # Fig. 6
    ("deployments_by_creator", deployments_by_creator),      # Extended Data Fig. 1
    ("vendor_countries", vendor_countries),                  # Extended Data Fig. 2
]


def main(argv: list[str] | None = None) -> None:
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--formats" in argv:
        i = argv.index("--formats")
        plot_style.FORMATS = tuple(argv[i + 1].split(","))
        del argv[i:i + 2]
    picked = [(n, f) for n, f in FIGURES
              if not argv or any(n.lower().startswith(a.lower()) for a in argv)]
    if not picked:
        raise SystemExit(f"no figure matches {argv}")
    apply_plot_style()
    out = paths.FIGURES_OUT
    out.mkdir(parents=True, exist_ok=True)
    for name, fn in picked:
        print(f"  {name} ...", end=" ", flush=True)
        fn(out / name)
        print("ok")
    print(f"\n{len(picked)} figure(s) written to {out} as {', '.join(plot_style.FORMATS)}")


if __name__ == "__main__":
    main()
