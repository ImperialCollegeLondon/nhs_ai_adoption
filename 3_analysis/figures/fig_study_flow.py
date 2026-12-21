"""Study flow: organisations surveyed, responses, and AI use identified.

A flow diagram in the style of a CONSORT/STROBE chart, organisations only.
Every number is computed from organisation_data.csv (responses, refusal
categories, and whether any information, FOI or public, exists for each
organisation), so the figure follows the data. Counts match the Results
"Response and coverage" paragraph and Extended Data Table tab:foi_response.

    python 3_analysis/figures/fig_study_flow.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import FancyBboxPatch

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "paths.py").exists())))
import paths  # noqa: E402
ROOT = paths.ROOT
from data_loading import yes  # noqa: E402
from plot_style import INK_MUTED, INK_SECONDARY, WIDE, apply_plot_style, apply_theme, save  # noqa: E402

OUT = paths.OUTPUT


def counts() -> dict:
    o = pd.read_csv(paths.TABLES_OUT / "organisation_data.csv")
    resp, info = yes(o["response_received"]), o["has_ai"].notna()
    nd = pd.to_numeric(o["num_deployed_observed"], errors="coerce").fillna(0)
    nv = pd.to_numeric(o["num_dev_observed"], errors="coerce").fillna(0)
    using = info & ((nd >= 1) | yes(o["has_ai"]))
    devonly = info & ~using & ((nv >= 1) | yes(o["has_dev_ai"]))
    cat = o["refusal_reason"].fillna("")
    nr = ~resp
    c = {
        "sent": len(o), "resp": int(resp.sum()), "nonresp": int(nr.sum()),
        "cost": int((nr & cat.str.startswith("S12")).sum()),
        "cyber": int((nr & (cat == "Cybersecurity")).sum()),
        "noreply": int((nr & (cat == "No response")).sum()),
        "public": int((nr & info).sum()), "unknown": int((nr & ~info).sum()),
        "analysed": int(info.sum()), "using": int(using.sum()), "devonly": int(devonly.sum()),
        "noai": int((info & ~using & ~devonly).sum()),
    }
    assert c["cost"] + c["cyber"] + c["noreply"] == c["nonresp"], c
    assert c["resp"] + c["public"] == c["analysed"], c
    assert c["using"] + c["devonly"] + c["noai"] == c["analysed"], c
    return c


def box(ax, x, y, w, h, text, main=True):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0,rounding_size=0.012",
                                linewidth=0.7 if main else 0.5, edgecolor=INK_SECONDARY if main else INK_MUTED,
                                facecolor="white" if main else "#f5f5f4"))
    ax.text(x, y, text, ha="center", va="center", fontsize=6.8 if main else 6.4, linespacing=1.35,
            color="black" if main else INK_SECONDARY)


def arrow(ax, x0, y0, x1, y1):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="-|>", lw=0.6, color=INK_SECONDARY, shrinkA=0, shrinkB=0,
                                mutation_scale=6))


def make_figure(out_path: Path) -> None:
    apply_theme()
    c = counts()
    fig, ax = plt.subplots(figsize=(WIDE, 3.9))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    L, R, W, WR = 0.24, 0.75, 0.44, 0.42
    y1, y2, y3, y4 = 0.92, 0.66, 0.38, 0.10

    box(ax, L, y1, W, 0.11, f"NHS acute organisations sent FOI requests\nn = {c['sent']}")
    box(ax, L, y2, W, 0.11, f"Responded\nn = {c['resp']}")
    box(ax, R, y2 + 0.10, WR, 0.20,
        f"Did not respond, n = {c['nonresp']}\n"
        f"Refused, cost limit: {c['cost']}\nRefused, cybersecurity: {c['cyber']}\nNo reply: {c['noreply']}",
        main=False)
    box(ax, R, y3, WR, 0.14,
        f"Public sources identified, n = {c['public']}\n"
        f"No information found, n = {c['unknown']}", main=False)
    box(ax, L, y3, W, 0.14,
        f"Organisations analysed\nn = {c['analysed']} ({c['resp']} FOI responses + {c['public']} public sources only)")
    box(ax, L, y4, W, 0.16,
        f"Deployed AI: {c['using']}\nIn development only: {c['devonly']}\nNo AI identified: {c['noai']}")

    arrow(ax, L, y1 - 0.055, L, y2 + 0.055)
    arrow(ax, L, y2 + 0.10, R - WR / 2, y2 + 0.10)
    arrow(ax, R, y2, R, y3 + 0.07)
    arrow(ax, L, y2 - 0.055, L, y3 + 0.07)
    arrow(ax, R - WR / 2, y3, L + W / 2, y3)
    arrow(ax, L, y3 - 0.07, L, y4 + 0.08)
    save(fig, out_path)
    plt.close(fig)


if __name__ == "__main__":
    apply_plot_style()
    make_figure(paths.FIGURES_OUT / "study_flow")
    print(counts())
