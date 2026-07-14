#!/usr/bin/env python3
"""Generate interactive Plotly reports (self-contained HTML) from simulations.

Produces `reports/dashboard.html` (one self-contained file with every chart) and
one HTML file per chart. Charts:

  1. Hand-frequency accuracy  — simulated vs exact theoretical frequencies.
  2. House-edge convergence   — estimate + 95% CI band vs number of rounds.
  3. Ante Bonus paytable sweep — house edge per variant, with CI error bars.
  4. Pair Plus paytable sweep  — exact house edge per variant.

Usage:
    python scripts/report.py [rounds]
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))          # for `sweep`
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # for the package

import plotly.graph_objects as go
import plotly.io as pio

from three_card_poker import HandCategory, MonteCarloSimulator, load_config
from sweep import (
    ANTE_BONUS_VARIANTS,
    PAIR_PLUS_VARIANTS,
    category_frequencies,
    exact_pair_plus_edge,
    run_ante_bonus_sweep,
    _have_numpy,
)

REPORTS = Path(__file__).resolve().parent.parent / "reports"
CONFIG = Path(__file__).resolve().parent.parent / "config" / "default.json"
TARGET_EDGE = 3.37
ENGINE = "numpy" if _have_numpy() else "python"

# Colorblind-safe palette (Okabe-Ito).
BLUE, ORANGE, GREEN, RED, GREY = "#0072B2", "#E69F00", "#009E73", "#D55E00", "#999999"


def fig_frequencies(rounds: int) -> go.Figure:
    res = MonteCarloSimulator(load_config(CONFIG)).run(rounds=rounds, seed=1, engine=ENGINE)
    freqs = category_frequencies()
    total = sum(freqs.values())
    cats = [c for c in sorted(HandCategory, reverse=True)]
    labels = [c.label for c in cats]
    theo = [freqs[c] / total * 100 for c in cats]
    sim = [res.category_counts.get(c, 0) / res.rounds * 100 for c in cats]

    fig = go.Figure()
    fig.add_bar(x=labels, y=theo, name="Theoretical (exact)", marker_color=BLUE)
    fig.add_bar(x=labels, y=sim, name=f"Simulated ({rounds:,})", marker_color=ORANGE)
    fig.update_layout(
        title="Hand-frequency accuracy: simulated vs exact",
        yaxis_title="% of hands", barmode="group", template="plotly_white",
    )
    return fig


def fig_convergence() -> go.Figure:
    sim = MonteCarloSimulator(load_config(CONFIG))
    ns = [1_000, 3_000, 10_000, 30_000, 100_000, 300_000, 1_000_000, 3_000_000]
    edges, los, his = [], [], []
    for n in ns:
        r = sim.run(rounds=n, seed=2024, engine=ENGINE)
        lo, hi = r.house_edge_ci95()
        edges.append(r.house_edge * 100)
        los.append(lo * 100)
        his.append(hi * 100)

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=ns + ns[::-1], y=his + los[::-1], fill="toself",
                             fillcolor="rgba(0,114,178,0.15)", line_color="rgba(0,0,0,0)",
                             name="95% CI", hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=ns, y=edges, mode="lines+markers",
                             line_color=BLUE, name="Estimated house edge"))
    fig.add_hline(y=TARGET_EDGE, line_dash="dash", line_color=RED,
                  annotation_text=f"Published {TARGET_EDGE}%", annotation_position="top right")
    fig.update_layout(
        title="House-edge convergence with 95% confidence interval",
        xaxis_title="Rounds simulated (log scale)", yaxis_title="House edge (%)",
        xaxis_type="log", template="plotly_white",
    )
    return fig


def fig_ante_bonus_sweep(rounds: int) -> go.Figure:
    df = run_ante_bonus_sweep(rounds)
    fig = go.Figure()
    fig.add_bar(
        x=df["variant"], y=df["house_edge_%"], marker_color=BLUE,
        error_y=dict(
            type="data", symmetric=False,
            array=df["ci_high_%"] - df["house_edge_%"],
            arrayminus=df["house_edge_%"] - df["ci_low_%"],
        ),
        text=[f"{v:.2f}%" for v in df["house_edge_%"]], textposition="outside",
    )
    fig.add_hline(y=TARGET_EDGE, line_dash="dash", line_color=RED,
                  annotation_text=f"Standard {TARGET_EDGE}%")
    fig.update_layout(
        title=f"Ante &amp; Play house edge by Ante Bonus paytable ({rounds:,} rounds each)",
        yaxis_title="House edge (%)", template="plotly_white",
    )
    return fig


def fig_pair_plus_sweep() -> go.Figure:
    names = list(PAIR_PLUS_VARIANTS)
    edges = [exact_pair_plus_edge(PAIR_PLUS_VARIANTS[n]) * 100 for n in names]
    fig = go.Figure()
    fig.add_bar(x=names, y=edges, marker_color=GREEN,
                text=[f"{e:.2f}%" for e in edges], textposition="outside")
    fig.update_layout(
        title="Pair Plus house edge by paytable (computed exactly)",
        yaxis_title="House edge (%)", template="plotly_white",
    )
    return fig


def main() -> int:
    rounds = int(sys.argv[1]) if len(sys.argv) > 1 else 2_000_000
    REPORTS.mkdir(exist_ok=True)
    print(f"Generating reports (engine={ENGINE}, {rounds:,} rounds) ...")

    charts = {
        "frequencies": fig_frequencies(rounds),
        "convergence": fig_convergence(),
        "ante_bonus_sweep": fig_ante_bonus_sweep(rounds),
        "pair_plus_sweep": fig_pair_plus_sweep(),
    }

    # Individual files (CDN-loaded plotly.js -> small files).
    for name, fig in charts.items():
        path = REPORTS / f"{name}.html"
        fig.write_html(path, include_plotlyjs="cdn", full_html=True)
        print(f"  wrote {path}")

    # One self-contained dashboard: plotly.js embedded once, all charts inline.
    parts = []
    for i, (name, fig) in enumerate(charts.items()):
        parts.append(pio.to_html(fig, full_html=False, include_plotlyjs=(i == 0),
                                 default_height="460px"))
    dashboard = (
        "<!doctype html><html><head><meta charset='utf-8'>"
        "<title>Three Card Poker - Simulation Report</title>"
        "<style>body{font-family:system-ui,Arial,sans-serif;max-width:1000px;"
        "margin:24px auto;padding:0 16px;color:#222}h1{margin-bottom:4px}"
        ".sub{color:#666;margin-top:0}</style></head><body>"
        "<h1>Three Card Poker - Monte Carlo Simulation Report</h1>"
        f"<p class='sub'>Engine: {ENGINE} &middot; {rounds:,} rounds/chart &middot; "
        "optimal Q-6-4 strategy &middot; standard paytable</p>"
        + "".join(f"<section>{p}</section>" for p in parts)
        + "</body></html>"
    )
    dash_path = REPORTS / "dashboard.html"
    dash_path.write_text(dashboard, encoding="utf-8")
    print(f"  wrote {dash_path}  (self-contained)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
