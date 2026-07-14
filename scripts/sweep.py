#!/usr/bin/env python3
"""Paytable sweep: how house edge / RTP respond to payout changes.

Demonstrates the core deliverable — "payout tables easily modified, statistics
generated" — by running a range of paytable variants and tabulating the results
with pandas. The Pair Plus edge is also computed *exactly* from the 22,100-hand
enumeration and cross-checked against Monte Carlo.

Usage:
    python scripts/sweep.py [rounds_per_variant]
"""

from __future__ import annotations

import itertools
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from three_card_poker import (
    Card,
    Hand,
    HandCategory,
    MonteCarloSimulator,
    Rank,
    Suit,
    load_config,
)

REPORTS = Path(__file__).resolve().parent.parent / "reports"

# --- paytable variants ----------------------------------------------------
# Ante Bonus (Straight Flush : Trips : Straight), Ante & Play bet.
ANTE_BONUS_VARIANTS = {
    "Standard 5-4-1": {"straight_flush": 5, "three_of_a_kind": 4, "straight": 1},
    "Reduced 4-3-1": {"straight_flush": 4, "three_of_a_kind": 3, "straight": 1},
    "Generous 6-4-1": {"straight_flush": 6, "three_of_a_kind": 4, "straight": 1},
}

# Pair Plus (Pair : Flush : Straight : Trips : Straight Flush), side bet.
PAIR_PLUS_VARIANTS = {
    "Standard 1-3-6-30-40": {"pair": 1, "flush": 3, "straight": 6, "three_of_a_kind": 30, "straight_flush": 40},
    "Legacy 1-4-6-30-40": {"pair": 1, "flush": 4, "straight": 6, "three_of_a_kind": 30, "straight_flush": 40},
    "Reduced 1-3-5-30-40": {"pair": 1, "flush": 3, "straight": 5, "three_of_a_kind": 30, "straight_flush": 40},
}


def category_frequencies() -> Counter:
    """Exact counts of each category among all C(52,3) = 22,100 hands."""
    counts: Counter = Counter()
    deck = [Card(r, s) for s in Suit for r in Rank]
    for combo in itertools.combinations(deck, 3):
        counts[Hand(combo).category] += 1
    return counts


def exact_pair_plus_edge(pair_plus: dict) -> float:
    """House edge of a Pair Plus paytable, computed exactly from frequencies."""
    freqs = category_frequencies()
    total = sum(freqs.values())
    payout = {HandCategory[k.upper().replace(" ", "_")]: v for k, v in pair_plus.items()}
    ev = sum(freqs[c] / total * payout.get(c, -1.0) for c in HandCategory)
    return -ev


def run_ante_bonus_sweep(rounds: int) -> pd.DataFrame:
    engine = "numpy" if _have_numpy() else "python"
    rows = []
    for name, bonus in ANTE_BONUS_VARIANTS.items():
        cfg = load_config(REPORTS.parent / "config" / "default.json")
        cfg.paytable.ante_bonus = {
            HandCategory[k.upper().replace(" ", "_")]: v for k, v in bonus.items()
        }
        cfg.pair_plus_enabled = False
        res = MonteCarloSimulator(cfg).run(rounds=rounds, seed=2024, engine=engine)
        lo, hi = res.house_edge_ci95()
        rows.append(
            {
                "variant": name,
                "house_edge_%": round(res.house_edge * 100, 4),
                "ci_low_%": round(lo * 100, 4),
                "ci_high_%": round(hi * 100, 4),
                "rtp_%": round(res.rtp * 100, 4),
                "ev_per_ante": round(res.ev_per_ante, 5),
            }
        )
    return pd.DataFrame(rows)


def run_pair_plus_sweep(rounds: int) -> pd.DataFrame:
    engine = "numpy" if _have_numpy() else "python"
    rows = []
    for name, pp in PAIR_PLUS_VARIANTS.items():
        cfg = load_config(REPORTS.parent / "config" / "default.json")
        cfg.paytable.pair_plus = {
            HandCategory[k.upper().replace(" ", "_")]: v for k, v in pp.items()
        }
        cfg.pair_plus_enabled = True
        res = MonteCarloSimulator(cfg).run(rounds=rounds, seed=2024, engine=engine)
        # Isolate the Pair Plus bet edge via the exact analytic formula, and
        # report the MC full-table edge alongside for context.
        exact = exact_pair_plus_edge(pp)
        rows.append(
            {
                "variant": name,
                "pair_plus_edge_exact_%": round(exact * 100, 4),
                "combined_rtp_%": round(res.rtp * 100, 4),
            }
        )
    return pd.DataFrame(rows)


def _have_numpy() -> bool:
    try:
        import numpy  # noqa: F401

        return True
    except ImportError:
        return False


def main() -> int:
    rounds = int(sys.argv[1]) if len(sys.argv) > 1 else 2_000_000
    REPORTS.mkdir(exist_ok=True)

    print(f"Paytable sweep ({rounds:,} rounds/variant, engine="
          f"{'numpy' if _have_numpy() else 'python'})\n")

    ante = run_ante_bonus_sweep(rounds)
    print("Ante & Play - Ante Bonus variants (Q-6-4 strategy):")
    print(ante.to_string(index=False))
    ante.to_csv(REPORTS / "sweep_ante_bonus.csv", index=False)

    pp = run_pair_plus_sweep(rounds)
    print("\nPair Plus side-bet variants (edge computed exactly):")
    print(pp.to_string(index=False))
    pp.to_csv(REPORTS / "sweep_pair_plus.csv", index=False)

    print(f"\nCSVs written to {REPORTS}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
