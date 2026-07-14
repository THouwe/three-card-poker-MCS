#!/usr/bin/env python3
"""Benchmark the engines and parallelism: serial/parallel x python/numpy.

Usage:
    python scripts/benchmark.py [rounds]

Reports wall time and rounds/second for each backend and the speedup over the
serial pure-Python baseline. Also checks parallel reproducibility.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from three_card_poker import MonteCarloSimulator, load_config  # noqa: E402

try:
    import numpy  # noqa: F401

    HAVE_NUMPY = True
except ImportError:
    HAVE_NUMPY = False


def main() -> int:
    rounds = int(sys.argv[1]) if len(sys.argv) > 1 else 1_000_000
    config_path = Path(__file__).resolve().parent.parent / "config" / "default.json"
    sim = MonteCarloSimulator(load_config(config_path))
    cores = os.cpu_count() or 1

    print(f"Rounds/run: {rounds:,}   CPU cores: {cores}   numpy: {HAVE_NUMPY}\n")
    print(f"{'backend':<26}{'time':>9}{'rounds/s':>15}{'edge':>10}{'speedup':>9}")
    print("-" * 69)

    def report(label: str, res, base: float) -> None:
        speedup = base / res.elapsed_seconds if res.elapsed_seconds else float("nan")
        print(
            f"{label:<26}{res.elapsed_seconds:8.2f}s{res.rounds_per_second:>15,.0f}"
            f"{res.house_edge * 100:>9.4f}%{speedup:>8.1f}x"
        )

    base = sim.run(rounds=rounds, seed=42, engine="python")
    b = base.elapsed_seconds
    report("python  serial", base, b)
    report("python  parallel (all)", sim.run_parallel(rounds=rounds, seed=42, engine="python"), b)

    if HAVE_NUMPY:
        report("numpy   serial", sim.run(rounds=rounds, seed=42, engine="numpy"), b)
        report(
            "numpy   parallel (all)",
            sim.run_parallel(rounds=rounds, seed=42, engine="numpy"),
            b,
        )

    # Reproducibility: same seed + workers -> identical aggregates.
    a1 = sim.run_parallel(rounds=rounds, seed=7, workers=min(4, cores))
    a2 = sim.run_parallel(rounds=rounds, seed=7, workers=min(4, cores))
    reproducible = (a1.net_total == a2.net_total) and (a1.category_counts == a2.category_counts)
    print(f"\nparallel reproducible (same seed): {reproducible}")
    return 0 if reproducible else 1


if __name__ == "__main__":
    raise SystemExit(main())
