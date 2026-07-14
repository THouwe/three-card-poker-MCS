#!/usr/bin/env python3
"""CLI entry point for the Three Card Poker Monte Carlo simulator.

Examples:
    python run.py                                  # use config/default.json
    python run.py --config config/default.json
    python run.py --rounds 5000000 --seed 7
    python run.py --pair-plus
"""

from __future__ import annotations

import argparse
from pathlib import Path

from three_card_poker import MonteCarloSimulator, load_config

DEFAULT_CONFIG = Path(__file__).parent / "config" / "default.json"


def main() -> None:
    parser = argparse.ArgumentParser(description="Three Card Poker Monte Carlo simulator")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="Path to config JSON.")
    parser.add_argument("--rounds", type=int, default=None, help="Override number of rounds.")
    parser.add_argument("--seed", type=int, default=None, help="Override RNG seed.")
    parser.add_argument("--strategy", type=str, default=None, help="Override strategy (q64, always_play).")
    parser.add_argument("--pair-plus", action="store_true", help="Enable the Pair Plus side bet.")
    parser.add_argument("--parallel", action="store_true", help="Run across multiple processes.")
    parser.add_argument("--workers", type=int, default=None, help="Worker processes (default: all cores).")
    parser.add_argument("--chunks", type=int, default=None, help="Work batches (default: one per worker).")
    parser.add_argument("--engine", choices=["python", "numpy"], default="python", help="Simulation engine.")
    parser.add_argument("--block-size", type=int, default=None, help="numpy engine: rounds per block.")
    args = parser.parse_args()

    config = load_config(args.config)
    if args.strategy:
        config.strategy = args.strategy
    if args.pair_plus:
        config.pair_plus_enabled = True

    sim = MonteCarloSimulator(config)
    if args.parallel or args.workers or args.chunks:
        result = sim.run_parallel(
            rounds=args.rounds, seed=args.seed, workers=args.workers,
            chunks=args.chunks, engine=args.engine, block_size=args.block_size,
        )
    else:
        result = sim.run(
            rounds=args.rounds, seed=args.seed, engine=args.engine, block_size=args.block_size
        )

    print(f"Config    : {args.config}")
    print(f"Strategy  : {sim.strategy.name}")
    print(f"Engine    : {args.engine}")
    print(f"Pair Plus : {'on' if config.pair_plus_enabled else 'off'}")
    print("-" * 60)
    print(result.summary())


if __name__ == "__main__":
    main()
