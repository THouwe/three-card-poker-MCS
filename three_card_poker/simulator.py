"""Monte Carlo driver and result aggregation."""

from __future__ import annotations

import math
import os
import random
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from .config import SimConfig
from .deck import Deck
from .game import Game
from .hand import HandCategory
from .strategy import Strategy, get_strategy


@dataclass
class SimulationResult:
    """Aggregated statistics over all simulated rounds."""

    rounds: int
    net_total: float
    ante_wagered_total: float
    total_wagered_total: float
    net_sum_sq: float  # sum of per-round net^2, for variance/standard error
    played_count: int
    dealer_qualified_count: int
    category_counts: Dict[HandCategory, int] = field(default_factory=dict)
    elapsed_seconds: float = 0.0
    workers: int = 1

    @property
    def ev_per_ante(self) -> float:
        """Expected net profit per unit of ante wagered (negative = house wins)."""
        return self.net_total / self.ante_wagered_total if self.ante_wagered_total else 0.0

    @property
    def house_edge(self) -> float:
        """House edge on the Ante bet: -EV per ante, as a fraction."""
        return -self.ev_per_ante

    @property
    def element_of_risk(self) -> float:
        """House edge relative to total money wagered (ante + play)."""
        return -self.net_total / self.total_wagered_total if self.total_wagered_total else 0.0

    @property
    def expected_return_per_ante(self) -> float:
        """Expected return per unit of ante staked (i.e. EV per ante). Same
        magnitude as the house edge, opposite sign."""
        return self.ev_per_ante

    @property
    def rtp(self) -> float:
        """Return-to-player: fraction of total money wagered that is returned to
        the player on average (= 1 - element of risk). The standard casino RTP."""
        return 1.0 + (self.net_total / self.total_wagered_total if self.total_wagered_total else 0.0)

    @property
    def std_error_per_ante(self) -> float:
        """Standard error of EV per ante (used for confidence intervals)."""
        n = self.rounds
        if n < 2 or self.ante_wagered_total == 0:
            return float("nan")
        mean = self.net_total / n
        variance = max(self.net_sum_sq / n - mean * mean, 0.0)
        per_ante = self.ante_wagered_total / n
        return math.sqrt(variance / n) / per_ante

    def house_edge_ci95(self) -> tuple[float, float]:
        """95% confidence interval for the house edge."""
        se = self.std_error_per_ante
        return (self.house_edge - 1.96 * se, self.house_edge + 1.96 * se)

    @property
    def play_rate(self) -> float:
        return self.played_count / self.rounds if self.rounds else 0.0

    @property
    def rounds_per_second(self) -> float:
        return self.rounds / self.elapsed_seconds if self.elapsed_seconds else float("nan")

    @classmethod
    def empty(cls) -> "SimulationResult":
        return cls(0, 0.0, 0.0, 0.0, 0.0, 0, 0, {})

    def __add__(self, other: "SimulationResult") -> "SimulationResult":
        """Merge two partial results.

        Every stored quantity is an additive sufficient statistic (sums and
        counts), so the merged result yields exactly the same EV, variance and
        confidence interval as if all rounds had run in one process.
        """
        merged_counts: Counter = Counter(self.category_counts)
        merged_counts.update(other.category_counts)
        return SimulationResult(
            rounds=self.rounds + other.rounds,
            net_total=self.net_total + other.net_total,
            ante_wagered_total=self.ante_wagered_total + other.ante_wagered_total,
            total_wagered_total=self.total_wagered_total + other.total_wagered_total,
            net_sum_sq=self.net_sum_sq + other.net_sum_sq,
            played_count=self.played_count + other.played_count,
            dealer_qualified_count=self.dealer_qualified_count + other.dealer_qualified_count,
            category_counts=dict(merged_counts),
            # elapsed/workers are set by the runner, not derived from the merge.
            elapsed_seconds=max(self.elapsed_seconds, other.elapsed_seconds),
            workers=self.workers + other.workers,
        )

    @classmethod
    def combine(cls, results: "list[SimulationResult]") -> "SimulationResult":
        merged = cls.empty()
        merged.workers = 0
        for r in results:
            merged = merged + r
        return merged

    def summary(self) -> str:
        lo, hi = self.house_edge_ci95()
        lines = [
            f"Rounds simulated : {self.rounds:,}",
            f"Net (units)      : {self.net_total:+,.1f}",
            f"Expected return  : {self.expected_return_per_ante * 100:+.4f}% per ante staked",
            f"House edge       : {self.house_edge * 100:.4f}% of ante  (95% CI "
            f"{lo * 100:.4f}% – {hi * 100:.4f}%)",
            f"Element of risk  : {self.element_of_risk * 100:.4f}% of total wagered",
            f"Return to player : {self.rtp * 100:.4f}% (RTP, of total wagered)",
            f"Play rate        : {self.play_rate * 100:.2f}%",
        ]
        if self.elapsed_seconds:
            lines.append(
                f"Throughput       : {self.rounds_per_second:,.0f} rounds/s "
                f"in {self.elapsed_seconds:.2f}s ({self.workers} worker"
                f"{'s' if self.workers != 1 else ''})"
            )
        lines += [
            "Player hand distribution:",
        ]
        for cat in sorted(HandCategory, reverse=True):
            count = self.category_counts.get(cat, 0)
            pct = count / self.rounds * 100 if self.rounds else 0.0
            lines.append(f"    {cat.label:<16}: {count:>10,}  ({pct:6.3f}%)")
        return "\n".join(lines)


def _simulate_chunk(game: Game, rounds: int, seed: Optional[int]) -> SimulationResult:
    """Run ``rounds`` rounds on one Game instance. Module-level so it is
    picklable and can execute inside a worker process.
    """
    deck = Deck(seed=seed)

    net_total = 0.0
    ante_total = 0.0
    wagered_total = 0.0
    net_sum_sq = 0.0
    played = 0
    dealer_qualified = 0
    categories: Counter = Counter()

    play_round = game.play_round  # local binding: hot loop
    for _ in range(rounds):
        deck.reset().shuffle()
        r = play_round(deck)
        net = r.net
        net_total += net
        net_sum_sq += net * net
        ante_total += r.ante_wagered
        wagered_total += r.total_wagered
        played += int(r.played)
        dealer_qualified += int(r.dealer_qualified)
        categories[r.player_hand.category] += 1

    return SimulationResult(
        rounds=rounds,
        net_total=net_total,
        ante_wagered_total=ante_total,
        total_wagered_total=wagered_total,
        net_sum_sq=net_sum_sq,
        played_count=played,
        dealer_qualified_count=dealer_qualified,
        category_counts=dict(categories),
        workers=1,
    )


def _child_seeds(seed: Optional[int], n: int) -> List[Optional[int]]:
    """Derive ``n`` independent, reproducible child seeds from a base seed.

    With a fixed base seed the whole parallel run is deterministic regardless of
    how the work is chunked (though it differs from the serial stream for the
    same seed, since the RNG is partitioned differently)."""
    if seed is None:
        return [None] * n
    master = random.Random(seed)
    return [master.randrange(2**31 - 1) for _ in range(n)]


def _split_rounds(rounds: int, chunks: int) -> List[int]:
    """Divide ``rounds`` into ``chunks`` batches as evenly as possible."""
    base, extra = divmod(rounds, chunks)
    return [base + (1 if i < extra else 0) for i in range(chunks)]


def _run_engine_chunk(
    engine: str,
    config: SimConfig,
    game: Game,
    rounds: int,
    seed: Optional[int],
    block_size: Optional[int],
) -> SimulationResult:
    """Dispatch one work batch to the requested engine. Module-level so it is
    picklable for process workers."""
    if engine == "numpy":
        from .vectorized import DEFAULT_BLOCK_SIZE, simulate_vectorized

        return simulate_vectorized(config, rounds, seed, block_size or DEFAULT_BLOCK_SIZE)
    if engine == "python":
        return _simulate_chunk(game, rounds, seed)
    raise ValueError(f"Unknown engine '{engine}'. Valid: 'python', 'numpy'.")


class MonteCarloSimulator:
    """Runs many independent rounds and aggregates the outcome.

    ``run`` executes serially; ``run_parallel`` fans the same work across
    processes and merges the partial results (identical statistics, faster).
    """

    def __init__(self, config: SimConfig, strategy: Optional[Strategy] = None):
        self.config = config
        self.strategy = strategy or get_strategy(config.strategy)
        self.game = Game(
            paytable=config.paytable,
            strategy=self.strategy,
            ante=config.ante,
            pair_plus_enabled=config.pair_plus_enabled,
            pair_plus_bet=config.pair_plus_bet,
        )

    def run(
        self,
        rounds: Optional[int] = None,
        seed: Optional[int] = None,
        engine: str = "python",
        block_size: Optional[int] = None,
    ) -> SimulationResult:
        """Run serially. ``engine`` is ``"python"`` (per-round) or ``"numpy"``
        (vectorized in blocks of ``block_size`` rounds)."""
        rounds = rounds if rounds is not None else self.config.rounds
        seed = seed if seed is not None else self.config.seed
        start = time.perf_counter()
        result = _run_engine_chunk(engine, self.config, self.game, rounds, seed, block_size)
        result.elapsed_seconds = time.perf_counter() - start
        result.workers = 1
        return result

    def run_parallel(
        self,
        rounds: Optional[int] = None,
        seed: Optional[int] = None,
        workers: Optional[int] = None,
        chunks: Optional[int] = None,
        engine: str = "python",
        block_size: Optional[int] = None,
    ) -> SimulationResult:
        """Run the simulation across multiple processes and merge the results.

        - ``workers``: process count (default: all CPU cores).
        - ``chunks``: number of work batches (default: one per worker). More
          chunks improve load balancing at the cost of more IPC.
        - ``engine`` / ``block_size``: forwarded to each worker, so the numpy
          engine can be combined with multiprocessing.
        """
        rounds = rounds if rounds is not None else self.config.rounds
        seed = seed if seed is not None else self.config.seed
        workers = workers or os.cpu_count() or 1
        workers = max(1, min(workers, rounds))
        chunks = chunks or workers
        chunks = max(1, min(chunks, rounds))

        # Serial fast path: avoid process-pool overhead when it can't help.
        if workers == 1 or rounds < 2:
            return self.run(rounds=rounds, seed=seed, engine=engine, block_size=block_size)

        batches = _split_rounds(rounds, chunks)
        seeds = _child_seeds(seed, chunks)

        start = time.perf_counter()
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = [
                pool.submit(
                    _run_engine_chunk, engine, self.config, self.game, batch, s, block_size
                )
                for batch, s in zip(batches, seeds)
                if batch > 0
            ]
            partials = [f.result() for f in futures]
        elapsed = time.perf_counter() - start

        result = SimulationResult.combine(partials)
        result.elapsed_seconds = elapsed
        result.workers = workers
        return result
