"""Vectorized numpy engine.

A drop-in alternative to the per-round Python engine that evaluates whole
*blocks* of rounds as numpy arrays. It produces the same
:class:`SimulationResult` statistics; only the RNG stream differs, so results
match the Python engine statistically (same house edge within CI) but not
round-for-round.

Encoding
--------
Cards are indices ``0..51``: ``rank_index = card % 13`` (0 = deuce ... 12 = ace),
``suit = card // 13``. A whole block of ``M`` rounds is dealt at once by
argsorting an ``(M, 52)`` matrix of random keys (a uniform permutation per row)
and taking the first six columns: three player, three dealer.

Each 3-card hand is packed into a single integer ``key`` of the form
``(category << 12) | (t0 << 8) | (t1 << 4) | t2`` where the tiebreakers ``t*``
are rank indices (0..12, each < 16). Because the category occupies the high
nibble, a single ``>``/``<``/``==`` on ``key`` reproduces the full Three Card
Poker hand ordering — including *Straight beats Flush* — across all categories.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

from .config import SimConfig
from .hand import HandCategory
from .simulator import SimulationResult

# Category codes equal HandCategory values (HIGH_CARD=1 ... STRAIGHT_FLUSH=6).
_HIGH = int(HandCategory.HIGH_CARD)
_PAIR = int(HandCategory.PAIR)
_FLUSH = int(HandCategory.FLUSH)
_STRAIGHT = int(HandCategory.STRAIGHT)
_TRIPS = int(HandCategory.THREE_OF_A_KIND)
_SF = int(HandCategory.STRAIGHT_FLUSH)

# Wheel A-2-3 in rank-index space: ace=12, three=1, two=0 (sorted desc = 12,1,0).
_ACE_IDX = 12

# Q-6-4 threshold as a HIGH_CARD key: Q->10, 6->4, 4->2 (rank value minus 2).
_Q64_KEY = (_HIGH << 12) | (10 << 8) | (4 << 4) | 2

DEFAULT_BLOCK_SIZE = 500_000


@dataclass
class _Tables:
    """Config lowered into numpy lookup arrays, indexed by category 1..6."""

    ante_bonus: np.ndarray          # (7,) multiplier per category
    pair_plus: np.ndarray           # (7,) multiplier per category (-1 = lose)
    qualify_rank_index: int         # dealer qualifies at this rank index or above
    ante: float
    pair_plus_enabled: bool
    pair_plus_bet: float
    ante_bonus_requires_win: bool

    @classmethod
    def from_config(cls, config: SimConfig) -> "_Tables":
        pt = config.paytable
        ante_bonus = np.zeros(7, dtype=np.float64)
        for cat, mult in pt.ante_bonus.items():
            ante_bonus[int(cat)] = mult
        pair_plus = np.full(7, -1.0, dtype=np.float64)  # unlisted categories lose
        for cat, mult in pt.pair_plus.items():
            pair_plus[int(cat)] = mult
        return cls(
            ante_bonus=ante_bonus,
            pair_plus=pair_plus,
            qualify_rank_index=pt.dealer_qualify_min_rank - 2,
            ante=config.ante,
            pair_plus_enabled=config.pair_plus_enabled,
            pair_plus_bet=config.pair_plus_bet,
            ante_bonus_requires_win=pt.ante_bonus_requires_win,
        )


def _evaluate(cards: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate an ``(M, 3)`` array of card indices.

    Returns ``(key, category, top_rank)`` as ``(M,)`` arrays.
    """
    ranks = cards % 13
    suits = cards // 13
    rs = np.sort(ranks, axis=1)[:, ::-1]  # descending
    r0, r1, r2 = rs[:, 0], rs[:, 1], rs[:, 2]

    is_flush = (suits[:, 0] == suits[:, 1]) & (suits[:, 1] == suits[:, 2])

    pair01 = r0 == r1
    pair12 = r1 == r2
    trips = pair01 & pair12
    pair_present = pair01 | pair12
    all_distinct = ~pair_present

    wheel = (r0 == _ACE_IDX) & (r1 == 1) & (r2 == 0)
    consecutive = (r0 - r2) == 2
    is_straight = all_distinct & (consecutive | wheel)
    straight_high = np.where(wheel, 1, r0)

    category = np.select(
        [is_straight & is_flush, trips, is_straight, is_flush, pair_present],
        [_SF, _TRIPS, _STRAIGHT, _FLUSH, _PAIR],
        default=_HIGH,
    ).astype(np.int64)

    # Tiebreakers default to the descending ranks (correct for flush & high card).
    t0, t1, t2 = r0.astype(np.int64), r1.astype(np.int64), r2.astype(np.int64)

    straight_like = (category == _SF) | (category == _STRAIGHT)
    t0 = np.where(straight_like, straight_high, t0)
    t1 = np.where(straight_like, 0, t1)
    t2 = np.where(straight_like, 0, t2)

    is_trips = category == _TRIPS
    t1 = np.where(is_trips, 0, t1)  # t0 already r0 (the triple rank)
    t2 = np.where(is_trips, 0, t2)

    is_pair = category == _PAIR
    pair_rank = np.where(pair01, r0, r1)
    kicker = np.where(pair01, r2, r0)
    t0 = np.where(is_pair, pair_rank, t0)
    t1 = np.where(is_pair, kicker, t1)
    t2 = np.where(is_pair, 0, t2)

    key = (category << 12) | (t0 << 8) | (t1 << 4) | t2
    return key, category, r0


def _simulate_block(cards6: np.ndarray, tables: _Tables) -> SimulationResult:
    """Resolve one block of dealt rounds (``(M, 6)`` card indices)."""
    m = cards6.shape[0]
    ante = tables.ante

    p_key, p_cat, _ = _evaluate(cards6[:, :3])
    d_key, d_cat, d_top = _evaluate(cards6[:, 3:])

    dealer_qualifies = (d_cat > _HIGH) | (d_top >= tables.qualify_rank_index)
    played = p_key >= _Q64_KEY
    win = p_key > d_key
    lose = p_key < d_key

    # Ante + Play net (play bet equals the ante).
    ante_play = np.where(
        ~played,
        -ante,
        np.where(
            ~dealer_qualifies,
            ante,  # ante pays 1:1, play pushes
            np.where(win, 2.0 * ante, np.where(lose, -2.0 * ante, 0.0)),
        ),
    )

    # Ante Bonus: paid on the player's hand only when they played.
    bonus_mult = tables.ante_bonus[p_cat]
    if tables.ante_bonus_requires_win:
        bonus_mult = np.where(win, bonus_mult, 0.0)
    ante_bonus = np.where(played, ante * bonus_mult, 0.0)

    if tables.pair_plus_enabled:
        pair_plus = tables.pair_plus_bet * tables.pair_plus[p_cat]
    else:
        pair_plus = 0.0

    net = ante_play + ante_bonus + pair_plus

    played_count = int(played.sum())
    counts = np.bincount(p_cat, minlength=7)
    category_counts = {cat: int(counts[int(cat)]) for cat in HandCategory}

    pp_wagered = m * tables.pair_plus_bet if tables.pair_plus_enabled else 0.0

    return SimulationResult(
        rounds=m,
        net_total=float(net.sum()),
        ante_wagered_total=m * ante,
        total_wagered_total=m * ante + played_count * ante + pp_wagered,
        net_sum_sq=float(np.dot(net, net)),
        played_count=played_count,
        dealer_qualified_count=int(dealer_qualifies.sum()),
        category_counts=category_counts,
        workers=1,
    )


def simulate_vectorized(
    config: SimConfig,
    rounds: int,
    seed: Optional[int] = None,
    block_size: int = DEFAULT_BLOCK_SIZE,
) -> SimulationResult:
    """Run ``rounds`` rounds with the numpy engine, in memory-bounded blocks."""
    tables = _Tables.from_config(config)
    rng = np.random.default_rng(seed)

    result = SimulationResult.empty()
    result.workers = 0
    remaining = rounds
    while remaining > 0:
        m = min(block_size, remaining)
        # Uniform permutation per row via argsort of random keys; take top 6.
        keys = rng.random((m, 52), dtype=np.float32)
        order = np.argsort(keys, axis=1)[:, :6].astype(np.int64)
        result = result + _simulate_block(order, tables)
        remaining -= m

    result.workers = 1
    return result
