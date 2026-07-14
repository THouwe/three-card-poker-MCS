"""Player decision strategies for the Play/Fold choice."""

from __future__ import annotations

from abc import ABC, abstractmethod

from .card import Rank
from .hand import Hand, HandCategory


class Strategy(ABC):
    """Decides whether the player raises (Play) or folds a given hand."""

    name: str = "abstract"

    @abstractmethod
    def should_play(self, hand: Hand) -> bool:
        ...


class Q64Strategy(Strategy):
    """Optimal basic strategy: Play on Queen-6-4 or better, otherwise fold.

    This is the mathematically optimal rule for the Ante & Play bet and is what
    yields the canonical 3.37% house edge under the standard Ante Bonus.
    """

    name = "q64"

    # Q-6-4 as a HIGH_CARD compare_key: (category=1, 12, 6, 4).
    _THRESHOLD = (int(HandCategory.HIGH_CARD), Rank.QUEEN.value, 6, 4)

    def should_play(self, hand: Hand) -> bool:
        return hand.compare_key >= self._THRESHOLD


class AlwaysPlayStrategy(Strategy):
    """Naive strategy that never folds. Useful as a house-edge upper bound."""

    name = "always_play"

    def should_play(self, hand: Hand) -> bool:
        return True


class ThresholdStrategy(Strategy):
    """Play only if the hand's high card meets/exceeds a rank threshold.

    Made hands (Pair or better) are always played. Handy for exploring
    suboptimal cutoffs (e.g. the common 'play any Queen' heuristic).
    """

    def __init__(self, min_high_rank: Rank = Rank.QUEEN):
        self.min_high_rank = min_high_rank
        self.name = f"high_card_{min_high_rank.symbol}"

    def should_play(self, hand: Hand) -> bool:
        return hand.category > HandCategory.HIGH_CARD or hand.high_card >= self.min_high_rank.value


_REGISTRY = {
    "q64": Q64Strategy,
    "always_play": AlwaysPlayStrategy,
}


def get_strategy(name: str) -> Strategy:
    """Look up a strategy by config name."""
    key = name.strip().lower()
    if key not in _REGISTRY:
        valid = ", ".join(_REGISTRY)
        raise ValueError(f"Unknown strategy '{name}'. Valid: {valid}.")
    return _REGISTRY[key]()
