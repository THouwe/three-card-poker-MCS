"""Three-card hand evaluation and comparison.

Note the Three Card Poker ranking quirk: a **Straight beats a Flush**, because
with only three cards straights are combinatorially rarer than flushes.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from enum import IntEnum
from typing import List, Sequence, Tuple

from .card import Card, Rank


class HandCategory(IntEnum):
    """Hand categories ordered by strength (higher is better)."""

    HIGH_CARD = 1
    PAIR = 2
    FLUSH = 3
    STRAIGHT = 4
    THREE_OF_A_KIND = 5
    STRAIGHT_FLUSH = 6

    @property
    def label(self) -> str:
        return self.name.replace("_", " ").title()


# The A-2-3 "wheel" is the lowest straight; the Ace plays low with high card 3.
_WHEEL = [2, 3, 14]


@dataclass(frozen=True)
class Hand:
    """An immutable three-card hand.

    Evaluation happens once at construction. Hands are fully orderable via
    ``compare_key``; the key's first element is the category, so cross-category
    comparisons are correct without special-casing.
    """

    cards: Tuple[Card, Card, Card]
    category: HandCategory = field(init=False)
    compare_key: Tuple[int, ...] = field(init=False)

    def __init__(self, cards: Sequence[Card]):
        cards = tuple(cards)
        if len(cards) != 3:
            raise ValueError(f"A hand must have exactly 3 cards, got {len(cards)}.")
        object.__setattr__(self, "cards", cards)
        category, tiebreak = self._evaluate(cards)
        object.__setattr__(self, "category", category)
        object.__setattr__(self, "compare_key", (int(category),) + tiebreak)

    @staticmethod
    def _evaluate(cards: Sequence[Card]) -> Tuple[HandCategory, Tuple[int, ...]]:
        ranks = [c.rank.value for c in cards]
        suits = [c.suit for c in cards]
        ranks_desc = tuple(sorted(ranks, reverse=True))
        unique = sorted(set(ranks))
        is_flush = len(set(suits)) == 1

        is_straight = False
        straight_high = 0
        if len(unique) == 3:
            if unique == _WHEEL:
                is_straight, straight_high = True, 3
            elif unique[-1] - unique[0] == 2:
                is_straight, straight_high = True, unique[-1]

        counts = Counter(ranks)

        if is_straight and is_flush:
            return HandCategory.STRAIGHT_FLUSH, (straight_high,)
        if 3 in counts.values():
            return HandCategory.THREE_OF_A_KIND, (ranks_desc[0],)
        if is_straight:
            return HandCategory.STRAIGHT, (straight_high,)
        if is_flush:
            return HandCategory.FLUSH, ranks_desc
        if 2 in counts.values():
            pair_rank = next(r for r, c in counts.items() if c == 2)
            kicker = next(r for r, c in counts.items() if c == 1)
            return HandCategory.PAIR, (pair_rank, kicker)
        return HandCategory.HIGH_CARD, ranks_desc

    @property
    def high_card(self) -> int:
        """The value of the highest card, used for dealer qualification."""
        return max(c.rank.value for c in self.cards)

    def qualifies(self, min_high_rank: int) -> bool:
        """Whether this hand qualifies given a minimum high-card rank.

        A hand qualifies if it is a made hand (Pair or better) or its high card
        meets the threshold (Three Card Poker: dealer qualifies on Queen-high).
        """
        return self.category > HandCategory.HIGH_CARD or self.high_card >= min_high_rank

    # --- ordering ---------------------------------------------------------
    def __lt__(self, other: "Hand") -> bool:
        return self.compare_key < other.compare_key

    def __le__(self, other: "Hand") -> bool:
        return self.compare_key <= other.compare_key

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Hand) and self.compare_key == other.compare_key

    def __gt__(self, other: "Hand") -> bool:
        return self.compare_key > other.compare_key

    def __ge__(self, other: "Hand") -> bool:
        return self.compare_key >= other.compare_key

    def __hash__(self) -> int:
        return hash(self.compare_key)

    def __str__(self) -> str:
        return " ".join(str(c) for c in self.cards) + f" [{self.category.label}]"
