"""A standard 52-card deck with seedable shuffling and dealing."""

from __future__ import annotations

import random
from typing import Iterator, List, Optional

from .card import Card, Rank, Suit


class Deck:
    """A 52-card deck backed by an injectable RNG for reproducibility.

    Pass a ``random.Random`` instance (or a seed) so simulations are
    deterministic and independently reproducible per run.
    """

    def __init__(self, rng: Optional[random.Random] = None, seed: Optional[int] = None):
        if rng is not None and seed is not None:
            raise ValueError("Provide either rng or seed, not both.")
        self._rng = rng if rng is not None else random.Random(seed)
        self._cards: List[Card] = []
        self.reset()

    def reset(self) -> "Deck":
        """Restore the deck to a full, ordered 52 cards."""
        self._cards = [Card(rank, suit) for suit in Suit for rank in Rank]
        return self

    def shuffle(self) -> "Deck":
        self._rng.shuffle(self._cards)
        return self

    def deal(self, count: int) -> List[Card]:
        """Deal ``count`` cards off the top of the deck."""
        if count > len(self._cards):
            raise ValueError(f"Cannot deal {count} cards; only {len(self._cards)} remain.")
        dealt, self._cards = self._cards[:count], self._cards[count:]
        return dealt

    def __len__(self) -> int:
        return len(self._cards)

    def __iter__(self) -> Iterator[Card]:
        return iter(self._cards)
