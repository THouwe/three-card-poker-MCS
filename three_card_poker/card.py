"""Playing-card primitives: Suit, Rank and Card."""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum


class Suit(IntEnum):
    """The four suits. Value is arbitrary; suits are unordered in poker."""

    CLUBS = 0
    DIAMONDS = 1
    HEARTS = 2
    SPADES = 3

    @property
    def symbol(self) -> str:
        return {
            Suit.CLUBS: "♣",
            Suit.DIAMONDS: "♦",
            Suit.HEARTS: "♥",
            Suit.SPADES: "♠",
        }[self]


class Rank(IntEnum):
    """Card ranks. The integer value is the poker ordering (Ace high = 14).

    The Ace is treated as low only inside the A-2-3 "wheel" straight, which is
    handled explicitly by the hand evaluator.
    """

    TWO = 2
    THREE = 3
    FOUR = 4
    FIVE = 5
    SIX = 6
    SEVEN = 7
    EIGHT = 8
    NINE = 9
    TEN = 10
    JACK = 11
    QUEEN = 12
    KING = 13
    ACE = 14

    @property
    def symbol(self) -> str:
        return {
            10: "T",
            11: "J",
            12: "Q",
            13: "K",
            14: "A",
        }.get(self.value, str(self.value))

    @classmethod
    def from_symbol(cls, symbol: str) -> "Rank":
        """Parse a rank from a single-character symbol such as 'Q' or 'T'."""
        symbol = symbol.strip().upper()
        table = {"T": 10, "J": 11, "Q": 12, "K": 13, "A": 14}
        if symbol in table:
            return cls(table[symbol])
        return cls(int(symbol))


@dataclass(frozen=True, order=True)
class Card:
    """An immutable playing card.

    Ordering compares by rank first (suit only breaks ties, and is never
    meaningful for poker hand strength).
    """

    rank: Rank
    suit: Suit

    def __str__(self) -> str:
        return f"{self.rank.symbol}{self.suit.symbol}"

    def __repr__(self) -> str:
        return f"Card({self.rank.name}, {self.suit.name})"
