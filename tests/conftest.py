"""Shared test helpers: concise card/hand construction and a stacked deck."""

from __future__ import annotations

from typing import List, Sequence

from three_card_poker import Card, Hand, Rank, Suit

_SUITS = {"C": Suit.CLUBS, "D": Suit.DIAMONDS, "H": Suit.HEARTS, "S": Suit.SPADES}


def card(token: str) -> Card:
    """Build a Card from a token like 'AS', 'TD', '7C'."""
    return Card(Rank.from_symbol(token[:-1]), _SUITS[token[-1].upper()])


def cards(spec: str) -> List[Card]:
    """Build a list of cards from 'AS KH QD'."""
    return [card(tok) for tok in spec.split()]


def hand(spec: str) -> Hand:
    """Build a Hand from 'AS KH QD'."""
    return Hand(cards(spec))


class StackedDeck:
    """A deck that deals predetermined cards, for deterministic round tests.

    ``Game.play_round`` deals 3 (player) then 3 (dealer), so pass 6 cards.
    """

    def __init__(self, spec_or_cards):
        if isinstance(spec_or_cards, str):
            self._cards = cards(spec_or_cards)
        else:
            self._cards = list(spec_or_cards)

    def reset(self) -> "StackedDeck":
        return self

    def shuffle(self) -> "StackedDeck":
        return self

    def deal(self, n: int) -> Sequence[Card]:
        out, self._cards = self._cards[:n], self._cards[n:]
        return out
