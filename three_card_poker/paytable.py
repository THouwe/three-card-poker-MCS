"""Config-driven paytables for the Ante Bonus and Pair Plus bets."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Mapping

from .card import Rank
from .hand import HandCategory


def _parse_category_map(raw: Mapping[str, float]) -> Dict[HandCategory, float]:
    """Turn a {category_name: payout} config block into a typed dict.

    Keys are matched case-insensitively against HandCategory names
    (e.g. "three_of_a_kind", "Straight Flush").
    """
    result: Dict[HandCategory, float] = {}
    for key, payout in raw.items():
        normalized = key.strip().upper().replace(" ", "_")
        try:
            category = HandCategory[normalized]
        except KeyError as exc:
            valid = ", ".join(c.name for c in HandCategory)
            raise ValueError(f"Unknown hand category '{key}'. Valid: {valid}.") from exc
        result[category] = float(payout)
    return result


@dataclass
class PayTable:
    """All payout rules for a single Three Card Poker variant.

    Payouts are expressed as "to 1" multipliers (net winnings per unit staked).
    ``ante_bonus`` and ``pair_plus`` only list winning categories; any category
    absent from the map pays nothing (0) for that bet.
    """

    ante_bonus: Dict[HandCategory, float] = field(default_factory=dict)
    pair_plus: Dict[HandCategory, float] = field(default_factory=dict)
    dealer_qualify_min_rank: int = Rank.QUEEN.value
    ante_bonus_requires_win: bool = False

    @classmethod
    def from_dict(cls, data: Mapping) -> "PayTable":
        qualify = data.get("dealer_qualifies_rank", "Q")
        min_rank = Rank.from_symbol(qualify).value if isinstance(qualify, str) else int(qualify)
        return cls(
            ante_bonus=_parse_category_map(data.get("ante_bonus", {})),
            pair_plus=_parse_category_map(data.get("pair_plus", {})),
            dealer_qualify_min_rank=min_rank,
            ante_bonus_requires_win=bool(data.get("ante_bonus_requires_win", False)),
        )

    def ante_bonus_payout(self, category: HandCategory) -> float:
        return self.ante_bonus.get(category, 0.0)

    def pair_plus_payout(self, category: HandCategory) -> float:
        """Net Pair Plus payout multiplier; negative means the bet loses.

        A category not listed in the paytable loses the stake (-1).
        """
        return self.pair_plus.get(category, -1.0)
