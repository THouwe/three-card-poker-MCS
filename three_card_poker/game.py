"""Resolution of a single Three Card Poker round (Ante & Play + Pair Plus)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from .deck import Deck
from .hand import Hand
from .paytable import PayTable
from .strategy import Strategy


@dataclass
class RoundResult:
    """The full accounting of one round, in betting units.

    ``ante_wagered`` / ``play_wagered`` / ``pair_plus_wagered`` record what was
    staked (for house-edge denominators); the ``*_result`` fields are net
    profit/loss on each component (positive = player win).
    """

    player_hand: Hand
    dealer_hand: Hand
    played: bool
    dealer_qualified: bool

    ante_wagered: float
    play_wagered: float
    pair_plus_wagered: float

    ante_result: float
    play_result: float
    ante_bonus_result: float
    pair_plus_result: float

    @property
    def net(self) -> float:
        return self.ante_result + self.play_result + self.ante_bonus_result + self.pair_plus_result

    @property
    def total_wagered(self) -> float:
        return self.ante_wagered + self.play_wagered + self.pair_plus_wagered


class Game:
    """Deals and resolves rounds under a given paytable and player strategy."""

    def __init__(
        self,
        paytable: PayTable,
        strategy: Strategy,
        ante: float = 1.0,
        pair_plus_enabled: bool = False,
        pair_plus_bet: float = 1.0,
    ):
        self.paytable = paytable
        self.strategy = strategy
        self.ante = ante
        self.pair_plus_enabled = pair_plus_enabled
        self.pair_plus_bet = pair_plus_bet

    def play_round(self, deck: Deck) -> RoundResult:
        """Play one round from a shuffled deck and return the accounting."""
        player = Hand(deck.deal(3))
        dealer = Hand(deck.deal(3))

        # --- Pair Plus (side bet, independent of the dealer) ---------------
        pp_wagered = self.pair_plus_bet if self.pair_plus_enabled else 0.0
        pp_result = 0.0
        if self.pair_plus_enabled:
            pp_result = self.pair_plus_bet * self.paytable.pair_plus_payout(player.category)

        # --- Ante & Play --------------------------------------------------
        played = self.strategy.should_play(player)
        if not played:
            return RoundResult(
                player_hand=player,
                dealer_hand=dealer,
                played=False,
                dealer_qualified=dealer.qualifies(self.paytable.dealer_qualify_min_rank),
                ante_wagered=self.ante,
                play_wagered=0.0,
                pair_plus_wagered=pp_wagered,
                ante_result=-self.ante,  # folding forfeits the ante
                play_result=0.0,
                ante_bonus_result=0.0,
                pair_plus_result=pp_result,
            )

        play_bet = self.ante  # the Play bet must equal the ante
        dealer_qualified = dealer.qualifies(self.paytable.dealer_qualify_min_rank)

        # Ante Bonus is paid on the player's hand regardless of the dealer,
        # unless the paytable requires the player to also win the hand.
        bonus_mult = self.paytable.ante_bonus_payout(player.category)
        if self.paytable.ante_bonus_requires_win and player <= dealer:
            bonus_mult = 0.0
        ante_bonus_result = self.ante * bonus_mult

        if not dealer_qualified:
            # Ante pays 1:1, Play bet pushes.
            ante_result, play_result = self.ante, 0.0
        elif player > dealer:
            ante_result, play_result = self.ante, play_bet
        elif player < dealer:
            ante_result, play_result = -self.ante, -play_bet
        else:  # exact tie -> both push
            ante_result, play_result = 0.0, 0.0

        return RoundResult(
            player_hand=player,
            dealer_hand=dealer,
            played=True,
            dealer_qualified=dealer_qualified,
            ante_wagered=self.ante,
            play_wagered=play_bet,
            pair_plus_wagered=pp_wagered,
            ante_result=ante_result,
            play_result=play_result,
            ante_bonus_result=ante_bonus_result,
            pair_plus_result=pp_result,
        )
