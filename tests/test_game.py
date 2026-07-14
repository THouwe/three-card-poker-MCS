"""Round resolution: fold, qualify/no-qualify, win/lose/tie, bonuses, pair plus."""

import pytest
from conftest import StackedDeck

from three_card_poker import Game, PayTable, Q64Strategy

STANDARD = PayTable.from_dict(
    {
        "dealer_qualifies_rank": "Q",
        "ante_bonus": {"straight_flush": 5, "three_of_a_kind": 4, "straight": 1},
        "pair_plus": {
            "straight_flush": 40,
            "three_of_a_kind": 30,
            "straight": 6,
            "flush": 3,
            "pair": 1,
        },
    }
)


def make_game(**kwargs) -> Game:
    return Game(STANDARD, Q64Strategy(), ante=1.0, **kwargs)


def play(game: Game, spec: str):
    """spec is 6 cards: first 3 player, next 3 dealer."""
    return game.play_round(StackedDeck(spec))


def test_fold_loses_only_the_ante():
    r = play(make_game(), "JS 9H 4D  2S 3H 5C")  # jack high -> fold
    assert r.played is False
    assert r.ante_result == -1
    assert r.play_result == 0
    assert r.net == -1


def test_dealer_does_not_qualify():
    # Player plays (king high); dealer is jack-high -> does not qualify.
    r = play(make_game(), "KS QH 8D  JS 9H 2D")
    assert r.played is True
    assert r.dealer_qualified is False
    assert r.ante_result == 1     # ante pays 1:1
    assert r.play_result == 0     # play bet pushes
    assert r.net == 1


def test_player_beats_qualifying_dealer():
    r = play(make_game(), "AS AH 5D  QS 5H 3D")  # pair of aces vs queen high
    assert r.dealer_qualified is True
    assert r.ante_result == 1
    assert r.play_result == 1
    assert r.net == 2


def test_player_loses_to_qualifying_dealer():
    r = play(make_game(), "QS 6H 4D  KS KH 2D")  # Q-6-4 plays, loses to pair kings
    assert r.dealer_qualified is True
    assert r.net == -2


def test_tie_pushes():
    r = play(make_game(), "KS QH 4D  KH QD 4C")
    assert r.dealer_qualified is True
    assert r.ante_result == 0
    assert r.play_result == 0
    assert r.net == 0


def test_ante_bonus_straight_paid_regardless_of_dealer():
    # Dealer does not qualify, so ante wins and play pushes; bonus still paid.
    r = play(make_game(), "9S 8H 7D  JS 9C 2D")
    assert r.ante_bonus_result == 1   # straight bonus = 1:1
    assert r.net == 1 + 1


def test_ante_bonus_trips():
    r = play(make_game(), "7S 7H 7D  JS 9C 2D")
    assert r.ante_bonus_result == 4   # trips bonus = 4:1
    assert r.net == 1 + 4


@pytest.mark.parametrize(
    "spec,expected_pp",
    [
        ("QS QH 4D  2S 3H 5C", 1),    # pair -> 1:1
        ("9S 8H 7D  2S 3H 5C", 6),    # straight -> 6:1
        ("KS 9S 4S  2D 3H 5C", 3),    # flush -> 3:1
        ("KS 9H 4D  2S 3C 5D", -1),   # high card -> lose stake
    ],
)
def test_pair_plus_payouts(spec, expected_pp):
    r = play(make_game(pair_plus_enabled=True, pair_plus_bet=1.0), spec)
    assert r.pair_plus_result == expected_pp


def test_pair_plus_resolves_even_on_fold():
    r = play(make_game(pair_plus_enabled=True), "JS 9H 4D  2S 3H 5C")  # fold
    assert r.played is False
    assert r.pair_plus_result == -1   # high card loses the side bet
    assert r.net == -1 + -1           # ante lost + pair plus lost
