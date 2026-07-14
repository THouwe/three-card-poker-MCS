"""Player strategy: the optimal Q-6-4 cutoff and alternatives."""

from conftest import hand

from three_card_poker import AlwaysPlayStrategy, Q64Strategy
from three_card_poker.strategy import ThresholdStrategy, get_strategy

from three_card_poker import Rank


def test_q64_boundary_plays_and_folds():
    q64 = Q64Strategy()
    assert q64.should_play(hand("QS 6H 4D"))       # exactly Q-6-4: play
    assert not q64.should_play(hand("QS 6H 3D"))   # Q-6-3: fold
    assert not q64.should_play(hand("QS 5H 4D"))   # Q-5-x: fold
    assert q64.should_play(hand("QS 7H 2D"))       # Q-7-2 > Q-6-4: play


def test_q64_high_card_cutoffs():
    q64 = Q64Strategy()
    assert not q64.should_play(hand("JS 9H 4D"))   # jack high: fold
    assert q64.should_play(hand("KS 8H 2D"))       # king high: play
    assert q64.should_play(hand("AS 4H 2D"))       # ace high: play


def test_q64_always_plays_made_hands():
    q64 = Q64Strategy()
    for spec in ["2S 2H 5D", "9S 8H 7D", "KS 9S 4S", "7S 7H 7D", "AS KS QS"]:
        assert q64.should_play(hand(spec))


def test_always_play_strategy():
    always = AlwaysPlayStrategy()
    assert always.should_play(hand("2S 3H 5D"))    # worst possible hand: still plays


def test_threshold_strategy():
    play_any_queen = ThresholdStrategy(Rank.QUEEN)
    assert play_any_queen.should_play(hand("QS 2H 3D"))
    assert not play_any_queen.should_play(hand("JS 9H 4D"))


def test_registry_lookup():
    assert isinstance(get_strategy("q64"), Q64Strategy)
    assert isinstance(get_strategy("always_play"), AlwaysPlayStrategy)
