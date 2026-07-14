"""Hand evaluation, ranking and the Three Card Poker ordering quirks."""

import itertools

from conftest import cards, hand

from three_card_poker import Card, HandCategory, Rank, Suit


def test_category_detection():
    assert hand("AS KS QS").category is HandCategory.STRAIGHT_FLUSH
    assert hand("7S 7H 7D").category is HandCategory.THREE_OF_A_KIND
    assert hand("9S 8H 7D").category is HandCategory.STRAIGHT
    assert hand("KS 9S 4S").category is HandCategory.FLUSH
    assert hand("QS QH 4D").category is HandCategory.PAIR
    assert hand("KS 9H 4D").category is HandCategory.HIGH_CARD


def test_straight_beats_flush():
    """The defining 3-card quirk: a straight outranks a flush."""
    straight = hand("9S 8H 7D")
    flush = hand("KS 9S 4S")
    assert straight > flush


def test_full_category_order():
    ranked = [
        hand("AS KS QS"),   # straight flush
        hand("7S 7H 7D"),   # trips
        hand("9S 8H 7D"),   # straight
        hand("KS 9S 4S"),   # flush
        hand("QS QH 4D"),   # pair
        hand("KS 9H 4D"),   # high card
    ]
    for higher, lower in zip(ranked, ranked[1:]):
        assert higher > lower


def test_wheel_is_lowest_straight():
    wheel = hand("AS 2H 3D")
    assert wheel.category is HandCategory.STRAIGHT
    assert wheel < hand("4S 3H 2D")           # next straight up
    assert wheel < hand("AS KH QD")           # highest straight (A-K-Q)


def test_ace_high_straight_is_highest():
    assert hand("AS KH QD").category is HandCategory.STRAIGHT
    assert hand("AS KH QD") > hand("KS QH JD")


def test_pair_tiebreakers():
    # Higher pair wins.
    assert hand("KS KH 2D") > hand("QS QH AD")
    # Same pair, higher kicker wins.
    assert hand("9S 9H KD") > hand("9S 9C QD")
    # Kicker position is correct regardless of sort order.
    assert hand("9S 9H 2D") < hand("9S 9C 3D")


def test_high_card_tiebreakers():
    # Both high-card hands (no straight/flush); compare lexicographically.
    assert hand("AS 9H 4D") > hand("KS 9H 4D")   # ace beats king
    assert hand("KS QH 5D") > hand("KS QH 4D")   # same top two, higher third


def test_equal_hands_tie():
    assert hand("KS QH 4D") == hand("KH QD 4C")


def test_dealer_qualification():
    q_val = Rank.QUEEN.value
    assert hand("QS 5H 3D").qualifies(q_val)       # queen high qualifies
    assert not hand("JS 9H 3D").qualifies(q_val)   # jack high does not
    assert hand("2S 2H 5D").qualifies(q_val)       # any pair qualifies
    assert hand("AS 4H 2D").qualifies(q_val)       # ace high qualifies


def test_exhaustive_category_frequencies():
    """All C(52,3) = 22,100 hands must hit the known category counts exactly."""
    expected = {
        HandCategory.STRAIGHT_FLUSH: 48,
        HandCategory.THREE_OF_A_KIND: 52,
        HandCategory.STRAIGHT: 720,
        HandCategory.FLUSH: 1096,
        HandCategory.PAIR: 3744,
        HandCategory.HIGH_CARD: 16440,
    }
    counts = {c: 0 for c in HandCategory}
    deck = [Card(r, s) for s in Suit for r in Rank]
    for combo in itertools.combinations(deck, 3):
        from three_card_poker import Hand

        counts[Hand(combo).category] += 1
    assert counts == expected
    assert sum(counts.values()) == 22100
