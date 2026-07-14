"""Config loading and paytable parsing."""

from pathlib import Path

import pytest

from three_card_poker import HandCategory, PayTable, Rank, load_config

CONFIG = Path(__file__).resolve().parent.parent / "config" / "default.json"


def test_load_default_config():
    cfg = load_config(CONFIG)
    assert cfg.strategy == "q64"
    assert cfg.rounds > 0
    assert cfg.paytable.ante_bonus[HandCategory.THREE_OF_A_KIND] == 4
    assert cfg.paytable.dealer_qualify_min_rank == Rank.QUEEN.value


def test_paytable_category_name_normalization():
    pt = PayTable.from_dict(
        {
            "ante_bonus": {"Straight Flush": 5, "three_of_a_kind": 4},
            "pair_plus": {"PAIR": 1},
        }
    )
    assert pt.ante_bonus[HandCategory.STRAIGHT_FLUSH] == 5
    assert pt.ante_bonus[HandCategory.THREE_OF_A_KIND] == 4
    assert pt.pair_plus[HandCategory.PAIR] == 1


def test_paytable_unlisted_categories():
    pt = PayTable.from_dict({"ante_bonus": {"straight": 1}, "pair_plus": {"pair": 1}})
    assert pt.ante_bonus_payout(HandCategory.HIGH_CARD) == 0      # no bonus
    assert pt.pair_plus_payout(HandCategory.HIGH_CARD) == -1      # loses stake


def test_unknown_category_raises():
    with pytest.raises(ValueError):
        PayTable.from_dict({"ante_bonus": {"royal_flush": 100}})


def test_missing_config_raises():
    with pytest.raises(FileNotFoundError):
        load_config(CONFIG.parent / "does_not_exist.json")
