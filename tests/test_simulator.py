"""Simulator aggregation: result merging, reproducibility, RTP relationships."""

from pathlib import Path

from three_card_poker import (
    HandCategory,
    MonteCarloSimulator,
    SimulationResult,
    load_config,
)

CONFIG = Path(__file__).resolve().parent.parent / "config" / "default.json"


def _sim():
    return MonteCarloSimulator(load_config(CONFIG))


def test_result_addition_is_additive():
    a = SimulationResult(
        rounds=100, net_total=-5.0, ante_wagered_total=100.0, total_wagered_total=170.0,
        net_sum_sq=250.0, played_count=67, dealer_qualified_count=60,
        category_counts={HandCategory.PAIR: 17, HandCategory.HIGH_CARD: 83},
    )
    b = SimulationResult(
        rounds=100, net_total=-3.0, ante_wagered_total=100.0, total_wagered_total=168.0,
        net_sum_sq=240.0, played_count=66, dealer_qualified_count=61,
        category_counts={HandCategory.PAIR: 16, HandCategory.HIGH_CARD: 84},
    )
    merged = a + b
    assert merged.rounds == 200
    assert merged.net_total == -8.0
    assert merged.net_sum_sq == 490.0
    assert merged.played_count == 133
    assert merged.category_counts[HandCategory.PAIR] == 33
    assert merged.category_counts[HandCategory.HIGH_CARD] == 167


def test_combine_matches_sequential_addition():
    parts = [_sim().run(rounds=500, seed=s) for s in (1, 2, 3)]
    combined = SimulationResult.combine(parts)
    assert combined.rounds == 1500
    assert combined.net_total == sum(p.net_total for p in parts)


def test_serial_run_is_reproducible():
    a = _sim().run(rounds=5000, seed=123)
    b = _sim().run(rounds=5000, seed=123)
    assert a.net_total == b.net_total
    assert a.category_counts == b.category_counts


def test_different_seeds_differ():
    a = _sim().run(rounds=5000, seed=1)
    b = _sim().run(rounds=5000, seed=2)
    assert a.net_total != b.net_total


def test_rtp_matches_element_of_risk():
    r = _sim().run(rounds=20000, seed=7)
    assert abs(r.rtp - (1 - r.element_of_risk)) < 1e-12
    assert abs(r.house_edge + r.ev_per_ante) < 1e-12  # house edge = -EV per ante


def test_hand_frequencies_are_plausible():
    r = _sim().run(rounds=50000, seed=9)
    # High card should dominate (~74.4% of hands); pair next (~16.9%).
    freq = {c: r.category_counts.get(c, 0) / r.rounds for c in HandCategory}
    assert 0.70 < freq[HandCategory.HIGH_CARD] < 0.78
    assert 0.14 < freq[HandCategory.PAIR] < 0.20
