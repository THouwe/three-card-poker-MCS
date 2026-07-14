"""Vectorized numpy engine equivalence and multiprocessing reproducibility."""

import itertools
from pathlib import Path

import pytest

from three_card_poker import (
    Card,
    Hand,
    MonteCarloSimulator,
    Rank,
    Suit,
    load_config,
)

CONFIG = Path(__file__).resolve().parent.parent / "config" / "default.json"


def _sim():
    return MonteCarloSimulator(load_config(CONFIG))


# --- multiprocessing ------------------------------------------------------
def test_parallel_total_rounds_and_reproducible():
    a = _sim().run_parallel(rounds=4000, seed=42, workers=2)
    b = _sim().run_parallel(rounds=4000, seed=42, workers=2)
    assert a.rounds == 4000
    assert a.net_total == b.net_total
    assert a.category_counts == b.category_counts


def test_parallel_conserves_round_count_with_uneven_split():
    # 7 chunks over 1000 rounds must still sum to exactly 1000.
    r = _sim().run_parallel(rounds=1000, seed=1, workers=2, chunks=7)
    assert r.rounds == 1000


# --- numpy engine ---------------------------------------------------------
def test_numpy_engine_matches_scalar_over_all_hands():
    np = pytest.importorskip("numpy")
    from three_card_poker.vectorized import _evaluate

    combos = list(itertools.combinations(range(52), 3))
    arr = np.array(combos, dtype=np.int64)
    np_key, np_cat, _ = _evaluate(arr)

    def idx_to_card(i):
        return Card(Rank(i % 13 + 2), Suit(i // 13))

    scalar_cat = np.array(
        [int(Hand([idx_to_card(i), idx_to_card(j), idx_to_card(k)]).category) for i, j, k in combos]
    )
    assert (np_cat == scalar_cat).all()


def test_numpy_engine_ordering_matches_scalar():
    np = pytest.importorskip("numpy")
    from three_card_poker.vectorized import _evaluate

    combos = list(itertools.combinations(range(52), 3))
    arr = np.array(combos, dtype=np.int64)
    np_key, _, _ = _evaluate(arr)

    def idx_to_card(i):
        return Card(Rank(i % 13 + 2), Suit(i // 13))

    scalar_keys = [Hand([idx_to_card(i), idx_to_card(j), idx_to_card(k)]).compare_key for i, j, k in combos]
    order = sorted(range(len(scalar_keys)), key=lambda t: scalar_keys[t])
    np_sorted = np_key[order]
    sc_sorted = [scalar_keys[t] for t in order]
    for a in range(len(sc_sorted) - 1):
        if sc_sorted[a] < sc_sorted[a + 1]:
            assert np_sorted[a] < np_sorted[a + 1]
        else:  # equal scalar keys must map to equal numpy keys
            assert np_sorted[a] == np_sorted[a + 1]


def test_numpy_engine_runs_and_is_reproducible():
    pytest.importorskip("numpy")
    a = _sim().run(rounds=20000, seed=5, engine="numpy")
    b = _sim().run(rounds=20000, seed=5, engine="numpy")
    assert a.rounds == 20000
    assert a.net_total == b.net_total
    assert 0.0 < a.house_edge < 0.10   # sane ballpark around 3.37%


def test_numpy_and_python_engines_agree_statistically():
    pytest.importorskip("numpy")
    py = _sim().run(rounds=100000, seed=11, engine="python")
    np_res = _sim().run(rounds=100000, seed=11, engine="numpy")
    # Independent RNG streams, but both estimate the same edge: within ~1pp.
    assert abs(py.house_edge - np_res.house_edge) < 0.01
