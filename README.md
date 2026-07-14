# Three Card Poker — Monte Carlo Simulator

A config-driven, object-oriented Monte Carlo simulator for **Three Card Poker**.
It models the **Ante & Play** bet (and an optional **Pair Plus** side bet) and
reports **expected return, hand frequencies, and house edge**. It ships with a
pytest suite, a validation script that proves the model reproduces the canonical
**3.37%** house edge, a paytable-sweep tool, and interactive Plotly reports.

> The 3.37% figure is the house edge on the **Ante bet** under the standard Ante
> Bonus paytable (Straight Flush 5:1, Trips 4:1, Straight 1:1), dealer
> qualification of **Queen-high**, and optimal **Q-6-4** player strategy.

> **Why Three Card Poker?** It's a public-domain game with well-documented
> figures, so it makes an ideal NDA-safe stand-in for a proprietary game: the
> paytable, hand ranking, strategy and game flow are all swappable (see
> [Adapting to another game](#adapting-to-another-game)), and every published
> number is reproduced exactly as a correctness proof.

---

## Requirements

- Python 3.9+ (**standard library only** for the simulator + validation)
- Optional extras: **numpy** (fast engine), **pandas** + **plotly** (sweep &
  reports), **pyyaml** (YAML configs), **pytest** (tests).

No third-party packages are required to run or validate the core simulator.

### Setup with Anaconda

```bash
# From the project root:
conda env create -f environment.yml
conda activate three-card-poker

# ...or create it by hand:
conda create -n three-card-poker python=3.12 pyyaml pytest numpy pandas plotly
conda activate three-card-poker
```

### Why isn't numpy / pandas required?

The **reference engine** (`engine="python"`) is **branchy per-hand control flow
with O(1) streaming aggregation**, not array math over a dataset — so it needs no
third-party packages:

- **Nothing to vectorize (in the obvious way).** Each round is `shuffle → deal →
  evaluate → branch on strategy → branch on dealer-qualify → compare`. numpy
  accelerates the *same* operation over a big array; it can't vectorize per-round
  `if/elif` branches. Making it fast requires *re-encoding the whole game* as
  array masks (see the numpy engine below) — a real rewrite, not a drop-in.
- **Nothing to tabulate.** Aggregation keeps running sums (`net_total`,
  `net_sum_sq`, counters) and derives EV/variance/CI in O(1). A 50M-round run
  uses *constant* memory because no per-round array is materialized — so there is
  no DataFrame for pandas to hold.
- The stdlib covers the reference engine: `random.Random`, `collections.Counter`,
  `itertools.combinations`, `dataclasses`, `math`.

So numpy is an **optional accelerator** (the vectorized `engine="numpy"`,
~50× serial), not a requirement. **pandas** and **plotly** are used only by the
optional *analysis* tooling (`scripts/sweep.py`, `scripts/report.py`) — the
paytable sweep and interactive reports — never by the core sim. Install the
optional extras as needed:

```bash
pip install numpy              # fast vectorized engine
pip install pandas plotly      # paytable sweep + interactive reports
# or, with the package metadata:  pip install -e ".[fast,analysis,dev]"
```

## Quick start

```bash
# Run with the default config (config/default.json)
python run.py

# More rounds, fixed seed, Pair Plus side bet enabled
python run.py --rounds 5000000 --seed 7 --pair-plus

# Fast: vectorized numpy engine (~50x), optionally across all cores
python run.py --rounds 50000000 --engine numpy
python run.py --rounds 50000000 --engine numpy --parallel

# Run the pure-Python engine in parallel across all CPU cores
python run.py --rounds 20000000 --parallel

# Prove the model is correct (frequencies + convergence + numpy equivalence)
python scripts/validate.py

# Compare serial vs. parallel throughput
python scripts/benchmark.py 1000000

# Run the test suite
pytest

# Sweep paytable variants -> tables + CSV; build interactive HTML reports
python scripts/sweep.py
python scripts/report.py      # writes reports/dashboard.html
```

Example output:

```
Expected return  : -3.3690% per ante staked
House edge       : 3.3690% of ante  (95% CI 3.1400% – 3.5980%)
Element of risk  : 2.0100% of total wagered
Return to player : 97.9900% (RTP, of total wagered)
Play rate        : 67.42%
Player hand distribution:
    High Card       : ... (74.43%)   Pair : ... (16.93%)   ...
```

The three headline statistics the brief asks for map directly to the output:
**expected return** (per ante *and* as RTP), **hand frequencies** (the
distribution block), and **house edge** (with a confidence interval).

---

## Domain model & class design

The code separates **cards → hands → strategy → payouts → round → simulation**,
so each rule of the game lives in exactly one place.

| Class | File | Responsibility |
|-------|------|----------------|
| `Suit`, `Rank`, `Card` | `card.py` | Immutable card primitives; ranks are Ace-high (14). |
| `Deck` | `deck.py` | 52-card deck with a **seedable** RNG for reproducible runs. |
| `HandCategory` | `hand.py` | Ordered enum of the six categories. |
| `Hand` | `hand.py` | Evaluates 3 cards once at construction; fully orderable via a `compare_key`. |
| `Strategy` (+ `Q64Strategy`, `AlwaysPlayStrategy`, `ThresholdStrategy`) | `strategy.py` | The Play/Fold decision. `Q64Strategy` is optimal. |
| `PayTable` | `paytable.py` | Config-driven Ante Bonus & Pair Plus payouts + dealer qualification. |
| `SimConfig`, `load_config` | `config.py` | Loads JSON/YAML config into typed objects. |
| `Game`, `RoundResult` | `game.py` | Resolves one full round into per-bet profit/loss. |
| `MonteCarloSimulator`, `SimulationResult` | `simulator.py` | Runs N rounds (serial or parallel) and aggregates EV, house edge, CI, distributions. |
| `simulate_vectorized` | `vectorized.py` | Optional numpy engine: evaluates whole blocks of rounds as arrays. |

### Hand ranking (the Three Card Poker quirk)

With only three cards, straights are rarer than flushes, so the ranking is:

```
Straight Flush > Three of a Kind > Straight > Flush > Pair > High Card
```

Each `Hand` computes a `compare_key` tuple `(category, tiebreakers...)`. Because
the category leads the tuple, comparing any two hands — even across categories —
is a single tuple comparison. The A-2-3 "wheel" is handled as the lowest
straight (Ace plays low, high card = 3).

### Round logic (`Game.play_round`)

1. Player and dealer each receive 3 cards.
2. *(Optional)* **Pair Plus** resolves immediately against the paytable,
   independent of the dealer.
3. Player applies its `Strategy`:
   - **Fold** → forfeit the Ante.
   - **Play** → post a Play bet equal to the Ante.
4. **Ante Bonus** is paid on the player's hand (Straight / Trips / Straight
   Flush) regardless of the dealer.
5. Dealer **qualifies** with Queen-high or better:
   - Not qualified → Ante pays 1:1, Play bet pushes.
   - Qualified → best hand wins Ante **and** Play (1:1 each); ties push.

`RoundResult` records both what was **wagered** and the **net** on each bet, so
the simulator can report both the house edge (per ante) and the element of risk
(per total wagered).

---

## Configuration

Everything about a variant lives in a JSON config (see
[`config/default.json`](config/default.json)). Payouts are "to 1" multipliers;
categories omitted from a block simply don't pay.

```json
{
  "paytable": {
    "dealer_qualifies_rank": "Q",
    "ante_bonus_requires_win": false,
    "ante_bonus": { "straight_flush": 5, "three_of_a_kind": 4, "straight": 1 },
    "pair_plus":  { "straight_flush": 40, "three_of_a_kind": 30,
                    "straight": 6, "flush": 3, "pair": 1 }
  },
  "simulation": {
    "rounds": 1000000, "seed": 12345, "ante": 1.0,
    "strategy": "q64", "pair_plus_enabled": false, "pair_plus_bet": 1.0
  }
}
```

Swap in any casino's paytable (e.g. a 6:1 or 3:1 Straight Flush Ante Bonus, or a
different Pair Plus schedule) and the reported edge updates accordingly.

---

## Validation

`scripts/validate.py` runs three independent checks:

1. **Exact combinatorics** — enumerates all C(52,3) = 22,100 hands and confirms
   the evaluator reproduces the known category frequencies *exactly*
   (Straight Flush 48, Trips 52, Straight 720, Flush 1096, Pair 3744,
   High Card 16440). This validates hand ranking with zero uncertainty.
2. **Convergence** — runs a large seeded simulation and confirms the published
   3.37% house edge falls within the run's 95% confidence interval.
3. **numpy-engine equivalence** *(skipped if numpy absent)* — confirms the
   vectorized engine reproduces the exact category, ordering and Q-6-4 decision
   for all 22,100 hands, and converges to 3.37%.

```bash
python scripts/validate.py            # default rounds
python scripts/validate.py 5000000    # more rounds -> tighter CI
```

## Tests

A `pytest` suite (`tests/`) covers hand ranking and the 3-card ordering quirks,
the Q-6-4 strategy boundary, every round-resolution branch (fold, qualify/no-
qualify, win/lose/tie, ante bonus, pair plus), config parsing, result-merging
arithmetic, reproducibility, and numpy/Python engine equivalence.

```bash
pytest                # 45 tests; numpy-engine tests skip cleanly if numpy absent
```

## Analysis & reporting

- **Paytable sweep** (`scripts/sweep.py`) — runs a range of Ante Bonus and Pair
  Plus paytables and tabulates house edge / RTP with pandas, writing CSVs to
  `reports/`. The Pair Plus edge is also computed *exactly* from the 22,100-hand
  enumeration (e.g. the standard table gives **7.276%**, the legacy 1-4-6 table
  **2.317%** — both matching published figures), cross-checking the simulation.
- **Interactive reports** (`scripts/report.py`) — generates a self-contained
  `reports/dashboard.html` (Plotly, no network needed) plus one file per chart:
  hand-frequency accuracy (simulated vs exact), house-edge convergence with a
  95% CI band, and the two paytable sweeps.

```bash
python scripts/sweep.py 2000000
python scripts/report.py 2000000      # open reports/dashboard.html
```

---

## Performance: two engines + parallelism

There are two interchangeable engines behind the same API and the same
`SimulationResult`:

| Engine | How | When to use |
|---|---|---|
| `"python"` (default) | Per-round OOP objects; readable reference implementation. | Correctness, debugging, small runs, zero dependencies. |
| `"numpy"` | Vectorized: deals & evaluates whole *blocks* as arrays. | Large runs — ~50× faster serial. Requires numpy. |

```python
sim.run(rounds=5_000_000, seed=42, engine="numpy")          # ~50x faster, serial
sim.run_parallel(rounds=50_000_000, seed=42, engine="numpy")  # both levers together
```

The numpy engine is **provably equivalent** to the reference engine: the
validator checks it reproduces the exact category counts, the exact hand
*ordering*, and the exact Q-6-4 decision on all 22,100 hands (0 mismatches). Only
the RNG stream differs, so Monte Carlo estimates match within CI, not
round-for-round.

Measured throughput (16 logical cores; edge shown to confirm correctness):

| Backend | Rounds | Wall time | Rounds/s | Speedup |
|---|---|---|---|---|
| python, serial | 1M | ~89 s | ~11k | 1.0× |
| python, parallel (16) | 1M | ~11 s | ~89k | 7.9× |
| numpy, serial | 1M | ~1.6 s | ~629k | 56× |
| numpy, parallel (8) | 50M | ~16 s | ~3.1M | ~250× |

**Note the interaction:** for the numpy engine, multiprocessing only pays off
past a few million rounds. Below that, each worker's process spawn + numpy import
+ IPC costs more than the (already tiny) compute, so `numpy + parallel` can be
*slower* than `numpy` serial. Use numpy-serial for ≲2M rounds, numpy-parallel for
tens of millions.

### Parallelism (`run_parallel`)

`MonteCarloSimulator.run_parallel()` fans the rounds across worker processes and
merges the partial results. Processes (not threads) are the win because CPython
is single-threaded per process for this object-churny work.

```python
from three_card_poker import MonteCarloSimulator, load_config

sim = MonteCarloSimulator(load_config("config/default.json"))
result = sim.run_parallel(rounds=20_000_000, seed=42, workers=8)
print(result.summary())   # includes throughput + worker count
```

How it works:

- **Chunking** — `rounds` are split into `chunks` batches (default: one per
  worker); each batch runs `_simulate_chunk` in a separate process.
- **Correct merging** — every stored quantity is an *additive sufficient
  statistic* (sums, sums-of-squares, counts), so `SimulationResult.__add__`
  reconstructs the exact same EV, variance and 95% CI as a single-process run.
  No accuracy is lost by parallelizing.
- **Reproducibility** — child seeds are derived deterministically from the base
  seed, so `(seed, chunks)` fully determines the output. Note a parallel run
  does *not* match the serial stream for the same seed: the RNG is partitioned
  across workers, which is a different (equally valid) sample.

Pure-Python engine scaling is sublinear (SMT, process-spawn/pickle overhead,
allocator pressure) and improves on larger runs as startup amortizes; e.g. at 1M
rounds: 4 procs ≈ 2.5×, 16 procs ≈ 7.9×. The vectorized numpy engine (above) is
the bigger lever.

> **Windows note:** parallel runs use the `spawn` start method, so any script
> that calls `run_parallel` must guard its entry point with
> `if __name__ == "__main__":` (both `run.py` and the scripts already do).

## Adapting to another game

The design isolates each rule of the game so a *related* game reuses the engine,
statistics, parallelism and reporting unchanged. To model a different
poker-style table game you touch only the domain pieces:

| To change… | Edit / subclass | Everything else is reused |
|---|---|---|
| **Payouts / bonuses** | the JSON config (`paytable`) | no code change at all |
| **Player decisions** | subclass `Strategy` (implement `should_play`) and register it | `Game`, simulator, CLI |
| **Hand ranking** | `Hand._evaluate` (and the numpy `_evaluate` for the fast path) | ordering, comparisons, stats |
| **Round flow / bets** | `Game.play_round` returning a `RoundResult` | aggregation, EV/edge/CI, reports |
| **Number of cards / deck** | `Deck` / the deal counts in `Game` | RNG seeding, blocks |

What you **never** rewrite: `SimulationResult` (EV, house edge, RTP, variance,
CI, category counts), the serial/parallel drivers, the numpy block loop, the
sweep, and the Plotly reports — because they all operate on the generic
`RoundResult` / additive-statistic interface. That's exactly the "related games
on the same simulation framework" path: a new game is a new `Hand` evaluator, a
`Strategy`, a `Game.play_round`, and a config — typically a day's work, not a
rewrite.

`Strategy` is already an abstract base class with a registry, so alternative
decision rules (e.g. the `ThresholdStrategy` "play any Queen" heuristic) plug in
without touching the engine — the pattern the follow-on games would follow.

## Project layout

```
3-card-poker/
├── three_card_poker/     # the package (one class-cluster per module)
│   ├── card.py  deck.py  hand.py  strategy.py
│   ├── paytable.py  config.py  game.py  simulator.py
│   └── vectorized.py     # optional numpy engine
├── config/default.json   # config-driven paytable
├── tests/                # pytest suite (hand/strategy/game/config/engines)
├── scripts/
│   ├── validate.py       # correctness + convergence validation
│   ├── benchmark.py      # serial vs. parallel, python vs. numpy throughput
│   ├── sweep.py          # paytable sweep -> pandas tables + CSV
│   └── report.py         # interactive Plotly dashboard
├── reports/              # generated CSVs + HTML (created on demand)
├── environment.yml       # conda env (python + pyyaml + pytest + numpy + pandas + plotly)
├── pyproject.toml        # packaging + pytest config + optional-dependency extras
├── run.py                # CLI (--engine, --parallel, --workers, --chunks, --pair-plus)
└── README.md
```
