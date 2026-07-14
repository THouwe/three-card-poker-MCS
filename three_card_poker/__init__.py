"""Three Card Poker Monte Carlo simulator.

A config-driven, object-oriented simulator for the Ante & Play bet
(and optional Pair Plus side bet) in Three Card Poker.
"""

from .card import Card, Rank, Suit
from .deck import Deck
from .hand import Hand, HandCategory
from .paytable import PayTable
from .config import SimConfig, load_config
from .strategy import Strategy, Q64Strategy, AlwaysPlayStrategy
from .game import Game, RoundResult
from .simulator import MonteCarloSimulator, SimulationResult

__all__ = [
    "Card",
    "Rank",
    "Suit",
    "Deck",
    "Hand",
    "HandCategory",
    "PayTable",
    "SimConfig",
    "load_config",
    "Strategy",
    "Q64Strategy",
    "AlwaysPlayStrategy",
    "Game",
    "RoundResult",
    "MonteCarloSimulator",
    "SimulationResult",
]

__version__ = "0.1.0"
