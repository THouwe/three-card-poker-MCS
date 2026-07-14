"""Loading and validation of simulation configuration.

Config is JSON (stdlib only). If PyYAML is installed, ``.yaml``/``.yml`` files
are also accepted, but JSON remains the zero-dependency default.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Union

from .paytable import PayTable

PathLike = Union[str, Path]


@dataclass
class SimConfig:
    """Top-level simulation settings plus the paytable."""

    paytable: PayTable
    rounds: int = 1_000_000
    seed: Optional[int] = None
    ante: float = 1.0
    strategy: str = "q64"
    pair_plus_enabled: bool = False
    pair_plus_bet: float = 1.0

    @classmethod
    def from_dict(cls, data: dict) -> "SimConfig":
        sim = data.get("simulation", {})
        return cls(
            paytable=PayTable.from_dict(data.get("paytable", {})),
            rounds=int(sim.get("rounds", 1_000_000)),
            seed=sim.get("seed"),
            ante=float(sim.get("ante", 1.0)),
            strategy=str(sim.get("strategy", "q64")),
            pair_plus_enabled=bool(sim.get("pair_plus_enabled", False)),
            pair_plus_bet=float(sim.get("pair_plus_bet", 1.0)),
        )


def _read_raw(path: Path) -> dict:
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() in (".yaml", ".yml"):
        try:
            import yaml  # type: ignore
        except ImportError as exc:
            raise ImportError(
                "YAML config requires PyYAML (`pip install pyyaml`), "
                "or use a JSON config instead."
            ) from exc
        return yaml.safe_load(text)
    return json.loads(text)


def load_config(path: PathLike) -> SimConfig:
    """Load a :class:`SimConfig` from a JSON (or optional YAML) file."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    return SimConfig.from_dict(_read_raw(path))
