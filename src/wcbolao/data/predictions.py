"""Loader for the pool's historical predictions (real bolao data)."""
from __future__ import annotations
import csv
from pathlib import Path

DEFAULT_PATH = "data/predictions/match_predictions_all_players.csv"


def load_predictions(path: str = DEFAULT_PATH) -> list[dict[str, str]]:
    with Path(path).open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def settled_match_numbers(rows: list[dict[str, str]]) -> list[str]:
    """match_no values that already have an actual score (settled -> excluded from future slate)."""
    return sorted({r["match_no"] for r in rows if r.get("actual_score")}, key=int)
