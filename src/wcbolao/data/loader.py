"""
Runtime overlay loader for acquired per-match data.

Acquired match markets / fixtures and team ratings are written to
version-controlled JSON under ``data/matches/<match_id>.json`` and
``data/teams_overlay.json``.  This module reads those files and overlays them
onto the in-memory :data:`wcbolao.data.matches.MATCHES` and
:data:`wcbolao.data.matches.TEAM` dicts, so the existing engine / fusion /
optimizer stack sees the new match WITHOUT editing ``matches.py``.

The JSON shape mirrors a MATCHES entry but uses JSON-friendly types:
    {
      "teams": ["Portugal", "DR Congo"],
      "group": "X",
      "x12":  [[1.5, 4.0, 6.0], ...],          # lists -> tuples
      "ou25": [[1.9, 1.9], ...],               # lists -> tuples
      "cs":   {"1-0": 7.5, "2-1": 9.0, ...}    # "h-a" str keys -> (h, a) tuples
    }
"""

from __future__ import annotations

import json
import os
from typing import Any

from wcbolao.data import matches as _matches


def _match_key(home: str, away: str) -> str:
    return f"{home} vs {away}"


def _parse_cs_key(k: Any) -> Any:
    """Convert a correct-score key.

    Accepts a JSON string "h-a" (e.g. "2-1") and returns ``(h, a)`` as ints.
    A key that is already a 2-tuple/list is normalised to a tuple of ints.
    """
    if isinstance(k, str):
        h_s, a_s = k.split("-")
        return (int(h_s), int(a_s))
    if isinstance(k, (tuple, list)) and len(k) == 2:
        return (int(k[0]), int(k[1]))
    return k


def _normalise_entry(entry: dict) -> dict:
    """Return a copy of ``entry`` with lists->tuples and cs keys parsed."""
    out = dict(entry)

    if "teams" in out and out["teams"] is not None:
        out["teams"] = tuple(out["teams"])

    if "x12" in out and out["x12"] is not None:
        out["x12"] = [tuple(row) for row in out["x12"]]

    if "ou25" in out and out["ou25"] is not None:
        out["ou25"] = [tuple(row) for row in out["ou25"]]

    if "cs" in out and out["cs"] is not None:
        out["cs"] = {_parse_cs_key(k): v for k, v in out["cs"].items()}

    return out


def register_match_overlay(match_id: str, entry: dict) -> str:
    """Register a single match overlay into ``MATCHES``.

    ``match_id`` is the canonical id (e.g. ``'2026-06-17-POR-DRC'``) and is
    stored on the entry under ``match_id`` for traceability.  The MATCHES key
    is derived from the teams as ``f"{home} vs {away}"``.  Returns that key.
    """
    norm = _normalise_entry(entry)
    home, away = norm["teams"]
    key = _match_key(home, away)
    norm.setdefault("match_id", match_id)
    _matches.MATCHES[key] = norm
    return key


def register_team_overlay(teams: dict) -> None:
    """Merge ``teams`` (name -> {elo,fifa,stale,gf,ga,gp}) into ``TEAM``."""
    _matches.TEAM.update(teams)


def load_persisted(
    overlays_dir: str = "data/matches",
    teams_path: str = "data/teams_overlay.json",
) -> int:
    """Load every ``data/matches/*.json`` and the team overlay file.

    Idempotent: re-running simply re-registers the same overlays.  Returns the
    number of match overlays registered (team overlay file, if present, is not
    counted in the total of *matches* but is applied).
    """
    count = 0

    if os.path.isdir(overlays_dir):
        for name in sorted(os.listdir(overlays_dir)):
            if not name.endswith(".json"):
                continue
            path = os.path.join(overlays_dir, name)
            with open(path, "r", encoding="utf-8") as fh:
                entry = json.load(fh)
            match_id = entry.get("match_id") or name[: -len(".json")]
            register_match_overlay(match_id, entry)
            count += 1

    if teams_path and os.path.isfile(teams_path):
        with open(teams_path, "r", encoding="utf-8") as fh:
            teams = json.load(fh)
        if teams:
            register_team_overlay(teams)

    return count


def _cs_key_to_str(k: Any) -> str:
    if isinstance(k, (tuple, list)) and len(k) == 2:
        return f"{int(k[0])}-{int(k[1])}"
    return str(k)


def _jsonify_entry(entry: dict) -> dict:
    """Inverse of :func:`_normalise_entry`: tuples->lists, cs keys->'h-a'."""
    out = dict(entry)

    if "teams" in out and out["teams"] is not None:
        out["teams"] = list(out["teams"])

    if "x12" in out and out["x12"] is not None:
        out["x12"] = [list(row) for row in out["x12"]]

    if "ou25" in out and out["ou25"] is not None:
        out["ou25"] = [list(row) for row in out["ou25"]]

    if "cs" in out and out["cs"] is not None:
        out["cs"] = {_cs_key_to_str(k): v for k, v in out["cs"].items()}

    return out


def save_match_overlay(match_id: str, entry: dict, dir: str = "data/matches") -> str:
    """Persist a match overlay to ``data/matches/<match_id>.json``.

    Accepts either a JSON-shaped entry or an already-normalised (tuple-keyed)
    entry; output is always JSON-friendly.  Returns the written path.
    """
    os.makedirs(dir, exist_ok=True)
    payload = _jsonify_entry(entry)
    payload.setdefault("match_id", match_id)
    path = os.path.join(dir, f"{match_id}.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, ensure_ascii=False)
        fh.write("\n")
    return path


def save_team_overlay(teams: dict, path: str = "data/teams_overlay.json") -> str:
    """Merge ``teams`` into the on-disk team overlay file.

    Reads any existing overlay, updates it with ``teams`` and writes it back so
    repeated acquisitions accumulate rather than clobber.  Returns the path.
    """
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)

    merged: dict = {}
    if os.path.isfile(path):
        with open(path, "r", encoding="utf-8") as fh:
            existing = json.load(fh)
        if existing:
            merged.update(existing)
    merged.update(teams)

    with open(path, "w", encoding="utf-8") as fh:
        json.dump(merged, fh, indent=2, ensure_ascii=False)
        fh.write("\n")
    return path
