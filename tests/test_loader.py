"""Tests for the runtime overlay loader (no network)."""

import json

from wcbolao.data import matches as _matches
from wcbolao.data.loader import (
    load_persisted,
    register_match_overlay,
    register_team_overlay,
    save_match_overlay,
    save_team_overlay,
)
from wcbolao.market.engine import consensus_targets


def _sample_entry():
    return {
        "teams": ["Portugal", "DR Congo"],
        "group": "X",
        "x12": [[1.50, 4.00, 6.50], [1.55, 3.90, 6.00]],
        "ou25": [[1.90, 1.90], [1.85, 1.95]],
        "cs": {"1-0": 7.5, "2-1": 9.0, "0-0": 11.0},
    }


def test_register_match_overlay_tuples_and_cs_keys():
    key = register_match_overlay("2026-06-17-POR-DRC", _sample_entry())
    assert key == "Portugal vs DR Congo"
    assert key in _matches.MATCHES

    entry = _matches.MATCHES[key]
    # teams -> tuple
    assert entry["teams"] == ("Portugal", "DR Congo")
    assert isinstance(entry["teams"], tuple)
    # x12 / ou25 rows -> tuples
    assert all(isinstance(r, tuple) for r in entry["x12"])
    assert all(isinstance(r, tuple) for r in entry["ou25"])
    # cs string keys -> (int, int) tuple keys
    assert (1, 0) in entry["cs"]
    assert (2, 1) in entry["cs"]
    assert all(
        isinstance(k, tuple) and len(k) == 2 and all(isinstance(i, int) for i in k)
        for k in entry["cs"]
    )
    # match_id stamped
    assert entry["match_id"] == "2026-06-17-POR-DRC"


def test_engine_runs_on_registered_match():
    key = register_match_overlay("2026-06-17-POR-DRC", _sample_entry())
    entry = _matches.MATCHES[key]
    H, D, A, over = consensus_targets(entry["x12"], entry["ou25"])
    assert 0.0 < H < 1.0
    assert 0.0 < D < 1.0
    assert 0.0 < A < 1.0
    assert abs((H + D + A) - 1.0) < 1e-6
    assert 0.0 < over < 1.0


def test_register_team_overlay():
    register_team_overlay(
        {"Portugal": dict(elo=1990, fifa=6, stale=False, gf=20, ga=6, gp=10)}
    )
    assert _matches.TEAM["Portugal"]["elo"] == 1990


def test_save_and_load_persisted_roundtrip(tmp_path):
    overlays_dir = tmp_path / "matches"
    teams_path = tmp_path / "teams_overlay.json"

    path = save_match_overlay(
        "2026-06-17-POR-DRC", _sample_entry(), dir=str(overlays_dir)
    )
    # written file is JSON-friendly (string cs keys, list rows)
    with open(path, "r", encoding="utf-8") as fh:
        raw = json.load(fh)
    assert raw["teams"] == ["Portugal", "DR Congo"]
    assert raw["cs"]["1-0"] == 7.5
    assert isinstance(raw["x12"][0], list)

    save_team_overlay(
        {"Portugal": dict(elo=1990, fifa=6, stale=False, gf=20, ga=6, gp=10)},
        path=str(teams_path),
    )

    # drop any prior in-memory registration to prove load_persisted does it
    _matches.MATCHES.pop("Portugal vs DR Congo", None)

    count = load_persisted(
        overlays_dir=str(overlays_dir), teams_path=str(teams_path)
    )
    assert count == 1

    entry = _matches.MATCHES["Portugal vs DR Congo"]
    assert entry["teams"] == ("Portugal", "DR Congo")
    assert (1, 0) in entry["cs"]
    assert _matches.TEAM["Portugal"]["elo"] == 1990

    # idempotent
    count2 = load_persisted(
        overlays_dir=str(overlays_dir), teams_path=str(teams_path)
    )
    assert count2 == 1


def test_save_team_overlay_merges(tmp_path):
    teams_path = tmp_path / "teams_overlay.json"
    save_team_overlay({"A": {"elo": 1500}}, path=str(teams_path))
    save_team_overlay({"B": {"elo": 1600}}, path=str(teams_path))
    with open(teams_path, "r", encoding="utf-8") as fh:
        merged = json.load(fh)
    assert merged["A"]["elo"] == 1500
    assert merged["B"]["elo"] == 1600
