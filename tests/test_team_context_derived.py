"""Tests for deterministic derived team-context features (RFC sections 2 + 6).

NO NETWORK: every fixture is a tiny synthetic row dict assembled in-memory and
loaded through a real ``TeamContextDataset`` (via tmp JSONL files) so the same
contract validation the production path uses also runs here.

Core assertion (from the task): in a dataset where a KEY CREATOR is injured the
``creator_availability_score`` drops below 1 and ``continuity_score`` reflects
the missing node, while EVERY score stays inside the closed interval [0, 1].
"""
from __future__ import annotations

import json

import pytest

from wcbolao.team_context.store import load_dataset
from wcbolao.team_context.derived import (
    build_continuity_rows,
    compute_roster_continuity,
)

SRC = ["src-1"]
UPCOMING = "2026-06-16-ARG-ALG"
HIST = "2025-11-20-ARG-BRA"


# --------------------------------------------------------------------------- #
# synthetic fixture builders (minimal-but-valid per contracts)                #
# --------------------------------------------------------------------------- #
def _team_identity(team_id="arg", code="ARG", name="Argentina"):
    return {
        "team_id": team_id, "team_name": name, "fifa_code": code,
        "confederation": "CONMEBOL", "source_ids": SRC,
        "row_status": "confirmed", "confidence": 0.9,
    }


def _player(player_id, team_id="arg", role_tags=("primary_creator",)):
    return {
        "player_id": player_id, "player_name": player_id.title(), "team_id": team_id,
        "club": "Club", "natural_positions": ["CAM"], "footedness": "right",
        "age": 27, "role_tags": list(role_tags), "source_ids": SRC,
        "row_status": "confirmed", "confidence": 0.9,
    }


def _availability(player_id, status="available", match_id=UPCOMING, team_id="arg"):
    return {
        "match_id": match_id, "player_id": player_id, "team_id": team_id,
        "status": status, "expected_minutes_band": "61-90",
        "evidence_timestamp": "2026-06-15T10:00:00Z", "source_ids": SRC,
        "row_status": "confirmed", "confidence": 0.8,
    }


def _lp(player_id, is_key=False, role_fit="natural"):
    return {
        "player_id": player_id, "shirt_name": player_id.title(),
        "natural_position": "CAM", "deployed_position": "CAM",
        "deployed_role": "creator", "side_zone": "central",
        "is_key_node": is_key, "role_fit": role_fit,
    }


def _lineup(match_id, players, formation="4-3-3", lineup_type="probable", team_id="arg"):
    return {
        "match_id": match_id, "team_id": team_id, "lineup_type": lineup_type,
        "formation": formation, "players": players,
        "timestamp": "2026-06-15T10:00:00Z", "source_ids": SRC,
        "row_status": "probable" if lineup_type == "probable" else "confirmed",
        "confidence": 0.6,
    }


def _play_pattern(play_id, phase, core, fragility="high", team_id="arg"):
    return {
        "team_id": team_id, "play_id": play_id, "play_name": play_id,
        "phase": phase, "description": "d", "core_player_ids": list(core),
        "supporting_player_ids": [], "required_roles": [], "fragility": fragility,
        "failure_mode": "node pressed out", "source_ids": SRC,
        "row_status": "confirmed", "confidence": 0.7,
    }


def _match_lineup_context(historical_match_id=HIST, team_id="arg"):
    return {
        "historical_match_id": historical_match_id, "team_id": team_id,
        "opponent_team_id": "bra", "date": "2025-11-20", "competition": "WCQ",
        "actual_result": "W 1-0", "xg_for": 1.4, "xg_against": 0.8,
        "formation": "4-3-3", "starter_player_ids": ["creator", "striker", "anchor"],
        "sub_player_ids": [], "key_node_status": {"creator": "started"},
        "source_ids": SRC, "row_status": "confirmed", "confidence": 0.8,
    }


def _write(dir_path, rowtype, rows):
    p = dir_path / f"{rowtype}.jsonl"
    with p.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def _build(dir_path, creator_status="available", creator_in_lineup=True):
    """A team whose key creator may be injured/absent.

    Players: creator (key node, primary_creator), striker, anchor.
    Play patterns: chance_creation core=creator (the creation node) and
    transition core=striker. Historical lineup started all three; probable
    lineup keeps striker+anchor and optionally the creator.
    """
    _write(dir_path, "team_identity", [_team_identity()])
    _write(dir_path, "player_profile", [
        _player("creator", role_tags=("primary_creator",)),
        _player("striker", role_tags=("target_forward",)),
        _player("anchor", role_tags=("rest_defense_anchor",)),
    ])
    _write(dir_path, "play_pattern", [
        _play_pattern("p-create", "chance_creation", ["creator"]),
        _play_pattern("p-trans", "transition", ["striker"]),
    ])
    _write(dir_path, "availability_snapshot", [
        _availability("creator", creator_status),
        _availability("striker", "available"),
        _availability("anchor", "available"),
    ])

    probable_players = []
    if creator_in_lineup:
        probable_players.append(_lp("creator", is_key=True))
    probable_players += [_lp("striker", is_key=True), _lp("anchor")]
    _write(dir_path, "lineup_snapshot", [
        _lineup(UPCOMING, probable_players, lineup_type="probable"),
        _lineup(
            HIST,
            [_lp("creator", is_key=True), _lp("striker", is_key=True), _lp("anchor")],
            lineup_type="historical",
        ),
    ])
    _write(dir_path, "match_lineup_context", [_match_lineup_context()])


def _all_scores(feat):
    return [
        feat["starter_overlap"], feat["key_node_overlap"], feat["role_fit_delta"],
        feat["formation_similarity"], feat["play_pattern_preservation"],
        feat["creator_availability_score"], feat["defensive_spine_availability_score"],
        feat["set_piece_threat_preservation"], feat["transition_threat_preservation"],
        feat["continuity_score"],
    ]


# --------------------------------------------------------------------------- #
# tests                                                                       #
# --------------------------------------------------------------------------- #
def test_full_continuity_when_roster_preserved(tmp_path):
    _build(tmp_path, creator_status="available", creator_in_lineup=True)
    ds = load_dataset(tmp_path)
    feat = compute_roster_continuity(ds, UPCOMING, "arg", HIST)

    assert feat["starter_overlap"] == pytest.approx(1.0)
    assert feat["creator_availability_score"] == pytest.approx(1.0)
    assert feat["play_pattern_preservation"] == pytest.approx(1.0)
    assert feat["continuity_score"] == pytest.approx(1.0)
    for s in _all_scores(feat):
        assert 0.0 <= s <= 1.0


def test_injured_creator_drops_creator_score_and_continuity(tmp_path):
    # KEY CREATOR injured AND dropped from the probable lineup.
    _build(tmp_path, creator_status="injured", creator_in_lineup=False)
    ds = load_dataset(tmp_path)
    feat = compute_roster_continuity(ds, UPCOMING, "arg", HIST)

    # the missing creation node must be visible in section-6 + section-2 scores
    assert feat["creator_availability_score"] < 1.0
    assert feat["play_pattern_preservation"] < 1.0
    assert feat["starter_overlap"] < 1.0
    assert feat["key_node_overlap"] < 1.0

    # continuity reflects the missing node vs the fully-preserved baseline
    base_dir = tmp_path / "base"
    base_dir.mkdir()
    _build(base_dir, creator_status="available", creator_in_lineup=True)
    base = compute_roster_continuity(
        load_dataset(base_dir), UPCOMING, "arg", HIST)
    assert feat["continuity_score"] < base["continuity_score"]

    # the creator should be named in the notes (no silent loss)
    assert "creator" in feat["notes"]

    # every score still in [0, 1]
    for s in _all_scores(feat):
        assert 0.0 <= s <= 1.0


def test_doubtful_creator_is_partial_not_zero(tmp_path):
    # creator doubtful but still in the lineup -> partial availability
    _build(tmp_path, creator_status="doubtful", creator_in_lineup=True)
    ds = load_dataset(tmp_path)
    feat = compute_roster_continuity(ds, UPCOMING, "arg", HIST)
    assert 0.0 < feat["creator_availability_score"] < 1.0
    for s in _all_scores(feat):
        assert 0.0 <= s <= 1.0


def test_missing_inputs_degrade_not_crash(tmp_path):
    # no lineups / patterns at all for the team -> scores degrade, no exception
    _write(tmp_path, "team_identity", [_team_identity()])
    ds = load_dataset(tmp_path)
    feat = compute_roster_continuity(ds, UPCOMING, "arg", HIST)
    assert feat["continuity_score"] == pytest.approx(0.0) or feat["continuity_score"] >= 0.0
    assert "no probable/confirmed lineup for upcoming match" in feat["notes"]
    for s in _all_scores(feat):
        assert 0.0 <= s <= 1.0


def test_build_continuity_rows_validate_and_cite_upstream(tmp_path):
    _build(tmp_path, creator_status="injured", creator_in_lineup=False)
    ds = load_dataset(tmp_path)
    rows = build_continuity_rows(ds, UPCOMING)

    assert rows, "expected at least one roster_continuity row"
    for row in rows:
        # validated shape: section-2 fields present, scores in [0,1]
        assert row["match_id"] == UPCOMING
        assert row["team_id"] == "arg"
        assert row["historical_match_id"] == HIST
        assert 0.0 <= row["continuity_score"] <= 1.0
        assert 0.0 <= row["play_pattern_preservation"] <= 1.0
        # derived rows cite UPSTREAM row ids, not external source ids
        assert row["upstream_row_ids"]
        assert any("lineup_snapshot" in u for u in row["upstream_row_ids"])
        assert all(not str(u).startswith("src-") for u in row["upstream_row_ids"])
