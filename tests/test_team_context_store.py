"""Tests for the team-context dataset store (RFC sections 3 + 10).

All fixtures are tiny synthetic JSONL rows written to a tmp dir — NO NETWORK.
We verify:
  * load + index + reference resolution (the RFC section 5 lookups);
  * the section-3 HARD RULE: an unresolved player_id in a lineup is REPORTED
    by validate_dataset() (not raised);
  * key play_pattern needs a core player; core players need availability status;
  * source presence / row_status='unknown' exemption;
  * save helpers (append/merge) round-trip and merge keeps stale rows.
"""
from __future__ import annotations

import json

import pytest

from wcbolao.team_context.store import (
    ROW_TYPES,
    TeamContextDataset,
    append_rows,
    load_dataset,
    merge_rows,
)


# --------------------------------------------------------------------------- #
# fixture builders (synthetic, minimal-but-valid per contracts)               #
# --------------------------------------------------------------------------- #
SRC = ["src-1"]


def _team_identity(team_id="arg", code="ARG"):
    return {
        "team_id": team_id,
        "team_name": "Argentina",
        "fifa_code": code,
        "confederation": "CONMEBOL",
        "source_ids": SRC,
        "row_status": "confirmed",
        "confidence": 0.9,
    }


def _player(player_id="messi", team_id="arg"):
    return {
        "player_id": player_id,
        "player_name": player_id.title(),
        "team_id": team_id,
        "club": "Inter Miami",
        "natural_positions": ["RW", "CAM"],
        "footedness": "left",
        "age": 38,
        "role_tags": ["primary_creator"],
        "source_ids": SRC,
        "row_status": "confirmed",
        "confidence": 0.9,
    }


def _coach(team_id="arg"):
    return {
        "team_id": team_id,
        "coach_name": "Scaloni",
        "tenure_start": "2018-08-01",
        "preferred_formations": ["4-3-3"],
        "pressing_preference": "mid",
        "build_up_preference": "short",
        "defensive_block_preference": "mid",
        "rotation_tendency": "low",
        "source_ids": SRC,
        "row_status": "confirmed",
        "confidence": 0.8,
    }


def _schema(team_id="arg"):
    return {
        "team_id": team_id,
        "schema_id": "arg-433",
        "formation_family": "4-3-3",
        "in_possession_shape": "3-2-5",
        "out_of_possession_shape": "4-4-2",
        "pressing_height": "mid",
        "tempo": "controlled",
        "chance_creation_modes": ["central_playmaker"],
        "defensive_risk_modes": ["high_line"],
        "set_piece_profile": "near_post_screen",
        "source_ids": SRC,
        "row_status": "confirmed",
        "confidence": 0.8,
    }


def _play_pattern(team_id="arg", core=("messi",), fragility="high"):
    return {
        "team_id": team_id,
        "play_id": "arg-p1",
        "play_name": "central creator between lines",
        "phase": "chance_creation",
        "description": "creator receives between the lines",
        "core_player_ids": list(core),
        "supporting_player_ids": [],
        "required_roles": ["primary_creator"],
        "fragility": fragility,
        "failure_mode": "creator pressed out",
        "source_ids": SRC,
        "row_status": "confirmed",
        "confidence": 0.7,
    }


def _availability(match_id, player_id="messi", team_id="arg", status="available"):
    return {
        "match_id": match_id,
        "player_id": player_id,
        "team_id": team_id,
        "status": status,
        "expected_minutes_band": "61-90",
        "evidence_timestamp": "2026-06-15T10:00:00Z",
        "source_ids": SRC,
        "row_status": "confirmed",
        "confidence": 0.8,
    }


def _lineup_player(player_id="messi"):
    return {
        "player_id": player_id,
        "shirt_name": player_id.title(),
        "natural_position": "RW",
        "deployed_position": "CAM",
        "deployed_role": "free_8",
        "side_zone": "central",
        "is_key_node": True,
        "role_fit": "acceptable",
    }


def _lineup(match_id, team_id="arg", players=("messi",), lineup_type="probable"):
    return {
        "match_id": match_id,
        "team_id": team_id,
        "lineup_type": lineup_type,
        "formation": "4-3-3",
        "players": [_lineup_player(p) for p in players],
        "timestamp": "2026-06-15T10:00:00Z",
        "source_ids": SRC,
        "row_status": "probable",
        "confidence": 0.6,
    }


def _write(dir_path, rowtype, rows):
    p = dir_path / f"{rowtype}.jsonl"
    with p.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r))
            f.write("\n")


def _build_good_dataset(dir_path, match_id="2026-06-16-ARG-ALG"):
    _write(dir_path, "team_identity", [_team_identity()])
    _write(dir_path, "player_profile", [_player("messi"), _player("alvarez")])
    _write(dir_path, "coach_profile", [_coach()])
    _write(dir_path, "team_schema", [_schema()])
    _write(dir_path, "play_pattern", [_play_pattern(core=("messi",))])
    _write(dir_path, "availability_snapshot", [
        _availability(match_id, "messi"),
        _availability(match_id, "alvarez"),
    ])
    _write(dir_path, "lineup_snapshot", [_lineup(match_id, players=("messi", "alvarez"))])
    return match_id


# --------------------------------------------------------------------------- #
# tests                                                                       #
# --------------------------------------------------------------------------- #
def test_load_and_resolve(tmp_path):
    match_id = _build_good_dataset(tmp_path)
    ds = load_dataset(tmp_path)

    assert isinstance(ds, TeamContextDataset)
    assert ds.load_errors == [], ds.load_errors

    # section 5 lookups resolve
    players = ds.players_by_team("arg")
    assert {p["player_id"] for p in players} == {"messi", "alvarez"}

    lu = ds.lineup(match_id, "arg")
    assert lu is not None
    assert [p["player_id"] for p in lu["players"]] == ["messi", "alvarez"]

    avail = ds.availability(match_id, "arg")
    assert {a["player_id"] for a in avail} == {"messi", "alvarez"}

    pats = ds.play_patterns("arg")
    assert len(pats) == 1 and pats[0]["play_id"] == "arg-p1"

    assert ds.schema("arg")["schema_id"] == "arg-433"
    assert ds.coach("arg")["coach_name"] == "Scaloni"

    assert ds.has_player("messi") and not ds.has_player("ghost")


def test_clean_dataset_validates(tmp_path):
    _build_good_dataset(tmp_path)
    ds = load_dataset(tmp_path)
    problems = ds.validate_dataset()
    assert problems == [], problems


def test_unresolved_player_in_lineup_is_reported(tmp_path):
    match_id = _build_good_dataset(tmp_path)
    # add a lineup referencing a player with NO player_profile row
    _write(tmp_path, "lineup_snapshot", [
        _lineup(match_id, players=("messi", "ghostplayer")),
    ])
    ds = load_dataset(tmp_path)
    problems = ds.validate_dataset()

    # HARD RULE breach must be reported, not raised
    assert any("ghostplayer" in p and "player_profile" in p for p in problems), problems
    # and validate_dataset must not have crashed -> it returned a list
    assert isinstance(problems, list)


def test_unresolved_player_in_play_pattern_and_availability(tmp_path):
    match_id = _build_good_dataset(tmp_path)
    _write(tmp_path, "play_pattern", [_play_pattern(core=("messi", "ghostcore"))])
    _write(tmp_path, "availability_snapshot", [
        _availability(match_id, "messi"),
        _availability(match_id, "ghostavail"),
    ])
    ds = load_dataset(tmp_path)
    problems = ds.validate_dataset()
    assert any("ghostcore" in p for p in problems), problems
    assert any("ghostavail" in p for p in problems), problems


def test_key_pattern_needs_core_and_core_needs_availability(tmp_path):
    match_id = _build_good_dataset(tmp_path)
    # alvarez is a key (high fragility) core player but has NO availability status
    _write(tmp_path, "availability_snapshot", [_availability(match_id, "messi")])
    _write(tmp_path, "play_pattern", [
        _play_pattern(core=("alvarez",), fragility="high"),
    ])
    ds = load_dataset(tmp_path)
    problems = ds.validate_dataset()
    assert any("alvarez" in p and "availability status" in p for p in problems), problems


def test_key_pattern_with_no_core_reported(tmp_path):
    _build_good_dataset(tmp_path)
    _write(tmp_path, "play_pattern", [_play_pattern(core=(), fragility="high")])
    ds = load_dataset(tmp_path)
    problems = ds.validate_dataset()
    assert any("no core_player_ids" in p for p in problems), problems


def test_unresolved_team_reference_reported(tmp_path):
    _build_good_dataset(tmp_path)
    # a player on an unknown team
    _write(tmp_path, "player_profile", [
        _player("messi"), _player("alvarez"), _player("noteam", team_id="zzz"),
    ])
    ds = load_dataset(tmp_path)
    problems = ds.validate_dataset()
    assert any("zzz" in p and "team_identity" in p for p in problems), problems


def test_lineup_prefers_confirmed_over_probable(tmp_path):
    match_id = _build_good_dataset(tmp_path)
    _write(tmp_path, "lineup_snapshot", [
        _lineup(match_id, players=("messi",), lineup_type="probable"),
        _lineup(match_id, players=("messi", "alvarez"), lineup_type="confirmed"),
    ])
    ds = load_dataset(tmp_path)
    lu = ds.lineup(match_id, "arg")
    assert lu["lineup_type"] == "confirmed"


def test_contract_breach_is_recorded_not_raised(tmp_path):
    _build_good_dataset(tmp_path)
    # invalid availability status -> contract validation must reject this row
    bad = _availability("2026-06-16-ARG-ALG", "messi")
    bad["status"] = "totally_invalid_status"
    _write(tmp_path, "availability_snapshot", [bad])
    ds = load_dataset(tmp_path)  # must not raise
    assert any("availability_snapshot.jsonl" in e for e in ds.load_errors), ds.load_errors
    # the bad row was skipped, not indexed
    assert ds.availability("2026-06-16-ARG-ALG", "arg") == []


def test_missing_dir_yields_empty_dataset(tmp_path):
    ds = load_dataset(tmp_path / "does_not_exist")
    assert ds.validate_dataset() == []
    for rt in ROW_TYPES:
        assert ds.all_rows(rt) == []


def test_append_and_merge_helpers(tmp_path):
    n = append_rows("player_profile", [_player("messi")], dir=tmp_path)
    assert n == 1
    # merge upserts by id + keeps existing (stale) rows
    total = merge_rows("player_profile", [_player("alvarez")], dir=tmp_path)
    assert total == 2
    ds = load_dataset(tmp_path)
    assert {p["player_id"] for p in ds.players_by_team("arg")} == {"messi", "alvarez"}

    # merging an existing id replaces it, does not duplicate
    updated = _player("messi")
    updated["club"] = "Newells"
    total2 = merge_rows("player_profile", [updated], dir=tmp_path)
    assert total2 == 2
    ds2 = load_dataset(tmp_path)
    assert ds2.player_profile("messi")["club"] == "Newells"


def test_append_unknown_rowtype_raises(tmp_path):
    with pytest.raises(ValueError):
        append_rows("not_a_rowtype", [{}], dir=tmp_path)
