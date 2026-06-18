"""Tests for the team-context COVERAGE GATE (RFC section 8).

All fixtures are tiny inline synthetic JSONL rows written to a tmp dir — NO
NETWORK. We verify the decisive RFC section-8 rule:

  * a COMPLETE synthetic team (player_profiles for starters, a coach, a schema,
    key-node availability, a probable lineup, >=2 play patterns, recent-form
    lineup context, known opponent style) -> NOT data_poor, all gates True;
  * a team MISSING play patterns -> data_poor True, with the missing-play-pattern
    reason listed in the row notes;
  * the same when a probable/confirmed lineup is missing, and when key-node
    availability is missing;
  * the public entry point returns one validated row per team (home + away);
  * every derived row cites upstream row ids.
"""
from __future__ import annotations

import json

from wcbolao.team_context.contracts import TeamContextCoverage
from wcbolao.team_context.coverage import (
    coverage_for_team,
    team_context_coverage,
)
from wcbolao.team_context.store import load_dataset

MATCH_ID = "2026-06-16-ARG-ALG"
SRC = ["src-1"]


# --------------------------------------------------------------------------- #
# synthetic fixture builders (minimal-but-valid per contracts)                #
# --------------------------------------------------------------------------- #
def _team_identity(team_id, name, code, conf="CONMEBOL"):
    return {
        "team_id": team_id,
        "team_name": name,
        "fifa_code": code,
        "confederation": conf,
        "source_ids": SRC,
        "row_status": "confirmed",
        "confidence": 0.9,
    }


def _player(player_id, team_id):
    return {
        "player_id": player_id,
        "player_name": player_id.title(),
        "team_id": team_id,
        "club": "Some FC",
        "natural_positions": ["CM"],
        "footedness": "right",
        "age": 27,
        "role_tags": ["ball_progressor"],
        "source_ids": SRC,
        "row_status": "confirmed",
        "confidence": 0.9,
    }


def _coach(team_id, name="Coach"):
    return {
        "team_id": team_id,
        "coach_name": name,
        "tenure_start": "2022-01-01",
        "preferred_formations": ["4-3-3"],
        "pressing_preference": "mid",
        "build_up_preference": "short",
        "defensive_block_preference": "mid",
        "rotation_tendency": "low",
        "source_ids": SRC,
        "row_status": "confirmed",
        "confidence": 0.8,
    }


def _schema(team_id, schema_id):
    return {
        "team_id": team_id,
        "schema_id": schema_id,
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


def _play_pattern(team_id, play_id, core):
    return {
        "team_id": team_id,
        "play_id": play_id,
        "play_name": "central creator between lines",
        "phase": "chance_creation",
        "description": "creator receives between the lines",
        "core_player_ids": list(core),
        "supporting_player_ids": [],
        "required_roles": ["primary_creator"],
        "fragility": "high",
        "failure_mode": "creator pressed out",
        "source_ids": SRC,
        "row_status": "confirmed",
        "confidence": 0.7,
    }


def _availability(match_id, player_id, team_id, status="available"):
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


def _lineup_player(player_id, is_key=True):
    return {
        "player_id": player_id,
        "shirt_name": player_id.title(),
        "natural_position": "CM",
        "deployed_position": "CM",
        "deployed_role": "8",
        "side_zone": "central",
        "is_key_node": is_key,
        "role_fit": "natural",
    }


def _lineup(match_id, team_id, players, lineup_type="probable"):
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


def _match_lineup_context(team_id, opponent_team_id, hist_id):
    return {
        "historical_match_id": hist_id,
        "team_id": team_id,
        "opponent_team_id": opponent_team_id,
        "date": "2026-03-20",
        "competition": "friendly",
        "actual_result": "W 2-1",
        "xg_for": 1.8,
        "xg_against": 0.9,
        "formation": "4-3-3",
        "starter_player_ids": ["p1", "p2"],
        "sub_player_ids": [],
        "key_node_status": {"p1": "started"},
        "source_ids": SRC,
        "row_status": "confirmed",
        "confidence": 0.7,
    }


def _opponent_style(team_id, opponent_team_id, match_id):
    return {
        "team_id": team_id,
        "opponent_team_id": opponent_team_id,
        "match_id": match_id,
        "opponent_style_tags": ["low_block"],
        "opponent_strength_band": "mid",
        "opponent_roster_strength": "full",
        "style_similarity_to_next_opponent": 0.6,
        "source_ids": SRC,
        "row_status": "confirmed",
        "confidence": 0.6,
    }


def _write(dir_path, rowtype, rows):
    p = dir_path / f"{rowtype}.jsonl"
    with p.open("a", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r))
            f.write("\n")


def _build_complete_team(
    dir_path, team_id="arg", code="ARG", opponent_id="alg", match_id=MATCH_ID
):
    """Write a COMPLETE, gates-satisfying team. Returns its player ids."""
    p1, p2 = f"{team_id}_p1", f"{team_id}_p2"
    _write(dir_path, "team_identity", [_team_identity(team_id, team_id.title(), code)])
    _write(dir_path, "player_profile", [_player(p1, team_id), _player(p2, team_id)])
    _write(dir_path, "coach_profile", [_coach(team_id)])
    _write(dir_path, "team_schema", [_schema(team_id, f"{team_id}-433")])
    _write(dir_path, "play_pattern", [
        _play_pattern(team_id, f"{team_id}-pp1", core=(p1,)),
        _play_pattern(team_id, f"{team_id}-pp2", core=(p2,)),
    ])
    _write(dir_path, "availability_snapshot", [
        _availability(match_id, p1, team_id),
        _availability(match_id, p2, team_id),
    ])
    _write(dir_path, "lineup_snapshot", [_lineup(match_id, team_id, (p1, p2))])
    _write(dir_path, "match_lineup_context", [
        _match_lineup_context(team_id, opponent_id, f"{team_id}-h1"),
    ])
    _write(dir_path, "opponent_style_context", [
        _opponent_style(team_id, opponent_id, f"{team_id}-h1"),
    ])
    return [p1, p2]


# --------------------------------------------------------------------------- #
# tests                                                                        #
# --------------------------------------------------------------------------- #
def test_complete_team_is_not_data_poor(tmp_path):
    _build_complete_team(tmp_path, team_id="arg", code="ARG", opponent_id="alg")
    ds = load_dataset(tmp_path)
    assert ds.load_errors == [], ds.load_errors

    cov = coverage_for_team(ds, MATCH_ID, "arg")
    assert isinstance(cov, TeamContextCoverage)

    # every section-8 gate satisfied
    assert cov.has_player_profiles_for_starters is True
    assert cov.has_coach_profile is True
    assert cov.has_current_schema is True
    assert cov.has_key_node_availability is True
    assert cov.has_probable_or_confirmed_lineup is True
    assert cov.has_two_play_patterns is True
    assert cov.recent_form_has_lineup_context is True
    assert cov.opponent_style_relevance_known is True

    # NOT data-poor
    assert cov.data_poor is False
    assert "DATA-POOR" not in cov.notes

    # derived row cites upstream rows it consulted
    assert cov.upstream_row_ids, "coverage row must cite upstream row ids"


def test_team_missing_play_patterns_is_data_poor(tmp_path):
    """A team with <2 play patterns -> data_poor True, reason listed in notes."""
    p1, p2 = "arg_p1", "arg_p2"
    # build a team that satisfies everything EXCEPT play patterns (only one).
    _write(tmp_path, "team_identity", [_team_identity("arg", "Arg", "ARG")])
    _write(tmp_path, "player_profile", [_player(p1, "arg"), _player(p2, "arg")])
    _write(tmp_path, "coach_profile", [_coach("arg")])
    _write(tmp_path, "team_schema", [_schema("arg", "arg-433")])
    _write(tmp_path, "play_pattern", [_play_pattern("arg", "arg-pp1", core=(p1,))])
    _write(tmp_path, "availability_snapshot", [
        _availability(MATCH_ID, p1, "arg"),
        _availability(MATCH_ID, p2, "arg"),
    ])
    _write(tmp_path, "lineup_snapshot", [_lineup(MATCH_ID, "arg", (p1, p2))])
    _write(tmp_path, "match_lineup_context", [
        _match_lineup_context("arg", "alg", "arg-h1"),
    ])
    _write(tmp_path, "opponent_style_context", [
        _opponent_style("arg", "alg", "arg-h1"),
    ])

    ds = load_dataset(tmp_path)
    assert ds.load_errors == [], ds.load_errors

    cov = coverage_for_team(ds, MATCH_ID, "arg")

    # the play-pattern gate fails ...
    assert cov.has_two_play_patterns is False
    # ... which forces data_poor ...
    assert cov.data_poor is True
    # ... and the reason is listed (RFC: data-poor reasons surfaced to scouts).
    assert "DATA-POOR" in cov.notes
    assert "play patterns" in cov.notes

    # the lineup + availability gates were otherwise fine, proving it is the
    # missing play patterns driving data_poor here.
    assert cov.has_probable_or_confirmed_lineup is True
    assert cov.has_key_node_availability is True


def test_missing_probable_lineup_is_data_poor(tmp_path):
    """No probable/confirmed lineup -> data_poor True with the lineup reason."""
    _build_complete_team(tmp_path, team_id="arg", code="ARG", opponent_id="alg")
    # overwrite the lineup file with a HISTORICAL lineup only (not forward)
    p = tmp_path / "lineup_snapshot.jsonl"
    p.write_text(
        json.dumps(_lineup(MATCH_ID, "arg", ("arg_p1", "arg_p2"),
                           lineup_type="historical")) + "\n",
        encoding="utf-8",
    )
    ds = load_dataset(tmp_path)
    cov = coverage_for_team(ds, MATCH_ID, "arg")

    assert cov.has_probable_or_confirmed_lineup is False
    assert cov.data_poor is True
    assert "DATA-POOR" in cov.notes
    assert "lineup" in cov.notes


def test_missing_key_node_availability_is_data_poor(tmp_path):
    """No availability for a key node -> data_poor True with the availability reason."""
    _build_complete_team(tmp_path, team_id="arg", code="ARG", opponent_id="alg")
    # overwrite availability so a key node (arg_p2) has NO availability row
    p = tmp_path / "availability_snapshot.jsonl"
    p.write_text(
        json.dumps(_availability(MATCH_ID, "arg_p1", "arg")) + "\n",
        encoding="utf-8",
    )
    ds = load_dataset(tmp_path)
    cov = coverage_for_team(ds, MATCH_ID, "arg")

    assert cov.has_key_node_availability is False
    assert cov.data_poor is True
    assert "DATA-POOR" in cov.notes
    assert "availability for key nodes" in cov.notes


def test_team_context_coverage_returns_one_row_per_team(tmp_path):
    """The public entry point returns one validated row per team (home + away)."""
    _build_complete_team(tmp_path, team_id="arg", code="ARG", opponent_id="alg")
    # away team 'alg' is sparse (only an identity) -> should be data_poor
    _write(tmp_path, "team_identity", [
        _team_identity("alg", "Algeria", "ALG", conf="CAF"),
    ])

    ds = load_dataset(tmp_path)
    rows = team_context_coverage(ds, MATCH_ID, "arg", "alg")

    assert len(rows) == 2
    assert all(isinstance(r, TeamContextCoverage) for r in rows)
    home, away = rows
    assert home.team_id == "arg" and away.team_id == "alg"

    # complete home team is fine, sparse away team is data-poor
    assert home.data_poor is False
    assert away.data_poor is True
    assert away.has_probable_or_confirmed_lineup is False
    assert away.has_two_play_patterns is False
