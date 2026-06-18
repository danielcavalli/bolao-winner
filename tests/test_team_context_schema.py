"""Schema tests for the team-context dataset contracts.

All fixtures are tiny inline synthetic rows; nothing here hits the network.
Covers (per task + RFC section 10):
  * a valid row of EVERY row type validates;
  * an out-of-enum role_fit / status rejects;
  * continuity_score = 1.3 rejects;
  * a non-derived row with empty source_ids and row_status != "unknown" rejects.
"""
from __future__ import annotations

import pytest
from pydantic import ValidationError

from wcbolao.team_context import contracts as c


# --------------------------------------------------------------------------- #
# Valid fixtures: one minimal row per type.                                    #
# --------------------------------------------------------------------------- #
def _team_identity() -> dict:
    return {
        "team_id": "arg",
        "team_name": "Argentina",
        "fifa_code": "ARG",
        "confederation": "CONMEBOL",
        "source_ids": ["src1"],
        "retrieved_at": "2026-06-15T00:00:00Z",
        "freshness": "season-stable",
        "confidence": 0.9,
        "row_status": "confirmed",
    }


def _coach_profile() -> dict:
    return {
        "team_id": "arg",
        "coach_name": "Lionel Scaloni",
        "tenure_start": "2018-08-01",
        "preferred_formations": ["4-3-3", "4-4-2"],
        "pressing_preference": "mid-block",
        "build_up_preference": "short",
        "defensive_block_preference": "compact mid",
        "rotation_tendency": "low",
        "source_ids": ["src1"],
        "confidence": 0.8,
        "row_status": "probable",
    }


def _player_profile() -> dict:
    return {
        "player_id": "lionel-messi",
        "player_name": "Lionel Messi",
        "team_id": "arg",
        "club": "Inter Miami",
        "natural_positions": ["RW", "AM"],
        "secondary_positions": ["CF"],
        "footedness": "left",
        "age": 38,
        "role_tags": ["primary_creator", "set_piece_taker"],
        "source_ids": ["src1"],
        "confidence": 0.95,
        "row_status": "confirmed",
    }


def _availability_snapshot() -> dict:
    return {
        "match_id": "2026-06-16-ARG-ALG",
        "player_id": "lionel-messi",
        "team_id": "arg",
        "status": "available",
        "expected_minutes_band": "61-90",
        "evidence_timestamp": "2026-06-15T10:00:00Z",
        "source_ids": ["src1"],
        "confidence": 0.7,
        "row_status": "probable",
    }


def _lineup_snapshot() -> dict:
    return {
        "match_id": "2026-06-16-ARG-ALG",
        "team_id": "arg",
        "lineup_type": "probable",
        "formation": "4-3-3",
        "players": [
            {
                "player_id": "lionel-messi",
                "shirt_name": "Messi",
                "natural_position": "RW",
                "deployed_position": "RW",
                "deployed_role": "free creator",
                "side_zone": "right",
                "is_key_node": True,
                "role_fit": "natural",
            }
        ],
        "timestamp": "2026-06-15T12:00:00Z",
        "source_ids": ["src1"],
        "confidence": 0.6,
        "row_status": "probable",
    }


def _team_schema() -> dict:
    return {
        "team_id": "arg",
        "schema_id": "arg-433-v1",
        "formation_family": "4-3-3",
        "in_possession_shape": "2-3-5",
        "out_of_possession_shape": "4-4-2",
        "pressing_height": "mid",
        "tempo": "controlled",
        "chance_creation_modes": ["central_playmaker", "halfspace_combinations"],
        "defensive_risk_modes": ["high fullbacks"],
        "set_piece_profile": "near-post screens",
        "source_ids": ["src1"],
        "confidence": 0.8,
        "row_status": "inferred",
    }


def _play_pattern() -> dict:
    return {
        "team_id": "arg",
        "play_id": "arg-right-overload",
        "play_name": "right-side overload to cutback",
        "phase": "chance_creation",
        "description": "overload right halfspace then cut back",
        "core_player_ids": ["lionel-messi"],
        "supporting_player_ids": [],
        "required_roles": ["primary_creator"],
        "fragility": "high",
        "failure_mode": "no creator between lines",
        "source_ids": ["src1"],
        "confidence": 0.7,
        "row_status": "inferred",
    }


def _match_lineup_context() -> dict:
    return {
        "historical_match_id": "2026-03-20-ARG-BRA",
        "team_id": "arg",
        "opponent_team_id": "bra",
        "date": "2026-03-20",
        "competition": "friendly",
        "actual_result": "2-1",
        "xg_for": 1.8,
        "xg_against": 1.1,
        "formation": "4-3-3",
        "starter_player_ids": ["lionel-messi"],
        "sub_player_ids": [],
        "key_node_status": {"lionel-messi": "started"},
        "source_ids": ["src1"],
        "confidence": 0.9,
        "row_status": "confirmed",
    }


def _opponent_style_context() -> dict:
    return {
        "team_id": "arg",
        "opponent_team_id": "bra",
        "match_id": "2026-03-20-ARG-BRA",
        "opponent_style_tags": ["high-press", "wide-attack"],
        "opponent_strength_band": "elite",
        "opponent_roster_strength": "full",
        "style_similarity_to_next_opponent": 0.4,
        "source_ids": ["src1"],
        "confidence": 0.6,
        "row_status": "inferred",
    }


def _roster_continuity() -> dict:
    return {
        "match_id": "2026-06-16-ARG-ALG",
        "team_id": "arg",
        "historical_match_id": "2026-03-20-ARG-BRA",
        "starter_overlap": 0.8,
        "key_node_overlap": 0.9,
        "role_fit_delta": 0.05,
        "formation_similarity": 1.0,
        "play_pattern_preservation": 0.75,
        "continuity_score": 0.82,
        "notes": "messi preserved",
        "upstream_row_ids": ["lineup:2026-06-16-ARG-ALG:arg"],
    }


def _team_context_coverage() -> dict:
    return {
        "match_id": "2026-06-16-ARG-ALG",
        "team_id": "arg",
        "has_player_profiles_for_starters": True,
        "has_coach_profile": True,
        "has_current_schema": True,
        "has_key_node_availability": True,
        "has_probable_or_confirmed_lineup": True,
        "has_two_play_patterns": True,
        "recent_form_has_lineup_context": True,
        "opponent_style_relevance_known": True,
        "data_poor": False,
        "notes": "full coverage",
        "upstream_row_ids": ["coach:arg"],
    }


VALID_CASES = [
    (c.validate_team_identity, _team_identity),
    (c.validate_coach_profile, _coach_profile),
    (c.validate_player_profile, _player_profile),
    (c.validate_availability_snapshot, _availability_snapshot),
    (c.validate_lineup_snapshot, _lineup_snapshot),
    (c.validate_team_schema, _team_schema),
    (c.validate_play_pattern, _play_pattern),
    (c.validate_match_lineup_context, _match_lineup_context),
    (c.validate_opponent_style_context, _opponent_style_context),
    (c.validate_roster_continuity, _roster_continuity),
    (c.validate_team_context_coverage, _team_context_coverage),
]


@pytest.mark.parametrize("validator,factory", VALID_CASES, ids=[f.__name__ for _, f in VALID_CASES])
def test_valid_row_validates(validator, factory):
    model = validator(factory())
    assert model is not None


def test_out_of_enum_role_fit_rejects():
    payload = _lineup_snapshot()
    payload["players"][0]["role_fit"] = "perfect"  # not in {natural,acceptable,makeshift,unknown}
    with pytest.raises(ValidationError):
        c.validate_lineup_snapshot(payload)


def test_out_of_enum_status_rejects():
    payload = _availability_snapshot()
    payload["status"] = "questionable"  # not a valid AvailabilityStatus
    with pytest.raises(ValidationError):
        c.validate_availability_snapshot(payload)


def test_continuity_score_above_one_rejects():
    payload = _roster_continuity()
    payload["continuity_score"] = 1.3
    with pytest.raises(ValidationError):
        c.validate_roster_continuity(payload)


def test_play_pattern_preservation_out_of_range_rejects():
    payload = _roster_continuity()
    payload["play_pattern_preservation"] = 1.5
    with pytest.raises(ValidationError):
        c.validate_roster_continuity(payload)


def test_non_derived_empty_sources_non_unknown_status_rejects():
    payload = _player_profile()
    payload["source_ids"] = []
    payload["row_status"] = "confirmed"  # not unknown -> must cite a source
    with pytest.raises(ValidationError):
        c.validate_player_profile(payload)


def test_non_derived_empty_sources_unknown_status_allowed():
    payload = _player_profile()
    payload["source_ids"] = []
    payload["row_status"] = "unknown"
    payload["confidence"] = 0.0
    model = c.validate_player_profile(payload)
    assert model.row_status == c.RowStatus.unknown


def test_key_node_overlap_above_starter_overlap_allowed():
    # RFC section 10: key_node_overlap <= starter_overlap must NOT be enforced.
    payload = _roster_continuity()
    payload["starter_overlap"] = 0.5
    payload["key_node_overlap"] = 0.9
    model = c.validate_roster_continuity(payload)
    assert model.key_node_overlap == 0.9
