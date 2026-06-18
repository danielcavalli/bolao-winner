"""Integration of the team-context dataset into the scout input packet.

RFC_TEAM_CONTEXT_DATASET.md section 5: `source_collect.team_context_section`
produces a {home, away} block, and `build_packet` optionally attaches it while
keeping its existing fields. These tests use a tiny synthetic JSONL dataset
written to a temp dir (NO network, NO live runner) plus the empty-safe path.
"""
from __future__ import annotations

import json
from pathlib import Path

from wcbolao.scout.source_collect import (
    build_packet,
    load_facts,
    team_context_section,
)
from wcbolao.team_context.store import load_dataset

FACTS = Path(__file__).parent.parent / "data" / "evidence" / "scout_facts.jsonl"
MATCH_ID = "2026-06-16-ARG-ALG"


# --------------------------------------------------------------------------- #
# tiny synthetic dataset (Argentina vs Algeria) — minimal valid rows          #
# --------------------------------------------------------------------------- #
def _write_dataset(base: Path) -> None:
    base.mkdir(parents=True, exist_ok=True)

    def dump(rowtype: str, rows: list[dict]) -> None:
        (base / f"{rowtype}.jsonl").write_text(
            "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
        )

    sourced = {
        "source_ids": ["s1"],
        "retrieved_at": "2026-06-15T12:00:00Z",
        "freshness": "fresh",
        "confidence": 0.8,
        "row_status": "probable",
    }

    dump("team_identity", [
        {"team_id": "arg", "team_name": "Argentina", "fifa_code": "ARG",
         "confederation": "CONMEBOL", **sourced},
        {"team_id": "dza", "team_name": "Algeria", "fifa_code": "DZA",
         "confederation": "CAF", **sourced},
    ])
    dump("coach_profile", [
        {"team_id": "arg", "coach_name": "Scaloni", "tenure_start": "2018",
         "preferred_formations": ["4-3-3"], "pressing_preference": "mid",
         "build_up_preference": "short", "defensive_block_preference": "mid",
         "rotation_tendency": "low", **sourced},
    ])
    dump("player_profile", [
        {"player_id": "messi", "player_name": "Lionel Messi", "team_id": "arg",
         "club": "Inter Miami", "natural_positions": ["RW"], "footedness": "left",
         "age": 38, "role_tags": ["primary_creator"], **sourced},
        {"player_id": "mac-allister", "player_name": "Alexis Mac Allister",
         "team_id": "arg", "club": "Liverpool", "natural_positions": ["CM"],
         "footedness": "right", "age": 27, "role_tags": ["ball_progressor"],
         **sourced},
    ])
    dump("team_schema", [
        {"team_id": "arg", "schema_id": "arg-433", "formation_family": "4-3-3",
         "in_possession_shape": "3-2-5", "out_of_possession_shape": "4-4-2",
         "pressing_height": "mid", "tempo": "medium",
         "chance_creation_modes": ["central_playmaker"],
         "defensive_risk_modes": ["high_line"], "set_piece_profile": "strong",
         **sourced},
    ])
    dump("play_pattern", [
        {"team_id": "arg", "play_id": "arg-rw-cutback", "play_name": "RW cutback",
         "phase": "chance_creation", "description": "Messi cutback",
         "core_player_ids": ["messi"], "supporting_player_ids": ["mac-allister"],
         "required_roles": ["primary_creator"], "fragility": "high",
         "failure_mode": "no creator", **sourced},
        {"team_id": "arg", "play_id": "arg-press-trap", "play_name": "press trap",
         "phase": "press", "description": "press trap on fullback",
         "core_player_ids": ["mac-allister"], "fragility": "medium",
         "failure_mode": "press broken", **sourced},
    ])
    dump("availability_snapshot", [
        {"match_id": MATCH_ID, "player_id": "messi", "team_id": "arg",
         "status": "available", "expected_minutes_band": "61-90",
         "evidence_timestamp": "2026-06-15T12:00:00Z", **sourced},
        {"match_id": MATCH_ID, "player_id": "mac-allister", "team_id": "arg",
         "status": "available", "expected_minutes_band": "61-90",
         "evidence_timestamp": "2026-06-15T12:00:00Z", **sourced},
    ])
    dump("lineup_snapshot", [
        {"match_id": MATCH_ID, "team_id": "arg", "lineup_type": "probable",
         "formation": "4-3-3", "timestamp": "2026-06-15T12:00:00Z",
         "players": [
             {"player_id": "messi", "shirt_name": "Messi",
              "natural_position": "RW", "deployed_position": "RW",
              "deployed_role": "free_role", "side_zone": "right",
              "is_key_node": True, "role_fit": "natural"},
             {"player_id": "mac-allister", "shirt_name": "Mac Allister",
              "natural_position": "CM", "deployed_position": "CM",
              "deployed_role": "progressor", "side_zone": "center",
              "is_key_node": True, "role_fit": "natural"},
         ], **sourced},
    ])


# --------------------------------------------------------------------------- #
# team_context_section                                                         #
# --------------------------------------------------------------------------- #
_SIDE_KEYS = {
    "team_id", "coach_profile", "team_schema", "probable_lineup",
    "availability", "play_patterns", "roster_continuity", "coverage",
}


def test_section_empty_safe_with_no_dataset(tmp_path):
    # an empty dataset directory -> structurally complete but empty blocks
    ds = load_dataset(str(tmp_path / "absent"))
    sec = team_context_section(MATCH_ID, "Argentina", "Algeria", dataset=ds)
    assert set(sec) == {"home", "away"}
    for side in ("home", "away"):
        block = sec[side]
        assert _SIDE_KEYS <= set(block)
        assert block["coach_profile"] == {}
        assert block["team_schema"] == {}
        assert block["probable_lineup"] == {}
        assert block["availability"] == []
        assert block["play_patterns"] == []
        assert block["roster_continuity"] == []
        assert block["coverage"] == {} or isinstance(block["coverage"], dict)
    # home/away resolve to the RFC section-3 fifa-code-lowercased ids
    assert sec["home"]["team_id"] == "arg"
    assert sec["away"]["team_id"] == "dza"


def test_section_populated_from_dataset(tmp_path):
    base = tmp_path / "team_context"
    _write_dataset(base)
    ds = load_dataset(str(base))
    assert not ds.load_errors, ds.load_errors

    sec = team_context_section(MATCH_ID, "Argentina", "Algeria", dataset=ds)
    home = sec["home"]
    assert home["team_id"] == "arg"
    assert home["coach_profile"].get("coach_name") == "Scaloni"
    assert home["team_schema"].get("schema_id") == "arg-433"
    assert home["probable_lineup"].get("lineup_type") == "probable"
    assert len(home["availability"]) == 2
    assert len(home["play_patterns"]) == 2
    # coverage gate row is present and structured
    assert home["coverage"].get("team_id") == "arg"
    assert "data_poor" in home["coverage"]

    # away has no rows in the fixture -> empty-safe
    away = sec["away"]
    assert away["team_id"] == "dza"
    assert away["play_patterns"] == []


# --------------------------------------------------------------------------- #
# build_packet backward compatibility + optional team_context                 #
# --------------------------------------------------------------------------- #
def test_build_packet_keeps_existing_fields_without_dataset():
    facts = load_facts(str(FACTS))
    p = build_packet(MATCH_ID, "Argentina vs Algeria", "", facts)
    # legacy fields intact
    assert p["teams"] == ["Argentina", "Algeria"]
    assert p["match_id"] == MATCH_ID
    assert "market" in p and "p_home" in p["market"]
    assert "sources" in p and "team_evidence" in p
    assert "n_evidence_facts" in p and "input_sha256" in p
    # no dataset -> no team_context attached (byte-for-byte legacy shape)
    assert "team_context" not in p


def test_build_packet_attaches_team_context_when_dataset_present(tmp_path):
    base = tmp_path / "team_context"
    _write_dataset(base)
    ds = load_dataset(str(base))
    facts = load_facts(str(FACTS))
    p = build_packet(MATCH_ID, "Argentina vs Algeria", "", facts, dataset=ds)
    # existing fields still present
    assert p["teams"] == ["Argentina", "Algeria"]
    assert "market" in p and "sources" in p and "team_evidence" in p
    # and the structured block is attached
    assert "team_context" in p
    assert set(p["team_context"]) == {"home", "away"}
    assert p["team_context"]["home"]["team_id"] == "arg"
