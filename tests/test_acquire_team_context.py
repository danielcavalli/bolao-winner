"""Unit tests for wcbolao.acquire.team_context — NO network.

A FakeRunner returns a canned JSON bundle (as the web agent's `.text` would).
acquire_team_context parses + validates it through team_context.contracts into
structured rows. persist=False keeps the test off the filesystem.

Coverage:
  * a valid bundle with self-consistent player_id slugs -> rows that pass the
    contracts, no problems, a populated source ledger;
  * a bundle whose play_pattern core player is MISSING from player_profile is
    REPORTED as a problem (RFC section 3 hard rule), not silently accepted;
  * the prompt instructs web tools, the enums, and no fabrication.
"""
import json
from dataclasses import dataclass

import pytest

from wcbolao.acquire.team_context import (
    acquire_team_context,
    build_prompt,
    player_slug,
    team_id_for,
)
from wcbolao.team_context import contracts as tc_contracts

TEAM = "Portugal"
FIFA = "POR"
TID = "por"
MATCH_ID = "2026-06-17-POR-DRC"
OPP = "DR Congo"

URL = "https://en.wikipedia.org/wiki/Portugal_national_football_team"
TS = "2026-06-16T09:00:00Z"


def _player(name, club, pos, tags):
    return {
        "player_id": player_slug(name), "player_name": name, "team_id": TID,
        "club": club, "natural_positions": [pos], "secondary_positions": [],
        "footedness": "right", "age": 27, "role_tags": tags,
        "source_ids": [URL], "row_status": "confirmed", "confidence": 0.8,
        "retrieved_at": TS,
    }


def _lineup_player(name, nat, dep, fit, key=False):
    return {
        "player_id": player_slug(name), "shirt_name": name.split()[-1],
        "natural_position": nat, "deployed_position": dep,
        "deployed_role": "anchor", "side_zone": "center",
        "is_key_node": key, "role_fit": fit,
    }


def _valid_bundle():
    bruno = "Bruno Fernandes"
    diogo = "Diogo Costa"
    ruben = "Ruben Dias"
    return {
        "team_identity": {
            "team_id": TID, "team_name": TEAM, "fifa_code": FIFA,
            "confederation": "UEFA", "source_ids": [URL],
            "row_status": "confirmed", "confidence": 0.95, "retrieved_at": TS,
        },
        "coach_profile": {
            "team_id": TID, "coach_name": "Roberto Martinez",
            "coach_id": "roberto-martinez", "tenure_start": "2023",
            "preferred_formations": ["4-3-3"], "pressing_preference": "high",
            "build_up_preference": "short", "defensive_block_preference": "mid",
            "rotation_tendency": "low", "source_ids": [URL],
            "row_status": "confirmed", "confidence": 0.8,
            "freshness": "current", "retrieved_at": TS,
        },
        "player_profile": [
            _player(bruno, "Manchester United", "CM", ["primary_creator"]),
            _player(diogo, "Porto", "GK", ["keeper_sweeper"]),
            _player(ruben, "Manchester City", "CB", ["aerial_defender"]),
        ],
        "team_schema": {
            "team_id": TID, "schema_id": f"{TID}-base", "formation_family": "4-3-3",
            "in_possession_shape": "2-3-5", "out_of_possession_shape": "4-4-2",
            "pressing_height": "high", "tempo": "medium",
            "chance_creation_modes": ["central_playmaker"],
            "defensive_risk_modes": ["high_line"], "set_piece_profile": "strong",
            "source_ids": [URL], "row_status": "inferred", "confidence": 0.7,
            "retrieved_at": TS,
        },
        "play_pattern": [
            {
                "team_id": TID, "play_id": f"{TID}-central-creator",
                "play_name": "central creator between lines",
                "phase": "chance_creation", "description": "Bruno receives between lines",
                "core_player_ids": [player_slug(bruno)],
                "supporting_player_ids": [player_slug(ruben)],
                "required_roles": ["primary_creator"], "fragility": "high",
                "failure_mode": "creator marked out", "source_ids": [URL],
                "row_status": "inferred", "confidence": 0.6, "retrieved_at": TS,
            },
        ],
        "lineup_snapshot": {
            "match_id": MATCH_ID, "team_id": TID, "lineup_type": "probable",
            "formation": "4-3-3",
            "players": [
                _lineup_player(diogo, "GK", "GK", "natural", key=True),
                _lineup_player(ruben, "CB", "CB", "natural", key=True),
                _lineup_player(bruno, "CM", "CM", "natural", key=True),
            ],
            "timestamp": TS, "source_ids": [URL],
            "row_status": "probable", "confidence": 0.6,
        },
        "availability_snapshot": [
            {
                "match_id": MATCH_ID, "player_id": player_slug(bruno), "team_id": TID,
                "status": "available", "expected_minutes_band": "61-90",
                "evidence_timestamp": TS, "source_ids": [URL],
                "row_status": "confirmed", "confidence": 0.8,
            },
        ],
    }


@dataclass
class _FakeResult:
    text: str
    cost: float = 0.0


class FakeRunner:
    """Stand-in for OpenCodeRunner: .run() returns canned text, never hits network."""

    def __init__(self, payload):
        self._text = payload if isinstance(payload, str) else json.dumps(payload)
        self.calls = []

    def run(self, prompt, artifact_dir=None, attach_files=None):
        self.calls.append(prompt)
        return _FakeResult(text=self._text)


def test_valid_bundle_returns_contract_passing_rows():
    runner = FakeRunner(_valid_bundle())
    out = acquire_team_context(TEAM, FIFA, MATCH_ID, OPP, runner=runner, persist=False)

    assert out["team_id"] == TID
    assert out["match_id"] == MATCH_ID
    # every row type present in the expected count
    assert out["counts"]["player_profile"] == 3
    assert out["counts"]["play_pattern"] == 1
    assert out["counts"]["lineup_snapshot"] == 1
    assert out["counts"]["availability_snapshot"] == 1
    # no problems for a self-consistent bundle
    assert out["problems"] == [], out["problems"]
    # source ledger populated and deduped
    assert out["source_ledger"] == [URL]
    # nothing persisted (persist=False)
    assert out["persisted"] == {}

    # every returned row actually passes its contract validator
    for r in out["rows"]["player_profile"]:
        tc_contracts.validate_player_profile(r)
    tc_contracts.validate_lineup_snapshot(out["rows"]["lineup_snapshot"][0])
    tc_contracts.validate_play_pattern(out["rows"]["play_pattern"][0])
    tc_contracts.validate_availability_snapshot(out["rows"]["availability_snapshot"][0])

    # the agent was prompted, and the prompt names team + opponent
    assert runner.calls and TEAM in runner.calls[0] and OPP in runner.calls[0]


def test_recent_form_and_opponent_style_rows_validate_without_cross_ref():
    """The acquirer PRODUCES match_lineup_context + opponent_style_context (RFC §2),
    validates + counts them, and does NOT cross-ref historical/opponent player slugs
    against player_profile (that rule is only for current-squad rows)."""
    bundle = _valid_bundle()
    bundle["match_lineup_context"] = [
        {
            "historical_match_id": "2026-06-10-por-isl", "team_id": TID,
            "opponent_team_id": "isl", "date": "2026-06-10", "competition": "friendly",
            "actual_result": "3-0", "xg_for": 2.4, "xg_against": 0.5,
            "formation": "4-3-3",
            # cristiano-ronaldo is NOT in player_profile — allowed for historical rows
            "starter_player_ids": ["bruno-fernandes", "cristiano-ronaldo"],
            "sub_player_ids": [], "key_node_status": {"bruno-fernandes": "started"},
            "source_ids": [URL], "row_status": "confirmed", "confidence": 0.7,
            "retrieved_at": TS,
        }
    ]
    bundle["opponent_style_context"] = [
        {
            "team_id": TID, "opponent_team_id": "isl", "match_id": "2026-06-10-por-isl",
            "opponent_style_tags": ["low_block", "counter_attacking"],
            "opponent_strength_band": "mid", "opponent_roster_strength": "full",
            "style_similarity_to_next_opponent": 0.4,
            "source_ids": [URL], "row_status": "inferred", "confidence": 0.5,
            "retrieved_at": TS,
        }
    ]
    runner = FakeRunner(bundle)
    out = acquire_team_context(TEAM, FIFA, MATCH_ID, OPP, runner=runner,
                               persist=False, opponent_code="DRC")

    assert out["counts"]["match_lineup_context"] == 1
    assert out["counts"]["opponent_style_context"] == 1
    # historical/opponent player slug absent from player_profile must NOT be flagged
    assert out["problems"] == [], out["problems"]
    tc_contracts.validate_match_lineup_context(out["rows"]["match_lineup_context"][0])
    tc_contracts.validate_opponent_style_context(out["rows"]["opponent_style_context"][0])
    # the opponent code reaches the prompt (drives opponent_team_id + similarity)
    assert "drc" in runner.calls[0]


def test_missing_recent_form_rows_are_not_a_problem():
    """A bundle WITHOUT the two search-heavy rows is still valid (they are best-effort;
    the §8 completeness gate rebuilds the team next run instead of erroring)."""
    runner = FakeRunner(_valid_bundle())  # no match_lineup_context / opponent_style_context
    out = acquire_team_context(TEAM, FIFA, MATCH_ID, OPP, runner=runner, persist=False)
    assert out["problems"] == [], out["problems"]
    assert out["counts"]["match_lineup_context"] == 0
    assert out["counts"]["opponent_style_context"] == 0


def test_play_pattern_core_player_missing_from_profile_is_reported():
    bundle = _valid_bundle()
    # add a play_pattern whose core player has NO player_profile row
    bundle["play_pattern"].append({
        "team_id": TID, "play_id": f"{TID}-ghost-overlap",
        "play_name": "right overlap to cutback",
        "phase": "chance_creation", "description": "ghost winger overlaps",
        "core_player_ids": ["nonexistent-ghost-player"],
        "supporting_player_ids": [], "required_roles": ["overlap_crossing"],
        "fragility": "medium", "failure_mode": "no overlap",
        "source_ids": [URL], "row_status": "inferred", "confidence": 0.5,
        "retrieved_at": TS,
    })

    out = acquire_team_context(TEAM, FIFA, MATCH_ID, OPP, runner=FakeRunner(bundle),
                               persist=False)

    # the pattern row itself is structurally valid, so it is kept...
    assert out["counts"]["play_pattern"] == 2
    # ...but the unresolved player reference is REPORTED, not silently accepted
    assert any(
        "nonexistent-ghost-player" in p and "play_pattern" in p
        for p in out["problems"]
    ), out["problems"]


def test_invalid_row_is_dropped_and_logged_not_crashed():
    bundle = _valid_bundle()
    # a player_profile row with a non-numeric age violates the contract
    bundle["player_profile"].append({
        "player_id": "broken-player", "player_name": "Broken Player", "team_id": TID,
        "club": "Nowhere", "natural_positions": ["CB"], "secondary_positions": [],
        "footedness": "right", "age": "not-an-int", "role_tags": [],
        "source_ids": [URL], "row_status": "confirmed", "confidence": 0.5,
        "retrieved_at": TS,
    })

    out = acquire_team_context(TEAM, FIFA, MATCH_ID, OPP, runner=FakeRunner(bundle),
                               persist=False)

    # the broken row is dropped (still 3 valid profiles), and logged
    assert out["counts"]["player_profile"] == 3
    assert any("player_profile" in p and "validation failed" in p
               for p in out["problems"]), out["problems"]


def test_persist_appends_deduped_rows(tmp_path):
    d = str(tmp_path / "team_context")
    runner = FakeRunner(_valid_bundle())
    out1 = acquire_team_context(TEAM, FIFA, MATCH_ID, OPP, runner=runner,
                                persist=True, team_context_dir=d)
    assert out1["persisted"]["player_profile"] == 3

    # re-acquire the SAME bundle -> dedup by id keeps the count stable
    out2 = acquire_team_context(TEAM, FIFA, MATCH_ID, OPP, runner=FakeRunner(_valid_bundle()),
                                persist=True, team_context_dir=d)
    assert out2["persisted"]["player_profile"] == 3

    # file has exactly 3 player_profile lines (no duplicates)
    import pathlib
    lines = [ln for ln in pathlib.Path(d, "player_profile.jsonl").read_text().splitlines() if ln.strip()]
    assert len(lines) == 3


def test_prompt_instructs_web_tools_enums_and_no_fabrication():
    p = build_prompt(TEAM, FIFA, MATCH_ID, OPP)
    assert "google_search" in p and "webfetch" in p
    assert "ONLY" in p and "JSON" in p
    # enums surfaced
    assert "minutes_managed" in p and "makeshift" in p and "build_up" in p
    # no-fabrication + unknown fallback
    assert "NEVER" in p and "unknown" in p
    # canonical team_id appears
    assert team_id_for(FIFA) in p


class _FakeXgGet:
    """url -> JSON by substring; canned ESPN scoreboard + summary for one fixture."""

    _BOARD = {"events": [{"id": "99", "competitions": [{"competitors": [
        {"homeAway": "home", "team": {"id": "10", "displayName": "Portugal"}},
        {"homeAway": "away", "team": {"id": "20", "displayName": "Iceland"}}]}]}]}
    _SUMMARY = {"boxscore": {"teams": [
        {"team": {"id": "10", "displayName": "Portugal"},
         "statistics": [{"name": "expectedGoals", "displayValue": "2.4"}]},
        {"team": {"id": "20", "displayName": "Iceland"},
         "statistics": [{"name": "expectedGoals", "displayValue": "0.5"}]}]}}

    def __call__(self, url):
        if "scoreboard?dates=20260610" in url:
            return self._BOARD
        if "summary?event=99" in url:
            return self._SUMMARY
        raise RuntimeError(f"404 {url}")


def test_xg_backfill_fills_null_match_lineup_context():
    """A recent-form row with NULL xG is backfilled with real ESPN xG + a cited URL —
    never the old 0.0 placeholder — via the injected (offline) xG getter."""
    bundle = _valid_bundle()
    bundle["match_lineup_context"] = [{
        "historical_match_id": "2026-06-10-por-isl", "team_id": TID,
        "opponent_team_id": "isl", "date": "2026-06-10", "competition": "friendly",
        "actual_result": "3-0", "xg_for": None, "xg_against": None,
        "formation": "4-3-3", "starter_player_ids": ["bruno-fernandes"],
        "sub_player_ids": [], "key_node_status": {},
        "source_ids": [URL], "row_status": "confirmed", "confidence": 0.7,
        "retrieved_at": TS,
    }]
    out = acquire_team_context(TEAM, FIFA, MATCH_ID, OPP, runner=FakeRunner(bundle),
                               persist=False, opponent_code="DRC",
                               xg_get=_FakeXgGet())
    row = out["rows"]["match_lineup_context"][0]
    assert row["xg_for"] == 2.4 and row["xg_against"] == 0.5
    assert any("summary?event=99" in s for s in row["source_ids"])
    # the backfilled source url is folded into the ledger and a note is recorded
    assert any("summary?event=99" in s for s in out["source_ledger"])
    assert out["xg_notes"] and "2026-06-10-por-isl" in out["xg_notes"][0]
    assert out["problems"] == [], out["problems"]


def test_prompt_points_at_free_sources_and_forbids_zero_xg():
    p = build_prompt(TEAM, FIFA, MATCH_ID, OPP)
    # footedness + strength + xG guidance name the verified FREE sources
    assert "transfermarkt.com" in p and "eloratings.net" in p
    # the old 0.0-placeholder instruction is gone; null is the honest fallback
    assert "0.0" not in p.split("NO-FABRICATION")[0].replace("NEVER write 0.0", "")
    assert "null" in p and "NEVER write 0.0" in p


@pytest.mark.skip(reason="live network test: hits OpenCode web agent (google_search+webfetch)")
def test_live_acquire_team_context():  # pragma: no cover
    out = acquire_team_context(TEAM, FIFA, MATCH_ID, OPP, persist=False)
    assert out["counts"]["player_profile"] >= 1
