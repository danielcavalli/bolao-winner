"""Unit tests for wcbolao.acquire.xg — DETERMINISTIC free xG, NO network.

Every network touch goes through an injected ``get(url) -> JSON`` callable; a
``FakeGet`` resolves canned JSON by URL substring, so nothing here hits the wire.
Covers the ESPN expectedGoals path (team-level + athlete-sum shapes), the StatsBomb
shot-xG summation, and the match_lineup_context backfill (fill / skip / honest-miss).
"""
from __future__ import annotations

import pytest

from wcbolao.acquire import xg


class FakeGet:
    """url -> JSON by substring match; an Exception value is raised (dead endpoint)."""

    def __init__(self, mapping: dict):
        self.mapping = mapping
        self.calls: list[str] = []

    def __call__(self, url: str):
        self.calls.append(url)
        for key, val in self.mapping.items():
            if key in url:
                if isinstance(val, Exception):
                    raise val
                return val
        raise RuntimeError(f"404 {url}")


# --------------------------------------------------------------------------- #
# ESPN
# --------------------------------------------------------------------------- #
_BOARD = {
    "events": [
        {
            "id": "99", "date": "2026-06-10T18:00Z",
            "competitions": [{
                "competitors": [
                    {"homeAway": "home",
                     "team": {"id": "10", "displayName": "Portugal", "abbreviation": "POR"}},
                    {"homeAway": "away",
                     "team": {"id": "20", "displayName": "Iceland", "abbreviation": "ISL"}},
                ]
            }],
        }
    ]
}

_SUMMARY_TEAM = {
    "boxscore": {
        "teams": [
            {"team": {"id": "10", "displayName": "Portugal"},
             "statistics": [{"name": "expectedGoals", "displayValue": "2.4"}]},
            {"team": {"id": "20", "displayName": "Iceland"},
             "statistics": [{"name": "expectedGoals", "displayValue": "0.5"}]},
        ]
    }
}

_SUMMARY_PLAYERS = {
    "boxscore": {
        "players": [
            {"team": {"id": "10", "displayName": "Portugal"},
             "statistics": [{"keys": ["expectedGoals"],
                             "athletes": [{"stats": ["1.1"]}, {"stats": ["0.7"]}]}]},
            {"team": {"id": "20", "displayName": "Iceland"},
             "statistics": [{"keys": ["expectedGoals"],
                             "athletes": [{"stats": ["0.3"]}]}]},
        ]
    }
}


def test_espn_match_xg_team_level():
    get = FakeGet({"scoreboard?dates=20260610": _BOARD, "summary?event=99": _SUMMARY_TEAM})
    hit = xg.espn_match_xg("2026-06-10", "Portugal", get=get, leagues=("fifa.friendly",))
    assert hit is not None
    assert hit["xg_for"] == 2.4 and hit["xg_against"] == 0.5
    assert "summary?event=99" in hit["source_url"]
    assert hit["opponent"] == "Iceland"


def test_espn_match_xg_assigns_for_against_by_subject():
    # Subject = Iceland -> for/against flip relative to the previous test.
    get = FakeGet({"scoreboard?dates=20260610": _BOARD, "summary?event=99": _SUMMARY_TEAM})
    hit = xg.espn_match_xg("2026-06-10", "Iceland", get=get, leagues=("fifa.friendly",))
    assert hit["xg_for"] == 0.5 and hit["xg_against"] == 2.4


def test_espn_player_level_sum_fallback():
    get = FakeGet({"scoreboard?dates=20260610": _BOARD, "summary?event=99": _SUMMARY_PLAYERS})
    hit = xg.espn_match_xg("2026-06-10", "Portugal", get=get, leagues=("fifa.friendly",))
    assert hit["xg_for"] == pytest.approx(1.8) and hit["xg_against"] == pytest.approx(0.3)


def test_espn_team_not_playing_that_date_returns_none():
    get = FakeGet({"scoreboard?dates=20260610": _BOARD, "summary?event=99": _SUMMARY_TEAM})
    assert xg.espn_match_xg("2026-06-10", "Brazil", get=get, leagues=("fifa.friendly",)) is None


def test_espn_dead_league_is_swallowed_then_next_succeeds():
    # First league errors; second has the data. The search must not abort on the first.
    get = FakeGet({"fifa.world/scoreboard": RuntimeError("boom"),
                   "fifa.friendly/scoreboard?dates=20260610": _BOARD,
                   "summary?event=99": _SUMMARY_TEAM})
    hit = xg.espn_match_xg("2026-06-10", "Portugal", get=get,
                           leagues=("fifa.world", "fifa.friendly"))
    assert hit is not None and hit["league"] == "fifa.friendly"


def test_espn_bad_date_returns_none_without_fetch():
    get = FakeGet({})
    assert xg.espn_match_xg("not-a-date", "Portugal", get=get) is None
    assert get.calls == []


def test_parse_summary_half_filled_returns_none():
    # Only one side has xG -> a half-filled row would mislead, so None.
    summary = {"boxscore": {"teams": [
        {"team": {"id": "10"}, "statistics": [{"name": "expectedGoals", "displayValue": "2.4"}]},
        {"team": {"id": "20"}, "statistics": [{"name": "possession", "displayValue": "55"}]},
    ]}}
    subj = {"team": {"id": "10", "displayName": "Portugal"}}
    opp = {"team": {"id": "20", "displayName": "Iceland"}}
    assert xg.parse_espn_summary_xg(summary, subj, opp) is None


# --------------------------------------------------------------------------- #
# StatsBomb
# --------------------------------------------------------------------------- #
_EVENTS = [
    {"type": {"name": "Shot"}, "team": {"name": "Argentina"}, "shot": {"statsbomb_xg": 0.3}},
    {"type": {"name": "Shot"}, "team": {"name": "Argentina"}, "shot": {"statsbomb_xg": 0.1}},
    {"type": {"name": "Shot"}, "team": {"name": "France"}, "shot": {"statsbomb_xg": 0.5}},
    {"type": {"name": "Pass"}, "team": {"name": "Argentina"}},
]


def test_statsbomb_team_xg_from_events_sums_shots():
    out = xg.statsbomb_team_xg_from_events(_EVENTS, "Argentina", "France")
    assert out == {"Argentina": pytest.approx(0.4), "France": pytest.approx(0.5)}


def test_statsbomb_find_match_either_order():
    matches = [{"match_id": 7,
                "home_team": {"home_team_name": "Argentina"},
                "away_team": {"away_team_name": "France"},
                "match_date": "2022-12-18"}]
    assert xg.statsbomb_find_match(matches, "France", "Argentina")["match_id"] == 7
    assert xg.statsbomb_find_match(matches, "Spain", "France") is None


def test_statsbomb_match_xg_end_to_end():
    get = FakeGet({
        "competitions.json": [{"competition_id": 43, "season_id": 106}],
        "matches/43/106.json": [{"match_id": 7,
                                 "home_team": {"home_team_name": "Argentina"},
                                 "away_team": {"away_team_name": "France"},
                                 "match_date": "2022-12-18"}],
        "events/7.json": _EVENTS,
    })
    hit = xg.statsbomb_match_xg("Argentina", "France", get=get)
    assert hit["xg_for"] == pytest.approx(0.4) and hit["xg_against"] == pytest.approx(0.5)
    assert hit["match_id"] == 7 and "events/7.json" in hit["source_url"]


# --------------------------------------------------------------------------- #
# enrichment
# --------------------------------------------------------------------------- #
def _row(hist, date, xg_for=None, xg_against=None):
    return {"historical_match_id": hist, "team_id": "por", "opponent_team_id": "isl",
            "date": date, "competition": "friendly", "actual_result": "3-0",
            "xg_for": xg_for, "xg_against": xg_against, "formation": "4-3-3",
            "starter_player_ids": [], "source_ids": ["https://en.wikipedia.org/x"],
            "row_status": "confirmed", "confidence": 0.7}


def test_enrich_fills_null_xg_and_cites_source():
    rows = [_row("h1", "2026-06-10")]
    get = FakeGet({"scoreboard?dates=20260610": _BOARD, "summary?event=99": _SUMMARY_TEAM})
    out, notes = xg.enrich_match_lineup_context_rows(rows, "Portugal", get=get,
                                                     leagues=("fifa.friendly",))
    assert out[0]["xg_for"] == 2.4 and out[0]["xg_against"] == 0.5
    assert any("summary?event=99" in s for s in out[0]["source_ids"])
    assert notes and "h1" in notes[0]


def test_enrich_skips_rows_with_real_xg():
    rows = [_row("h2", "2026-06-07", xg_for=2.0, xg_against=1.0)]
    get = FakeGet({})  # would raise if fetched
    out, notes = xg.enrich_match_lineup_context_rows(rows, "Portugal", get=get)
    assert out[0]["xg_for"] == 2.0 and get.calls == [] and notes == []


def test_enrich_zero_placeholder_is_treated_as_unknown():
    rows = [_row("h3", "2026-06-10", xg_for=0.0, xg_against=0.0)]
    get = FakeGet({"scoreboard?dates=20260610": _BOARD, "summary?event=99": _SUMMARY_TEAM})
    out, _ = xg.enrich_match_lineup_context_rows(rows, "Portugal", get=get,
                                                 leagues=("fifa.friendly",))
    assert out[0]["xg_for"] == 2.4


def test_enrich_miss_leaves_null_and_notes_honestly():
    rows = [_row("h4", "2026-06-10")]
    get = FakeGet({"scoreboard?dates=20260610": {"events": []}})  # team not found
    out, notes = xg.enrich_match_lineup_context_rows(rows, "Portugal", get=get,
                                                     leagues=("fifa.friendly",))
    assert out[0]["xg_for"] is None  # never fabricated
    assert notes and "no free xG" in notes[0]
