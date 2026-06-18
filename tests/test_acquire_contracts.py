"""Anti-fabrication gate for ACQUIRED data (wcbolao.acquire.contracts).

A good market payload validates; impossible/<=1.0 odds are rejected; non-empty 1x2
with no source URL is rejected (no unsourced odds).
"""
import pytest
from pydantic import ValidationError

from wcbolao.acquire.contracts import (
    EvidenceFact,
    MarketData,
    TeamRatings,
    validate_evidence_list,
    validate_market,
    validate_ratings,
)


GOOD_MARKET = {
    "match_id": "2026-06-17-POR-DRC",
    "home_team": "Portugal",
    "away_team": "DR Congo",
    "group": "F",
    "kickoff": "2026-06-17T18:00:00Z",
    "x12": [[1.45, 4.50, 7.00], [1.44, 4.60, 7.25]],
    "ou25": [[1.90, 1.90], [1.85, 1.95]],
    "cs": {"2-0": 6.50, "1-0": 7.00, "2-1": 8.50},
    "sources": ["https://www.oddsshark.com/soccer/portugal-dr-congo-odds"],
}


def test_good_market_validates():
    out = validate_market(GOOD_MARKET)
    assert isinstance(out, MarketData)
    assert out.match_id == "2026-06-17-POR-DRC"
    assert out.x12[0] == [1.45, 4.50, 7.00]
    assert out.cs["2-1"] == 8.50
    assert len(out.sources) == 1


def test_x12_odds_at_or_below_one_rejected():
    bad = dict(GOOD_MARKET, x12=[[1.0, 4.50, 7.00]])
    with pytest.raises(ValidationError) as e:
        validate_market(bad)
    assert "must be > 1.01" in str(e.value)


def test_x12_odds_exactly_one_point_zero_one_rejected():
    # boundary: > MIN_ODDS is strict, so 1.01 itself must fail
    bad = dict(GOOD_MARKET, x12=[[1.01, 4.50, 7.00]])
    with pytest.raises(ValidationError):
        validate_market(bad)


def test_nonempty_x12_with_empty_sources_rejected():
    bad = dict(GOOD_MARKET, sources=[])
    with pytest.raises(ValidationError) as e:
        validate_market(bad)
    assert "unsourced" in str(e.value)


def test_x12_wrong_arity_rejected():
    bad = dict(GOOD_MARKET, x12=[[1.45, 4.50]])  # only 2 of 3
    with pytest.raises(ValidationError):
        validate_market(bad)


def test_bad_cs_key_rejected():
    bad = dict(GOOD_MARKET, cs={"2x1": 8.5})
    with pytest.raises(ValidationError) as e:
        validate_market(bad)
    assert "h-a" in str(e.value)


def test_empty_x12_allows_empty_sources():
    # if there are no odds at all, provenance is vacuously satisfied
    out = validate_market(dict(GOOD_MARKET, x12=[], ou25=[], cs={}, sources=[]))
    assert out.x12 == []


def test_ratings_validate_bare_mapping():
    payload = {
        "Portugal": {"elo": 2050, "fifa": 6, "stale": False, "gf": 18, "ga": 4, "gp": 8,
                     "sources": ["https://en.wikipedia.org/wiki/Portugal"]},
        "DR Congo": {"elo": None, "fifa": None, "stale": True, "gf": 0, "ga": 0, "gp": 0,
                     "sources": []},
    }
    out = validate_ratings(payload)
    assert isinstance(out, TeamRatings)
    assert out.teams["Portugal"].elo == 2050
    assert out.teams["DR Congo"].elo is None
    assert out.teams["DR Congo"].stale is True


def test_ratings_validate_wrapped_mapping():
    out = validate_ratings({"teams": {"Portugal": {"elo": 2050}}})
    assert out.teams["Portugal"].fifa is None  # default


def test_evidence_list_validates():
    facts = [{
        "match_id": "2026-06-17-POR-DRC", "team": "Portugal",
        "statement": "Pepe ruled out with a calf injury.",
        "url": "https://www.espn.com/soccer/report/_/gameId/1",
        "publisher": "ESPN", "retrieved_at": "2026-06-16T09:00:00Z",
        "source_type": "injury_report",
    }]
    out = validate_evidence_list(facts)
    assert len(out) == 1 and isinstance(out[0], EvidenceFact)
    assert out[0].source_type.value == "injury_report"


def test_evidence_bad_source_type_rejected():
    facts = [{
        "match_id": "2026-06-17-POR-DRC", "team": "Portugal",
        "statement": "x", "url": "https://x", "publisher": "X",
        "retrieved_at": "2026-06-16T09:00:00Z", "source_type": "rumor_mill",
    }]
    with pytest.raises(ValidationError):
        validate_evidence_list(facts)
