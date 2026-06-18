"""Unit tests for wcbolao.acquire.market — no network (FakeRunner injected)."""
from __future__ import annotations

import json
from dataclasses import dataclass

import pytest

from wcbolao.acquire.market import acquire_market, build_prompt


@dataclass
class _FakeResult:
    """Minimal stand-in for RunnerResult (only .text / .cost are used)."""
    text: str
    cost: float = 0.0


class FakeRunner:
    """Returns canned JSON; records the prompt it was given. Never hits the net."""

    def __init__(self, text: str):
        self._text = text
        self.last_prompt: str | None = None
        self.last_artifact_dir: object = None

    def run(self, prompt: str, artifact_dir=None, attach_files=None) -> _FakeResult:
        self.last_prompt = prompt
        self.last_artifact_dir = artifact_dir
        return _FakeResult(text=self._text, cost=0.0)


_VALID_JSON = json.dumps(
    {
        "match_id": "2026-06-17-POR-DRC",
        "home_team": "Portugal",
        "away_team": "DR Congo",
        "group": "X",
        "kickoff": "2026-06-17T18:00:00Z",
        "x12": [[1.30, 5.50, 9.00], [1.32, 5.20, 8.50]],
        "ou25": [[1.85, 1.95]],
        "cs": {"2-0": 7.5, "1-0": 8.0},
        "sources": ["https://www.oddsshark.com/soccer/world-cup"],
    }
)

# 1X2 odds present but no sources -> the contract MUST reject it.
_NO_SOURCES_JSON = json.dumps(
    {
        "match_id": "2026-06-17-POR-DRC",
        "home_team": "Portugal",
        "away_team": "DR Congo",
        "group": "X",
        "kickoff": None,
        "x12": [[1.30, 5.50, 9.00]],
        "ou25": [],
        "cs": {},
        "sources": [],
    }
)


def test_acquire_market_returns_validated_data():
    runner = FakeRunner(_VALID_JSON)
    market = acquire_market(
        "2026-06-17-POR-DRC", "Portugal", "DR Congo", "2026-06-17",
        runner=runner, persist=False,
    )
    assert market.home_team == "Portugal"
    assert market.away_team == "DR Congo"
    assert len(market.x12) >= 1
    assert market.x12[0] == [1.30, 5.50, 9.00]
    assert market.sources  # provenance carried through
    # the agent was actually driven with a web-acquisition prompt
    assert "google_search" in runner.last_prompt
    assert "2026-06-17-POR-DRC" in runner.last_prompt


def test_unsourced_odds_rejected():
    runner = FakeRunner(_NO_SOURCES_JSON)
    with pytest.raises(Exception):  # pydantic ValidationError subclass
        acquire_market(
            "2026-06-17-POR-DRC", "Portugal", "DR Congo", "2026-06-17",
            runner=runner, persist=False,
        )


def test_build_prompt_mentions_decimal_and_good_sources():
    p = build_prompt("2026-06-17-POR-DRC", "Portugal", "DR Congo", "2026-06-17")
    assert "DECIMAL" in p
    assert "webfetch" in p and "google_search" in p
    assert "oddsshark.com" in p


def test_persist_writes_overlay(tmp_path, monkeypatch):
    import wcbolao.acquire.market as mod

    written = {}

    def _fake_save(match_id, entry, dir="data/matches"):
        written["match_id"] = match_id
        written["entry"] = entry
        return f"{dir}/{match_id}.json"

    monkeypatch.setattr(mod, "save_match_overlay", _fake_save)
    runner = FakeRunner(_VALID_JSON)
    acquire_market(
        "2026-06-17-POR-DRC", "Portugal", "DR Congo", "2026-06-17",
        runner=runner, persist=True,
    )
    assert written["match_id"] == "2026-06-17-POR-DRC"
    assert written["entry"]["teams"] == ["Portugal", "DR Congo"]
    assert written["entry"]["x12"][0] == [1.30, 5.50, 9.00]
