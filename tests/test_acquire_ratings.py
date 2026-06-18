"""Unit tests for wcbolao.acquire.ratings (NO network).

A FakeRunner returns canned JSON so acquire_ratings is exercised entirely offline.
The genuinely-live path is marked skip (network/cost).
"""
import json
from dataclasses import dataclass

import pytest

from wcbolao.acquire.ratings import acquire_ratings, build_prompt, default_runner


@dataclass
class _FakeResult:
    """Minimal stand-in for RunnerResult: only .text / .cost are read."""
    text: str
    cost: float = 0.0


class FakeRunner:
    """Canned-response runner: .run() ignores the prompt and returns fixed JSON."""

    def __init__(self, text: str):
        self._text = text
        self.prompts: list[str] = []

    def run(self, prompt, artifact_dir=None, attach_files=None):
        self.prompts.append(prompt)
        return _FakeResult(text=self._text, cost=0.0)


CANNED = json.dumps({
    "Portugal": {
        "elo": 2050, "fifa": 6, "stale": False,
        "gf": 18, "ga": 4, "gp": 8,
        "sources": ["https://www.eloratings.net/",
                    "https://en.wikipedia.org/wiki/World_Football_Elo_Ratings"],
    },
    "DR Congo": {
        "elo": None, "fifa": None, "stale": True,
        "gf": 0, "ga": 0, "gp": 0,
        "sources": [],
    },
})


def test_acquire_ratings_returns_both_teams_no_persist():
    runner = FakeRunner(CANNED)
    out = acquire_ratings(["Portugal", "DR Congo"], runner=runner, persist=False)

    assert set(out) == {"Portugal", "DR Congo"}
    # elo is integer-or-None
    assert out["Portugal"]["elo"] == 2050
    assert isinstance(out["Portugal"]["elo"], int)
    assert out["DR Congo"]["elo"] is None
    # form + provenance carried through
    assert out["Portugal"]["gf"] == 18 and out["Portugal"]["gp"] == 8
    assert out["DR Congo"]["stale"] is True
    assert out["Portugal"]["sources"]


def test_acquire_ratings_fills_missing_team_with_stale_placeholder():
    # Agent only returns one of the two requested teams.
    runner = FakeRunner(json.dumps({"Portugal": {"elo": 2050, "sources": ["https://x"]}}))
    out = acquire_ratings(["Portugal", "DR Congo"], runner=runner, persist=False)

    assert set(out) == {"Portugal", "DR Congo"}
    assert out["DR Congo"]["elo"] is None
    assert out["DR Congo"]["gp"] == 0
    assert out["DR Congo"]["sources"] == []


def test_acquire_ratings_accepts_wrapped_teams_payload():
    runner = FakeRunner(json.dumps({"teams": {"Portugal": {"elo": 2050,
                                                           "sources": ["https://x"]}}}))
    out = acquire_ratings(["Portugal"], runner=runner, persist=False)
    assert out["Portugal"]["elo"] == 2050


def test_acquire_ratings_tolerates_fenced_json():
    runner = FakeRunner("```json\n" + CANNED + "\n```")
    out = acquire_ratings(["Portugal", "DR Congo"], runner=runner, persist=False)
    assert out["Portugal"]["fifa"] == 6


def test_acquire_ratings_raises_on_non_json():
    runner = FakeRunner("I could not find anything, sorry.")
    with pytest.raises(ValueError):
        acquire_ratings(["Portugal"], runner=runner, persist=False)


def test_acquire_ratings_persists_to_overlay(tmp_path, monkeypatch):
    # Persist into an isolated overlay file by monkeypatching save_team_overlay.
    written = {}

    def fake_save(teams, path="data/teams_overlay.json"):
        written.update(teams)
        return path

    monkeypatch.setattr("wcbolao.acquire.ratings.save_team_overlay", fake_save)
    runner = FakeRunner(CANNED)
    out = acquire_ratings(["Portugal", "DR Congo"], runner=runner, persist=True)
    assert written == out
    assert "Portugal" in written


def test_build_prompt_mentions_web_tools_and_teams():
    prompt = build_prompt(["Portugal", "DR Congo"])
    assert "google_search" in prompt
    assert "webfetch" in prompt
    assert "Portugal" in prompt and "DR Congo" in prompt
    # anti-fabrication instruction present
    assert "fabricate" in prompt.lower()


def test_default_runner_is_web_enabled():
    # Web tools require pure=False; permissions skipped for headless acquisition.
    r = default_runner()
    assert r.pure is False
    assert r.skip_permissions is True


@pytest.mark.skip(reason="network/cost: hits the live OpenCode web agent")
def test_acquire_ratings_live():
    out = acquire_ratings(["Portugal", "DR Congo"], persist=False)
    assert "Portugal" in out
