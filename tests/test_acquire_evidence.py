"""Unit tests for wcbolao.acquire.evidence — NO network.

A FakeRunner returns a canned JSON list (as the model `.text` would), and
acquire_evidence parses + validates it into provenance-locked EvidenceFact dicts,
each carrying a real `url` and a valid `source_type`. persist=False keeps the test
off the filesystem; one extra test exercises persist=True into a tmp dir.
"""
import json
from dataclasses import dataclass

import pytest
from pydantic import ValidationError

from wcbolao.acquire.evidence import acquire_evidence, build_prompt, persist_evidence

MATCH_ID = "2026-06-17-POR-DRC"
HOME, AWAY = "Portugal", "DR Congo"

CANNED_FACTS = [
    {
        "match_id": MATCH_ID, "team": "Portugal",
        "statement": "Pepe ruled out with a calf injury; Antonio Silva expected to start.",
        "url": "https://www.espn.com/soccer/report/_/gameId/1",
        "publisher": "ESPN", "retrieved_at": "2026-06-16T09:00:00Z",
        "source_type": "injury_report",
    },
    {
        "match_id": MATCH_ID, "team": "Portugal",
        "statement": "Bruno Fernandes is the primary creation node; in fine form from midfield.",
        "url": "https://en.wikipedia.org/wiki/Portugal_national_football_team",
        "publisher": "Wikipedia", "retrieved_at": "2026-06-16T09:05:00Z",
        "source_type": "analyst_preview",
    },
    {
        "match_id": MATCH_ID, "team": "DR Congo",
        "statement": "DR Congo set up in a compact 4-2-3-1, countering through Wissa.",
        "url": "https://www.kickoff.co.uk/dr-congo-preview",
        "publisher": "Kickoff", "retrieved_at": "2026-06-16T09:10:00Z",
        "source_type": "analyst_preview",
    },
]


@dataclass
class _FakeResult:
    text: str
    cost: float = 0.0


class FakeRunner:
    """Stand-in for OpenCodeRunner: .run() returns canned text, never hits the network."""

    def __init__(self, payload):
        # payload may be a python object (serialised here) or a raw string
        self._text = payload if isinstance(payload, str) else json.dumps(payload)
        self.calls = []

    def run(self, prompt, artifact_dir=None, attach_files=None):
        self.calls.append(prompt)
        return _FakeResult(text=self._text, cost=0.0)


def test_acquire_evidence_returns_validated_facts():
    runner = FakeRunner(CANNED_FACTS)
    facts = acquire_evidence(MATCH_ID, HOME, AWAY, runner=runner, persist=False)

    assert isinstance(facts, list) and len(facts) == 3
    for f in facts:
        assert f["match_id"] == MATCH_ID
        assert f["url"].startswith("http")          # every fact has a real-looking url
        assert f["source_type"]                      # valid (validated) source_type
        assert set(f) == {
            "match_id", "team", "statement", "url",
            "publisher", "retrieved_at", "source_type",
        }
    assert {f["team"] for f in facts} == {"Portugal", "DR Congo"}
    # the agent was actually prompted, and the prompt names both teams
    assert runner.calls and HOME in runner.calls[0] and AWAY in runner.calls[0]


def test_prompt_instructs_web_tools_and_no_fabrication():
    p = build_prompt(MATCH_ID, HOME, AWAY)
    assert "google_search" in p and "webfetch" in p
    assert "ONLY" in p and "JSON" in p
    # anti-fabrication instruction present
    assert "NEVER" in p or "Never" in p or "never" in p


def test_prompt_asks_for_deep_match_intelligence():
    """The richer prompt must dig into goals, stats, and positioning (not just preview)."""
    p = build_prompt(MATCH_ID, HOME, AWAY)
    for tag in ("[goal]", "[stat]", "[positioning]"):
        assert tag in p, tag
    # who scored + the build-up play + statistics
    assert "SCORED" in p and "ASSISTED" in p
    assert "build-up" in p or "build up" in p
    assert "xG" in p
    # good stat sources are named
    assert "fbref.com" in p and "understat.com" in p


def test_rich_structured_fields_round_trip():
    """A goal/stat fact carries its structured detail through validation."""
    rich = [
        {
            "match_id": MATCH_ID, "team": "Portugal",
            "statement": "Bruno Fernandes scored (34') finishing a right-wing cutback.",
            "url": "https://www.espn.com/soccer/report/_/gameId/9",
            "publisher": "ESPN", "retrieved_at": "2026-06-16T09:00:00Z",
            "source_type": "match_report",
            "category": "goal", "match_ref": "2026-06-10-POR-ISL",
            "match_date": "2026-06-10", "players": ["Bruno Fernandes", "Diogo Dalot"],
            "minute": "34",
        },
        {
            "match_id": MATCH_ID, "team": "Portugal",
            "statement": "Portugal generated 2.4 xG dominating the left half-space.",
            "url": "https://fbref.com/en/matches/x", "publisher": "FBref",
            "retrieved_at": "2026-06-16T09:01:00Z", "source_type": "stats_page",
            "category": "stat", "metric": "xg", "value": "2.4",
        },
    ]
    facts = acquire_evidence(MATCH_ID, HOME, AWAY, runner=FakeRunner(rich), persist=False)
    goal, stat = facts
    assert goal["category"] == "goal" and goal["minute"] == "34"
    assert goal["players"] == ["Bruno Fernandes", "Diogo Dalot"]
    assert stat["category"] == "stat" and stat["metric"] == "xg" and stat["value"] == "2.4"


def test_lenient_coercion_does_not_sink_the_ledger():
    """A non-string minute / a lone-string players value must NOT fail validation
    (validate_evidence_list is atomic — one bad row would drop the whole ledger)."""
    quirky = [
        dict(CANNED_FACTS[0], category="goal", minute=34, players="Bruno Fernandes",
             value=2.4, metric="xg"),
    ]
    facts = acquire_evidence(MATCH_ID, HOME, AWAY, runner=FakeRunner(quirky), persist=False)
    assert len(facts) == 1
    assert facts[0]["minute"] == "34"            # int coerced to str
    assert facts[0]["players"] == ["Bruno Fernandes"]  # lone string wrapped to list
    assert facts[0]["value"] == "2.4"


def test_extra_fields_are_dropped():
    noisy = [dict(CANNED_FACTS[0], confidence=0.9, evidence="extra note", junk=123)]
    runner = FakeRunner(noisy)
    facts = acquire_evidence(MATCH_ID, HOME, AWAY, runner=runner, persist=False)
    assert "confidence" not in facts[0] and "evidence" not in facts[0]
    assert set(facts[0]) == {
        "match_id", "team", "statement", "url",
        "publisher", "retrieved_at", "source_type",
    }


def test_wrapped_list_accepted():
    runner = FakeRunner({"facts": CANNED_FACTS})
    facts = acquire_evidence(MATCH_ID, HOME, AWAY, runner=runner, persist=False)
    assert len(facts) == 3


def test_fenced_json_is_extracted():
    fenced = "```json\n" + json.dumps(CANNED_FACTS) + "\n```"
    runner = FakeRunner(fenced)
    facts = acquire_evidence(MATCH_ID, HOME, AWAY, runner=runner, persist=False)
    assert len(facts) == 3


def test_empty_list_is_acceptable():
    runner = FakeRunner([])
    facts = acquire_evidence(MATCH_ID, HOME, AWAY, runner=runner, persist=False)
    assert facts == []


def test_unsourced_fact_rejected():
    bad = [dict(CANNED_FACTS[0])]
    del bad[0]["url"]                      # no url -> fails the anti-fabrication gate
    runner = FakeRunner(bad)
    with pytest.raises(ValidationError):
        acquire_evidence(MATCH_ID, HOME, AWAY, runner=runner, persist=False)


def test_bad_source_type_rejected():
    bad = [dict(CANNED_FACTS[0], source_type="rumor_mill")]
    runner = FakeRunner(bad)
    with pytest.raises(ValidationError):
        acquire_evidence(MATCH_ID, HOME, AWAY, runner=runner, persist=False)


def test_persist_writes_jsonl(tmp_path):
    runner = FakeRunner(CANNED_FACTS)
    facts = acquire_evidence(MATCH_ID, HOME, AWAY, runner=runner,
                             persist=True, evidence_dir=str(tmp_path))
    out = tmp_path / f"{MATCH_ID}.jsonl"
    assert out.exists()
    lines = [json.loads(ln) for ln in out.read_text().splitlines() if ln.strip()]
    assert len(lines) == len(facts) == 3
    assert lines[0]["url"].startswith("http")


def test_persist_evidence_helper_roundtrip(tmp_path):
    path = persist_evidence(MATCH_ID, CANNED_FACTS, evidence_dir=str(tmp_path))
    lines = [json.loads(ln) for ln in open(path).read().splitlines() if ln.strip()]
    assert len(lines) == 3


@pytest.mark.skip(reason="live network + cost: real OpenCode web acquisition")
def test_live_acquisition():  # pragma: no cover
    from wcbolao.acquire.evidence import default_runner
    facts = acquire_evidence(MATCH_ID, HOME, AWAY, runner=default_runner(), persist=False)
    assert isinstance(facts, list)
    for f in facts:
        assert f["url"].startswith("http")
