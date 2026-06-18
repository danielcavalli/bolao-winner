"""Deterministic test for source_collect: provenance integrity + replayability."""
from pathlib import Path
from wcbolao.scout.source_collect import build_packet, load_facts

FACTS = Path(__file__).parent.parent / "data" / "evidence" / "scout_facts.jsonl"


def _packet():
    facts = load_facts(str(FACTS))
    return build_packet("2026-06-16-ARG-ALG", "Argentina vs Algeria", "", facts), facts


def test_packet_shape_and_provenance():
    p, _ = _packet()
    assert p["teams"] == ["Argentina", "Algeria"]
    assert p["market"]["p_home"] > p["market"]["p_away"]
    assert p["n_evidence_facts"] >= 6
    nso = len(p["sources"])
    assert nso >= 6
    for team, items in p["team_evidence"].items():
        for it in items:
            for sid in it["source_ids"]:
                assert 0 <= sid < nso


def test_packet_is_deterministic():
    p1, facts = _packet()
    p2 = build_packet("2026-06-16-ARG-ALG", "Argentina vs Algeria", "", facts)
    assert p1["input_sha256"] == p2["input_sha256"]
