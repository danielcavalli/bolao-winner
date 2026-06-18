"""RFC Acceptance: schema rejection for unsourced scout claims."""
import pytest
from pydantic import ValidationError
from wcbolao.scout.contracts import validate_scout_payload, ScoutOutput


def _base(claims, sources):
    return {
        "stage": "creation_network", "match_id": "2026-06-16-ARG-ALG", "team": "Algeria",
        "model": "opencode-go/kimi-k2.7-code", "prompt_version": "v1",
        "input_sha256": "0" * 64, "claims": claims, "sources": sources,
        "features": {}, "uncertainty": "medium", "red_flags": [],
    }


GOOD_SOURCE = {
    "url": "https://www.espn.com/soccer/match/_/gameId/401874117",
    "publisher": "ESPN", "retrieved_at": "2026-06-15T12:00:00Z",
    "evidence": "Algeria 4-0 Bolivia: Mahrez & Bentaleb benched, Amoura a sub.",
    "source_type": "match_report",
}


def test_valid_payload_passes():
    out = validate_scout_payload(_base(
        claims=[
            {"claim_class": "fact", "statement": "Bolivia win was a rotated B-team", "source_ids": [0]},
            {"claim_class": "model_adjustment", "statement": "fade Algeria attack",
             "target": "away_xg", "value": -0.10, "cap": 0.15, "confidence": 0.6, "market_known": True},
        ],
        sources=[GOOD_SOURCE]))
    assert isinstance(out, ScoutOutput)


def test_unsourced_fact_is_rejected():
    with pytest.raises(ValidationError) as e:
        validate_scout_payload(_base(
            claims=[{"claim_class": "fact", "statement": "Algeria are exhausted", "source_ids": []}],
            sources=[GOOD_SOURCE]))
    assert "no source_ids" in str(e.value)


def test_source_id_out_of_range_is_rejected():
    with pytest.raises(ValidationError):
        validate_scout_payload(_base(
            claims=[{"claim_class": "fact", "statement": "x", "source_ids": [5]}],
            sources=[GOOD_SOURCE]))


def test_adjustment_exceeding_cap_is_rejected():
    with pytest.raises(ValidationError) as e:
        validate_scout_payload(_base(
            claims=[{"claim_class": "model_adjustment", "statement": "over-aggressive",
                     "target": "home_xg", "value": -0.50, "cap": 0.15}],
            sources=[GOOD_SOURCE]))
    assert "exceeds declared cap" in str(e.value)


def test_inference_and_unknown_need_no_source():
    out = validate_scout_payload(_base(
        claims=[
            {"claim_class": "inference", "statement": "likely sits deep vs Argentina"},
            {"claim_class": "unknown", "statement": "exact Messi minutes not found"},
        ],
        sources=[]))
    assert isinstance(out, ScoutOutput)
