"""RFC §8 adjudication + RFC §9 source-refresh tests (offline; no subprocess)."""
from __future__ import annotations

import json

import pytest

from wcbolao.scout.adjudication import (
    Adjudication,
    build_adjudication_prompt,
    parse_adjudication,
    source_refresh_request,
)
from wcbolao.scout.contracts import SourceType
from wcbolao.scout.source_quality import SourceTier


# --------------------------------------------------------------------------- #
# Fixtures                                                                     #
# --------------------------------------------------------------------------- #
@pytest.fixture
def source_ledger():
    return [
        {"id": 0, "url": "https://espn.com/x", "publisher": "ESPN",
         "source_type": "match_report", "evidence": "Starter rested last match"},
        {"id": 1, "url": "https://afa.com.ar/y", "publisher": "AFA",
         "source_type": "official_lineup", "evidence": "Confirmed XI posted"},
        {"id": 2, "url": "https://twitter.com/z", "publisher": "rumor",
         "source_type": "other", "evidence": "Off-cluster source, must not leak"},
    ]


@pytest.fixture
def cluster():
    return {
        "claim_id": "c-7",
        "claim_class": "fact",
        "canonical_statement": "Messi is confirmed to start for Argentina",
        "source_ids": [0, 1],          # NOT source 2
        "decision_targets": ["home_xg", "draw_mass"],
    }


@pytest.fixture
def prior_claims():
    return [
        {"claim_id": "c-7a", "claim_class": "fact",
         "statement": "Messi named in confirmed XI", "source_ids": [1],
         "family": "kimi"},
        {"claim_id": "c-7b", "claim_class": "inference",
         "statement": "Messi may be benched for rotation", "source_ids": [0],
         "family": "deepseek"},
    ]


# --------------------------------------------------------------------------- #
# parse_adjudication — enum acceptance + rejection                            #
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("verdict", [a.value for a in Adjudication])
def test_parse_accepts_each_enum(verdict):
    payload = {
        "adjudication": verdict,
        "reason": "ok",
        "accepted_claim_ids": ["c-7a"],
        "rejected_claim_ids": ["c-7b"],
        "missing_source_request": None,
        "allowed_adjustment_targets": ["home_xg"],
    }
    out = parse_adjudication(json.dumps(payload))
    assert out["adjudication"] == verdict
    assert out["reason"] == "ok"


def test_parse_rejects_bad_enum():
    payload = {"adjudication": "maybe_probably", "reason": "x"}
    with pytest.raises(ValueError):
        parse_adjudication(json.dumps(payload))


def test_parse_rejects_no_json():
    with pytest.raises(ValueError):
        parse_adjudication("there is no json object here")


def test_parse_strips_adjustment_targets_unless_accepted():
    payload = {
        "adjudication": "uncertain",
        "reason": "split",
        "allowed_adjustment_targets": ["home_xg", "away_xg"],
    }
    out = parse_adjudication(json.dumps(payload))
    assert out["allowed_adjustment_targets"] == []


def test_parse_drops_illegal_adjustment_targets_when_accepted():
    payload = {
        "adjudication": "accepted",
        "reason": "clear",
        "allowed_adjustment_targets": ["home_xg", "bogus_target"],
    }
    out = parse_adjudication(json.dumps(payload))
    assert out["allowed_adjustment_targets"] == ["home_xg"]


def test_parse_extracts_json_from_noisy_text():
    raw = 'Here is my verdict:\n{"adjudication": "rejected", "reason": "stale"}\nthanks'
    out = parse_adjudication(raw)
    assert out["adjudication"] == "rejected"


# --------------------------------------------------------------------------- #
# needs_source_refresh -> well-formed RFC §9 request                          #
# --------------------------------------------------------------------------- #
def test_needs_source_refresh_yields_wellformed_request(cluster):
    payload = {
        "adjudication": "needs_source_refresh",
        "reason": "no fresh lineup in packet",
        "missing_source_request": "Confirmed starting XI within 6h of kickoff",
    }
    out = parse_adjudication(json.dumps(payload))
    assert out["adjudication"] == Adjudication.needs_source_refresh.value

    # Fold the adjudicator's missing-source ask back into the cluster (as the
    # orchestrator would) and build the refresh request.
    enriched = {**cluster, "missing_source_request": out["missing_source_request"]}
    req = source_refresh_request(enriched, match_id="2026-06-16-ARG-ALG", team="Argentina")

    required = {
        "match_id",
        "team",
        "question",
        "required_source_type",
        "minimum_quality_tier",
        "deadline",
        "reason_decision_sensitive",
    }
    assert required.issubset(req.keys())
    assert req["match_id"] == "2026-06-16-ARG-ALG"
    assert req["team"] == "Argentina"
    assert req["question"] == "Confirmed starting XI within 6h of kickoff"
    # enum-valued fields are valid members
    SourceType(req["required_source_type"])
    SourceTier(req["minimum_quality_tier"])
    assert req["deadline"]
    assert "home_xg" in req["reason_decision_sensitive"] or "draw_mass" in req["reason_decision_sensitive"]


def test_source_refresh_request_honours_cluster_hints():
    cl = {
        "canonical_statement": "Is the keeper injured?",
        "question": "Confirm GK availability",
        "required_source_type": "injury_report",
        "minimum_quality_tier": "tier_1_primary",
        "deadline": "within_6h",
        "reason_decision_sensitive": "shifts away_xg materially",
    }
    req = source_refresh_request(cl, match_id="m1", team="Brazil")
    assert req["required_source_type"] == "injury_report"
    assert req["minimum_quality_tier"] == "tier_1_primary"
    assert req["deadline"] == "within_6h"
    assert req["question"] == "Confirm GK availability"
    assert req["reason_decision_sensitive"] == "shifts away_xg materially"


def test_source_refresh_request_defaults_are_valid_enums():
    # bare cluster -> safe defaults that still validate as enum members
    req = source_refresh_request({"canonical_statement": "unclear"}, match_id="m2", team=None)
    SourceType(req["required_source_type"])
    SourceTier(req["minimum_quality_tier"])
    assert req["team"] is None
    assert req["deadline"]
    assert req["question"]


# --------------------------------------------------------------------------- #
# build_adjudication_prompt — statement + ONLY allowed source ids             #
# --------------------------------------------------------------------------- #
def test_prompt_includes_statement_and_only_allowed_sources(
    cluster, source_ledger, prior_claims
):
    prompt = build_adjudication_prompt(cluster, source_ledger, prior_claims)

    # the RFC §8 header + cluster statement are present
    assert "You are adjudicating one disputed claim cluster." in prompt
    assert "Messi is confirmed to start for Argentina" in prompt
    assert "needs_source_refresh" in prompt

    # allowed source evidence is exposed
    assert "Confirmed XI posted" in prompt
    assert "Starter rested last match" in prompt

    # the off-cluster source (id 2) MUST NOT leak in
    assert "Off-cluster source, must not leak" not in prompt
    assert "rumor" not in prompt
    assert "twitter.com/z" not in prompt


def test_prompt_lists_prior_claims(cluster, source_ledger, prior_claims):
    prompt = build_adjudication_prompt(cluster, source_ledger, prior_claims)
    assert "Messi named in confirmed XI" in prompt
    assert "Messi may be benched for rotation" in prompt


def test_prompt_handles_string_keyed_ledger(cluster):
    # ledger as {id: record} dict
    ledger = {
        0: {"id": 0, "publisher": "ESPN", "evidence": "rested"},
        1: {"id": 1, "publisher": "AFA", "evidence": "confirmed"},
        2: {"id": 2, "publisher": "rumor", "evidence": "leak"},
    }
    prompt = build_adjudication_prompt(cluster, ledger, [])
    assert "confirmed" in prompt
    assert "leak" not in prompt


@pytest.mark.skip(reason="live model call; run manually with a real runner")
def test_live_adjudication_roundtrip():  # pragma: no cover
    raise NotImplementedError
