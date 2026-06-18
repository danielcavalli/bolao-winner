"""Typed scout contracts + validation gate (RFC Requirement 3 / Scope-Out anti-fabrication).

Hard rule: a `fact` claim with no source FAILS validation. A `model_adjustment`
claim that exceeds its declared cap FAILS validation. This is the structural
guarantee that agent prose cannot become a probability without provenance.
"""
from __future__ import annotations
from enum import Enum
from typing import Any, Optional
from pydantic import BaseModel, model_validator


class ClaimClass(str, Enum):
    fact = "fact"                      # directly sourced
    inference = "inference"            # derived from facts by the scout
    model_adjustment = "model_adjustment"  # a proposed numeric delta
    unknown = "unknown"                # explicitly not found


class SourceType(str, Enum):
    odds_screen = "odds_screen"
    match_report = "match_report"
    official_lineup = "official_lineup"
    injury_report = "injury_report"
    stats_page = "stats_page"
    analyst_preview = "analyst_preview"
    other = "other"


# Default hard caps by evidence quality (RFC open question #6) — answers in goals (xG)
# and probability points. Qualitative analyst opinion can nudge; only hard team-news
# (confirmed lineup/injury/suspension of a creation node) earns the larger cap.
ADJ_CAPS = {
    SourceType.analyst_preview: {"xg": 0.10, "draw_pp": 0.03},
    SourceType.stats_page:      {"xg": 0.15, "draw_pp": 0.04},
    SourceType.match_report:    {"xg": 0.15, "draw_pp": 0.04},
    SourceType.injury_report:   {"xg": 0.25, "draw_pp": 0.06},
    SourceType.official_lineup: {"xg": 0.25, "draw_pp": 0.06},
    SourceType.odds_screen:     {"xg": 0.00, "draw_pp": 0.00},  # market info: do not re-adjust
    SourceType.other:           {"xg": 0.08, "draw_pp": 0.02},
}


class Source(BaseModel):
    url: str
    publisher: str
    retrieved_at: str          # ISO timestamp
    evidence: str              # quoted/paraphrased note
    source_type: SourceType


class Claim(BaseModel):
    claim_class: ClaimClass
    statement: str
    source_ids: list[int] = []          # indices into ScoutOutput.sources
    # model_adjustment fields:
    target: Optional[str] = None        # e.g. "home_xg", "away_xg", "draw_mass", "total_goals"
    value: Optional[float] = None
    cap: Optional[float] = None
    confidence: Optional[float] = None  # 0..1
    market_known: Optional[bool] = None  # is this signal likely already priced? (RFC risk #2)


class ScoutOutput(BaseModel):
    stage: str
    match_id: str
    team: Optional[str] = None
    model: str
    prompt_version: str
    input_sha256: str
    claims: list[Claim]
    sources: list[Source]
    features: dict[str, Any] = {}
    uncertainty: str
    red_flags: list[str] = []

    @model_validator(mode="after")
    def _enforce_provenance_and_caps(self):
        n = len(self.sources)
        for i, c in enumerate(self.claims):
            if c.claim_class == ClaimClass.fact:
                if not c.source_ids:
                    raise ValueError(f"fact claim #{i} '{c.statement[:50]}' has no source_ids")
                for sid in c.source_ids:
                    if not (0 <= sid < n):
                        raise ValueError(f"claim #{i} references source_id {sid} (only {n} sources)")
            if c.claim_class == ClaimClass.model_adjustment:
                if c.target is None or c.value is None:
                    raise ValueError(f"model_adjustment claim #{i} requires target and value")
                if c.cap is not None and abs(c.value) > abs(c.cap) + 1e-9:
                    raise ValueError(
                        f"model_adjustment #{i} value {c.value} exceeds declared cap {c.cap}")
        return self


def validate_scout_payload(payload: dict) -> ScoutOutput:
    """Raises pydantic ValidationError on any contract breach; returns the model otherwise."""
    return ScoutOutput(**payload)
