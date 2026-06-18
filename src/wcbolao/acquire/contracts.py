"""Typed contracts for ACQUIRED (web-scraped) data — the anti-fabrication gate.

This is the structural boundary between "an agent said it found odds" and "odds
that may enter the engine". The validators here REJECT fabrication and malformed
markets so that nothing unsourced or numerically impossible reaches the loader
(data/matches/<match_id>.json, data/teams_overlay.json, data/evidence/*.jsonl).

Hard rules enforced below:
  * every 1x2 triple is exactly three DECIMAL odds, each > 1.01 (a price of <=1.0
    implies <=0% margin / >100% implied probability -> impossible, almost always a
    parse error or a fabricated placeholder);
  * over/under 2.5 quotes are pairs of decimal odds, each > 1.01;
  * correct-score keys are 'h-a' (e.g. '2-1') mapping to decimal odds > 1.01;
  * if ANY 1x2 odds are present there MUST be at least one source URL — no
    unsourced odds are allowed to exist.

`source_type` is reused from `wcbolao.scout.contracts.SourceType` so the acquired
evidence ledger and the scout evidence ledger speak the same vocabulary.
"""
from __future__ import annotations

import re
from typing import Optional

from pydantic import BaseModel, Field, field_validator, model_validator

from wcbolao.scout.contracts import SourceType  # reuse the canonical enum

# Decimal odds floor. A fair coin flip with zero margin is 2.0; the lowest credible
# real-world decimal price is a heavy favourite, but even those sit comfortably above
# 1.01. Anything <= 1.01 is treated as a parse error or fabricated placeholder.
MIN_ODDS = 1.01

_CS_KEY_RE = re.compile(r"^\d+-\d+$")  # 'h-a', e.g. '2-1', '0-0', '10-0'


def _check_decimal_odds(value: float, where: str) -> float:
    """Raise unless `value` is a sane decimal price strictly greater than MIN_ODDS."""
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise ValueError(f"{where}: odds must be numeric, got {value!r}")
    v = float(value)
    if v <= MIN_ODDS:
        raise ValueError(
            f"{where}: decimal odds {v} must be > {MIN_ODDS} "
            "(<=1.01 is impossible/fabricated)")
    return v


class MarketData(BaseModel):
    """Per-match market + fixture metadata acquired off the web.

    Mirrors the runtime shape of MATCHES[key] (x12 / ou25 / cs) but as JSON-friendly
    lists/dicts, plus provenance (`sources`).
    """
    match_id: str
    home_team: str
    away_team: str
    group: Optional[str] = None
    kickoff: Optional[str] = None
    # decimal [home, draw, away] per book:
    x12: list[list[float]] = Field(default_factory=list)
    # decimal [over, under] per book:
    ou25: list[list[float]] = Field(default_factory=list)
    # 'h-a' -> decimal odds:
    cs: dict[str, float] = Field(default_factory=dict)
    sources: list[str] = Field(default_factory=list)

    @field_validator("x12")
    @classmethod
    def _check_x12(cls, x12: list[list[float]]) -> list[list[float]]:
        for i, triple in enumerate(x12):
            if len(triple) != 3:
                raise ValueError(
                    f"x12[{i}] must be exactly 3 odds [home,draw,away], got {len(triple)}")
            for label, odd in zip(("home", "draw", "away"), triple):
                _check_decimal_odds(odd, f"x12[{i}].{label}")
        return x12

    @field_validator("ou25")
    @classmethod
    def _check_ou25(cls, ou25: list[list[float]]) -> list[list[float]]:
        for i, pair in enumerate(ou25):
            if len(pair) != 2:
                raise ValueError(
                    f"ou25[{i}] must be exactly 2 odds [over,under], got {len(pair)}")
            for label, odd in zip(("over", "under"), pair):
                _check_decimal_odds(odd, f"ou25[{i}].{label}")
        return ou25

    @field_validator("cs")
    @classmethod
    def _check_cs(cls, cs: dict[str, float]) -> dict[str, float]:
        for key, odd in cs.items():
            if not _CS_KEY_RE.match(key):
                raise ValueError(f"cs key {key!r} must be 'h-a' (e.g. '2-1')")
            _check_decimal_odds(odd, f"cs[{key!r}]")
        return cs

    @model_validator(mode="after")
    def _no_unsourced_odds(self) -> "MarketData":
        if self.x12 and not self.sources:
            raise ValueError(
                "x12 odds present but sources is empty — no unsourced odds allowed")
        return self


class TeamRating(BaseModel):
    """Per-team ratings (overlaid onto TEAM at runtime)."""
    elo: Optional[int] = None
    fifa: Optional[int] = None
    stale: bool = False
    gf: int = 0
    ga: int = 0
    gp: int = 0
    sources: list[str] = Field(default_factory=list)


class TeamRatings(BaseModel):
    """A mapping of team name -> TeamRating. Wraps a dict for validation."""
    teams: dict[str, TeamRating]


class EvidenceFact(BaseModel):
    """One cited statement about a team in a match — the acquired evidence ledger row.

    Compatible with `build_packet`'s `facts` rows (which also carry `evidence`); the
    extra fields build_packet needs are accepted on the raw dict, here we lock the
    provenance-critical fields.
    """
    match_id: str
    team: str
    statement: str
    url: str
    publisher: str
    retrieved_at: str
    source_type: SourceType

    # Optional STRUCTURED detail for richer match intelligence (goals, stats,
    # positioning). All default-empty so legacy prose facts stay valid, and all are
    # LENIENT strings/lists so one odd value (e.g. minute "34+2") can never sink the
    # whole ledger (validate_evidence_list is atomic). A fact stays cited prose AND
    # carries machine-readable detail when the agent can supply it.
    category: Optional[str] = None         # goal | stat | positioning | injury | style | form | roster
    match_ref: Optional[str] = None        # which match: id, 'recent', or 'upcoming'
    match_date: Optional[str] = None       # YYYY-MM-DD of the match the fact describes
    players: list[str] = Field(default_factory=list)  # players named in the fact
    minute: Optional[str] = None           # goal/event minute, e.g. "34" or "90+2"
    metric: Optional[str] = None           # xg | possession_pct | shots | shots_on_target | ...
    value: Optional[str] = None            # the metric's value, e.g. "2.4" or "61%"


def validate_market(payload: dict) -> MarketData:
    """Validate an acquired market payload. Raises pydantic ValidationError on breach."""
    return MarketData(**payload)


def validate_ratings(payload: dict) -> TeamRatings:
    """Validate an acquired team-ratings mapping (name -> rating dict).

    Accepts either {'teams': {...}} or a bare {name: rating} mapping.
    Raises pydantic ValidationError on breach.
    """
    if "teams" in payload and isinstance(payload.get("teams"), dict):
        return TeamRatings(**payload)
    return TeamRatings(teams=payload)


def validate_evidence_list(items: list[dict]) -> list[EvidenceFact]:
    """Validate a list of acquired evidence facts. Raises on any malformed row."""
    return [EvidenceFact(**item) for item in items]
