"""Typed contracts for the TEAM CONTEXT dataset (RFC_TEAM_CONTEXT_DATASET.md).

These pydantic v2 models are the deterministic schema gate between loose football
prose and the durable, structured team-context dataset that scouts adjudicate.
They mirror the acquisition-contracts pattern in `wcbolao.acquire.contracts`:
controlled vocabularies (enums), required-field enforcement, and validators that
REJECT fabrication — most importantly the rule that every non-derived row must
cite at least one `source_id` unless its `row_status` is `unknown`.

Row types implemented (RFC section 2):

  input (under data/team_context/<rowtype>.jsonl):
    team_identity, coach_profile, player_profile, availability_snapshot,
    lineup_snapshot, team_schema, play_pattern, match_lineup_context,
    opponent_style_context
  derived (under artifacts/feature_store/<rowtype>.jsonl):
    roster_continuity, team_context_coverage

Semantic checks (RFC section 10):
  * role_fit must be in its enum;
  * availability status must be in its enum;
  * continuity_score in [0, 1];
  * play_pattern_preservation in [0, 1];
  * key_node_overlap <= starter_overlap is NOT enforced (RFC says it is not
    always true).

This module owns no I/O. It only defines schemas + `validate_<rowtype>` helpers.
"""
from __future__ import annotations

from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field, field_validator, model_validator


# --------------------------------------------------------------------------- #
# Controlled vocabularies (CRITICAL ENUMS). All allow an explicit "unknown".   #
# --------------------------------------------------------------------------- #
class AvailabilityStatus(str, Enum):
    available = "available"
    doubtful = "doubtful"
    minutes_managed = "minutes_managed"
    suspended = "suspended"
    injured = "injured"
    omitted = "omitted"
    unknown = "unknown"


class ExpectedMinutesBand(str, Enum):
    zero = "0"
    low = "1-30"
    mid = "31-60"
    high = "61-90"
    unknown = "unknown"


class RoleFit(str, Enum):
    natural = "natural"
    acceptable = "acceptable"
    makeshift = "makeshift"
    unknown = "unknown"


class LineupType(str, Enum):
    confirmed = "confirmed"
    probable = "probable"
    historical = "historical"


class PlayPhase(str, Enum):
    build_up = "build_up"
    chance_creation = "chance_creation"
    transition = "transition"
    press = "press"
    set_piece = "set_piece"
    rest_defense = "rest_defense"


class Fragility(str, Enum):
    low = "low"
    medium = "medium"
    high = "high"


class RowStatus(str, Enum):
    confirmed = "confirmed"
    probable = "probable"
    inferred = "inferred"
    stale = "stale"
    unknown = "unknown"


class OpponentRosterStrength(str, Enum):
    full = "full"
    rotated = "rotated"
    weakened = "weakened"
    unknown = "unknown"


# --------------------------------------------------------------------------- #
# Shared base: provenance + freshness for non-derived rows.                    #
# --------------------------------------------------------------------------- #
def _check_unit_interval(value: float, where: str) -> float:
    """Raise unless `value` is a number in the closed interval [0, 1]."""
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise ValueError(f"{where}: must be numeric, got {value!r}")
    v = float(value)
    if v < 0.0 or v > 1.0:
        raise ValueError(f"{where}: {v} must be in [0, 1]")
    return v


class _SourcedRow(BaseModel):
    """Common provenance gate for every NON-derived input row.

    RFC section 4 requires source_ids/retrieved_at/freshness/confidence/row_status
    on each row. RFC section 10 + Constraints require: every row cites at least one
    source id UNLESS row_status == unknown (acquisition that finds nothing must emit
    row_status=unknown / low confidence, never invented data).
    """

    source_ids: list[str] = Field(default_factory=list)
    retrieved_at: Optional[str] = None
    freshness: Optional[str] = None
    confidence: float = 0.0
    row_status: RowStatus = RowStatus.unknown

    @field_validator("confidence")
    @classmethod
    def _check_confidence(cls, v: float) -> float:
        return _check_unit_interval(v, "confidence")

    @model_validator(mode="after")
    def _require_source_unless_unknown(self) -> "_SourcedRow":
        if self.row_status != RowStatus.unknown and not self.source_ids:
            raise ValueError(
                "non-derived row with row_status="
                f"{self.row_status.value!r} must cite at least one source_id "
                "(only row_status='unknown' rows may be unsourced)")
        return self


# --------------------------------------------------------------------------- #
# Input row models (RFC section 2).                                            #
# --------------------------------------------------------------------------- #
class TeamIdentity(_SourcedRow):
    """One row per national team."""

    team_id: str
    team_name: str
    fifa_code: str
    confederation: str


class CoachProfile(_SourcedRow):
    """One row per current coach/trainer context."""

    team_id: str
    coach_name: str
    coach_id: Optional[str] = None
    tenure_start: str
    preferred_formations: list[str]
    pressing_preference: str
    build_up_preference: str
    defensive_block_preference: str
    rotation_tendency: str


class PlayerProfile(_SourcedRow):
    """One row per player. The identity anchor every other row references."""

    player_id: str
    player_name: str
    team_id: str
    club: str
    natural_positions: list[str]
    secondary_positions: list[str] = Field(default_factory=list)
    footedness: str
    age: int
    role_tags: list[str] = Field(default_factory=list)


class AvailabilitySnapshot(_SourcedRow):
    """One row per player per match/slate."""

    match_id: str
    player_id: str
    team_id: str
    status: AvailabilityStatus
    expected_minutes_band: ExpectedMinutesBand
    evidence_timestamp: str


class LineupPlayer(BaseModel):
    """A single player entry inside a lineup_snapshot.players list."""

    player_id: str
    shirt_name: str
    natural_position: str
    deployed_position: str
    deployed_role: str
    side_zone: str
    is_key_node: bool
    role_fit: RoleFit


class LineupSnapshot(_SourcedRow):
    """One row per team per match. Key row type for detecting role distortion."""

    match_id: str
    team_id: str
    lineup_type: LineupType
    formation: str
    players: list[LineupPlayer]
    timestamp: str


class TeamSchema(_SourcedRow):
    """One row per team tactical schema."""

    team_id: str
    schema_id: str
    formation_family: str
    in_possession_shape: str
    out_of_possession_shape: str
    pressing_height: str
    tempo: str
    chance_creation_modes: list[str]
    defensive_risk_modes: list[str]
    set_piece_profile: str


class PlayPattern(_SourcedRow):
    """One row per recurring team play."""

    team_id: str
    play_id: str
    play_name: str
    phase: PlayPhase
    description: str
    core_player_ids: list[str]
    supporting_player_ids: list[str] = Field(default_factory=list)
    required_roles: list[str] = Field(default_factory=list)
    fragility: Fragility
    failure_mode: str


class MatchLineupContext(_SourcedRow):
    """One row per completed match per team."""

    historical_match_id: str
    team_id: str
    opponent_team_id: str
    date: str
    competition: str
    actual_result: str
    # xG is OPTIONAL and defaults to None ("not sourced"). A real 0.0 is vanishingly
    # rare for a completed match, so writing 0.0 as a stand-in for "unknown" is a
    # fabrication smell (see RFC Constraints / NO FABRICATION). Honest acquisition
    # emits null here unless it sourced a real xG (ESPN expectedGoals / StatsBomb /
    # a cited stats page); wcbolao.acquire.xg backfills real values where it can.
    xg_for: Optional[float] = None
    xg_against: Optional[float] = None
    formation: str
    starter_player_ids: list[str]
    sub_player_ids: list[str] = Field(default_factory=list)
    key_node_status: dict[str, str] = Field(default_factory=dict)


class OpponentStyleContext(_SourcedRow):
    """One row per historical opponent."""

    team_id: str
    opponent_team_id: str
    match_id: str
    opponent_style_tags: list[str]
    opponent_strength_band: str
    opponent_roster_strength: OpponentRosterStrength
    style_similarity_to_next_opponent: float

    @field_validator("style_similarity_to_next_opponent")
    @classmethod
    def _check_similarity(cls, v: float) -> float:
        return _check_unit_interval(v, "style_similarity_to_next_opponent")


# --------------------------------------------------------------------------- #
# Derived row models (RFC section 2; materialized under feature_store).        #
# Derived rows cite UPSTREAM row ids (not external source ids).                #
# --------------------------------------------------------------------------- #
class RosterContinuity(BaseModel):
    """Derived bridge from data quality to probability adjustment.

    Computed deterministically; cites the upstream row ids it was derived from.
    """

    match_id: str
    team_id: str
    historical_match_id: str
    starter_overlap: float
    key_node_overlap: float
    role_fit_delta: float
    formation_similarity: float
    play_pattern_preservation: float
    continuity_score: float
    notes: str = ""
    upstream_row_ids: list[str] = Field(default_factory=list)

    @field_validator("continuity_score")
    @classmethod
    def _check_continuity(cls, v: float) -> float:
        return _check_unit_interval(v, "continuity_score")

    @field_validator("play_pattern_preservation")
    @classmethod
    def _check_pattern_preservation(cls, v: float) -> float:
        return _check_unit_interval(v, "play_pattern_preservation")

    @field_validator("starter_overlap")
    @classmethod
    def _check_starter_overlap(cls, v: float) -> float:
        return _check_unit_interval(v, "starter_overlap")

    @field_validator("key_node_overlap")
    @classmethod
    def _check_key_node_overlap(cls, v: float) -> float:
        # In [0, 1] for validity, but deliberately NOT constrained to be
        # <= starter_overlap (RFC section 10: that is not always true).
        return _check_unit_interval(v, "key_node_overlap")

    @field_validator("formation_similarity")
    @classmethod
    def _check_formation_similarity(cls, v: float) -> float:
        return _check_unit_interval(v, "formation_similarity")


class TeamContextCoverage(BaseModel):
    """Derived coverage row per upcoming match (RFC section 8).

    Records which team-context gates are satisfied for each side so recursive
    scouting can label a match data-poor. Cites the upstream row ids consulted.
    """

    match_id: str
    team_id: str
    has_player_profiles_for_starters: bool
    has_coach_profile: bool
    has_current_schema: bool
    has_key_node_availability: bool
    has_probable_or_confirmed_lineup: bool
    has_two_play_patterns: bool
    recent_form_has_lineup_context: bool
    opponent_style_relevance_known: bool
    data_poor: bool
    notes: str = ""
    upstream_row_ids: list[str] = Field(default_factory=list)


# --------------------------------------------------------------------------- #
# validate_<rowtype>(payload) -> Model  (raise on violation)                   #
# --------------------------------------------------------------------------- #
def validate_team_identity(payload: dict) -> TeamIdentity:
    return TeamIdentity(**payload)


def validate_coach_profile(payload: dict) -> CoachProfile:
    return CoachProfile(**payload)


def validate_player_profile(payload: dict) -> PlayerProfile:
    return PlayerProfile(**payload)


def validate_availability_snapshot(payload: dict) -> AvailabilitySnapshot:
    return AvailabilitySnapshot(**payload)


def validate_lineup_snapshot(payload: dict) -> LineupSnapshot:
    return LineupSnapshot(**payload)


def validate_team_schema(payload: dict) -> TeamSchema:
    return TeamSchema(**payload)


def validate_play_pattern(payload: dict) -> PlayPattern:
    return PlayPattern(**payload)


def validate_match_lineup_context(payload: dict) -> MatchLineupContext:
    return MatchLineupContext(**payload)


def validate_opponent_style_context(payload: dict) -> OpponentStyleContext:
    return OpponentStyleContext(**payload)


def validate_roster_continuity(payload: dict) -> RosterContinuity:
    return RosterContinuity(**payload)


def validate_team_context_coverage(payload: dict) -> TeamContextCoverage:
    return TeamContextCoverage(**payload)
