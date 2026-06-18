"""Team-context COVERAGE GATE (RFC_TEAM_CONTEXT_DATASET.md section 8).

This is the deterministic gate that decides, per upcoming match and per team,
whether the structured team-context dataset is rich enough for recursive scouts
to make *confident qualitative adjustments* — or whether the match must be
labelled **data-poor** so scouts back off.

RFC section 8 lists the gates the source-coverage report must include, per team:

  * `player_profile` rows for the likely starters;
  * a coach profile;
  * at least one current schema row;
  * current availability rows for the key nodes;
  * a probable or confirmed lineup;
  * at least two play patterns;
  * recent form includes lineup context (or is marked weak);
  * historical opponent-style relevance is known (or marked unknown).

And the decisive rule (RFC section 8, last paragraph):

  > If a team lacks probable lineup, availability for key nodes, or play
  > patterns, recursive scouting should label the match as data-poor and avoid
  > confident qualitative adjustments.

So `data_poor` is True iff ANY of these three is missing:

  1. a probable OR confirmed lineup;
  2. availability for the key nodes;
  3. play patterns (the RFC requires >= 2 — fewer than two leaves the team
     without the play-dependency layer that makes the dataset decision-useful).

This module owns NO web/IO and never fabricates: it only reads already-loaded,
already-validated rows from a :class:`wcbolao.team_context.store.TeamContextDataset`
and emits derived `team_context_coverage` rows. Each derived row CITES the
upstream row ids it consulted (RFC Constraints: derived rows cite upstream row
ids) and is validated through the `team_context_coverage` contract model.

"Key nodes" for a team are the union of:
  * players flagged `is_key_node` in the chosen (probable/confirmed) lineup; and
  * `core_player_ids` of that team's play patterns,
because both are the play-dependency nodes RFC sections 2/8 care about. A node
"has current availability" when an `availability_snapshot` row exists for it in
*this* match. If a team has no identifiable key nodes at all (no lineup key
flags and no play-pattern core players), key-node availability is treated as
MISSING — there is nothing to confirm, which is itself a data-poor signal.
"""
from __future__ import annotations

from typing import Dict, List, Optional

from wcbolao.team_context.contracts import (
    TeamContextCoverage,
    validate_team_context_coverage,
)
from wcbolao.team_context.store import TeamContextDataset, _row_id

# Lineup types that count as a usable forward-looking lineup for the gate
# (RFC section 8: "a probable or confirmed lineup"). A purely `historical`
# lineup does NOT satisfy the upcoming-match gate.
_FORWARD_LINEUP_TYPES = frozenset({"probable", "confirmed"})

# RFC section 8: "at least two play patterns".
_MIN_PLAY_PATTERNS = 2


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def _is_forward_lineup(lineup: Optional[dict]) -> bool:
    """True iff `lineup` exists and is a probable/confirmed (forward) lineup."""
    if not lineup:
        return False
    return str(lineup.get("lineup_type")) in _FORWARD_LINEUP_TYPES


def _likely_starter_ids(lineup: Optional[dict]) -> List[str]:
    """player_ids of the likely starters = the players listed in the lineup.

    Returns [] when there is no usable lineup (the caller then records that the
    starter player_profile gate cannot be satisfied).
    """
    if not lineup:
        return []
    out: List[str] = []
    for p in lineup.get("players", []) or []:
        if isinstance(p, dict) and p.get("player_id"):
            out.append(str(p["player_id"]))
    return out


def _key_node_ids(lineup: Optional[dict], play_patterns: List[dict]) -> List[str]:
    """The team's key nodes = lineup `is_key_node` players + play-pattern core players.

    Order-stable, de-duplicated. These are the players whose availability the
    coverage gate requires (RFC section 8 "current availability rows for key
    nodes").
    """
    seen: set[str] = set()
    out: List[str] = []

    def _add(pid: object) -> None:
        if not pid:
            return
        s = str(pid)
        if s not in seen:
            seen.add(s)
            out.append(s)

    if lineup:
        for p in lineup.get("players", []) or []:
            if isinstance(p, dict) and p.get("is_key_node"):
                _add(p.get("player_id"))

    for pat in play_patterns:
        for pid in pat.get("core_player_ids", []) or []:
            _add(pid)

    return out


def _available_player_ids(availability_rows: List[dict]) -> set[str]:
    """Set of player_ids that have an availability_snapshot row for this match."""
    return {
        str(a["player_id"])
        for a in availability_rows
        if isinstance(a, dict) and a.get("player_id") is not None
    }


def _team_has_recent_lineup_context(
    dataset: TeamContextDataset, team_id: str
) -> bool:
    """True iff the team has >=1 `match_lineup_context` row (recent form w/ lineups).

    RFC section 8: "recent form includes lineup context or is marked weak". When
    no such row exists the gate is False and the coverage row's notes flag it; it
    does NOT (by itself) force data_poor.
    """
    tid = str(team_id)
    for r in dataset.all_rows("match_lineup_context"):
        if str(r.get("team_id")) == tid:
            return True
    return False


def _team_opponent_style_known(
    dataset: TeamContextDataset, team_id: str
) -> bool:
    """True iff opponent-style relevance is *known* for this team.

    RFC section 8: "historical opponent-style relevance is known or marked
    unknown". A row whose `row_status` / `opponent_roster_strength` is 'unknown'
    is the dataset *explicitly* marking it unknown, which does not count as
    "known". Any opponent_style_context row that is not so marked counts.
    """
    tid = str(team_id)
    for r in dataset.all_rows("opponent_style_context"):
        if str(r.get("team_id")) != tid:
            continue
        if str(r.get("row_status")) == "unknown":
            continue
        if str(r.get("opponent_roster_strength")) == "unknown":
            continue
        return True
    return False


# --------------------------------------------------------------------------- #
# per-team coverage
# --------------------------------------------------------------------------- #
def coverage_for_team(
    dataset: TeamContextDataset, match_id: str, team_id: str
) -> TeamContextCoverage:
    """Compute the RFC section-8 coverage row for one team in one match.

    Reads only already-validated rows from `dataset`. Returns a validated
    `TeamContextCoverage` model. The row cites every upstream row id it
    consulted so the derived artifact is traceable (RFC Constraints).
    """
    mid, tid = str(match_id), str(team_id)
    upstream: List[str] = []
    notes: List[str] = []

    # ---- gather the relevant rows --------------------------------------- #
    lineup = dataset.lineup(mid, tid)
    play_patterns = dataset.play_patterns(tid)
    availability_rows = dataset.availability(mid, tid)
    coach = dataset.coach(tid)
    schema = dataset.schema(tid)

    # cite upstream rows we actually looked at
    if lineup is not None:
        upstream.append(_row_id("lineup_snapshot", lineup))
    for pat in play_patterns:
        upstream.append(_row_id("play_pattern", pat))
    for a in availability_rows:
        upstream.append(_row_id("availability_snapshot", a))
    if coach is not None:
        upstream.append(_row_id("coach_profile", coach))
    if schema is not None:
        upstream.append(_row_id("team_schema", schema))

    # ---- gate: probable/confirmed lineup -------------------------------- #
    has_lineup = _is_forward_lineup(lineup)
    if not has_lineup:
        if lineup is None:
            notes.append("no lineup_snapshot for this match")
        else:
            notes.append(
                f"lineup_type={lineup.get('lineup_type')!r} is not "
                "probable/confirmed")

    # ---- gate: player_profile rows for likely starters ------------------ #
    starter_ids = _likely_starter_ids(lineup if has_lineup else None)
    missing_profiles = [pid for pid in starter_ids if not dataset.has_player(pid)]
    if not has_lineup:
        # no usable lineup => no identifiable likely starters to confirm
        has_starter_profiles = False
        notes.append("no probable/confirmed lineup => cannot confirm "
                     "player_profiles for likely starters")
    elif not starter_ids:
        has_starter_profiles = False
        notes.append("lineup lists no players")
    elif missing_profiles:
        has_starter_profiles = False
        notes.append("missing player_profile for likely starters: "
                     + ", ".join(sorted(missing_profiles)))
    else:
        has_starter_profiles = True
        for pid in starter_ids:
            prof = dataset.player_profile(pid)
            if prof is not None:
                upstream.append(_row_id("player_profile", prof))

    # ---- gate: coach profile -------------------------------------------- #
    has_coach = coach is not None
    if not has_coach:
        notes.append("no coach_profile")

    # ---- gate: >=1 current schema row ----------------------------------- #
    has_schema = schema is not None
    if not has_schema:
        notes.append("no team_schema")

    # ---- gate: >=2 play patterns ---------------------------------------- #
    has_two_patterns = len(play_patterns) >= _MIN_PLAY_PATTERNS
    if not has_two_patterns:
        notes.append(
            f"only {len(play_patterns)} play_pattern row(s) "
            f"(need >= {_MIN_PLAY_PATTERNS})")

    # ---- gate: current availability for key nodes ----------------------- #
    key_nodes = _key_node_ids(lineup if has_lineup else None, play_patterns)
    covered = _available_player_ids(availability_rows)
    if not key_nodes:
        # nothing to confirm — no key nodes identified at all
        has_key_node_availability = False
        notes.append("no key nodes identified (no lineup key flags, no "
                     "play-pattern core players) => cannot confirm key-node "
                     "availability")
    else:
        missing_avail = [pid for pid in key_nodes if pid not in covered]
        has_key_node_availability = not missing_avail
        if missing_avail:
            notes.append("missing availability for key nodes: "
                         + ", ".join(sorted(missing_avail)))

    # ---- gate: recent form lineup context ------------------------------- #
    has_recent_form_lineup = _team_has_recent_lineup_context(dataset, tid)
    if not has_recent_form_lineup:
        notes.append("no match_lineup_context (recent form lacks lineups)")
    else:
        for r in dataset.all_rows("match_lineup_context"):
            if str(r.get("team_id")) == tid:
                upstream.append(_row_id("match_lineup_context", r))

    # ---- gate: opponent-style relevance known --------------------------- #
    opp_style_known = _team_opponent_style_known(dataset, tid)
    if not opp_style_known:
        notes.append("opponent-style relevance unknown/absent")
    else:
        for r in dataset.all_rows("opponent_style_context"):
            if str(r.get("team_id")) == tid:
                upstream.append(_row_id("opponent_style_context", r))

    # ---- DATA-POOR decision (RFC section 8 last paragraph) -------------- #
    # data_poor iff: no probable/confirmed lineup OR no key-node availability OR
    # play patterns missing (< 2).
    data_poor_reasons: List[str] = []
    if not has_lineup:
        data_poor_reasons.append("no probable/confirmed lineup")
    if not has_key_node_availability:
        data_poor_reasons.append("no availability for key nodes")
    if not has_two_patterns:
        data_poor_reasons.append("missing play patterns (need >= 2)")
    data_poor = bool(data_poor_reasons)
    if data_poor:
        notes.append("DATA-POOR: " + "; ".join(data_poor_reasons))

    payload: Dict[str, object] = {
        "match_id": mid,
        "team_id": tid,
        "has_player_profiles_for_starters": has_starter_profiles,
        "has_coach_profile": has_coach,
        "has_current_schema": has_schema,
        "has_key_node_availability": has_key_node_availability,
        "has_probable_or_confirmed_lineup": has_lineup,
        "has_two_play_patterns": has_two_patterns,
        "recent_form_has_lineup_context": has_recent_form_lineup,
        "opponent_style_relevance_known": opp_style_known,
        "data_poor": data_poor,
        "notes": " | ".join(notes),
        # de-duplicate upstream ids, order-stable
        "upstream_row_ids": list(dict.fromkeys(upstream)),
    }
    return validate_team_context_coverage(payload)


# --------------------------------------------------------------------------- #
# public entry point
# --------------------------------------------------------------------------- #
def team_context_coverage(
    dataset: TeamContextDataset,
    match_id: str,
    home_team_id: str,
    away_team_id: str,
) -> List[TeamContextCoverage]:
    """RFC section-8 coverage gate for one upcoming match: one row per team.

    Returns ``[home_coverage_row, away_coverage_row]`` as validated
    ``TeamContextCoverage`` models. A row's ``data_poor`` flag is True when the
    team lacks a probable/confirmed lineup, key-node availability, or play
    patterns — i.e. when recursive scouts must avoid confident qualitative
    adjustments for that side (RFC section 8).
    """
    return [
        coverage_for_team(dataset, match_id, home_team_id),
        coverage_for_team(dataset, match_id, away_team_id),
    ]


__all__ = [
    "team_context_coverage",
    "coverage_for_team",
]
