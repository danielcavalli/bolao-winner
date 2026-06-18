"""Deterministic DERIVED features over the team-context dataset.

RFC_TEAM_CONTEXT_DATASET.md sections 2 (``roster_continuity``) and 6 (derived
features). This module is the "first pass" the RFC asks deterministic code to
compute BEFORE recursive LMs run: scouts and posterior fusion read these
structured numbers instead of re-deriving football context from prose. LMs may
explain or challenge them, but the deterministic code owns the first answer.

What this module computes
-------------------------

* :func:`compute_roster_continuity` — the RFC section-2 ``roster_continuity``
  bridge for one (match_id, team_id, historical_match_id) triple, plus the
  section-6 availability-conditioned scores:

    - ``starter_overlap``                  (probable starters vs historical)
    - ``key_node_overlap``                 (key-node starters vs historical)
    - ``role_fit_delta``                   (role distortion vs historical)
    - ``formation_similarity``             (probable vs historical formation)
    - ``play_pattern_preservation``        (core play-pattern players preserved)
    - ``continuity_score``                 (aggregate in [0, 1])
    - ``creator_availability_score``       (section 6)
    - ``defensive_spine_availability_score``
    - ``set_piece_threat_preservation``
    - ``transition_threat_preservation``
    - ``notes``

* :func:`build_continuity_rows` — for an upcoming match, validate one
  ``roster_continuity`` row per (team, historical_match) pair against
  :mod:`wcbolao.team_context.contracts` and return the validated dicts, each
  citing the UPSTREAM row ids it was derived from (RFC Constraints: derived rows
  cite upstream row ids, never external source ids).

Design rules honoured
----------------------

* No I/O, no network: pure functions over an in-memory
  :class:`wcbolao.team_context.store.TeamContextDataset`.
* No fabrication: when the inputs are missing (no probable lineup, no historical
  lineup, no play patterns, an injured/absent core player) the scores degrade
  toward 0 and ``notes`` records WHY — we never invent players or roles.
* Every output number is clamped into the closed interval ``[0, 1]`` so the
  contracts validator accepts it.
* Availability is read from ``availability_snapshot`` AND from the lineup's own
  membership: a core player who is injured/suspended/omitted (or simply absent
  from the probable lineup) drags the relevant section-6 score below 1.
"""
from __future__ import annotations

from typing import Iterable, List, Optional, Sequence

from wcbolao.team_context.store import (
    TeamContextDataset,
    _row_id,  # stable upstream-citation id, shared with the store/validator
)
from wcbolao.team_context.contracts import validate_roster_continuity


# --------------------------------------------------------------------------- #
# availability semantics (RFC critical enums)                                  #
# --------------------------------------------------------------------------- #
# Statuses under which a player still contributes a play pattern / starting role.
# "minutes_managed" and "doubtful" are partial: present but degraded.
_AVAILABLE = {"available"}
_PARTIAL = {"doubtful", "minutes_managed"}
_ABSENT = {"suspended", "injured", "omitted"}
# "unknown" -> treated as partial (we do not assert availability we cannot see).
_PARTIAL_WEIGHT = 0.5
_UNKNOWN_WEIGHT = 0.5

# Phases whose core players feed each section-6 score (RFC sections 6 + 2).
_CREATOR_PHASES = {"chance_creation", "build_up"}
_SET_PIECE_PHASES = {"set_piece"}
_TRANSITION_PHASES = {"transition"}
# Defensive spine: out-of-possession phases.
_DEFENSIVE_PHASES = {"press", "rest_defense"}

# role_fit -> numeric quality (RFC section 6 natural/deployed role fit).
_ROLE_FIT_SCORE = {
    "natural": 1.0,
    "acceptable": 0.7,
    "makeshift": 0.3,
    "unknown": 0.5,
}


def _clamp01(x: float) -> float:
    """Clamp into the closed unit interval the contracts validator requires."""
    if x != x:  # NaN guard
        return 0.0
    if x < 0.0:
        return 0.0
    if x > 1.0:
        return 1.0
    return float(x)


# --------------------------------------------------------------------------- #
# small dataset readers (tolerant of missing rows)                             #
# --------------------------------------------------------------------------- #
def _lineup_of_type(
    dataset: TeamContextDataset, match_id: str, team_id: str,
    types: Sequence[str],
) -> Optional[dict]:
    """Return a lineup_snapshot for (match, team) matching one of ``types``.

    ``dataset.lineup`` already prefers confirmed>probable>historical; here we
    instead need a SPECIFIC family (e.g. the historical lineup), so we scan.
    """
    mid, tid = str(match_id), str(team_id)
    want = set(types)
    cands = [
        r for r in dataset.all_rows("lineup_snapshot")
        if str(r.get("match_id")) == mid
        and str(r.get("team_id")) == tid
        and str(r.get("lineup_type")) in want
    ]
    if not cands:
        return None
    # freshest first by timestamp string (lexicographic ISO order is chronological)
    cands.sort(key=lambda r: str(r.get("timestamp") or ""), reverse=True)
    return cands[0]


def _probable_lineup(dataset: TeamContextDataset, match_id: str, team_id: str) -> Optional[dict]:
    """The forward-looking lineup for the upcoming match (confirmed or probable)."""
    return _lineup_of_type(dataset, match_id, team_id, ("confirmed", "probable"))


def _historical_lineup(
    dataset: TeamContextDataset, historical_match_id: str, team_id: str,
) -> Optional[dict]:
    """The lineup used in the historical match (any type, prefer 'historical')."""
    hist = _lineup_of_type(dataset, historical_match_id, team_id, ("historical",))
    if hist is not None:
        return hist
    # fall back to whatever lineup we have for that match/team
    return dataset.lineup(historical_match_id, team_id)


def _starter_ids(lineup: Optional[dict]) -> List[str]:
    if not lineup:
        return []
    out: List[str] = []
    for p in lineup.get("players", []) or []:
        pid = p.get("player_id") if isinstance(p, dict) else None
        if pid:
            out.append(str(pid))
    return out


def _key_node_ids(lineup: Optional[dict]) -> List[str]:
    if not lineup:
        return []
    out: List[str] = []
    for p in lineup.get("players", []) or []:
        if isinstance(p, dict) and p.get("is_key_node") and p.get("player_id"):
            out.append(str(p["player_id"]))
    return out


def _role_fit_by_player(lineup: Optional[dict]) -> dict[str, str]:
    out: dict[str, str] = {}
    if not lineup:
        return out
    for p in lineup.get("players", []) or []:
        if isinstance(p, dict) and p.get("player_id"):
            out[str(p["player_id"])] = str(p.get("role_fit") or "unknown")
    return out


def _availability_index(
    dataset: TeamContextDataset, match_id: str, team_id: str,
) -> dict[str, str]:
    """player_id -> availability status for (match, team)."""
    out: dict[str, str] = {}
    for r in dataset.availability(match_id, team_id):
        pid = r.get("player_id")
        if pid is not None:
            out[str(pid)] = str(r.get("status") or "unknown")
    return out


# --------------------------------------------------------------------------- #
# overlap / similarity primitives                                             #
# --------------------------------------------------------------------------- #
def _overlap(now: Iterable[str], hist: Iterable[str]) -> float:
    """Fraction of historical members preserved in the current set.

    Asymmetric on purpose: continuity asks "how much of what made the historical
    form is still here", so the denominator is the historical set. Empty
    historical set -> 0.0 (we cannot claim continuity we cannot measure).
    """
    hist_set = {str(x) for x in hist}
    if not hist_set:
        return 0.0
    now_set = {str(x) for x in now}
    return _clamp01(len(hist_set & now_set) / len(hist_set))


def _formation_similarity(now: Optional[str], hist: Optional[str]) -> float:
    """Similarity of two formation strings like '4-3-3' vs '4-2-3-1'.

    Exact match -> 1.0. Otherwise compare the per-line player counts as a
    fraction of matched lines; unparseable / missing -> 0.5 (unknown, not 0).
    """
    if not now or not hist:
        return 0.5
    n, h = str(now).strip(), str(hist).strip()
    if n == h:
        return 1.0
    try:
        nl = [int(x) for x in n.replace(" ", "").split("-") if x != ""]
        hl = [int(x) for x in h.replace(" ", "").split("-") if x != ""]
    except ValueError:
        return 0.5
    if not nl or not hl:
        return 0.5
    # align by line; matched lines / max line count, plus a same-total bonus.
    matched = sum(1 for a, b in zip(nl, hl) if a == b)
    base = matched / max(len(nl), len(hl))
    if sum(nl) == sum(hl):  # same number of outfield players -> related shape
        base = max(base, 0.5)
    return _clamp01(base)


# --------------------------------------------------------------------------- #
# section-6 availability-conditioned scores                                   #
# --------------------------------------------------------------------------- #
def _player_weight(status: str, in_lineup: bool, lineup_known: bool) -> float:
    """Availability weight in [0, 1] for one core player.

    Combines the explicit availability status with lineup membership: a player
    who is 'available' but NOT in the probable lineup is still only partially
    counted (the play loses its node), and an absent status zeroes the node.
    """
    s = (status or "unknown").lower()
    if s in _ABSENT:
        return 0.0
    if s in _AVAILABLE:
        base = 1.0
    elif s in _PARTIAL:
        base = _PARTIAL_WEIGHT
    else:  # unknown
        base = _UNKNOWN_WEIGHT
    # If we know the lineup and the player is missing from it, the node is gone
    # for this match regardless of a generic "available" status.
    if lineup_known and not in_lineup:
        return 0.0
    return base


def _phase_availability_score(
    dataset: TeamContextDataset,
    match_id: str,
    team_id: str,
    phases: set[str],
    avail: dict[str, str],
    starters: set[str],
    lineup_known: bool,
) -> Optional[float]:
    """Mean availability weight of the core players of patterns in ``phases``.

    Returns None when the team has NO play pattern in those phases (the caller
    decides how to encode "we cannot measure this" — RFC: no fabrication).
    """
    core_players: List[str] = []
    for pat in dataset.play_patterns(team_id):
        if str(pat.get("phase")) in phases:
            for pid in pat.get("core_player_ids", []) or []:
                if pid:
                    core_players.append(str(pid))
    if not core_players:
        return None
    weights = [
        _player_weight(avail.get(pid, "unknown"), pid in starters, lineup_known)
        for pid in core_players
    ]
    return _clamp01(sum(weights) / len(weights))


# --------------------------------------------------------------------------- #
# main: compute_roster_continuity                                             #
# --------------------------------------------------------------------------- #
def compute_roster_continuity(
    dataset: TeamContextDataset,
    match_id: str,
    team_id: str,
    historical_match_id: str,
) -> dict:
    """Compute the RFC section-2 + section-6 derived features for one triple.

    Returns a plain dict with every numeric field clamped to ``[0, 1]`` plus a
    human-readable ``notes`` string and the ``upstream_row_ids`` consulted.
    Missing inputs degrade scores toward 0 and are recorded in ``notes`` — this
    function never fabricates players, roles, or patterns.
    """
    notes: List[str] = []
    upstream: List[str] = []

    probable = _probable_lineup(dataset, match_id, team_id)
    historical = _historical_lineup(dataset, historical_match_id, team_id)
    avail = _availability_index(dataset, match_id, team_id)
    patterns = dataset.play_patterns(team_id)

    if probable is not None:
        upstream.append(_row_id("lineup_snapshot", probable))
    else:
        notes.append("no probable/confirmed lineup for upcoming match")
    if historical is not None:
        upstream.append(_row_id("lineup_snapshot", historical))
    else:
        notes.append("no historical lineup for comparison match")
    for r in dataset.availability(match_id, team_id):
        upstream.append(_row_id("availability_snapshot", r))
    for pat in patterns:
        upstream.append(_row_id("play_pattern", pat))

    now_starters = _starter_ids(probable)
    hist_starters = _starter_ids(historical)
    now_set = set(now_starters)
    lineup_known = probable is not None

    # ---- starter / key-node overlap ------------------------------------- #
    starter_overlap = _overlap(now_starters, hist_starters)
    now_keys = set(_key_node_ids(probable))
    hist_keys = _key_node_ids(historical)
    key_node_overlap = _overlap(now_keys, hist_keys)
    if hist_starters and starter_overlap < 1.0:
        missing = sorted(set(hist_starters) - now_set)
        if missing:
            notes.append("starters lost vs historical: " + ", ".join(missing))

    # ---- role_fit_delta (role distortion vs historical) ------------------ #
    now_fit = _role_fit_by_player(probable)
    hist_fit = _role_fit_by_player(historical)
    shared = set(now_fit) & set(hist_fit)
    if shared:
        deltas = [
            abs(_ROLE_FIT_SCORE.get(now_fit[p], 0.5)
                - _ROLE_FIT_SCORE.get(hist_fit[p], 0.5))
            for p in shared
        ]
        role_fit_delta = _clamp01(sum(deltas) / len(deltas))
    else:
        role_fit_delta = 0.0
    if role_fit_delta > 0.0:
        notes.append(f"role-fit shift on shared starters: {role_fit_delta:.2f}")

    # ---- formation similarity ------------------------------------------- #
    formation_similarity = _formation_similarity(
        probable.get("formation") if probable else None,
        historical.get("formation") if historical else None,
    )

    # ---- play_pattern_preservation -------------------------------------- #
    # Fraction of play-pattern CORE players that are still present AND available
    # for the upcoming match. A broken creator node (injured / dropped) lowers it.
    all_core: List[str] = []
    for pat in patterns:
        for pid in pat.get("core_player_ids", []) or []:
            if pid:
                all_core.append(str(pid))
    if all_core:
        pp_weights = [
            _player_weight(avail.get(pid, "unknown"), pid in now_set, lineup_known)
            for pid in all_core
        ]
        play_pattern_preservation = _clamp01(sum(pp_weights) / len(pp_weights))
        broken = [
            pid for pid, w in zip(all_core, pp_weights) if w <= 0.0
        ]
        if broken:
            notes.append("play-pattern core nodes lost: " + ", ".join(sorted(set(broken))))
    else:
        play_pattern_preservation = 0.0
        notes.append("no play patterns for team -> pattern preservation 0")

    # ---- section-6 availability-conditioned scores ----------------------- #
    creator = _phase_availability_score(
        dataset, match_id, team_id, _CREATOR_PHASES, avail, now_set, lineup_known)
    spine = _phase_availability_score(
        dataset, match_id, team_id, _DEFENSIVE_PHASES, avail, now_set, lineup_known)
    set_piece = _phase_availability_score(
        dataset, match_id, team_id, _SET_PIECE_PHASES, avail, now_set, lineup_known)
    transition = _phase_availability_score(
        dataset, match_id, team_id, _TRANSITION_PHASES, avail, now_set, lineup_known)

    # No pattern in a phase -> we cannot measure it; encode as 0.5 (unknown,
    # not a false 1.0 claim of full strength) and note it.
    def _resolve(name: str, val: Optional[float]) -> float:
        if val is None:
            notes.append(f"no {name} play pattern -> score unknown (0.5)")
            return 0.5
        return val

    creator_availability_score = _resolve("creator", creator)
    defensive_spine_availability_score = _resolve("defensive-spine", spine)
    set_piece_threat_preservation = _resolve("set-piece", set_piece)
    transition_threat_preservation = _resolve("transition", transition)

    if creator is not None and creator_availability_score < 1.0:
        notes.append(f"creator availability degraded: {creator_availability_score:.2f}")

    # ---- continuity_score: weighted aggregate --------------------------- #
    # Weights emphasise WHO and WHICH PLAYS survived over raw formation strings.
    continuity_score = _clamp01(
        0.30 * starter_overlap
        + 0.25 * key_node_overlap
        + 0.25 * play_pattern_preservation
        + 0.10 * formation_similarity
        + 0.10 * (1.0 - role_fit_delta)
    )

    return {
        "match_id": str(match_id),
        "team_id": str(team_id),
        "historical_match_id": str(historical_match_id),
        "starter_overlap": starter_overlap,
        "key_node_overlap": key_node_overlap,
        "role_fit_delta": role_fit_delta,
        "formation_similarity": formation_similarity,
        "play_pattern_preservation": play_pattern_preservation,
        "creator_availability_score": creator_availability_score,
        "defensive_spine_availability_score": defensive_spine_availability_score,
        "set_piece_threat_preservation": set_piece_threat_preservation,
        "transition_threat_preservation": transition_threat_preservation,
        "continuity_score": continuity_score,
        "notes": "; ".join(notes),
        "upstream_row_ids": _dedup(upstream),
    }


def _dedup(items: Iterable[str]) -> List[str]:
    """Order-preserving de-duplication for upstream id citation."""
    seen: set[str] = set()
    out: List[str] = []
    for x in items:
        if x not in seen:
            seen.add(x)
            out.append(x)
    return out


# --------------------------------------------------------------------------- #
# build_continuity_rows                                                        #
# --------------------------------------------------------------------------- #
def _historical_match_ids_for(dataset: TeamContextDataset, team_id: str) -> List[str]:
    """Historical matches to compare against for a team.

    Drawn from ``match_lineup_context`` rows (RFC: last-N + any match used as a
    form argument) and from any ``historical`` lineup_snapshot rows, so the
    derived row set covers every historical lineup we can actually measure.
    """
    tid = str(team_id)
    out: List[str] = []
    for r in dataset.all_rows("match_lineup_context"):
        if str(r.get("team_id")) == tid and r.get("historical_match_id"):
            out.append(str(r["historical_match_id"]))
    for r in dataset.all_rows("lineup_snapshot"):
        if (
            str(r.get("team_id")) == tid
            and str(r.get("lineup_type")) == "historical"
            and r.get("match_id")
        ):
            out.append(str(r["match_id"]))
    return _dedup(out)


def _teams_in_match(dataset: TeamContextDataset, match_id: str) -> List[str]:
    """Teams that have a forward-looking lineup or availability for ``match_id``."""
    mid = str(match_id)
    out: List[str] = []
    for r in dataset.all_rows("lineup_snapshot"):
        if (
            str(r.get("match_id")) == mid
            and str(r.get("lineup_type")) in ("confirmed", "probable")
            and r.get("team_id")
        ):
            out.append(str(r["team_id"]))
    for r in dataset.all_rows("availability_snapshot"):
        if str(r.get("match_id")) == mid and r.get("team_id"):
            out.append(str(r["team_id"]))
    return _dedup(out)


def build_continuity_rows(dataset: TeamContextDataset, match_id: str) -> List[dict]:
    """Build validated ``roster_continuity`` rows for an upcoming match.

    One row per (team in the match) x (historical match the team can be compared
    against). Each row is validated through
    :func:`wcbolao.team_context.contracts.validate_roster_continuity` and
    returned as a plain dict (``model_dump(mode="json")``) so it can be written
    straight to ``artifacts/feature_store/roster_continuity.jsonl``.

    The contracts ``RosterContinuity`` model does not carry the section-6
    availability scores; those remain on the richer
    :func:`compute_roster_continuity` output. The validated row keeps the
    section-2 fields the feature store schema owns, plus ``upstream_row_ids``.
    """
    rows: List[dict] = []
    for team_id in _teams_in_match(dataset, match_id):
        for hist_id in _historical_match_ids_for(dataset, team_id):
            feat = compute_roster_continuity(dataset, match_id, team_id, hist_id)
            payload = {
                "match_id": feat["match_id"],
                "team_id": feat["team_id"],
                "historical_match_id": feat["historical_match_id"],
                "starter_overlap": feat["starter_overlap"],
                "key_node_overlap": feat["key_node_overlap"],
                "role_fit_delta": feat["role_fit_delta"],
                "formation_similarity": feat["formation_similarity"],
                "play_pattern_preservation": feat["play_pattern_preservation"],
                "continuity_score": feat["continuity_score"],
                "notes": feat["notes"],
                "upstream_row_ids": feat["upstream_row_ids"],
            }
            model = validate_roster_continuity(payload)
            rows.append(model.model_dump(mode="json"))
    return rows


__all__ = [
    "compute_roster_continuity",
    "build_continuity_rows",
]
