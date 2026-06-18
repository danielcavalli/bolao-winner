"""RFC §14 deterministic cap enforcement.

The recursive synthesis model may PROPOSE an adjustment and even a cap, but it
must never be trusted to choose how large that cap is. This module computes the
*effective* cap from (a) the adjustment target family and (b) the quality tiers
of the sources that actually support the claim — then clips the model's declared
value into that envelope.

Policy (RFC §3 + §14, anchored on the existing ``contracts.ADJ_CAPS`` magnitudes):

  * Higher caps are earned only by higher-tier HARD evidence
    (``tier_1`` / ``tier_2`` / ``tier_3``) for the target family.
  * ``tier_4`` (preview / predicted-lineup / tactical blog) supports only a
    small nudge — it must not alone produce a large xG / draw-mass shift.
  * ``tier_5`` (weak / stale / social / scraped) earns ~0 — it may support a
    low-confidence inference but not move the posterior.
  * ``market_known`` evidence earns ~0: a signal that is already priced cannot
    be re-harvested as edge (RFC Scope-Out + risk "double-counting").

The effective cap for a claim is keyed off the *best* supporting tier (the
strongest tier wins), because one tier-1 injury source is enough to license the
larger cap even if it is accompanied by weaker corroboration.
"""
from __future__ import annotations

from enum import Enum

from wcbolao.scout.contracts import ADJ_CAPS, SourceType


# --------------------------------------------------------------------------- #
# Source tiers (RFC §3).                                                       #
# --------------------------------------------------------------------------- #
# ``source_quality.py`` is the canonical home of this enum (sibling Phase-A
# task). We prefer that definition when it is importable so the two modules stay
# in lockstep; otherwise we fall back to a byte-compatible local definition so
# this module (and its tests) are self-contained and never network/order
# dependent. The string *values* are the contract — code that compares tiers
# must compare ``SourceTier(...)`` members or their ``.value``.
try:  # pragma: no cover - exercised only once the sibling file lands
    from wcbolao.scout.source_quality import SourceTier  # type: ignore
except Exception:  # pragma: no cover - default path until source_quality exists

    class SourceTier(str, Enum):
        tier_1_primary = "tier_1_primary"
        tier_2_data = "tier_2_data"
        tier_3_reporting = "tier_3_reporting"
        tier_4_preview = "tier_4_preview"
        tier_5_weak = "tier_5_weak"


# Rank: lower number == stronger evidence. Used to pick the best supporting tier.
_TIER_RANK: dict[str, int] = {
    "tier_1_primary": 1,
    "tier_2_data": 2,
    "tier_3_reporting": 3,
    "tier_4_preview": 4,
    "tier_5_weak": 5,
}


# --------------------------------------------------------------------------- #
# Target families.                                                            #
# --------------------------------------------------------------------------- #
# Each ``model_adjustment`` target maps onto one of the two cap *axes* carried
# by ``ADJ_CAPS``: an xG-magnitude axis (goals) and a draw-probability axis
# (probability points). ``total_goals`` is an xG-scale quantity; ``draw_mass``
# is a probability-point quantity.
_XG_TARGETS = {"home_xg", "away_xg", "total_goals"}
_DRAW_TARGETS = {"draw_mass", "draw_pp"}


def _cap_axis(target: str) -> str:
    """Return the ADJ_CAPS axis key ('xg' | 'draw_pp') for a target family."""
    t = (target or "").strip().lower()
    if t in _DRAW_TARGETS:
        return "draw_pp"
    # home_xg / away_xg / total_goals and anything xG-shaped default to the xg axis.
    return "xg"


# Which SourceType in ADJ_CAPS represents each tier's *cap magnitude*.
# This anchors the deterministic cap directly on the already-reviewed magnitudes
# in contracts.ADJ_CAPS rather than introducing a second, drifting table:
#   tier_1 / tier_2  -> official_lineup / injury_report magnitude (the larger cap)
#   tier_3           -> match_report / stats_page magnitude (mid cap)
#   tier_4           -> analyst_preview magnitude (small cap)
#   tier_5           -> 0 (weak evidence earns nothing)
_TIER_TO_CAP_SOURCE: dict[str, SourceType] = {
    "tier_1_primary": SourceType.official_lineup,
    "tier_2_data": SourceType.injury_report,
    "tier_3_reporting": SourceType.match_report,
    "tier_4_preview": SourceType.analyst_preview,
    # tier_5 has no entry -> handled explicitly as 0.
}


def _tier_value(tier: object) -> str:
    """Normalise a SourceTier member / raw string to its tier string value."""
    if isinstance(tier, SourceTier):
        return tier.value
    if isinstance(tier, str):
        return tier
    # tolerate any Enum-like with a .value
    val = getattr(tier, "value", None)
    return val if isinstance(val, str) else str(tier)


def _best_tier(supporting_tiers: list) -> str | None:
    """Return the strongest (lowest-rank) recognised tier string, or None."""
    best: str | None = None
    best_rank = 10**9
    for t in supporting_tiers or []:
        tv = _tier_value(t)
        rank = _TIER_RANK.get(tv)
        if rank is None:
            continue
        if rank < best_rank:
            best_rank = rank
            best = tv
    return best


def compute_deterministic_cap(
    target: str,
    supporting_tiers: list,
    market_known: bool,
) -> float:
    """Code-computed maximum |adjustment| for ``target`` given its support.

    Returns a non-negative magnitude. The model's own declared cap never widens
    this; ``enforce_adjustment`` clips to ``min(|declared_cap|, det_cap)``.

    * ``market_known`` -> 0.0   (already-priced info earns no edge).
    * no recognised supporting tier -> 0.0.
    * tier_5 best support -> 0.0.
    * tier_4 best support -> small cap (analyst_preview magnitude).
    * tier_1..tier_3 best support -> mid/large cap for the target family.
    """
    if market_known:
        return 0.0

    best = _best_tier(supporting_tiers)
    if best is None or best == "tier_5_weak":
        return 0.0

    axis = _cap_axis(target)
    cap_source = _TIER_TO_CAP_SOURCE.get(best)
    if cap_source is None:
        return 0.0
    return float(ADJ_CAPS[cap_source][axis])


# Per-tier confidence ceiling: weak support cannot also carry high confidence.
_TIER_CONFIDENCE: dict[str, float] = {
    "tier_1_primary": 1.0,
    "tier_2_data": 0.9,
    "tier_3_reporting": 0.75,
    "tier_4_preview": 0.5,
    "tier_5_weak": 0.15,
}


def _clip(value: float, lo: float, hi: float) -> float:
    if value < lo:
        return lo
    if value > hi:
        return hi
    return value


def enforce_adjustment(claim: dict, supporting_tiers: list) -> dict:
    """Apply RFC §14 deterministic cap enforcement to a single adjustment claim.

    ``claim`` is a ``model_adjustment``-shaped mapping carrying at least
    ``target`` and ``value`` (``cap``, ``confidence``, ``market_known`` optional).
    ``supporting_tiers`` is the list of ``SourceTier`` (or tier strings) for the
    sources that actually back this claim.

    Returns a record with the full audit trail so the accepted-adjustments
    artifact can be replayed::

        {target, declared_value, declared_cap, deterministic_cap,
         accepted_value, confidence_factor, market_known}

    Semantics:
      * ``accepted_value`` is ``declared_value`` clipped into
        ``±min(|declared_cap|, deterministic_cap)`` (declared_cap omitted -> only
        the deterministic cap bounds it).
      * ``accepted_value`` is forced to 0.0 when ``market_known`` is true or when
        ``deterministic_cap == 0`` (weak/absent support).
      * ``confidence_factor`` downweights for weak supporting tiers and for an
        empty / fully-clipped envelope; it is in [0, 1].
    """
    target = str(claim.get("target") or "")
    declared_value = float(claim.get("value") or 0.0)
    raw_declared_cap = claim.get("cap")
    declared_cap = None if raw_declared_cap is None else float(raw_declared_cap)
    market_known = bool(claim.get("market_known") or False)
    declared_conf = claim.get("confidence")
    declared_conf = 1.0 if declared_conf is None else float(declared_conf)

    det_cap = compute_deterministic_cap(target, supporting_tiers, market_known)

    # Effective bound: the tighter of the deterministic cap and the model's own
    # declared cap (the model is allowed to be MORE conservative, never less).
    if declared_cap is None:
        effective = det_cap
    else:
        effective = min(abs(declared_cap), det_cap)

    if market_known or det_cap <= 0.0:
        accepted_value = 0.0
    else:
        accepted_value = _clip(declared_value, -effective, effective)

    # Confidence: start from the model's declared confidence, ceiling it by the
    # best supporting tier, and zero it out when nothing survived the cap.
    best = _best_tier(supporting_tiers)
    tier_ceiling = _TIER_CONFIDENCE.get(best, 0.0) if best is not None else 0.0
    confidence_factor = _clip(min(declared_conf, tier_ceiling), 0.0, 1.0)
    if accepted_value == 0.0:
        confidence_factor = 0.0

    return {
        "target": target,
        "declared_value": declared_value,
        "declared_cap": declared_cap,
        "deterministic_cap": det_cap,
        "accepted_value": accepted_value,
        "confidence_factor": confidence_factor,
        "market_known": market_known,
    }
