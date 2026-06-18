"""RFC §3 source-quality tiers + RFC §2 deterministic coverage gate.

Two responsibilities, both deterministic (no network, no model calls):

1. ``assign_tier(source)`` — map a packet source (``source_type`` + url host)
   to one of five quality tiers. The tier controls whether a source may back a
   ``fact`` claim, the maximum adjustment cap, and whether it can resolve
   contradictions (see ``TIER_POLICY``).

2. ``build_source_coverage_report(packet, standings=None)`` — implement the RFC
   §2 minimum-coverage gate. It walks the required source classes, records which
   are present and the tiers seen, and decides a ``status`` of ``proceed``,
   ``conditional_unknown`` or ``blocked``. It FAILS CLOSED: a missing high-impact
   class (market odds or team availability) blocks the packet; missing softer
   classes degrade to ``conditional_unknown``.

The module reuses :class:`wcbolao.scout.contracts.SourceType` /
:data:`ADJ_CAPS` and consumes packets produced by
:func:`wcbolao.scout.source_collect.build_packet`; it does not reimplement
either.
"""
from __future__ import annotations

import json
from enum import Enum
from pathlib import Path
from typing import Any, Optional
from urllib.parse import urlparse

from wcbolao.scout.contracts import ADJ_CAPS, SourceType


# --------------------------------------------------------------------------- #
# RFC §3 — source quality tiers                                               #
# --------------------------------------------------------------------------- #
class SourceTier(str, Enum):
    """Deterministic quality tier for a single source (RFC §3).

    Ordered best -> worst. ``tier_1_primary`` is authoritative/official;
    ``tier_5_weak`` is unsourced aggregation / social / stale.
    """

    tier_1_primary = "tier_1_primary"
    tier_2_data = "tier_2_data"
    tier_3_reporting = "tier_3_reporting"
    tier_4_preview = "tier_4_preview"
    tier_5_weak = "tier_5_weak"


# rank for comparisons (lower == stronger)
_TIER_RANK: dict[SourceTier, int] = {
    SourceTier.tier_1_primary: 1,
    SourceTier.tier_2_data: 2,
    SourceTier.tier_3_reporting: 3,
    SourceTier.tier_4_preview: 4,
    SourceTier.tier_5_weak: 5,
}


def tier_rank(tier: SourceTier) -> int:
    """Numeric rank (1=best .. 5=worst) for ordering/threshold checks."""
    return _TIER_RANK[SourceTier(tier)]


# Host fragments -> tier hints. Matched as substrings of the registrable host
# (so "sports.espn.com" matches "espn"). Deterministic and case-insensitive.
_TIER_1_HOSTS = (
    "fifa.com",
    "fifa.org",
    "uefa.com",
    "conmebol.com",
    "concacaf.com",
    "thefa.com",
    "afa.com.ar",          # official federation (Argentina)
    "federation",
    "official",
    "matchcenter",
    "match-center",
)
_TIER_2_HOSTS = (
    "espn.com",
    "espn.co",
    "espn.in",
    "fbref.com",
    "opta",
    "statsperform",
    "sofascore.com",
    "whoscored.com",
    "understat.com",
    "transfermarkt",
    "oddschecker.com",
    "oddsportal.com",
    "pinnacle.com",
    "bet365.com",
    "williamhill.com",
    "betfair.com",
    "draftkings.com",
    "fanduel.com",
)
_TIER_3_HOSTS = (
    "bbc.co.uk",
    "bbc.com",
    "theguardian.com",
    "reuters.com",
    "apnews.com",
    "skysports.com",
    "goal.com",
    "theathletic.com",
)
_TIER_4_HOSTS = (
    "blog",
    "preview",
    "predicted",
    "tactical",
    "medium.com",
    "substack.com",
)
_TIER_5_HOSTS = (
    "twitter.com",
    "x.com",
    "facebook.com",
    "instagram.com",
    "reddit.com",
    "t.me",
    "telegram",
    "tiktok.com",
    "youtube.com",
)

# Bookmaker odds and stats screens are inherently tier_2 regardless of host.
_TIER_2_SOURCE_TYPES = {SourceType.odds_screen, SourceType.stats_page}
# Official feeds are tier_1 by source_type.
_TIER_1_SOURCE_TYPES = {SourceType.official_lineup}
# Reputable reporting source types default to tier_3.
_TIER_3_SOURCE_TYPES = {SourceType.match_report, SourceType.injury_report}
# Preview/analyst opinion is tier_4 by source_type.
_TIER_4_SOURCE_TYPES = {SourceType.analyst_preview}


def _host(url: str) -> str:
    """Lower-cased network host of ``url`` (best-effort, never raises)."""
    if not url:
        return ""
    try:
        netloc = urlparse(url if "://" in url else f"//{url}", scheme="").netloc
    except Exception:
        netloc = ""
    host = (netloc or url).lower().strip()
    if "@" in host:                      # strip any userinfo
        host = host.rsplit("@", 1)[-1]
    if ":" in host:                      # strip port
        host = host.split(":", 1)[0]
    return host


def _host_matches(host: str, fragments: tuple[str, ...]) -> bool:
    return any(frag in host for frag in fragments)


def _coerce_source_type(value: Any) -> Optional[SourceType]:
    if isinstance(value, SourceType):
        return value
    if value is None:
        return None
    try:
        return SourceType(str(value))
    except Exception:
        return None


def assign_tier(source: dict) -> SourceTier:
    """Deterministically assign a :class:`SourceTier` to a packet source.

    Decision order (RFC §3): a tier_1 host (fifa / federation / official match
    center) always wins; then official-lineup source_type; then tier_2 hosts and
    bookmaker/stats source_types; then reputable reporting; then preview hosts /
    analyst-preview source_type; everything unrecognised, social, or ``other``
    degrades to ``tier_5_weak`` (fail-low).

    ``source`` is a packet source dict: ``{url, publisher, source_type, ...}``.
    Missing/garbage fields never raise — they fall through to ``tier_5_weak``.
    """
    if not isinstance(source, dict):
        return SourceTier.tier_5_weak

    host = _host(str(source.get("url", "")))
    stype = _coerce_source_type(source.get("source_type"))

    # 1. official / federation / official match-center hosts -> tier_1
    if _host_matches(host, _TIER_1_HOSTS):
        return SourceTier.tier_1_primary
    # 1b. official lineup feed by type -> tier_1
    if stype in _TIER_1_SOURCE_TYPES:
        return SourceTier.tier_1_primary

    # 2. data/odds providers: espn / fbref / opta-like / sofascore / bookmaker
    if _host_matches(host, _TIER_2_HOSTS):
        return SourceTier.tier_2_data
    if stype in _TIER_2_SOURCE_TYPES:        # odds_screen / stats_page
        return SourceTier.tier_2_data

    # 4. preview / predicted-lineup / tactical-blog / betting-preview.
    #    Checked before the reporting-host bucket so a "blog"/"preview" host on a
    #    reporting source_type is correctly demoted to preview.
    if _host_matches(host, _TIER_4_HOSTS):
        return SourceTier.tier_4_preview

    # 3. reputable reporting (match report / injury report) -> tier_3
    if _host_matches(host, _TIER_3_HOSTS):
        return SourceTier.tier_3_reporting
    if stype in _TIER_3_SOURCE_TYPES:
        return SourceTier.tier_3_reporting

    # 4b. analyst preview by type -> tier_4
    if stype in _TIER_4_SOURCE_TYPES:
        return SourceTier.tier_4_preview

    # 5. social / unknown / other / stale -> weak
    return SourceTier.tier_5_weak


# --------------------------------------------------------------------------- #
# RFC §3 — tier policy: what each tier may support                            #
# --------------------------------------------------------------------------- #
# For each tier: may it back a `fact` claim, may it back `inference`, the
# strongest claim_class it can underwrite, whether it can resolve a contradiction,
# and the max adjustment cap multiplier applied on top of the source_type cap.
TIER_POLICY: dict[SourceTier, dict[str, Any]] = {
    SourceTier.tier_1_primary: {
        "can_support_fact": True,
        "can_support_inference": True,
        "max_claim_class": "fact",
        "can_resolve_contradiction": True,
        "supports_availability_change": True,   # injury/availability needs tier_1..3
        "supports_tactical_style": True,
        "requires_dual_source": False,
        "cap_multiplier": 1.0,
    },
    SourceTier.tier_2_data: {
        "can_support_fact": True,
        "can_support_inference": True,
        "max_claim_class": "fact",
        "can_resolve_contradiction": True,
        "supports_availability_change": True,
        "supports_tactical_style": True,
        "requires_dual_source": False,
        "cap_multiplier": 1.0,
    },
    SourceTier.tier_3_reporting: {
        "can_support_fact": True,
        "can_support_inference": True,
        "max_claim_class": "fact",
        "can_resolve_contradiction": True,
        "supports_availability_change": True,   # tier_3 is the floor for availability
        "supports_tactical_style": True,        # tactical style: tier_3..4
        "requires_dual_source": True,           # single tier_3 fact wants a second source
        "cap_multiplier": 0.75,
    },
    SourceTier.tier_4_preview: {
        "can_support_fact": False,              # preview cannot mint a fact
        "can_support_inference": True,
        "max_claim_class": "inference",
        "can_resolve_contradiction": False,
        "supports_availability_change": False,  # cannot move injury/availability
        "supports_tactical_style": True,        # tactical style: tier_3..4 (small caps)
        "requires_dual_source": True,
        "cap_multiplier": 0.5,                  # small caps only
    },
    SourceTier.tier_5_weak: {
        "can_support_fact": False,
        "can_support_inference": True,          # low-confidence inference / unknown only
        "max_claim_class": "inference",
        "can_resolve_contradiction": False,
        "supports_availability_change": False,
        "supports_tactical_style": False,
        "requires_dual_source": True,
        "cap_multiplier": 0.0,                  # weak evidence earns no numeric cap
        "low_confidence_only": True,
    },
}


def tier_can_support_fact(tier: SourceTier) -> bool:
    """True if a source at ``tier`` may back a ``fact`` claim (tier_1..tier_3)."""
    return bool(TIER_POLICY[SourceTier(tier)]["can_support_fact"])


def tier_can_support_availability_change(tier: SourceTier) -> bool:
    """True if ``tier`` may back an injury/availability change (tier_1..tier_3)."""
    return bool(TIER_POLICY[SourceTier(tier)]["supports_availability_change"])


def tier_can_support_tactical_style(tier: SourceTier) -> bool:
    """True if ``tier`` may back a tactical-style claim (tier_1..tier_4)."""
    return bool(TIER_POLICY[SourceTier(tier)]["supports_tactical_style"])


# --------------------------------------------------------------------------- #
# RFC §2 — source coverage report (the gate)                                  #
# --------------------------------------------------------------------------- #
class CoverageStatus(str, Enum):
    proceed = "proceed"
    conditional_unknown = "conditional_unknown"
    blocked = "blocked"


# Required source classes (RFC §2). high_impact classes fail the packet CLOSED
# (blocked) when entirely missing; soft classes only degrade to conditional.
_CLASS_MARKET_ODDS = "market_odds"
_CLASS_AVAILABILITY = "team_availability"
_CLASS_TEAM_CONTEXT = "team_context_dataset"
_CLASS_ROSTER_FORM = "roster_conditional_form"
_CLASS_STYLE_CONTEXT = "style_opponent_context"
_CLASS_CONTEST_STATE = "contest_state"

_HIGH_IMPACT_CLASSES = {_CLASS_MARKET_ODDS, _CLASS_AVAILABILITY}


def _iter_sources(packet: dict) -> list[dict]:
    src = packet.get("sources") if isinstance(packet, dict) else None
    return [s for s in src if isinstance(s, dict)] if isinstance(src, list) else []


def _sources_of_type(sources: list[dict], types: set[SourceType]) -> list[dict]:
    out = []
    for s in sources:
        st = _coerce_source_type(s.get("source_type"))
        if st in types:
            out.append(s)
    return out


def _class_report(present: bool, sources: list[dict], note: str) -> dict:
    tiers = sorted(
        {assign_tier(s).value for s in sources},
        key=lambda t: tier_rank(SourceTier(t)),
    )
    return {
        "present": bool(present),
        "n_sources": len(sources),
        "tiers_seen": tiers,
        "source_ids": [s.get("id") for s in sources if "id" in s],
        "note": note,
    }


def _market_present(packet: dict, odds_sources: list[dict]) -> tuple[bool, str]:
    """Market odds class: 1X2 / totals / correct-score snapshot.

    Satisfied by an odds_screen source OR by a populated deterministic market
    summary in the packet (``market`` with a 1X2 prior and a totals prior), since
    ``build_packet`` derives that from a multi-book 1X2 + O/U 2.5 snapshot.
    """
    if odds_sources:
        return True, "odds_screen snapshot present"
    market = packet.get("market") if isinstance(packet, dict) else None
    if isinstance(market, dict):
        has_1x2 = all(k in market for k in ("p_home", "p_draw", "p_away"))
        has_totals = "p_over25" in market
        n_books = market.get("n_books_1x2", 0) or 0
        if has_1x2 and has_totals and n_books >= 1:
            return True, f"market summary present ({n_books} 1X2 book(s), totals prior)"
    return False, "no odds_screen source and no usable market summary"


def _availability_present(
    packet: dict, avail_sources: list[dict]
) -> tuple[bool, str]:
    """Team availability: official squad / injuries / likely-or-confirmed XI."""
    if avail_sources:
        return True, "lineup/injury source present"
    tc = packet.get("team_context") if isinstance(packet, dict) else None
    if isinstance(tc, dict):
        for side in ("home", "away"):
            blk = tc.get(side) or {}
            if blk.get("availability") or blk.get("probable_lineup"):
                return True, "team_context availability/lineup present"
    return False, "no lineup/injury source and no team_context availability"


def _team_context_present(packet: dict) -> tuple[bool, str, list[dict]]:
    tc = packet.get("team_context") if isinstance(packet, dict) else None
    if isinstance(tc, dict):
        for side in ("home", "away"):
            blk = tc.get(side) or {}
            if (
                blk.get("coach_profile")
                or blk.get("team_schema")
                or blk.get("play_patterns")
                or blk.get("probable_lineup")
            ):
                return True, "team_context dataset attached", []
    return False, "no team_context dataset attached to packet", []


def _roster_form_present(packet: dict, report_sources: list[dict]) -> tuple[bool, str]:
    if report_sources:
        return True, "match_report/results source present"
    tc = packet.get("team_context") if isinstance(packet, dict) else None
    if isinstance(tc, dict):
        for side in ("home", "away"):
            blk = tc.get(side) or {}
            if blk.get("roster_continuity"):
                return True, "team_context roster_continuity present"
    return False, "no recent-results/lineup source"


def _style_present(packet: dict, style_sources: list[dict]) -> tuple[bool, str]:
    if style_sources:
        return True, "tactical/style source present"
    tc = packet.get("team_context") if isinstance(packet, dict) else None
    if isinstance(tc, dict):
        for side in ("home", "away"):
            blk = tc.get(side) or {}
            if blk.get("team_schema") or blk.get("play_patterns"):
                return True, "team_context style/schema present"
    return False, "no tactical/style source"


def _contest_state_present(
    packet: dict, standings: Optional[Any]
) -> tuple[bool, str]:
    if standings:
        return True, "standings/contest state supplied"
    return False, "no standings/contest state supplied"


def build_source_coverage_report(
    packet: dict, standings: Optional[Any] = None
) -> dict:
    """RFC §2 coverage gate over an immutable evidence ``packet``.

    Walks the required source classes (market odds, team availability, team
    context dataset, roster-conditional form, style/opponent context, contest
    state), records present/absent + the tiers seen, assigns a tier to every
    packet source, and decides ``status``:

    * ``blocked`` — a HIGH-IMPACT class (market odds or availability) is entirely
      missing. FAIL CLOSED: the packet may not feed recursive scouting.
    * ``conditional_unknown`` — only softer classes are missing; the run may
      proceed but any recommendation must be labelled conditional.
    * ``proceed`` — every required class is present.

    ``standings`` (optional) supplies the contest-state class (settled matches /
    current standings / locked picks). It is treated as a soft class.
    """
    if not isinstance(packet, dict):
        raise TypeError("packet must be a dict produced by build_packet")

    sources = _iter_sources(packet)

    odds_sources = _sources_of_type(sources, {SourceType.odds_screen})
    avail_sources = _sources_of_type(
        sources, {SourceType.official_lineup, SourceType.injury_report}
    )
    report_sources = _sources_of_type(sources, {SourceType.match_report})
    style_sources = _sources_of_type(
        sources, {SourceType.analyst_preview, SourceType.stats_page}
    )

    classes: dict[str, dict] = {}

    present, note = _market_present(packet, odds_sources)
    classes[_CLASS_MARKET_ODDS] = {
        **_class_report(present, odds_sources, note),
        "high_impact": True,
    }

    present, note = _availability_present(packet, avail_sources)
    classes[_CLASS_AVAILABILITY] = {
        **_class_report(present, avail_sources, note),
        "high_impact": True,
    }

    present, note, _ = _team_context_present(packet)
    classes[_CLASS_TEAM_CONTEXT] = {
        **_class_report(present, [], note),
        "high_impact": False,
    }

    present, note = _roster_form_present(packet, report_sources)
    classes[_CLASS_ROSTER_FORM] = {
        **_class_report(present, report_sources, note),
        "high_impact": False,
    }

    present, note = _style_present(packet, style_sources)
    classes[_CLASS_STYLE_CONTEXT] = {
        **_class_report(present, style_sources, note),
        "high_impact": False,
    }

    present, note = _contest_state_present(packet, standings)
    classes[_CLASS_CONTEST_STATE] = {
        **_class_report(present, [], note),
        "high_impact": False,
    }

    # Per-source tier inventory (every packet source gets an assigned tier).
    source_tiers = [
        {
            "id": s.get("id"),
            "url": s.get("url"),
            "publisher": s.get("publisher"),
            "source_type": (
                _coerce_source_type(s.get("source_type")).value
                if _coerce_source_type(s.get("source_type"))
                else str(s.get("source_type"))
            ),
            "tier": assign_tier(s).value,
        }
        for s in sources
    ]

    # Decide status — FAIL CLOSED on high-impact gaps.
    missing = [name for name, c in classes.items() if not c["present"]]
    missing_high_impact = [m for m in missing if m in _HIGH_IMPACT_CLASSES]

    if missing_high_impact:
        status = CoverageStatus.blocked
    elif missing:
        status = CoverageStatus.conditional_unknown
    else:
        status = CoverageStatus.proceed

    return {
        "match_id": packet.get("match_id"),
        "input_sha256": packet.get("input_sha256"),
        "status": status.value,
        "classes": classes,
        "missing_classes": missing,
        "missing_high_impact": missing_high_impact,
        "source_tiers": source_tiers,
        "n_sources": len(sources),
    }


def write_coverage_report(report: dict, path: str) -> str:
    """Persist a coverage report as deterministic JSON; returns the path written."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(report, indent=2, sort_keys=True))
    return str(p)
