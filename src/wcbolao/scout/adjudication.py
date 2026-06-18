"""RFC §8 follow-up adjudication + RFC §9 source-refresh loop.

This module is the *narrow, decision-driven* recursion step (RFC §8). After the
claim graph (RFC §6) and consensus/disagreement scoring (RFC §7) flag a disputed,
high-impact claim cluster, exactly one adjudication prompt is built and run over
the IMMUTABLE source ledger plus the listed prior claims — nothing else.

Hard boundary (RFC §1 / §8 / §9): the adjudicator may ONLY use the provided
source ledger and the listed prior claims. It must NOT browse, search, or repair
missing data from memory. If the correct answer would require fresh internet
information, the only honest verdict is ``needs_source_refresh`` — which this
module turns into a deterministic :func:`source_refresh_request` (RFC §9) so the
pipeline can stop and ask ``source_collect`` to improve the packet instead of
hallucinating through the gap.

Three responsibilities, all deterministic except the single model call the caller
makes between :func:`build_adjudication_prompt` and :func:`parse_adjudication`:

1. :func:`build_adjudication_prompt` — emit the RFC §8 follow-up prompt for ONE
   disputed cluster, exposing only the cluster's allowed source ids from the
   ledger and the listed prior claims.
2. :func:`parse_adjudication` — parse + validate the model's JSON into the
   fixed adjudication shape (enum-checked verdict).
3. :func:`source_refresh_request` — RFC §9 request record derived from a cluster
   that the adjudicator (or the gate) decided ``needs_source_refresh``.

The module reuses :func:`wcbolao.scout.runner.extract_json`,
:class:`wcbolao.scout.source_quality.SourceTier` and
:class:`wcbolao.scout.contracts.SourceType`; it does not reimplement any of them.
It does NOT call the runner itself — the orchestrator owns the model call (so it
can inject a fake runner in tests) and feeds the raw stdout back here for parsing.
"""
from __future__ import annotations

import json
from enum import Enum
from typing import Any, Optional

from wcbolao.scout.contracts import SourceType
from wcbolao.scout.runner import extract_json
from wcbolao.scout.source_quality import SourceTier


# --------------------------------------------------------------------------- #
# RFC §8 — adjudication verdict enum                                           #
# --------------------------------------------------------------------------- #
class Adjudication(str, Enum):
    """The four legal verdicts for a disputed claim cluster (RFC §8)."""

    accepted = "accepted"
    rejected = "rejected"
    uncertain = "uncertain"
    needs_source_refresh = "needs_source_refresh"


_ADJUDICATION_VALUES = {a.value for a in Adjudication}

# Default RFC §9 freshness SLA per source class (RFC Open Questions). The
# adjudication module emits a request; the deterministic collector honours the
# deadline. Kept here so a refresh request is self-describing.
_DEADLINE_BY_SOURCE_TYPE: dict[str, str] = {
    SourceType.odds_screen.value: "within_12h",
    SourceType.official_lineup.value: "at_official_lineup",
    SourceType.injury_report.value: "within_6h",
    SourceType.match_report.value: "within_24h",
    SourceType.stats_page.value: "within_24h",
    SourceType.analyst_preview.value: "within_12h",
    SourceType.other.value: "within_24h",
}
_DEFAULT_DEADLINE = "within_12h"

# When a cluster only tells us *that* it needs refreshing (no explicit source
# type), pick a sane minimum quality tier the collector must clear. Availability
# / injury questions need tier_3 at worst (RFC §3 example policy).
_DEFAULT_MIN_TIER = SourceTier.tier_3_reporting
_DEFAULT_SOURCE_TYPE = SourceType.injury_report


# --------------------------------------------------------------------------- #
# Small helpers (never raise on garbage input)                                #
# --------------------------------------------------------------------------- #
def _as_list(value: Any) -> list:
    if value is None:
        return []
    if isinstance(value, (list, tuple, set)):
        return list(value)
    return [value]


def _cluster_statement(cluster: dict) -> str:
    """The human-readable statement of the disputed cluster (RFC §6 node)."""
    if not isinstance(cluster, dict):
        return ""
    for key in ("canonical_statement", "statement", "semantic_key", "claim_id"):
        val = cluster.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return ""


def _cluster_source_ids(cluster: dict) -> list:
    """The source ids this cluster is allowed to cite (RFC §6 ``source_ids``)."""
    if not isinstance(cluster, dict):
        return []
    return _as_list(cluster.get("source_ids"))


def _ledger_index(source_ledger: Any) -> dict:
    """Map source id -> source record from a ledger list or {id: record} dict.

    The ledger is the immutable packet ``sources`` list (each entry usually has
    an ``id``), but we tolerate a dict keyed by id as well.
    """
    index: dict = {}
    if isinstance(source_ledger, dict):
        for k, v in source_ledger.items():
            index[k] = v
            if isinstance(v, dict) and "id" in v:
                index[v["id"]] = v
    elif isinstance(source_ledger, (list, tuple)):
        for i, s in enumerate(source_ledger):
            if isinstance(s, dict) and "id" in s:
                index[s["id"]] = s
            index[i] = s
    return index


def _allowed_sources(cluster: dict, source_ledger: Any) -> list[dict]:
    """Resolve ONLY the cluster's allowed source ids against the ledger.

    Sources the cluster does not cite are deliberately excluded from the prompt:
    the adjudicator must not reach outside the cluster's evidence (RFC §8 — "you
    may only use the provided source ledger").
    """
    index = _ledger_index(source_ledger)
    allowed: list[dict] = []
    seen: set = set()
    for sid in _cluster_source_ids(cluster):
        # de-dup by id while preserving order
        key = sid
        if key in seen:
            continue
        seen.add(key)
        rec = index.get(sid)
        entry = {"id": sid}
        if isinstance(rec, dict):
            for f in ("url", "publisher", "retrieved_at", "source_type", "evidence", "tier"):
                if f in rec:
                    entry[f] = rec[f]
        elif rec is not None:
            entry["evidence"] = rec
        allowed.append(entry)
    return allowed


def _prior_claims_view(prior_claims: Any) -> list[dict]:
    """Normalise the listed prior claims into compact, prompt-safe records."""
    out: list[dict] = []
    for c in _as_list(prior_claims):
        if isinstance(c, dict):
            view = {}
            for f in (
                "claim_id",
                "claim_class",
                "statement",
                "source_ids",
                "family",
                "families_supporting",
                "families_contradicting",
                "target",
                "value",
                "confidence",
                "market_known",
            ):
                if f in c:
                    view[f] = c[f]
            out.append(view or c)
        else:
            out.append({"statement": str(c)})
    return out


# --------------------------------------------------------------------------- #
# RFC §8 — build the follow-up adjudication prompt                            #
# --------------------------------------------------------------------------- #
_ADJUDICATION_HEADER = (
    "You are adjudicating one disputed claim cluster.\n"
    "You may only use the provided source ledger and the listed prior claims.\n"
    "Do not browse, do not search, do not use outside knowledge, and do not "
    "invent facts. If the correct answer requires fresh internet information that "
    "is NOT in the source ledger below, you MUST return "
    '"adjudication": "needs_source_refresh" rather than guessing.\n'
)

_ADJUDICATION_FOOTER = (
    "Return ONLY a single JSON object (no prose, no code fences) with EXACTLY "
    "these keys:\n"
    "{\n"
    '  "adjudication": "accepted|rejected|uncertain|needs_source_refresh",\n'
    '  "reason": str,\n'
    '  "accepted_claim_ids": [..],\n'
    '  "rejected_claim_ids": [..],\n'
    '  "missing_source_request": str|null,\n'
    '  "allowed_adjustment_targets": [..]\n'
    "}\n"
    "- accepted_claim_ids / rejected_claim_ids MUST be drawn from the listed "
    "prior claims only.\n"
    "- allowed_adjustment_targets MUST be a subset of {home_xg, away_xg, "
    "draw_mass, total_goals} and only non-empty when adjudication is "
    '"accepted".\n'
    '- If adjudication is "needs_source_refresh", describe in '
    '"missing_source_request" the specific source you would need.\n'
)


def build_adjudication_prompt(
    cluster: dict,
    source_ledger: Any,
    prior_claims: Any,
) -> str:
    """RFC §8 follow-up prompt for ONE disputed claim cluster.

    The prompt exposes:

    * the disputed cluster's canonical statement and the decision targets it can
      influence;
    * ONLY the source ledger entries whose ids the cluster cites
      (``cluster["source_ids"]``) — no other packet sources leak in;
    * the listed prior claims (compact view).

    It instructs the adjudicator to return the fixed JSON verdict shape and to
    emit ``needs_source_refresh`` rather than hallucinate when the packet lacks
    the evidence required to resolve the dispute.
    """
    statement = _cluster_statement(cluster)
    allowed_sources = _allowed_sources(cluster, source_ledger)
    decision_targets = (
        _as_list(cluster.get("decision_targets")) if isinstance(cluster, dict) else []
    )
    claim_id = cluster.get("claim_id") if isinstance(cluster, dict) else None

    body = {
        "disputed_cluster": {
            "claim_id": claim_id,
            "statement": statement,
            "claim_class": (cluster.get("claim_class") if isinstance(cluster, dict) else None),
            "decision_targets": decision_targets,
            "source_ids": _cluster_source_ids(cluster),
        },
        "allowed_source_ledger": allowed_sources,
        "prior_claims": _prior_claims_view(prior_claims),
    }

    return (
        _ADJUDICATION_HEADER
        + "\nDISPUTED CLUSTER STATEMENT:\n"
        + statement
        + "\n\nALLOWED EVIDENCE (you may cite ONLY these source ids):\n"
        + json.dumps(body, indent=2, sort_keys=True, default=str)
        + "\n\n"
        + _ADJUDICATION_FOOTER
    )


# --------------------------------------------------------------------------- #
# RFC §8 — parse + validate the adjudication response                         #
# --------------------------------------------------------------------------- #
_VALID_ADJ_TARGETS = {"home_xg", "away_xg", "draw_mass", "total_goals"}


def parse_adjudication(text: Any) -> dict:
    """Parse + validate a model adjudication response into the fixed shape.

    Accepts the raw model stdout (or an already-parsed dict). Extracts the JSON
    object via :func:`runner.extract_json`, validates the ``adjudication`` enum,
    and normalises the remaining fields. Raises :class:`ValueError` on a missing
    object or an illegal verdict (so a bad enum can never silently pass).

    Returns::

        {
          "adjudication": "accepted|rejected|uncertain|needs_source_refresh",
          "reason": str,
          "accepted_claim_ids": [..],
          "rejected_claim_ids": [..],
          "missing_source_request": str|None,
          "allowed_adjustment_targets": [..],
        }
    """
    obj: Any
    if isinstance(text, dict):
        obj = text
    else:
        obj = extract_json(text if isinstance(text, str) else str(text))
    if not isinstance(obj, dict):
        raise ValueError("adjudication response contained no JSON object")

    raw = obj.get("adjudication")
    verdict = raw.strip() if isinstance(raw, str) else raw
    if verdict not in _ADJUDICATION_VALUES:
        raise ValueError(
            f"invalid adjudication verdict {raw!r}; "
            f"expected one of {sorted(_ADJUDICATION_VALUES)}"
        )

    reason = obj.get("reason")
    reason = reason if isinstance(reason, str) else ("" if reason is None else str(reason))

    accepted_ids = _as_list(obj.get("accepted_claim_ids"))
    rejected_ids = _as_list(obj.get("rejected_claim_ids"))

    missing = obj.get("missing_source_request")
    if missing is not None and not isinstance(missing, str):
        missing = str(missing)

    # allowed_adjustment_targets: keep only legal targets, and only when accepted.
    targets = [t for t in _as_list(obj.get("allowed_adjustment_targets")) if t in _VALID_ADJ_TARGETS]
    if verdict != Adjudication.accepted.value:
        targets = []

    return {
        "adjudication": verdict,
        "reason": reason,
        "accepted_claim_ids": accepted_ids,
        "rejected_claim_ids": rejected_ids,
        "missing_source_request": missing,
        "allowed_adjustment_targets": targets,
    }


# --------------------------------------------------------------------------- #
# RFC §9 — source refresh request                                             #
# --------------------------------------------------------------------------- #
def _coerce_source_type(value: Any) -> SourceType:
    if isinstance(value, SourceType):
        return value
    try:
        return SourceType(str(value))
    except Exception:
        return _DEFAULT_SOURCE_TYPE


def _coerce_tier(value: Any) -> SourceTier:
    if isinstance(value, SourceTier):
        return value
    try:
        return SourceTier(str(value))
    except Exception:
        return _DEFAULT_MIN_TIER


def source_refresh_request(
    cluster: dict,
    match_id: str,
    team: Optional[str],
) -> dict:
    """Build an RFC §9 ``source-refresh-requests.json`` entry from a cluster.

    Called when adjudication returns ``needs_source_refresh`` (or the gate decides
    the packet lacks the evidence to resolve a decision-sensitive dispute). The
    request tells deterministic ``source_collect`` exactly what to go fetch — the
    pipeline stops and asks rather than hallucinating through the gap (RFC §9).

    The cluster may carry hints (``missing_source_request`` / ``question``,
    ``required_source_type``, ``minimum_quality_tier``, ``decision_targets`` /
    ``reason_decision_sensitive``); anything absent falls back to safe defaults
    (an injury_report at ``tier_3_reporting`` within the RFC freshness SLA).

    Returns::

        {match_id, team, question, required_source_type,
         minimum_quality_tier, deadline, reason_decision_sensitive}
    """
    c = cluster if isinstance(cluster, dict) else {}

    statement = _cluster_statement(c)
    question = (
        c.get("question")
        or c.get("missing_source_request")
        or (
            f"Need fresh evidence to resolve the disputed claim: {statement}"
            if statement
            else "Need fresh evidence to resolve a disputed claim cluster"
        )
    )
    if not isinstance(question, str):
        question = str(question)

    required_type = _coerce_source_type(c.get("required_source_type"))
    min_tier = _coerce_tier(c.get("minimum_quality_tier"))

    deadline = c.get("deadline")
    if not isinstance(deadline, str) or not deadline.strip():
        deadline = _DEADLINE_BY_SOURCE_TYPE.get(required_type.value, _DEFAULT_DEADLINE)

    reason = c.get("reason_decision_sensitive") or c.get("reason")
    if not isinstance(reason, str) or not reason.strip():
        targets = _as_list(c.get("decision_targets"))
        if targets:
            reason = (
                "Decision-sensitive: this cluster can move "
                + ", ".join(str(t) for t in targets)
                + (f" for {team}" if team else "")
            )
        else:
            reason = (
                "Decision-sensitive disagreement could change the recommended pick"
                + (f" for {team}" if team else "")
            )

    return {
        "match_id": match_id,
        "team": team,
        "question": question,
        "required_source_type": required_type.value,
        "minimum_quality_tier": min_tier.value,
        "deadline": deadline,
        "reason_decision_sensitive": reason,
    }
