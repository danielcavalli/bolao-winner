"""RFC §6 claim graph + RFC §7 consensus scoring (deterministic, no network).

This module turns a flat list of validated scout instances (one per
``stage × model-family × replicate``, all reasoning over the SAME immutable
packet) into a CLAIM GRAPH: claims are clustered by *meaning* (deterministic
semantic fingerprint — RFC §6 explicitly accepts deterministic fingerprints as
the first version, no embeddings), each cluster is scored for CONSENSUS by
independent model-FAMILY agreement (RFC §7 — *not* raw replicate count), and the
decision-sensitive disagreements are selected for recursive follow-up (RFC §8).

Three public entry points:

* :func:`semantic_fingerprint` — deterministic cluster key for a single claim.
* :func:`build_claim_graph` — cluster + score every claim across instances.
* :func:`select_followups` — pick only decision-sensitive clusters to recurse on.

Design rules taken straight from the RFC:

* Consensus rewards multiple DISTINCT families agreeing, multiple distinct
  source ids, higher-tier sources, not-contradicted, not market-known, and
  replicate stability. It must NOT score high when all support cites the same
  single weak (tier_4/5) source, or all merely infer beyond the packet
  (RFC §7 "Consensus must not be treated as truth when…").
* Disagreement is high only when families CONTRADICT on a DECISION target
  (an adjustment target), not when two low-confidence inferences merely differ.
* Follow-up is narrow and decision-driven (RFC §8): touch an adjustment target
  AND (high disagreement OR high-confidence-but-low-source-quality OR
  key-player-availability ambiguity). Low-impact / colorful-prose clusters and
  two-low-confidence-inference disputes are never selected.

Nothing here calls a model or the network. Everything is a pure function of the
validated instance dicts + the immutable packet sources.
"""
from __future__ import annotations

import re
from typing import Any, Iterable, Optional

from wcbolao.scout.contracts import ClaimClass
from wcbolao.scout.source_quality import SourceTier, assign_tier, tier_rank


# --------------------------------------------------------------------------- #
# Normalisation helpers (deterministic fingerprint inputs).                   #
# --------------------------------------------------------------------------- #
# Stopwords stripped from statements before keyword extraction. Kept small and
# domain-neutral so the fingerprint stays stable and language-light; football
# entity tokens (player/team names) are NOT stopworded — they are signal.
_STOPWORDS = frozenset(
    """
    a an and are as at be been being but by can could did do does for from had
    has have he her here him his how i if in into is it its may might more most
    must no nor not of on or our out over own per shall she should so some such
    than that the their them then there these they this those through to too up
    us very was we were what when where which while who whom why will with would
    you your team teams side sides match game fixture will likely should could
    """.split()
)

_TOKEN_RE = re.compile(r"[a-z0-9]+")

# How many top keywords from the statement enter the fingerprint. Bounded so the
# key is stable and small; keywords are sorted (deterministic), not frequency
# ranked, to avoid order sensitivity across replicate phrasings.
_KEYWORD_LIMIT = 8


def _norm_text(value: Any) -> str:
    """Lowercase + collapse whitespace; ``None``/garbage -> ``""``."""
    if value is None:
        return ""
    return re.sub(r"\s+", " ", str(value).strip().lower())


def _norm_target(target: Any) -> str:
    """Normalise an adjustment target to a canonical token (``home_xg`` etc.)."""
    t = _norm_text(target)
    if not t:
        return ""
    # collapse separators so "home xg" / "home-xg" / "home_xg" all agree
    return re.sub(r"[\s\-]+", "_", t)


def _tokens(text: str) -> list[str]:
    return _TOKEN_RE.findall(_norm_text(text))


def _statement_keywords(statement: Any) -> list[str]:
    """Sorted, de-duplicated, stopworded keyword set for a statement.

    Deterministic: sorted (not frequency-ranked) and capped at
    ``_KEYWORD_LIMIT`` so two replicates that phrase the same claim with the same
    salient tokens fingerprint identically regardless of word order.
    """
    seen: set[str] = set()
    for tok in _tokens(statement):
        if tok in _STOPWORDS:
            continue
        if len(tok) <= 1:
            continue
        seen.add(tok)
    return sorted(seen)[:_KEYWORD_LIMIT]


def _entity_tokens(*values: Any) -> list[str]:
    """Sorted normalized team/player name tokens drawn from ``values``."""
    seen: set[str] = set()
    for v in values:
        for tok in _tokens(v):
            if tok in _STOPWORDS:
                continue
            seen.add(tok)
    return sorted(seen)


# --------------------------------------------------------------------------- #
# RFC §6 — semantic fingerprint (deterministic cluster key).                  #
# --------------------------------------------------------------------------- #
def semantic_fingerprint(
    claim: dict,
    *,
    team: Any = None,
) -> str:
    """Deterministic cluster key for a single claim (RFC §6, no embeddings).

    The key is built from, in order:

    * the normalized adjustment ``target`` (if any) — so two adjustments to the
      same target cluster together regardless of phrasing;
    * normalized team / player name tokens (the claim's ``team`` plus any
      provided ``team`` context plus name-like tokens in the statement are folded
      in via the statement keywords below);
    * the sorted ``source_ids`` the claim cites;
    * the top stopworded keywords of the statement (lowercased).

    Same meaning -> same key; different decision target or different cited
    sources -> different key. The function never raises on malformed input.
    """
    if not isinstance(claim, dict):
        claim = {}

    target = _norm_target(claim.get("target"))

    entities = _entity_tokens(team, claim.get("team"))

    src_ids = claim.get("source_ids") or []
    if not isinstance(src_ids, (list, tuple)):
        src_ids = [src_ids]
    norm_src = sorted({str(int(s)) for s in src_ids if _is_int(s)})

    keywords = _statement_keywords(claim.get("statement"))

    parts = [
        f"t={target}",
        f"e={'.'.join(entities)}",
        f"s={'.'.join(norm_src)}",
        f"k={'.'.join(keywords)}",
    ]
    return "|".join(parts)


def _is_int(value: Any) -> bool:
    try:
        int(value)
        return True
    except (TypeError, ValueError):
        return False


# --------------------------------------------------------------------------- #
# Instance / claim access helpers.                                            #
# --------------------------------------------------------------------------- #
def _validated_output(instance: dict) -> dict:
    """Return the ScoutOutput-dict carried by an instance (tolerant)."""
    out = instance.get("validated_output")
    if isinstance(out, dict):
        return out
    # tolerate a pydantic model or anything with model_dump()
    dump = getattr(out, "model_dump", None)
    if callable(dump):
        try:
            d = dump()
            if isinstance(d, dict):
                return d
        except Exception:
            pass
    return {}


def _instance_sources(instance: dict) -> list[dict]:
    out = _validated_output(instance)
    srcs = out.get("sources")
    return [s for s in srcs if isinstance(s, dict)] if isinstance(srcs, list) else []


def _claims(instance: dict) -> list[dict]:
    out = _validated_output(instance)
    claims = out.get("claims")
    return [c for c in claims if isinstance(c, dict)] if isinstance(claims, list) else []


def _claim_is_adjustment(claim: dict) -> bool:
    return _claim_class(claim) == ClaimClass.model_adjustment.value


def _claim_class(claim: dict) -> str:
    cc = claim.get("claim_class")
    if isinstance(cc, ClaimClass):
        return cc.value
    return _norm_text(cc) or ClaimClass.unknown.value


def _claim_tiers(claim: dict, instance_sources: list[dict]) -> list[SourceTier]:
    """Tiers of the packet sources this claim cites (via ``assign_tier``)."""
    tiers: list[SourceTier] = []
    n = len(instance_sources)
    for sid in claim.get("source_ids") or []:
        if not _is_int(sid):
            continue
        i = int(sid)
        if 0 <= i < n:
            tiers.append(assign_tier(instance_sources[i]))
    return tiers


def _best_tier(tiers: Iterable[SourceTier]) -> Optional[SourceTier]:
    best: Optional[SourceTier] = None
    best_rank = 10**9
    for t in tiers:
        r = tier_rank(t)
        if r < best_rank:
            best_rank = r
            best = t
    return best


# --------------------------------------------------------------------------- #
# Contradiction detection.                                                     #
# --------------------------------------------------------------------------- #
# Two adjustment claims to the SAME target with opposite-sign value (beyond a
# small deadband) are contradicting; an adjustment vs an explicit zero is not.
_CONTRADICT_DEADBAND = 1e-6


def _adjustment_direction(claim: dict) -> int:
    """Sign of an adjustment value (+1/-1/0); 0 for non-adjustment / ~zero."""
    if not _claim_is_adjustment(claim):
        return 0
    v = claim.get("value")
    try:
        f = float(v)
    except (TypeError, ValueError):
        return 0
    if f > _CONTRADICT_DEADBAND:
        return 1
    if f < -_CONTRADICT_DEADBAND:
        return -1
    return 0


# --------------------------------------------------------------------------- #
# RFC §6/§7 — build the claim graph.                                          #
# --------------------------------------------------------------------------- #
# Decision targets that, when ambiguous, are decision-sensitive availability
# questions (RFC §8 key-player availability). Heuristic keyword set on the
# canonical statement; deterministic.
_AVAILABILITY_KEYWORDS = frozenset(
    """
    injury injured injuries doubt doubtful fitness fit unfit available
    availability unavailable suspended suspension start starting starter
    benched bench out ruled minutes restriction restricted knock
    """.split()
)

_HIGH_CONFIDENCE = 0.7
_LOW_TIER_RANK = tier_rank(SourceTier.tier_4_preview)  # >=4 is weak (tier_4/5)


def _node_template(claim_id: str, semantic_key: str, claim: dict) -> dict:
    return {
        "claim_id": claim_id,
        "claim_class": _claim_class(claim),
        "semantic_key": semantic_key,
        "canonical_statement": _norm_text(claim.get("statement")),
        "source_ids": set(),
        "supporting_instances": [],
        "contradicting_instances": [],
        "families_supporting": set(),
        "families_contradicting": set(),
        "source_tiers": [],
        "market_known": False,
        "decision_targets": set(),
        "_directions": {},          # family -> set of adjustment directions (internal)
        "_confidences": [],         # internal: confidences seen
        "_statements": [],          # internal: for canonical-statement choice
        "_n_market_known": 0,
        "_n_claims": 0,
    }


def build_claim_graph(instances: list[dict]) -> dict:
    """Cluster every claim across ``instances`` and score consensus (RFC §6/§7).

    ``instances`` is a list of dicts shaped::

        {stage, model, family, replicate, validated_output(ScoutOutput-dict)}

    Returns ``{"nodes": {claim_id: node, ...}, "claim_ids": [...]}`` where each
    node carries the RFC §6 fields plus the computed ``confidence_score`` /
    ``disagreement_score`` / ``needs_followup``.

    Clustering is by :func:`semantic_fingerprint`; ``claim_id`` is the
    deterministic ``"c{index}"`` assigned in sorted-key order, so the same
    instance set always yields the same graph (clustering is deterministic).
    """
    instances = instances or []

    # First pass: cluster claims by fingerprint, collecting raw membership.
    clusters: dict[str, dict] = {}
    for inst in instances:
        if not isinstance(inst, dict):
            continue
        family = _norm_text(inst.get("family")) or _norm_text(inst.get("model")) or "?"
        stage = _norm_text(inst.get("stage"))
        replicate = inst.get("replicate")
        team_ctx = _validated_output(inst).get("team")
        inst_sources = _instance_sources(inst)

        for claim in _claims(inst):
            key = semantic_fingerprint(claim, team=team_ctx)
            node = clusters.get(key)
            if node is None:
                node = _node_template("", key, claim)
                clusters[key] = node

            ref = {
                "stage": stage,
                "model": _norm_text(inst.get("model")),
                "family": family,
                "replicate": replicate,
                "claim_class": _claim_class(claim),
            }

            node["_n_claims"] += 1
            node["_statements"].append(_norm_text(claim.get("statement")))

            # source ids + tiers
            for sid in claim.get("source_ids") or []:
                if _is_int(sid):
                    node["source_ids"].add(int(sid))
            for tier in _claim_tiers(claim, inst_sources):
                node["source_tiers"].append(tier.value)

            # market-known accounting
            if bool(claim.get("market_known")):
                node["_n_market_known"] += 1

            # adjustment target + direction
            direction = _adjustment_direction(claim)
            if _claim_is_adjustment(claim):
                tgt = _norm_target(claim.get("target"))
                if tgt:
                    node["decision_targets"].add(tgt)
                node["_directions"].setdefault(family, set()).add(direction)

            # confidence
            conf = claim.get("confidence")
            if conf is not None:
                try:
                    node["_confidences"].append(float(conf))
                except (TypeError, ValueError):
                    pass

            # support / contradiction membership is decided in pass two (needs
            # the per-family majority direction), so record the ref + its dir.
            ref["_direction"] = direction
            node.setdefault("_refs", []).append((family, ref))

    # Second pass: resolve support vs contradiction per family, finalise scores.
    nodes: dict[str, dict] = {}
    for idx, key in enumerate(sorted(clusters.keys())):
        node = clusters[key]
        claim_id = f"c{idx}"
        node["claim_id"] = claim_id

        _resolve_membership(node)
        _finalise_node(node)

        nodes[claim_id] = node

    return {"nodes": nodes, "claim_ids": list(nodes.keys())}


def _family_majority_direction(directions: set[int]) -> int:
    """Reduce a family's observed adjustment directions to one sign.

    A family is 'supporting' the cluster's dominant direction; here we collapse
    its own observations: if it ever pushed a non-zero direction and they do not
    cancel, return that sign, else 0.
    """
    nonzero = {d for d in directions if d != 0}
    if nonzero == {1}:
        return 1
    if nonzero == {-1}:
        return -1
    return 0  # mixed or all-zero


def _resolve_membership(node: dict) -> None:
    """Split refs into supporting/contradicting using per-family direction.

    For adjustment clusters: the cluster's dominant direction is the sign held by
    the most families; families holding the opposite non-zero sign CONTRADICT.
    For non-adjustment clusters: every instance supports (mere phrasing variants
    of the same fingerprinted claim are agreement, not contradiction).
    """
    refs = node.pop("_refs", [])
    directions = node.pop("_directions", {})

    # Per-family resolved direction (only meaningful for adjustment clusters).
    fam_dir = {
        fam: _family_majority_direction(dirs) for fam, dirs in directions.items()
    }
    signed = [d for d in fam_dir.values() if d != 0]
    dominant = 0
    if signed:
        n_pos = signed.count(1)
        n_neg = signed.count(-1)
        if n_pos > n_neg:
            dominant = 1
        elif n_neg > n_pos:
            dominant = -1
        else:
            dominant = 1  # tie -> treat +1 as dominant deterministically

    for family, ref in refs:
        contradicts = False
        if dominant != 0:
            fd = fam_dir.get(family, 0)
            if fd != 0 and fd != dominant:
                contradicts = True
        if contradicts:
            node["contradicting_instances"].append(ref)
            node["families_contradicting"].add(family)
        else:
            node["supporting_instances"].append(ref)
            node["families_supporting"].add(family)


# --------------------------------------------------------------------------- #
# RFC §7 — consensus + disagreement scoring.                                  #
# --------------------------------------------------------------------------- #
def _replicate_stability(supporting: list[dict]) -> float:
    """Fraction in [0,1]: are families internally consistent across replicates?

    For each supporting family with >1 replicate, agreement is rewarded. A single
    replicate is neutral (0.5). Mixed signals are not directly observable here
    (contradictions already split membership), so stability is driven by whether
    families contributed multiple consistent supporting instances.
    """
    by_family: dict[str, int] = {}
    for ref in supporting:
        by_family[ref["family"]] = by_family.get(ref["family"], 0) + 1
    if not by_family:
        return 0.0
    # families that repeated (>=2 supporting reps) are 'stable'; singletons 0.5.
    score = 0.0
    for _, n in by_family.items():
        score += 1.0 if n >= 2 else 0.5
    return min(1.0, score / max(1, len(by_family)))


def _finalise_node(node: dict) -> None:
    """Compute confidence_score, disagreement_score, needs_followup; tidy types."""
    fams_sup = node["families_supporting"]
    fams_con = node["families_contradicting"]
    n_fam_sup = len(fams_sup)
    n_fam_con = len(fams_con)
    n_sources = len(node["source_ids"])
    tiers = [SourceTier(t) for t in node["source_tiers"]]
    best = _best_tier(tiers)

    # market-known if a majority of contributing claims flagged it.
    n_claims = max(1, node.pop("_n_claims", 0))
    node["market_known"] = node.pop("_n_market_known", 0) * 2 >= n_claims

    # canonical statement: the most common normalized statement (deterministic
    # tie-break: longest then lexicographic) so the cluster reads sensibly.
    statements = node.pop("_statements", [])
    if statements:
        counts: dict[str, int] = {}
        for s in statements:
            counts[s] = counts.get(s, 0) + 1
        node["canonical_statement"] = max(
            counts, key=lambda s: (counts[s], len(s), s)
        )

    confidences = node.pop("_confidences", [])
    mean_conf = sum(confidences) / len(confidences) if confidences else 0.0

    # ---- consensus_score (RFC §7) ----------------------------------------- #
    # Independent-family agreement dominates (NOT raw replicate count): the
    # family term saturates at the number of distinct supporting families.
    family_term = _saturate(n_fam_sup, full=3)          # 0,0.33,0.67,1.0...
    source_term = _saturate(n_sources, full=2)          # multiple distinct sources

    # source-tier quality term: best supporting tier. tier_1 -> 1.0 .. tier_5 ->0.
    tier_term = _tier_quality(best)

    # not-contradicted term.
    contra_penalty = 1.0 if n_fam_con == 0 else max(0.0, 1.0 - 0.5 * n_fam_con)

    # replicate stability.
    stability = _replicate_stability(node["supporting_instances"])

    # base weighted blend.
    score = (
        0.42 * family_term
        + 0.18 * source_term
        + 0.22 * tier_term
        + 0.18 * stability
    )
    score *= contra_penalty

    # ---- the RFC §7 "must NOT score high" guards -------------------------- #
    # (a) all support cites the SAME single weak (tier_4/5) source.
    only_weak = bool(tiers) and all(tier_rank(t) >= _LOW_TIER_RANK for t in tiers)
    single_source = n_sources <= 1
    if only_weak and single_source:
        score = min(score, 0.25)

    # (b) all support merely infers beyond the packet (no fact, no source).
    all_inference = (
        node["claim_class"] != ClaimClass.fact.value and n_sources == 0
    )
    if all_inference:
        score = min(score, 0.3)

    # (c) market-known signal cannot be re-harvested as confident edge.
    if node["market_known"]:
        score = min(score, 0.35)

    node["confidence_score"] = round(_clip01(score), 4)

    # ---- disagreement_score (RFC §7/§8) ----------------------------------- #
    # High only when families CONTRADICT on a DECISION target. Non-decision
    # contradictions and two-low-confidence-inference disputes stay low.
    is_decision = bool(node["decision_targets"])
    if n_fam_con > 0 and is_decision:
        # scale by how split the families are.
        total_fam = max(1, n_fam_sup + n_fam_con)
        split = n_fam_con / total_fam
        disagreement = 0.5 + 0.5 * split
    elif n_fam_con > 0:
        disagreement = 0.25  # disagreement exists but not on a decision target
    else:
        disagreement = 0.0
    node["disagreement_score"] = round(_clip01(disagreement), 4)

    # ---- needs_followup (cheap pre-flag; select_followups is authoritative) #
    node["needs_followup"] = _needs_followup(
        node, mean_conf=mean_conf, best_tier=best
    )

    # tidy: expose sets as sorted lists for JSON-determinism, keep sets too?
    # RFC §6 specifies families_* as SETs; keep them as sets in-memory but also
    # provide sorted lists for serialisation downstream.
    node["source_ids"] = sorted(node["source_ids"])
    node["decision_targets"] = sorted(node["decision_targets"])
    node["source_tiers"] = sorted(
        set(node["source_tiers"]), key=lambda t: tier_rank(SourceTier(t))
    )
    node["_mean_confidence"] = round(mean_conf, 4)


def _needs_followup(node: dict, *, mean_conf: float, best_tier) -> bool:
    """Pre-flag: decision-sensitive cluster worth a closer look."""
    if not node["decision_targets"] and not _looks_like_availability(node):
        return False
    high_disagree = node["disagreement_score"] >= 0.5
    low_quality_tier = best_tier is None or tier_rank(best_tier) >= _LOW_TIER_RANK
    high_conf_low_quality = mean_conf >= _HIGH_CONFIDENCE and low_quality_tier
    avail_ambiguous = _looks_like_availability(node) and node["disagreement_score"] > 0.0
    return bool(high_disagree or high_conf_low_quality or avail_ambiguous)


def _looks_like_availability(node: dict) -> bool:
    toks = set(_tokens(node.get("canonical_statement", "")))
    return bool(toks & _AVAILABILITY_KEYWORDS)


# --------------------------------------------------------------------------- #
# Small numeric helpers.                                                       #
# --------------------------------------------------------------------------- #
def _clip01(x: float) -> float:
    if x < 0.0:
        return 0.0
    if x > 1.0:
        return 1.0
    return float(x)


def _saturate(n: int, *, full: int) -> float:
    """Map a count to [0,1], reaching 1.0 at ``full`` (diminishing returns)."""
    if n <= 0:
        return 0.0
    if n >= full:
        return 1.0
    return n / float(full)


_TIER_QUALITY = {
    SourceTier.tier_1_primary: 1.0,
    SourceTier.tier_2_data: 0.85,
    SourceTier.tier_3_reporting: 0.6,
    SourceTier.tier_4_preview: 0.3,
    SourceTier.tier_5_weak: 0.0,
}


def _tier_quality(best_tier: Optional[SourceTier]) -> float:
    if best_tier is None:
        return 0.0
    return _TIER_QUALITY.get(best_tier, 0.0)


# --------------------------------------------------------------------------- #
# RFC §8 — follow-up selection.                                               #
# --------------------------------------------------------------------------- #
def select_followups(
    graph: dict,
    decision_impact: Optional[dict] = None,
) -> list[str]:
    """Select DECISION-SENSITIVE clusters for recursive follow-up (RFC §8).

    A cluster is selected only when it touches an adjustment (decision) target —
    OR raises a key-player-availability ambiguity — AND meets one of:

    * high disagreement (families contradict on a decision target);
    * high confidence but low source quality (tier_4/5 best support);
    * key-player-availability ambiguity (availability wording + any disagreement).

    NOT selected: low-impact / colorful-prose clusters (no decision target, no
    availability wording), and two-low-confidence-inference disputes (a
    disagreement between non-adjustment, low-confidence inferences).

    ``decision_impact`` (optional) maps ``decision_target -> impact_score``; a
    target whose impact is explicitly ``0`` is treated as low-impact and its
    cluster is skipped even if it otherwise qualifies.

    Returns ``claim_id``s in deterministic (sorted) order.
    """
    if not isinstance(graph, dict):
        return []
    nodes = graph.get("nodes")
    if not isinstance(nodes, dict):
        return []

    impact = decision_impact if isinstance(decision_impact, dict) else {}
    selected: list[str] = []

    for claim_id in sorted(nodes.keys()):
        node = nodes[claim_id]
        if not isinstance(node, dict):
            continue

        targets = node.get("decision_targets") or []
        is_availability = _looks_like_availability(node)

        # Gate 1: must be decision-sensitive (touches a target) or availability.
        if not targets and not is_availability:
            continue

        # Respect an explicit zero decision-impact -> low-impact, skip.
        if targets and impact:
            impacts = [impact.get(t) for t in targets if t in impact]
            if impacts and all(_is_zero_impact(v) for v in impacts):
                continue

        disagreement = float(node.get("disagreement_score") or 0.0)
        confidence = float(node.get("_mean_confidence") or 0.0)
        best_rank = _best_rank_from_node(node)
        low_quality = best_rank >= _LOW_TIER_RANK

        high_disagree = disagreement >= 0.5
        high_conf_low_quality = confidence >= _HIGH_CONFIDENCE and low_quality
        avail_ambiguous = is_availability and disagreement > 0.0

        # Reject the two-low-confidence-inference dispute: a non-adjustment,
        # low-confidence cluster whose only signal is mild disagreement.
        is_adjustment_cluster = bool(targets)
        if (
            not is_adjustment_cluster
            and not avail_ambiguous
            and confidence < _HIGH_CONFIDENCE
        ):
            continue

        if high_disagree or high_conf_low_quality or avail_ambiguous:
            selected.append(claim_id)

    return selected


def _is_zero_impact(value: Any) -> bool:
    try:
        return float(value) == 0.0
    except (TypeError, ValueError):
        return False


def _best_rank_from_node(node: dict) -> int:
    tiers = node.get("source_tiers") or []
    best = 10**9
    for t in tiers:
        try:
            r = tier_rank(SourceTier(t))
        except Exception:
            continue
        best = min(best, r)
    return best
