"""RFC §6 claim graph + §7 consensus scoring + §8 follow-up selection.

All instances here are synthetic ScoutOutput-shaped dicts; nothing touches the
network or spawns a subprocess. Consensus must reward INDEPENDENT FAMILY
agreement, not raw replicate count; disagreement must be high only on contradicted
DECISION targets; follow-up must be narrow and decision-driven; clustering must be
deterministic.
"""
from wcbolao.scout.claim_graph import (
    build_claim_graph,
    select_followups,
    semantic_fingerprint,
)


# --------------------------------------------------------------------------- #
# synthetic builders                                                           #
# --------------------------------------------------------------------------- #
def _src(i, url, stype, publisher="pub"):
    return {
        "id": i,
        "url": url,
        "publisher": publisher,
        "retrieved_at": "2026-06-16T00:00:00Z",
        "evidence": "note",
        "source_type": stype,
    }


# a strong (tier_1/2) and a weak (tier_4/5) source ledger reused per instance.
_STRONG_SOURCES = [
    _src(0, "https://fifa.com/lineups", "official_lineup"),
    _src(1, "https://www.espn.com/report", "match_report"),
]
_WEAK_SOURCES = [
    _src(0, "https://some-blog.com/preview", "analyst_preview"),
    _src(1, "https://twitter.com/x", "other"),
]


def _instance(stage, family, replicate, claims, sources=None, team=None):
    return {
        "stage": stage,
        "model": f"opencode-go/{family}",
        "family": family,
        "replicate": replicate,
        "validated_output": {
            "stage": stage,
            "match_id": "2026-06-16-ARG-ALG",
            "team": team,
            "model": f"opencode-go/{family}",
            "prompt_version": "v1",
            "input_sha256": "deadbeef",
            "claims": claims,
            "sources": sources if sources is not None else _STRONG_SOURCES,
            "features": {},
            "uncertainty": "medium",
            "red_flags": [],
        },
    }


def _fact(statement, source_ids):
    return {
        "claim_class": "fact",
        "statement": statement,
        "source_ids": source_ids,
    }


def _adjustment(statement, target, value, source_ids, confidence=0.7,
                market_known=False):
    return {
        "claim_class": "model_adjustment",
        "statement": statement,
        "source_ids": source_ids,
        "target": target,
        "value": value,
        "cap": abs(value) + 0.05,
        "confidence": confidence,
        "market_known": market_known,
    }


# --------------------------------------------------------------------------- #
# 1. three families agreeing > three replicates of ONE family                 #
# --------------------------------------------------------------------------- #
def test_three_families_beats_three_replicates_of_one():
    stmt = "Argentina starting striker confirmed available and starting"
    # Cluster A: same fact supported by ONE family, three replicates.
    one_family = [
        _instance("roster_ledger", "deepseek", r, [_fact(stmt, [0])])
        for r in (1, 2, 3)
    ]
    graph_one = build_claim_graph(one_family)
    nodes_one = list(graph_one["nodes"].values())
    assert len(nodes_one) == 1
    node_one = nodes_one[0]
    assert len(node_one["families_supporting"]) == 1

    # Cluster B: same fact supported by THREE distinct families, one rep each.
    three_families = [
        _instance("roster_ledger", fam, 1, [_fact(stmt, [0])])
        for fam in ("deepseek", "kimi", "openai")
    ]
    graph_three = build_claim_graph(three_families)
    nodes_three = list(graph_three["nodes"].values())
    assert len(nodes_three) == 1
    node_three = nodes_three[0]
    assert node_three["families_supporting"] == {"deepseek", "kimi", "openai"}

    assert node_three["confidence_score"] > node_one["confidence_score"]


# --------------------------------------------------------------------------- #
# 2. contradicted DECISION target -> disagreement>0 and selected for follow-up #
# --------------------------------------------------------------------------- #
def test_contradicted_decision_target_disagrees_and_is_selected():
    stmt = "Adjust Argentina attack output for the key creator situation home_xg"
    # Two families push home_xg UP, one family pushes it DOWN -> same fingerprint
    # (same target + same statement keywords + same cited source).
    insts = [
        _instance("market_maker_synthesis", "deepseek", 1,
                  [_adjustment(stmt, "home_xg", +0.2, [0])]),
        _instance("market_maker_synthesis", "kimi", 1,
                  [_adjustment(stmt, "home_xg", +0.18, [0])]),
        _instance("market_maker_synthesis", "openai", 1,
                  [_adjustment(stmt, "home_xg", -0.2, [0])]),
    ]
    graph = build_claim_graph(insts)
    assert len(graph["nodes"]) == 1
    node = next(iter(graph["nodes"].values()))

    assert "home_xg" in node["decision_targets"]
    assert node["families_contradicting"]  # openai contradicts
    assert node["disagreement_score"] > 0.0

    selected = select_followups(graph)
    assert node["claim_id"] in selected


# --------------------------------------------------------------------------- #
# 3. a low-impact agreed claim is NOT selected for follow-up                   #
# --------------------------------------------------------------------------- #
def test_low_impact_agreed_claim_not_selected():
    stmt = "Both sides tend to play attractive possession football in midfield"
    insts = [
        _instance("style_matchup", fam, 1, [_fact(stmt, [1])])
        for fam in ("deepseek", "kimi", "openai")
    ]
    graph = build_claim_graph(insts)
    node = next(iter(graph["nodes"].values()))

    # no decision target, no contradiction, colorful prose -> not selected.
    assert node["disagreement_score"] == 0.0
    assert not node["decision_targets"]
    assert select_followups(graph) == []


# --------------------------------------------------------------------------- #
# 3b. two-low-confidence-inference dispute is NOT selected                     #
# --------------------------------------------------------------------------- #
def test_two_low_confidence_inferences_not_selected():
    stmt = "Argentina may press slightly higher than usual in this fixture"
    # non-adjustment inferences, low confidence, even if mildly disagreeing.
    a = {
        "claim_class": "inference",
        "statement": stmt,
        "source_ids": [],
        "confidence": 0.3,
    }
    insts = [
        _instance("style_matchup", "deepseek", 1, [a], sources=_STRONG_SOURCES),
        _instance("style_matchup", "kimi", 1, [a], sources=_STRONG_SOURCES),
    ]
    graph = build_claim_graph(insts)
    assert select_followups(graph) == []


# --------------------------------------------------------------------------- #
# 4. clustering is deterministic                                               #
# --------------------------------------------------------------------------- #
def test_clustering_is_deterministic():
    stmt = "Argentina key creator confirmed to start home_xg"
    insts = [
        _instance("roster_ledger", "deepseek", 1, [_fact(stmt, [0])]),
        _instance("roster_ledger", "kimi", 2, [_fact(stmt, [0])]),
        _instance("roster_ledger", "openai", 1,
                  [_adjustment("Different home_xg bump", "home_xg", 0.1, [0])]),
    ]
    g1 = build_claim_graph(insts)
    g2 = build_claim_graph(list(reversed(insts)))
    # same claim_ids, same semantic keys, same scores regardless of input order.
    assert g1["claim_ids"] == g2["claim_ids"]
    for cid in g1["claim_ids"]:
        assert g1["nodes"][cid]["semantic_key"] == g2["nodes"][cid]["semantic_key"]
        assert (
            g1["nodes"][cid]["confidence_score"]
            == g2["nodes"][cid]["confidence_score"]
        )


def test_semantic_fingerprint_stable_across_phrasing_order():
    a = _fact("Messi confirmed to start for Argentina", [0, 1])
    b = _fact("for Argentina start to confirmed Messi", [1, 0])
    assert semantic_fingerprint(a) == semantic_fingerprint(b)

    # different cited source -> different cluster key.
    c = _fact("Messi confirmed to start for Argentina", [0])
    assert semantic_fingerprint(a) != semantic_fingerprint(c)

    # different adjustment target -> different cluster key.
    d = _adjustment("bump", "home_xg", 0.1, [0])
    e = _adjustment("bump", "away_xg", 0.1, [0])
    assert semantic_fingerprint(d) != semantic_fingerprint(e)


def test_single_weak_source_does_not_score_high():
    stmt = "Argentina likely to dominate possession based on a blog preview"
    insts = [
        _instance("opponent_context", fam, 1, [_fact(stmt, [0])],
                  sources=_WEAK_SOURCES)
        for fam in ("deepseek", "kimi", "openai")
    ]
    graph = build_claim_graph(insts)
    node = next(iter(graph["nodes"].values()))
    # all support cites the SAME single weak source -> capped low despite 3 fams.
    assert node["confidence_score"] <= 0.25


def test_market_known_signal_capped():
    stmt = "Argentina are clear favourites priced in by the market home_xg"
    insts = [
        _instance("market_maker_synthesis", fam, 1,
                  [_adjustment(stmt, "home_xg", 0.2, [0], market_known=True)])
        for fam in ("deepseek", "kimi", "openai")
    ]
    graph = build_claim_graph(insts)
    node = next(iter(graph["nodes"].values()))
    assert node["market_known"] is True
    assert node["confidence_score"] <= 0.35


def test_zero_decision_impact_skips_followup():
    stmt = "Adjust total goals slightly for tempo total_goals"
    insts = [
        _instance("market_maker_synthesis", "deepseek", 1,
                  [_adjustment(stmt, "total_goals", +0.1, [0])]),
        _instance("market_maker_synthesis", "openai", 1,
                  [_adjustment(stmt, "total_goals", -0.1, [0])]),
    ]
    graph = build_claim_graph(insts)
    node = next(iter(graph["nodes"].values()))
    # would normally be selected (contradicted decision target) ...
    assert node["claim_id"] in select_followups(graph)
    # ... but explicit zero impact suppresses it.
    assert select_followups(graph, decision_impact={"total_goals": 0.0}) == []
