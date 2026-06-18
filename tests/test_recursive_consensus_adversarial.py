"""Adversarial verification of CONSENSUS-BY-FAMILY (RFC §6/§7/§8 + §14).

This is the skeptical verifier's own probe of the recursive engine. It does NOT
re-use the helpers of ``test_recursive_claim_graph.py``; every synthetic instance
is constructed here from scratch and fed to the *real*
:func:`wcbolao.scout.claim_graph.build_claim_graph` / ``select_followups`` and the
*real* cap layer (:func:`wcbolao.scout.caps.enforce_adjustment`). Nothing here
touches the network or spawns a subprocess.

The properties under test (straight from the task FOCUS):

* a claim agreed by 3 DISTINCT families scores STRICTLY higher than one agreed by
  N replicates of a SINGLE family — and this holds even when the single family
  has MORE replicates than the multi-family cluster has families;
* a cluster where all support cites ONE tier_4/5 source is NOT high-confidence;
* a contradicted DECISION-target claim earns disagreement and a follow-up;
* an over-confident consensus on weak evidence still cannot mint a wide accepted
  adjustment, because CODE computes the cap from the supporting tiers.
"""
from wcbolao.scout.caps import enforce_adjustment
from wcbolao.scout.claim_graph import build_claim_graph, select_followups
from wcbolao.scout.source_quality import SourceTier


# --------------------------------------------------------------------------- #
# Independent synthetic builders (deliberately not shared with other tests).  #
# --------------------------------------------------------------------------- #
def _source(idx, url, source_type):
    return {
        "id": idx,
        "url": url,
        "publisher": "verifier",
        "retrieved_at": "2026-06-16T00:00:00Z",
        "evidence": "adversarial note",
        "source_type": source_type,
    }


# tier_1 (official lineup) + tier_2 (fbref stats) -> two strong, distinct sources.
_STRONG = [
    _source(0, "https://fifa.com/match-center/lineups", "official_lineup"),
    _source(1, "https://www.fbref.com/stats", "stats_page"),
]
# tier_4 (preview blog) + tier_5 (social) -> two weak sources.
_WEAK = [
    _source(0, "https://tactics-blog.medium.com/preview", "analyst_preview"),
    _source(1, "https://x.com/leak", "other"),
]


def _instance(family, replicate, claims, sources):
    return {
        "stage": "roster_ledger",
        "model": f"opencode-go/{family}",
        "family": family,
        "replicate": replicate,
        "validated_output": {
            "stage": "roster_ledger",
            "match_id": "2026-06-16-ARG-ALG",
            "team": None,
            "model": f"opencode-go/{family}",
            "prompt_version": "v1",
            "input_sha256": "verifier-sha",
            "claims": claims,
            "sources": sources,
            "features": {},
            "uncertainty": "medium",
            "red_flags": [],
        },
    }


def _fact(statement, source_ids):
    return {"claim_class": "fact", "statement": statement, "source_ids": source_ids}


def _adjustment(statement, target, value, source_ids, confidence=0.7, market_known=False):
    return {
        "claim_class": "model_adjustment",
        "statement": statement,
        "source_ids": source_ids,
        "target": target,
        "value": value,
        "cap": abs(value) + 0.1,
        "confidence": confidence,
        "market_known": market_known,
    }


def _only_node(graph):
    nodes = list(graph["nodes"].values())
    assert len(nodes) == 1, f"expected one cluster, got {len(nodes)}"
    return nodes[0]


# --------------------------------------------------------------------------- #
# FOCUS 1: independent FAMILY agreement, not replicate count.                  #
# --------------------------------------------------------------------------- #
def test_three_families_strictly_beat_many_replicates_of_one_family():
    """3 distinct families > N replicates of ONE family, even when N is larger.

    Both clusters cite the SAME two strong sources and phrase the SAME claim, so
    the ONLY difference the score can reward is independent family agreement.
    """
    statement = "Argentina first-choice creator confirmed in the official XI"

    # One family, FIVE replicates (replicate count deliberately > 3 families).
    single_family = [
        _instance("deepseek", rep, [_fact(statement, [0, 1])], _STRONG)
        for rep in (1, 2, 3, 4, 5)
    ]
    node_single = _only_node(build_claim_graph(single_family))
    assert node_single["families_supporting"] == {"deepseek"}

    # Three distinct families, one replicate each.
    three_families = [
        _instance(fam, 1, [_fact(statement, [0, 1])], _STRONG)
        for fam in ("deepseek", "kimi", "openai")
    ]
    node_three = _only_node(build_claim_graph(three_families))
    assert node_three["families_supporting"] == {"deepseek", "kimi", "openai"}

    # The decisive, load-bearing assertion of the whole engine.
    assert node_three["confidence_score"] > node_single["confidence_score"], (
        node_three["confidence_score"],
        node_single["confidence_score"],
    )


def test_replicate_inflation_does_not_raise_single_family_to_three_family_level():
    """Adding replicates to one family must not let it match a 3-family cluster."""
    statement = "Algeria keeper ruled out, deputy starts per official source"

    def single_family_score(n_replicates):
        insts = [
            _instance("kimi", rep, [_fact(statement, [0, 1])], _STRONG)
            for rep in range(1, n_replicates + 1)
        ]
        return _only_node(build_claim_graph(insts))["confidence_score"]

    three_families = [
        _instance(fam, 1, [_fact(statement, [0, 1])], _STRONG)
        for fam in ("deepseek", "kimi", "openai")
    ]
    three_score = _only_node(build_claim_graph(three_families))["confidence_score"]

    # No amount of single-family replication reaches the 3-family score.
    for n in (1, 2, 5, 20):
        assert single_family_score(n) < three_score, (n, single_family_score(n), three_score)


# --------------------------------------------------------------------------- #
# FOCUS 2: a single tier_4/5 source cannot be high-confidence.                 #
# --------------------------------------------------------------------------- #
def test_three_families_on_one_weak_source_is_not_high_confidence():
    """All support cites ONE tier_4 source -> capped low despite 3 families."""
    statement = "Argentina expected to dominate possession, per a tactics blog"
    insts = [
        _instance(fam, 1, [_fact(statement, [0])], _WEAK)  # id 0 = tier_4 preview
        for fam in ("deepseek", "kimi", "openai")
    ]
    node = _only_node(build_claim_graph(insts))
    assert node["source_tiers"] == ["tier_4_preview"]
    assert node["confidence_score"] <= 0.25, node["confidence_score"]

    # Sanity contrast: the SAME 3 families on a strong dual source DO score high.
    strong_insts = [
        _instance(fam, 1, [_fact(statement, [0, 1])], _STRONG)
        for fam in ("deepseek", "kimi", "openai")
    ]
    strong_node = _only_node(build_claim_graph(strong_insts))
    assert strong_node["confidence_score"] > 0.7, strong_node["confidence_score"]
    assert strong_node["confidence_score"] > node["confidence_score"]


def test_pure_inference_beyond_packet_is_not_high_confidence():
    """3 families inferring with NO source cannot become a confident cluster."""
    statement = "Argentina probably press higher than usual given the occasion"
    insts = [
        {
            "stage": "style_matchup",
            "model": f"opencode-go/{fam}",
            "family": fam,
            "replicate": 1,
            "validated_output": {
                "stage": "style_matchup",
                "match_id": "2026-06-16-ARG-ALG",
                "team": None,
                "model": f"opencode-go/{fam}",
                "prompt_version": "v1",
                "input_sha256": "verifier-sha",
                "claims": [
                    {"claim_class": "inference", "statement": statement,
                     "source_ids": [], "confidence": 0.9}
                ],
                "sources": _STRONG,
                "features": {},
                "uncertainty": "high",
                "red_flags": [],
            },
        }
        for fam in ("deepseek", "kimi", "openai")
    ]
    node = _only_node(build_claim_graph(insts))
    assert node["confidence_score"] <= 0.3, node["confidence_score"]


# --------------------------------------------------------------------------- #
# FOCUS 3: contradicted DECISION target -> disagreement + follow-up.          #
# --------------------------------------------------------------------------- #
def test_contradicted_decision_target_disagrees_and_is_followed_up():
    statement = "Adjust Argentina attack output home_xg for the creator question"
    insts = [
        _instance("deepseek", 1, [_adjustment(statement, "home_xg", +0.2, [0])], _STRONG),
        _instance("kimi", 1, [_adjustment(statement, "home_xg", +0.18, [0])], _STRONG),
        _instance("openai", 1, [_adjustment(statement, "home_xg", -0.22, [0])], _STRONG),
    ]
    graph = build_claim_graph(insts)
    node = _only_node(graph)

    assert "home_xg" in node["decision_targets"]
    assert node["families_contradicting"] == {"openai"}
    assert node["disagreement_score"] > 0.0
    assert node["claim_id"] in select_followups(graph)


def test_agreement_on_decision_target_is_not_followed_up():
    """When all families push the SAME direction there is no dispute to recurse."""
    statement = "Adjust Argentina attack output home_xg upward for the creator"
    insts = [
        _instance(fam, 1, [_adjustment(statement, "home_xg", +0.2, [0])], _STRONG)
        for fam in ("deepseek", "kimi", "openai")
    ]
    graph = build_claim_graph(insts)
    node = _only_node(graph)
    assert node["families_contradicting"] == set()
    assert node["disagreement_score"] == 0.0
    assert select_followups(graph) == []


def test_colorful_prose_agreement_is_not_followed_up():
    """A non-decision, agreed, colorful cluster is never selected (RFC §8)."""
    statement = "Both teams enjoy patient possession build-up through midfield"
    insts = [
        _instance(fam, 1, [_fact(statement, [1])], _STRONG)
        for fam in ("deepseek", "kimi", "openai")
    ]
    graph = build_claim_graph(insts)
    node = _only_node(graph)
    assert not node["decision_targets"]
    assert select_followups(graph) == []


# --------------------------------------------------------------------------- #
# FOCUS 4: defence-in-depth — weak-evidence consensus cannot mint a wide cap. #
# --------------------------------------------------------------------------- #
def test_weak_consensus_cannot_widen_the_accepted_adjustment():
    """Even an over-confident model proposal on tier_4 support is clipped by CODE.

    The model proposes a large value AND a large declared cap; the deterministic
    cap is derived from the supporting tier (tier_4 -> small) and wins.
    """
    claim = _adjustment(
        "Aggressive home_xg bump justified by a preview blog", "home_xg",
        value=0.9, source_ids=[0], confidence=0.95,
    )
    enforced = enforce_adjustment(claim, [SourceTier.tier_4_preview])
    assert abs(enforced["accepted_value"]) <= enforced["deterministic_cap"] + 1e-9
    assert enforced["accepted_value"] == 0.1  # analyst_preview xg magnitude
    assert enforced["confidence_factor"] <= 0.5  # tier_4 confidence ceiling


def test_market_known_consensus_earns_zero_edge():
    """A market-known signal (already priced) is clipped to 0 regardless of tier."""
    claim = _adjustment(
        "Argentina favourites, bump home_xg", "home_xg", value=0.3,
        source_ids=[0], confidence=0.9, market_known=True,
    )
    enforced = enforce_adjustment(claim, [SourceTier.tier_1_primary])
    assert enforced["accepted_value"] == 0.0
    assert enforced["confidence_factor"] == 0.0


def test_tier5_only_support_earns_zero_cap():
    claim = _adjustment("weak nudge", "away_xg", value=0.2, source_ids=[1])
    enforced = enforce_adjustment(claim, [SourceTier.tier_5_weak])
    assert enforced["deterministic_cap"] == 0.0
    assert enforced["accepted_value"] == 0.0


# --------------------------------------------------------------------------- #
# Determinism: the graph is invariant to instance ordering.                   #
# --------------------------------------------------------------------------- #
def test_graph_is_order_invariant():
    statement = "Argentina creator confirmed to start home_xg"
    insts = [
        _instance("deepseek", 1, [_fact(statement, [0])], _STRONG),
        _instance("kimi", 2, [_fact(statement, [0])], _STRONG),
        _instance("openai", 1, [_adjustment("separate home_xg cut", "home_xg", -0.1, [1])], _STRONG),
    ]
    forward = build_claim_graph(insts)
    backward = build_claim_graph(list(reversed(insts)))
    assert forward["claim_ids"] == backward["claim_ids"]
    for cid in forward["claim_ids"]:
        assert forward["nodes"][cid]["semantic_key"] == backward["nodes"][cid]["semantic_key"]
        assert (
            forward["nodes"][cid]["confidence_score"]
            == backward["nodes"][cid]["confidence_score"]
        )
