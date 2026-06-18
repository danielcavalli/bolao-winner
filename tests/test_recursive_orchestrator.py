"""RFC §4/§5/§10/§11/§12/§15 recursive orchestrator — MOCKED (no network).

A ``FakeRunnerFactory`` returns canned per-``(stage, family)`` ScoutOutput JSON;
``run_recursive`` over a synthetic packet (coverage=proceed) must produce
claim-graph.json, consensus.json, accepted-adjustments.json; every accepted
adjustment must satisfy ``|accepted_value| <= deterministic_cap``; a
blocked-coverage packet must return ``status=blocked`` with NO scout calls; and
the SAME packet_sha256 must be used by every instance. Nothing here spawns a
subprocess or touches the network.
"""
import hashlib
import json
from dataclasses import dataclass

import pytest

from wcbolao.scout.recursive import (
    DEFAULT_CONFIG,
    ModelSpec,
    RecursiveScoutConfig,
    run_recursive,
)


# --------------------------------------------------------------------------- #
# Fake runner (no subprocess / no network).                                   #
# --------------------------------------------------------------------------- #
@dataclass
class _FakeResult:
    text: str
    cost: float = 0.001
    tokens: dict = None

    def __post_init__(self):
        if self.tokens is None:
            self.tokens = {"input": 10, "output": 10}


class _FakeRunner:
    """Returns canned ScoutOutput JSON keyed by (stage, family); counts calls."""

    def __init__(self, spec, canned, call_log):
        self.spec = spec
        self.canned = canned
        self.call_log = call_log

    def run(self, prompt, artifact_dir=None, attach_files=None):
        # infer the stage from the prompt (stages.build_prompt embeds `stage `...).
        stage = _stage_from_prompt(prompt)
        self.call_log.append((stage, self.spec.family))
        payload = self.canned.get((stage, self.spec.family))
        if payload is None:
            payload = self.canned.get(stage, {"claims": [], "features": {},
                                              "uncertainty": "high", "red_flags": []})
        return _FakeResult(text=json.dumps(payload))


_KNOWN_STAGES = (
    "roster_ledger",
    "creation_network",
    "opponent_context",
    "style_matchup",
    "market_maker_synthesis",
    "red_team_review",
)


def _stage_from_prompt(prompt: str) -> str:
    # adjudication prompt has a distinct header.
    if "adjudicating one disputed claim cluster" in prompt:
        return "adjudication"
    for st in _KNOWN_STAGES:
        if f"stage `{st}`" in prompt:
            return st
    return "unknown"


class FakeRunnerFactory:
    """Injectable runner_factory(spec)->runner returning canned outputs."""

    def __init__(self, canned):
        self.canned = canned
        self.call_log: list = []

    def __call__(self, spec):
        return _FakeRunner(spec, self.canned, self.call_log)


# --------------------------------------------------------------------------- #
# Synthetic packet helpers.                                                    #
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


def _packet(sources, market=None):
    pkt = {
        "match_id": "2026-06-16-ARG-ALG",
        "key": "ARG-ALG",
        "kickoff_et": "2026-06-16T12:00:00Z",
        "teams": ["Argentina", "Algeria"],
        "group": "A",
        "sources": sources,
        "team_evidence": {"Argentina": [], "Algeria": []},
        "n_evidence_facts": len(sources),
    }
    if market is not None:
        pkt["market"] = market
    pkt["input_sha256"] = hashlib.sha256(
        json.dumps(pkt, sort_keys=True).encode()
    ).hexdigest()
    return pkt


def _proceed_packet():
    """Packet whose coverage gate returns 'proceed' (all classes present)."""
    sources = [
        _src(0, "https://www.bet365.com/odds", "odds_screen"),
        _src(1, "https://fifa.com/lineups", "official_lineup"),
        _src(2, "https://www.espn.com/report", "match_report"),
        _src(3, "https://www.fbref.com/stats", "stats_page"),
        _src(4, "https://www.afa.com.ar/injury", "injury_report"),
    ]
    market = {
        "p_home": 0.55, "p_draw": 0.25, "p_away": 0.20,
        "p_over25": 0.52, "lambda_home": 1.6, "lambda_away": 1.0,
        "n_books_1x2": 4,
    }
    pkt = _packet(sources, market)
    # team_context supplies the soft classes so status == proceed.
    pkt["team_context"] = {
        "home": {"team_schema": {"formation_family": "433"},
                 "play_patterns": [{"play_id": "p1"}],
                 "roster_continuity": [{"continuity_score": 0.9}],
                 "coach_profile": {"name": "x"},
                 "probable_lineup": {"x": 1},
                 "availability": [{"status": "fit"}]},
        "away": {"team_schema": {"formation_family": "442"},
                 "play_patterns": [{"play_id": "p2"}],
                 "roster_continuity": [{"continuity_score": 0.8}],
                 "coach_profile": {"name": "y"},
                 "probable_lineup": {"y": 1},
                 "availability": [{"status": "fit"}]},
    }
    pkt["input_sha256"] = hashlib.sha256(
        json.dumps(pkt, sort_keys=True).encode()
    ).hexdigest()
    return pkt


def _blocked_packet():
    """No odds and no availability -> high-impact classes missing -> blocked."""
    return _packet([_src(0, "https://blog.example/preview", "analyst_preview")])


# --------------------------------------------------------------------------- #
# Canned scout outputs per (stage, family).                                    #
# --------------------------------------------------------------------------- #
def _evidence_payload(statement, source_ids):
    return {
        "claims": [
            {"claim_class": "fact", "statement": statement, "source_ids": source_ids},
        ],
        "features": {},
        "uncertainty": "medium",
        "red_flags": [],
    }


def _synthesis_payload():
    # A real adjustment backed by tier_1 (official_lineup id=1) so the
    # deterministic cap is non-zero, and an over-cap proposal that code must clip.
    return {
        "claims": [
            {
                "claim_class": "model_adjustment",
                "statement": "home creation node confirmed available, nudge home_xg",
                "source_ids": [1],
                "target": "home_xg",
                "value": 0.20,
                "cap": 0.25,
                "confidence": 0.8,
                "market_known": False,
            },
            {
                # over-cap proposal: declared value far above any deterministic cap.
                "claim_class": "model_adjustment",
                "statement": "aggressive away_xg cut on preview only",
                "source_ids": [0],   # odds_screen -> market info, cap ~0
                "target": "away_xg",
                "value": 0.9,
                "cap": 1.0,
                "confidence": 0.9,
                "market_known": True,
            },
        ],
        "features": {},
        "uncertainty": "medium",
        "red_flags": [],
    }


def _redteam_payload(flag=False):
    return {
        "claims": [],
        "features": {},
        "uncertainty": "low",
        "red_flags": (["accepted adjustment double-counts market"] if flag else []),
    }


def _canned(redteam_flag=False):
    families = ("deepseek", "kimi", "openai")
    canned = {}
    for fam in families:
        canned[("roster_ledger", fam)] = _evidence_payload(
            "Argentina key creation node confirmed in official lineup", [1])
        canned[("creation_network", fam)] = _evidence_payload(
            "Argentina creation is central playmaker dependent", [2])
        canned[("opponent_context", fam)] = _evidence_payload(
            "recent Argentina win came against full-strength peer", [2])
        canned[("style_matchup", fam)] = _evidence_payload(
            "Algeria low block resists Argentina pressing", [3])
    canned[("market_maker_synthesis", "openai")] = _synthesis_payload()
    canned[("market_maker_synthesis", "deepseek")] = _synthesis_payload()
    canned[("market_maker_synthesis", "kimi")] = _synthesis_payload()
    for fam in families:
        canned[("red_team_review", fam)] = _redteam_payload(redteam_flag)
    # adjudication (if any followups fire): accept nothing, stay uncertain.
    canned["adjudication"] = {
        "adjudication": "uncertain", "reason": "not enough evidence",
        "accepted_claim_ids": [], "rejected_claim_ids": [],
        "missing_source_request": None, "allowed_adjustment_targets": [],
    }
    return canned


# --------------------------------------------------------------------------- #
# Tests                                                                        #
# --------------------------------------------------------------------------- #
def test_blocked_coverage_returns_blocked_without_any_scout_call(tmp_path):
    factory = FakeRunnerFactory(_canned())
    pkt = _blocked_packet()

    result = run_recursive(
        "2026-06-16-ARG-ALG", pkt, config=DEFAULT_CONFIG,
        run_dir=str(tmp_path / "run"), runner_factory=factory,
    )

    assert result["status"] == "blocked"
    assert result["coverage"]["status"] == "blocked"
    # FAIL CLOSED: not a single model call was made.
    assert factory.call_log == []
    assert result["accepted_adjustments"] == []


def test_proceed_run_produces_core_artifacts(tmp_path):
    factory = FakeRunnerFactory(_canned())
    pkt = _proceed_packet()
    run_dir = tmp_path / "run"

    result = run_recursive(
        "2026-06-16-ARG-ALG", pkt, config=DEFAULT_CONFIG,
        run_dir=str(run_dir), runner_factory=factory,
    )

    assert result["status"] == "completed"
    # high-impact classes present -> not blocked; contest_state (standings) is a
    # soft class the orchestrator does not receive, so the run is non-blocked but
    # conditional. The key invariant is that it proceeded and ran scouts.
    assert result["coverage_status"] in ("proceed", "conditional_unknown")
    assert result["status"] == "completed"

    match_dir = run_dir / "matches" / "2026-06-16-ARG-ALG" / "recursive"
    for name in ("claim-graph.json", "consensus.json", "disagreements.json",
                 "accepted-adjustments.json", "run-manifest.json", "config.json"):
        assert (match_dir / name).exists(), f"missing artifact {name}"

    graph = json.loads((match_dir / "claim-graph.json").read_text())
    assert graph["nodes"], "claim graph has no clusters"

    consensus = json.loads((match_dir / "consensus.json").read_text())
    assert consensus["n_clusters"] >= 1


def test_evidence_fanout_runs_all_families_and_replicates(tmp_path):
    factory = FakeRunnerFactory(_canned())
    pkt = _proceed_packet()

    run_recursive(
        "2026-06-16-ARG-ALG", pkt, config=DEFAULT_CONFIG,
        run_dir=str(tmp_path / "run"), runner_factory=factory,
    )

    # 4 evidence stages × 3 families × 2 replicates = 24 evidence calls.
    evidence_calls = [c for c in factory.call_log
                      if c[0] in ("roster_ledger", "creation_network",
                                  "opponent_context", "style_matchup")]
    assert len(evidence_calls) == 24
    # all three families participated in roster_ledger.
    rl_fams = {fam for st, fam in evidence_calls if st == "roster_ledger"}
    assert rl_fams == {"deepseek", "kimi", "openai"}


def test_accepted_adjustments_respect_deterministic_cap(tmp_path):
    factory = FakeRunnerFactory(_canned())
    pkt = _proceed_packet()
    run_dir = tmp_path / "run"

    result = run_recursive(
        "2026-06-16-ARG-ALG", pkt, config=DEFAULT_CONFIG,
        run_dir=str(run_dir), runner_factory=factory,
    )

    adjustments = result["accepted_adjustments"]
    assert adjustments, "synthesis produced no adjustments"
    for adj in adjustments:
        assert abs(adj["accepted_value"]) <= adj["deterministic_cap"] + 1e-9, adj

    # the market_known / odds-backed away_xg proposal is clipped to 0.
    away = [a for a in adjustments if a["target"] == "away_xg"]
    assert away and away[0]["accepted_value"] == 0.0

    # persisted doc carries the audit fields.
    doc = json.loads(
        (run_dir / "matches" / "2026-06-16-ARG-ALG" / "recursive"
         / "accepted-adjustments.json").read_text())
    assert doc["packet_sha256"] == pkt["input_sha256"]
    assert "deterministic_cap" in doc["adjustments"][0]
    assert "supporting_source_ids" in doc["adjustments"][0]


def test_red_team_different_family_than_synthesis(tmp_path):
    factory = FakeRunnerFactory(_canned())
    pkt = _proceed_packet()
    run_dir = tmp_path / "run"

    run_recursive(
        "2026-06-16-ARG-ALG", pkt, config=DEFAULT_CONFIG,
        run_dir=str(run_dir), runner_factory=factory,
    )

    manifest = json.loads(
        (run_dir / "matches" / "2026-06-16-ARG-ALG" / "recursive"
         / "run-manifest.json").read_text())
    assert manifest["synthesis_model"] != manifest["red_team_model"]


def test_red_team_high_impact_marks_conditional_and_downgrades(tmp_path):
    factory = FakeRunnerFactory(_canned(redteam_flag=True))
    pkt = _proceed_packet()

    result = run_recursive(
        "2026-06-16-ARG-ALG", pkt, config=DEFAULT_CONFIG,
        run_dir=str(tmp_path / "run"), runner_factory=factory,
    )

    assert result["conditional"] is True
    # downgraded adjustments are halved / flagged.
    home = [a for a in result["accepted_adjustments"] if a["target"] == "home_xg"]
    assert home and home[0].get("red_team_downgraded") is True


def test_same_packet_sha256_used_by_all_instances(tmp_path):
    factory = FakeRunnerFactory(_canned())
    pkt = _proceed_packet()
    run_dir = tmp_path / "run"

    result = run_recursive(
        "2026-06-16-ARG-ALG", pkt, config=DEFAULT_CONFIG,
        run_dir=str(run_dir), runner_factory=factory,
    )

    expected = pkt["input_sha256"]
    assert result["packet_sha256"] == expected

    rec = run_dir / "matches" / "2026-06-16-ARG-ALG" / "recursive"
    # every persisted structured-response.json carries the SAME input_sha256.
    seen = set()
    for sr in rec.rglob("structured-response.json"):
        data = json.loads(sr.read_text())
        if data.get("input_sha256"):
            seen.add(data["input_sha256"])
    assert seen == {expected}, seen


def test_budget_cap_stops_calls(tmp_path):
    factory = FakeRunnerFactory(_canned())
    pkt = _proceed_packet()
    # a tiny call ceiling: only a handful of model calls allowed.
    cfg = RecursiveScoutConfig(
        models=DEFAULT_CONFIG.models,
        max_model_calls=3,
        cost_budget_usd=DEFAULT_CONFIG.cost_budget_usd,
    )

    run_recursive(
        "2026-06-16-ARG-ALG", pkt, config=cfg,
        run_dir=str(tmp_path / "run"), runner_factory=factory,
    )

    assert len(factory.call_log) <= 3


def test_budget_cap_holds_under_real_concurrency(tmp_path):
    """The cap must hold even when the runner is slow enough to truly overlap.

    The fake runner used elsewhere is instant and never yields the GIL, so the
    parallel fan-out effectively serialises and a plain ``can_spend()`` gate
    *appears* to honour the ceiling. A real subprocess runner blocks on I/O and
    releases the GIL — every queued thunk would then pass a read-only gate before
    any of them charged, overshooting ``max_model_calls``. This slow runner
    reproduces that interleaving; it passes only because ``_Budget.reserve()``
    claims the call slot atomically.
    """
    import time

    class _SlowRunner(_FakeRunner):
        def run(self, prompt, artifact_dir=None, attach_files=None):
            time.sleep(0.05)  # block long enough for sibling threads to overlap
            return super().run(prompt, artifact_dir, attach_files)

    class _SlowFactory(FakeRunnerFactory):
        def __call__(self, spec):
            return _SlowRunner(spec, self.canned, self.call_log)

    factory = _SlowFactory(_canned())
    pkt = _proceed_packet()
    cfg = RecursiveScoutConfig(
        models=DEFAULT_CONFIG.models,
        max_model_calls=3,
        cost_budget_usd=DEFAULT_CONFIG.cost_budget_usd,
    )

    run_recursive(
        "2026-06-16-ARG-ALG", pkt, config=cfg,
        run_dir=str(tmp_path / "run"), runner_factory=factory,
    )

    assert len(factory.call_log) <= 3


def test_default_config_is_three_families_two_reps():
    assert len(DEFAULT_CONFIG.models) == 3
    assert all(isinstance(m, ModelSpec) for m in DEFAULT_CONFIG.models)
    assert {m.family for m in DEFAULT_CONFIG.models} == {"deepseek", "kimi", "openai"}
    assert all(m.replicates == 2 for m in DEFAULT_CONFIG.models)
    assert DEFAULT_CONFIG.max_depth == 2
    assert DEFAULT_CONFIG.max_followup_questions == 5


@pytest.mark.skip(reason="live network/subprocess; run manually with real models")
def test_live_recursive_run():  # pragma: no cover
    pass
