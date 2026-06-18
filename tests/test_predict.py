"""Unit tests for wcbolao.predict — the turnkey orchestrator. NO network.

The three ``acquire_*`` seams and ``run_stage`` on the predict module are
monkeypatched to feed canned market + ratings + evidence, so nothing here drives
an OpenCode agent or touches the live web. We assert that ``predict(do_scout=...)``
returns status ``'ok'`` with a valid pick tuple and writes a non-empty markdown
report.
"""
from __future__ import annotations

import os
from dataclasses import dataclass

import pytest

import wcbolao.predict as predict_mod
# Capture the REAL function before the autouse fixture shadows it with a stub, so
# the §8-predicate test can exercise the genuine acquisition skip/re-acquire logic.
from wcbolao.predict import _acquire_team_context_both as _REAL_ACQUIRE_TC
from wcbolao.acquire.contracts import MarketData
from wcbolao.data import loader
from wcbolao.data.matches import MATCHES, TEAM

MATCH_ID = "2026-06-17-POR-DRC"
HOME, AWAY = "Portugal", "DR Congo"
KEY = f"{HOME} vs {AWAY}"


# ---------------------------------------------------------------------------
# Canned acquisition payloads
# ---------------------------------------------------------------------------
_CANNED_MARKET = MarketData(
    match_id=MATCH_ID,
    home_team=HOME,
    away_team=AWAY,
    group="X",
    kickoff="2026-06-17T18:00:00Z",
    x12=[[1.30, 5.50, 9.00], [1.32, 5.20, 8.50], [1.28, 5.80, 9.50]],
    ou25=[[1.85, 1.95], [1.90, 1.90]],
    cs={"1-0": 8.0, "2-0": 7.5, "0-0": 12.0},
    sources=["https://www.oddsshark.com/soccer/world-cup"],
)

_CANNED_RATINGS = {
    HOME: {"elo": 2000, "fifa": 6, "stale": False, "gf": 18, "ga": 5, "gp": 8,
           "sources": ["https://en.wikipedia.org/wiki/World_Football_Elo_Ratings"]},
    AWAY: {"elo": 1650, "fifa": 55, "stale": False, "gf": 9, "ga": 11, "gp": 8,
           "sources": ["https://en.wikipedia.org/wiki/World_Football_Elo_Ratings"]},
}

_CANNED_EVIDENCE = [
    {"match_id": MATCH_ID, "team": HOME,
     "statement": "Bruno Fernandes is the primary creation node and in fine form.",
     "url": "https://en.wikipedia.org/wiki/Portugal_national_football_team",
     "publisher": "Wikipedia", "retrieved_at": "2026-06-16T09:00:00Z",
     "source_type": "analyst_preview"},
    {"match_id": MATCH_ID, "team": AWAY,
     "statement": "DR Congo set up compact, countering through Wissa.",
     "url": "https://www.kickoff.co.uk/dr-congo-preview",
     "publisher": "Kickoff", "retrieved_at": "2026-06-16T09:10:00Z",
     "source_type": "analyst_preview"},
]


# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------
@dataclass
class _FakeResult:
    text: str
    cost: float = 0.0


@dataclass
class _Cov:
    """Stand-in for a TeamContextCoverage row. Gate booleans default True (fully
    RFC-complete); tests flip individual gates to exercise the build/skip logic."""
    data_poor: bool
    notes: str = ""
    has_player_profiles_for_starters: bool = True
    has_coach_profile: bool = True
    has_current_schema: bool = True
    has_key_node_availability: bool = True
    has_probable_or_confirmed_lineup: bool = True
    has_two_play_patterns: bool = True
    recent_form_has_lineup_context: bool = True
    opponent_style_relevance_known: bool = True


class FakeRunner:
    """Stand-in for OpenCodeRunner; never hits the network."""

    def __init__(self, model="fake", **kw):
        self.model = model

    def run(self, prompt, artifact_dir=None, attach_files=None):
        return _FakeResult(text="{}", cost=0.0)


def _fake_acquire_market(match_id, home_hint, away_hint, date,
                         runner=None, persist=True, artifact_dir=None):
    if persist:
        loader.save_match_overlay(match_id, {
            "match_id": match_id,
            "teams": [_CANNED_MARKET.home_team, _CANNED_MARKET.away_team],
            "group": _CANNED_MARKET.group,
            "kickoff": _CANNED_MARKET.kickoff,
            "x12": [list(t) for t in _CANNED_MARKET.x12],
            "ou25": [list(p) for p in _CANNED_MARKET.ou25],
            "cs": dict(_CANNED_MARKET.cs),
            "sources": list(_CANNED_MARKET.sources),
        })
    return _CANNED_MARKET


def _fake_acquire_ratings(team_names, runner=None, persist=True):
    out = {n: _CANNED_RATINGS[n] for n in team_names if n in _CANNED_RATINGS}
    if persist:
        loader.save_team_overlay(out)
    return out


def _fake_acquire_evidence(match_id, home_team, away_team,
                           runner=None, persist=True, evidence_dir="data/evidence"):
    if persist:
        from wcbolao.acquire.evidence import persist_evidence
        persist_evidence(match_id, _CANNED_EVIDENCE, evidence_dir=evidence_dir)
    return list(_CANNED_EVIDENCE)


def _fake_run_stage(runner, stage, packet, artifact_dir, prior=None):
    """Return a validated-shaped stage output; synthesis carries deltas."""
    os.makedirs(artifact_dir, exist_ok=True)
    claims = []
    features = {}
    if stage == "market_maker_synthesis":
        claims = [
            {"claim_class": "model_adjustment", "statement": "Portugal creation edge",
             "source_ids": [0], "target": "home_xg", "value": 0.12, "cap": 0.25,
             "confidence": 0.6, "market_known": False},
            {"claim_class": "model_adjustment", "statement": "opener caution lowers goals",
             "source_ids": [1], "target": "total_goals", "value": -0.08, "cap": 0.25,
             "confidence": 0.5, "market_known": False},
        ]
    return {"ok": True, "stage": stage, "model": "fake",
            "validated": {"stage": stage, "claims": claims, "features": features,
                          "uncertainty": "medium", "red_flags": []},
            "error": None, "cost": 0.0}


@pytest.fixture(autouse=True)
def _isolate(tmp_path, monkeypatch):
    """Run each test in a tmp cwd with the acquisition seams monkeypatched."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(predict_mod, "acquire_market", _fake_acquire_market)
    monkeypatch.setattr(predict_mod, "acquire_ratings", _fake_acquire_ratings)
    monkeypatch.setattr(predict_mod, "acquire_evidence", _fake_acquire_evidence)
    monkeypatch.setattr(predict_mod, "run_stage", _fake_run_stage)
    monkeypatch.setattr(predict_mod, "OpenCodeRunner", FakeRunner)
    # recursive-path seams: keep do_scout=True offline by default (no live model calls)
    monkeypatch.setattr(predict_mod, "_acquire_team_context_both",
                        lambda *a, **k: {"acquired": [], "skipped": [], "errors": []})
    monkeypatch.setattr(predict_mod, "_run_recursive",
                        lambda *a, **k: {"deltas": {}, "cost": 0.0, "run_dir": None, "ok": True})
    # §8 readiness seams: pretend the team-context dataset is present & sufficient so
    # do_scout tests exercise the REAL _assess_readiness logic and still reach the
    # scout path. Individual tests override _coverage_for_team to force data-poor.
    monkeypatch.setattr(predict_mod, "_load_dataset", lambda *a, **k: object())
    monkeypatch.setattr(predict_mod, "_team_id_for", lambda code: str(code).lower())
    monkeypatch.setattr(predict_mod, "_coverage_for_team",
                        lambda *a, **k: _Cov(data_poor=False))
    # keep the global MATCHES/TEAM clean between tests so overlays don't leak
    monkeypatch.setitem(MATCHES, "__sentinel__", {})
    MATCHES.pop(KEY, None)
    yield
    MATCHES.pop(KEY, None)
    MATCHES.pop("__sentinel__", None)


def test_predict_no_scout_returns_ok_and_writes_report():
    out = predict_mod.predict(MATCH_ID, do_scout=False, n_fuse=40,
                              outdir="artifacts/predictions")
    assert out["status"] == "ok"
    assert out["match_id"] == MATCH_ID
    assert out["key"] == KEY

    pick = out["pick"]
    assert isinstance(pick, tuple) and len(pick) == 2
    assert all(isinstance(v, int) and 0 <= v <= 6 for v in pick)

    probs = out["probabilities"]
    for k in ("P_home", "P_draw", "P_away", "over25", "btts"):
        assert 0.0 <= probs[k] <= 1.0
    # the match is decisively favoured to Portugal; home prob should dominate away
    assert probs["P_home"] > probs["P_away"]

    # no scout -> no deltas
    assert out["scout_deltas"] == {}

    report = out["report_path"]
    assert os.path.isfile(report)
    text = open(report, encoding="utf-8").read()
    assert len(text) > 200
    assert "Data provenance" in text
    assert "oddsshark.com" in text
    assert f"{pick[0]}-{pick[1]}" in text


def test_predict_with_scout_applies_deltas():
    # simple single-pass scout path (synthesis -> deltas via the mocked run_stage)
    out = predict_mod.predict(MATCH_ID, do_scout=True, recursive=False, n_fuse=40,
                              outdir="artifacts/predictions")
    assert out["status"] == "ok"
    deltas = out["scout_deltas"]
    # synthesis produced home_xg and total_goals adjustments, capped
    assert "home_xg" in deltas and abs(deltas["home_xg"]) <= 0.25
    assert "total_goals" in deltas and abs(deltas["total_goals"]) <= 0.25
    assert pytest.approx(deltas["home_xg"], abs=1e-9) == 0.12

    text = open(out["report_path"], encoding="utf-8").read()
    assert "Scout adjustments" in text
    assert "home_xg" in text


def test_predict_recursive_is_default_and_applies_accepted_deltas(monkeypatch):
    # default path is recursive multi-model scouting; fusion consumes its capped
    # accepted-adjustment deltas (mocked here so no live model calls).
    monkeypatch.setattr(predict_mod, "_run_recursive",
                        lambda *a, **k: {"deltas": {"draw_mass": 0.04}, "cost": 0.0,
                                         "run_dir": "artifacts/runs/x", "ok": True})
    out = predict_mod.predict(MATCH_ID, do_scout=True, n_fuse=40,
                              outdir="artifacts/predictions")
    assert out["status"] == "ok"
    assert out["scout_deltas"].get("draw_mass") == 0.04
    assert out.get("scout_run_dir") == "artifacts/runs/x"


def test_predict_builds_dataset_then_scouts_when_data_poor(monkeypatch):
    """A data-poor side must NOT skip scouting. The pipeline BUILDS the missing
    team-context dataset (step 3.5) and then runs the recursive fan-out on it —
    user intent: 'it should create the dataset that is missing', not skip."""
    # readiness still reports thin even after the build (worst case: build helped
    # but didn't fully complete the §8 rows) — scouting must STILL run.
    monkeypatch.setattr(predict_mod, "_coverage_for_team",
                        lambda ds, mid, tid: _Cov(data_poor=True, notes="thin"))
    seen = {"built": False, "scouted": False}

    def _build(*a, **k):
        seen["built"] = True
        return {"acquired": [HOME, AWAY], "skipped": [], "errors": []}

    def _rec(*a, **k):
        seen["scouted"] = True
        return {"deltas": {"draw_mass": 0.03}, "cost": 0.1, "run_dir": "artifacts/runs/z",
                "ok": True}

    monkeypatch.setattr(predict_mod, "_acquire_team_context_both", _build)
    monkeypatch.setattr(predict_mod, "_run_recursive", _rec)

    out = predict_mod.predict(MATCH_ID, do_scout=True, n_fuse=40,
                              outdir="artifacts/predictions")
    assert out["status"] == "ok"
    assert seen["built"] is True       # dataset build attempted (create what's missing)
    assert seen["scouted"] is True     # scouting RAN on the built data (NOT skipped)
    assert out["data_poor"] is True    # readiness still reports thin (informational)
    assert out["scout_deltas"].get("draw_mass") == 0.03
    # report still records the §8 readiness verdict
    text = open(out["report_path"], encoding="utf-8").read()
    assert "Data readiness" in text


def test_assess_readiness_requires_market_and_both_teams(monkeypatch):
    """Unit test of the real gate: ready iff market has books AND neither side is
    data-poor; otherwise reasons name the failing component."""
    loader.save_match_overlay(MATCH_ID, {
        "match_id": MATCH_ID, "teams": [HOME, AWAY], "group": "X", "kickoff": None,
        "x12": [[1.3, 5.0, 9.0]], "ou25": [], "cs": {}, "sources": ["https://u"]})
    loader.load_persisted()
    parsed = {"home_code": "POR", "away_code": "DRC", "home_team": HOME, "away_team": AWAY}

    # both teams ready -> ready
    monkeypatch.setattr(predict_mod, "_coverage_for_team",
                        lambda ds, mid, tid: _Cov(data_poor=False))
    r = predict_mod._assess_readiness(MATCH_ID, KEY, parsed, [])
    assert r["ready"] is True
    assert r["market"]["books"] == 1 and r["market"]["ok"] is True

    # away team data-poor -> not ready, reason names the away side
    monkeypatch.setattr(predict_mod, "_coverage_for_team",
                        lambda ds, mid, tid: _Cov(data_poor=(tid == "drc"), notes="x"))
    r2 = predict_mod._assess_readiness(MATCH_ID, KEY, parsed, [])
    assert r2["ready"] is False
    assert any("away" in reason for reason in r2["reasons"])

    # no market books -> not ready even if teams are fine
    MATCHES[KEY]["x12"] = []
    monkeypatch.setattr(predict_mod, "_coverage_for_team",
                        lambda ds, mid, tid: _Cov(data_poor=False))
    r3 = predict_mod._assess_readiness(MATCH_ID, KEY, parsed, [])
    assert r3["ready"] is False
    assert any("market" in reason for reason in r3["reasons"])


def test_acquire_team_context_rebuilds_until_rfc_complete(monkeypatch):
    """ALWAYS BUILD unless RFC-complete: a team that clears the data_poor MINIMUM
    but lacks recent-form lineup context / opponent-style relevance is NOT 'rich
    enough' and must be REBUILT — only a FULLY §8-covered side is skipped."""
    monkeypatch.setattr(predict_mod, "_load_dataset", lambda *a, **k: object())
    monkeypatch.setattr(predict_mod, "_team_id_for", lambda code: str(code).lower())

    def _cov(ds, mid, tid):
        if tid == "drc":
            # passes data_poor minimum (lineup/availability/patterns present) but
            # is NOT rfc-complete (no recent form, no opponent style) -> rebuild
            return _Cov(data_poor=False, recent_form_has_lineup_context=False,
                        opponent_style_relevance_known=False)
        return _Cov(data_poor=False)  # all gates True -> fully complete

    monkeypatch.setattr(predict_mod, "_coverage_for_team", _cov)

    acquired = []
    opp_codes = []
    import wcbolao.acquire.team_context as tc_mod

    def _spy(team, code, mid, opp, opponent_code="", persist=True):
        acquired.append(team)
        opp_codes.append(opponent_code)

    monkeypatch.setattr(tc_mod, "acquire_team_context", _spy)

    parsed = {"home_code": "POR", "away_code": "DRC", "home_team": HOME, "away_team": AWAY}
    prov = {"home_team": HOME, "away_team": AWAY}
    out = _REAL_ACQUIRE_TC(MATCH_ID, parsed, prov, refresh=False)
    assert HOME in out["skipped"]          # RFC-complete -> cached
    assert AWAY in acquired                # only minimum-covered -> rebuilt
    assert AWAY in out["acquired"]
    assert out["missing"][AWAY]            # records which §8 gates triggered rebuild
    assert opp_codes == ["POR"]            # opponent_code threaded for opponent rows


def test_cached_match_gathers_evidence_when_ledger_empty(monkeypatch):
    """A cached-market match with an EMPTY evidence ledger must STILL gather evidence
    (the old bug: cached path -> '0 prose evidence facts', then scouted blind)."""
    # seed a cached market overlay but NO evidence ledger
    loader.save_match_overlay(MATCH_ID, {
        "match_id": MATCH_ID, "teams": [HOME, AWAY], "group": "X",
        "kickoff": "2026-06-17T18:00:00Z",
        "x12": [[1.30, 5.50, 9.00]], "ou25": [[1.9, 1.9]], "cs": {},
        "sources": ["https://u"]})
    loader.load_persisted()

    calls = {"n": 0}

    def _ev(match_id, home, away, runner=None, persist=True, evidence_dir="data/evidence"):
        calls["n"] += 1
        return list(_CANNED_EVIDENCE)

    monkeypatch.setattr(predict_mod, "acquire_evidence", _ev)
    # forbid market re-acquire so the cached path is the one under test
    monkeypatch.setattr(predict_mod, "acquire_market",
                        lambda *a, **k: pytest.fail("market must not re-acquire (cached)"))

    out = predict_mod.predict(MATCH_ID, do_scout=True, n_fuse=20,
                              outdir="artifacts/predictions")
    assert out["status"] == "ok"
    assert calls["n"] == 1  # evidence WAS gathered on the cached path (no longer blind)


def test_build_team_context_features_materializes_feature_store(monkeypatch, tmp_path):
    """RFC §6/§9: roster_continuity + team_context_coverage are WRITTEN to the
    feature store, and re-running a match REPLACES its rows (no duplication)."""
    import wcbolao.team_context.derived as der
    import wcbolao.team_context.coverage as cov

    monkeypatch.setattr(predict_mod, "_team_id_for", lambda c: str(c).lower())
    monkeypatch.setattr(predict_mod, "_load_dataset", lambda *a, **k: object())
    monkeypatch.setattr(der, "build_continuity_rows", lambda ds, mid: [
        {"match_id": mid, "team_id": "por", "historical_match_id": "h1",
         "continuity_score": 0.7}])

    class _CovRow:
        def __init__(self, tid):
            self._tid = tid

        def model_dump(self, mode="json"):
            return {"match_id": MATCH_ID, "team_id": self._tid, "data_poor": False}

    monkeypatch.setattr(cov, "team_context_coverage",
                        lambda ds, mid, h, a: [_CovRow(h), _CovRow(a)])

    parsed = {"home_code": "POR", "away_code": "DRC"}
    fdir = tmp_path / "fs"
    out = predict_mod._build_team_context_features(MATCH_ID, parsed, feature_dir=str(fdir))
    assert out["roster_continuity"] == 1
    assert out["team_context_coverage"] == 2
    assert (fdir / "roster_continuity.jsonl").is_file()
    assert (fdir / "team_context_coverage.jsonl").is_file()

    # re-run replaces this match's rows rather than appending duplicates
    predict_mod._build_team_context_features(MATCH_ID, parsed, feature_dir=str(fdir))
    lines = (fdir / "team_context_coverage.jsonl").read_text().strip().splitlines()
    assert len(lines) == 2  # not 4


def test_predict_insufficient_market_data_returns_early(monkeypatch):
    """An acquisition that yields no 1X2 odds must NOT fabricate a market."""

    def _empty_market(match_id, home_hint, away_hint, date,
                      runner=None, persist=True, artifact_dir=None):
        empty = MarketData(match_id=match_id, home_team=HOME, away_team=AWAY,
                           group="X", kickoff=None, x12=[], ou25=[], cs={},
                           sources=[])
        if persist:
            loader.save_match_overlay(match_id, {
                "match_id": match_id, "teams": [HOME, AWAY], "group": "X",
                "kickoff": None, "x12": [], "ou25": [], "cs": {}, "sources": [],
            })
        return empty

    monkeypatch.setattr(predict_mod, "acquire_market", _empty_market)
    out = predict_mod.predict(MATCH_ID, do_scout=False, n_fuse=20)
    assert out["status"] == "insufficient_market_data"
    assert out["match_id"] == MATCH_ID
    assert out["acquired"]["n_x12"] == 0


def test_cached_match_skips_acquisition(monkeypatch):
    """A match already overlaid (with market) should not re-acquire."""
    # First call persists the overlay via the fake acquirer.
    predict_mod.predict(MATCH_ID, do_scout=False, n_fuse=20)

    # Now forbid acquisition: a second call must use the cached overlay.
    def _boom(*a, **k):
        raise AssertionError("acquisition must not run for a cached match")

    monkeypatch.setattr(predict_mod, "acquire_market", _boom)
    out = predict_mod.predict(MATCH_ID, do_scout=False, refresh=False, n_fuse=20)
    assert out["status"] == "ok"
    assert out["key"] == KEY


@pytest.mark.skip(reason="live network + OpenCode cost; run manually")
def test_predict_live_smoke():
    out = predict_mod.predict("2026-06-17-POR-DRC", do_scout=True, refresh=True)
    assert out["status"] in ("ok", "insufficient_market_data")
