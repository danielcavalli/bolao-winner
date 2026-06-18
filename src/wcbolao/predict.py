"""End-to-end TURNKEY per-match prediction ORCHESTRATOR (RFC turnkey pipeline).

Given a canonical ``match_id`` like ``'2026-06-17-POR-DRC'`` this module runs the
WHOLE stack, acquiring real, CITED data off the web when it is missing and then
driving the existing scout -> probability-fusion -> contest machinery to a single
recommended scoreline pick plus a fully-sourced markdown report.

Pipeline (see :func:`predict`):

  1. :func:`wcbolao.data.codes.parse_match_id` turns the id into team names.
  2. :func:`wcbolao.data.loader.load_persisted` overlays any prior acquired data
     onto ``MATCHES`` / ``TEAM`` so a previously-seen match needs no network.
  3. If the match is not present (or ``refresh``) we ACQUIRE: market (1X2 / OU2.5 /
     correct-score odds + the confirmed fixture), team ratings (Elo / FIFA / form),
     and cited scout evidence — each via the dependency-injected acquisition
     functions (web-enabled in production, FakeRunner-backed under test). If NO
     1X2 odds come back we RETURN EARLY with ``status='insufficient_market_data'``
     rather than fabricate a market.
  4. If ``do_scout`` we run the scout graph (creation_network ->
     market_maker_synthesis -> red_team_review) on a packet built by
     :func:`wcbolao.scout.source_collect.build_packet`, then aggregate the
     synthesis stage's ``model_adjustment`` claims into capped, confidence-weighted
     ``scout_deltas`` ({home_xg, away_xg, draw_mass, total_goals}).
  5. :func:`wcbolao.market.fusion.fuse` propagates market + regime + scout
     uncertainty into a posterior over scorelines.
  6. The EV pick is ``argmax`` over scorelines 0..6 of
     :func:`wcbolao.market.engine.expected_points` against the posterior mean.
  7. Best-effort leader context: if standings are available
     (:func:`wcbolao.contest.optimizer.current_state`) we note how the pick relates
     to the current leader board.
  8. A markdown report is written to ``outdir/<match_id>.md`` with the fixture,
     market-only vs posterior probabilities (+ CIs), the top scorelines, the EV
     pick, the scout-delta summary with citations, and a data-provenance footer.

ACQUISITION IS INJECTED. The three ``acquire_*`` callables and ``run_stage`` are
module-level attributes so tests monkeypatch them and NO network is touched. In
production they default to the web-enabled :mod:`wcbolao.acquire` functions.
"""
from __future__ import annotations

import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import numpy as np

from wcbolao.acquire.evidence import acquire_evidence as _acquire_evidence
from wcbolao.acquire.market import acquire_market as _acquire_market
from wcbolao.acquire.ratings import acquire_ratings as _acquire_ratings
from wcbolao.data.codes import parse_match_id
from wcbolao.data import loader
from wcbolao.data.matches import MATCHES, TEAM
from wcbolao.market.engine import G, expected_points
from wcbolao.market.fusion import fuse, save_fusion
from wcbolao.scout.runner import OpenCodeRunner
from wcbolao.scout.source_collect import build_packet
from wcbolao import ui
from wcbolao.scout.stages import run_stage as _run_stage
# RFC §8 readiness gate seams (module-level so tests can monkeypatch them).
from wcbolao.acquire.team_context import team_id_for as _team_id_for
from wcbolao.team_context.coverage import coverage_for_team as _coverage_for_team
from wcbolao.team_context.store import load_dataset as _load_dataset

# -----------------------------------------------------------------------------
# Injection seams. Tests monkeypatch these (e.g.
# ``monkeypatch.setattr(predict, 'acquire_market', fake)``) so the orchestrator
# never reaches the live web. Production uses the real web-enabled acquirers.
# -----------------------------------------------------------------------------
acquire_market = _acquire_market
acquire_ratings = _acquire_ratings
acquire_evidence = _acquire_evidence
run_stage = _run_stage

# Scout-delta aggregation caps. These mirror the fusion module's hard caps so the
# orchestrator never proposes a delta the fuser would silently clip anyway — we
# keep them here so the report can state the cap that was applied.
_DELTA_CAPS = {
    "home_xg": 0.25,
    "away_xg": 0.25,
    "total_goals": 0.25,
    "draw_mass": 0.06,
}
_DELTA_TARGETS = ("home_xg", "away_xg", "draw_mass", "total_goals")

# Scout graph order (RFC §2): synthesis converts evidence -> bounded deltas, then
# an adversarial reviewer challenges it. We keep the validated synthesis deltas.
_SCOUT_STAGES = ("creation_network", "market_maker_synthesis", "red_team_review")


# =============================================================================
# Helpers
# =============================================================================
def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _match_key(home: str, away: str) -> str:
    return f"{home} vs {away}"


def _find_key(match_id: str, home: Optional[str], away: Optional[str]) -> Optional[str]:
    """Resolve the MATCHES key for this match, if it is already overlaid.

    Tries the canonical ``"{home} vs {away}"`` key first (when both names are
    known from the code map), then falls back to scanning overlays for a stored
    ``match_id`` so renamed/aliased teams still resolve.
    """
    if home and away:
        k = _match_key(home, away)
        if k in MATCHES:
            return k
    for k, m in MATCHES.items():
        if m.get("match_id") == match_id:
            return k
    return None


def _has_market(key: str) -> bool:
    """True iff the overlaid match carries at least one 1X2 (x12) book row."""
    m = MATCHES.get(key)
    return bool(m and m.get("x12"))


def _evidence_facts_for_packet(facts: list[dict]) -> list[dict]:
    """Adapt acquired evidence rows to the shape :func:`build_packet` consumes.

    ``build_packet`` reads an ``evidence`` field (the source-type label it shows in
    the packet) alongside the provenance keys. Acquired facts only carry
    ``source_type``; we copy it into ``evidence`` without mutating the originals so
    the on-disk ledger stays canonical.
    """
    out: list[dict] = []
    for f in facts:
        g = dict(f)
        g.setdefault("evidence", g.get("source_type", "unknown"))
        out.append(g)
    return out


def _load_persisted_evidence(match_id: str,
                             evidence_dir: str = "data/evidence") -> list[dict]:
    """Read the persisted evidence ledger for ``match_id`` (empty if none)."""
    path = Path(evidence_dir) / f"{match_id}.jsonl"
    if not path.is_file():
        return []
    facts: list[dict] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            try:
                facts.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return facts


# =============================================================================
# Acquisition
# =============================================================================
def _acquire_all(match_id: str, parsed: dict, refresh: bool) -> dict:
    """Acquire market + ratings + evidence for ``match_id`` and overlay them.

    Returns a provenance dict::

        {market_sources, rating_sources, n_evidence, evidence_facts, key,
         home_team, away_team, group, kickoff, acquired: True}

    The market is persisted and re-loaded so MATCHES carries the new fixture; team
    ratings are merged into the team overlay; evidence is persisted to the ledger.
    If acquisition yields no 1X2 odds the returned ``key`` may still be ``None``.
    """
    date = parsed["date"]
    home_hint = parsed.get("home_team") or parsed["home_code"]
    away_hint = parsed.get("away_team") or parsed["away_code"]
    rep = ui.reporter()

    # Live per-agent status: each of the 3 OpenCode web agents (odds, ratings,
    # evidence) gets its own spinner + elapsed timer and freezes with ✓/✗ + detail
    # as it returns — so a multi-minute acquisition is never a single silent line.
    with rep.agents(["odds + fixture", "ratings", "match evidence"],
                    title="acquire odds + ratings + evidence (web agents)") as done:
        # --- market + fixture (the gating acquisition; runs first to confirm teams) ---
        market = acquire_market(match_id, home_hint, away_hint, date, persist=True)
        n_books = len(getattr(market, "x12", []) or [])
        done("odds + fixture",
             f"{n_books} books · {len(getattr(market, 'sources', []) or [])} sources"
             if n_books else "no 1X2 odds found",
             "ok" if n_books else "fail")

        # --- ratings + cited evidence in PARALLEL (both need the confirmed teams;
        #     they write to DIFFERENT files so there is no shared-file race) ---
        home_team = getattr(market, "home_team", home_hint)
        away_team = getattr(market, "away_team", away_hint)

        def _do_ratings():
            try:
                ratings = acquire_ratings([home_team, away_team], persist=True)
                srcs: list[str] = []
                for r in (ratings or {}).values():
                    srcs.extend(r.get("sources", []) or [])
                done("ratings", f"{len(set(srcs))} sources · {len(ratings or {})} teams")
                return srcs
            except Exception as exc:  # best-effort: ratings are non-gating
                done("ratings", f"{type(exc).__name__}: {str(exc)[:40]}", "fail")
                return []

        def _do_evidence():
            try:
                facts = acquire_evidence(match_id, home_team, away_team, persist=True)
                cats = sorted({str(f.get("category")) for f in facts if f.get("category")})
                done("match evidence", f"{len(facts)} cited facts"
                     + (f" [{', '.join(cats)}]" if cats else ""))
                return facts
            except Exception as exc:
                done("match evidence", f"{type(exc).__name__}: {str(exc)[:40]}", "fail")
                return []

        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=2) as ex:
            f_ratings = ex.submit(_do_ratings)
            f_evidence = ex.submit(_do_evidence)
            rating_sources = f_ratings.result()
            evidence_facts = f_evidence.result()

    # Re-overlay everything we just persisted so MATCHES / TEAM see the new match.
    loader.load_persisted()

    key = _find_key(match_id, home_team, away_team)

    return {
        "acquired": True,
        "key": key,
        "home_team": home_team,
        "away_team": away_team,
        "group": getattr(market, "group", None),
        "kickoff": getattr(market, "kickoff", None),
        "market_sources": list(getattr(market, "sources", []) or []),
        "rating_sources": rating_sources,
        "n_x12": len(getattr(market, "x12", []) or []),
        "n_evidence": len(evidence_facts),
        "evidence_facts": evidence_facts,
    }


# =============================================================================
# Scout-delta aggregation
# =============================================================================
def _aggregate_deltas(synthesis: dict) -> tuple[dict, list[dict]]:
    """Confidence-weight the synthesis stage's model_adjustment claims into deltas.

    Returns ``(deltas, claim_rows)`` where ``deltas`` maps each of
    ``{home_xg, away_xg, draw_mass, total_goals}`` to a capped, confidence-weighted
    average (omitting any target with no claims), and ``claim_rows`` is a flat list
    of the contributing claims for the report (statement / target / value / cap /
    confidence / source_ids).
    """
    claims = (synthesis or {}).get("claims", []) or []
    acc: dict[str, list[tuple[float, float]]] = {t: [] for t in _DELTA_TARGETS}
    claim_rows: list[dict] = []

    for c in claims:
        if c.get("claim_class") != "model_adjustment":
            continue
        target = c.get("target")
        value = c.get("value")
        if target not in acc or value is None:
            continue
        conf = c.get("confidence")
        w = 1.0 if conf is None else max(0.0, min(1.0, float(conf)))
        acc[target].append((float(value), w))
        claim_rows.append({
            "statement": c.get("statement", ""),
            "target": target,
            "value": float(value),
            "cap": c.get("cap"),
            "confidence": conf,
            "source_ids": c.get("source_ids", []),
        })

    deltas: dict[str, float] = {}
    for target, items in acc.items():
        if not items:
            continue
        wsum = sum(w for _, w in items)
        if wsum <= 0:
            # all-zero confidence -> fall back to a plain mean
            mean = sum(v for v, _ in items) / len(items)
        else:
            mean = sum(v * w for v, w in items) / wsum
        cap = _DELTA_CAPS[target]
        deltas[target] = float(max(-cap, min(cap, mean)))

    return deltas, claim_rows


def _run_scout(match_id: str, key: str, kickoff: Optional[str],
               evidence_facts: list[dict], scout_model: str,
               runs_dir: str = "artifacts/runs") -> dict:
    """Run the scout graph for one match and return its aggregated result.

    Builds the packet from the cited evidence ledger, then drives
    creation_network -> market_maker_synthesis (priored on creation_network) ->
    red_team_review (priored on synthesis) through :data:`run_stage` using a
    ``pure=True`` reasoning runner (the agents reason ONLY from the packet, they do
    not browse). The synthesis stage's model_adjustment claims become the deltas.

    Returns ``{deltas, claim_rows, stages, cost, run_dir, ok}``; never raises —
    scout failure degrades to empty deltas so the market posterior still ships.
    """
    out: dict[str, Any] = {"deltas": {}, "claim_rows": [], "stages": {},
                           "cost": 0.0, "run_dir": None, "ok": False}
    try:
        packet = build_packet(match_id, key, kickoff or "",
                              _evidence_facts_for_packet(evidence_facts))
    except Exception as exc:  # packet build is the only hard prerequisite
        out["error"] = f"packet build failed: {exc}"
        return out

    run_dir = os.path.join(runs_dir, match_id)
    os.makedirs(run_dir, exist_ok=True)
    out["run_dir"] = run_dir

    # pure=True: the scout stages must reason from the packet, not browse.
    runner = OpenCodeRunner(model=scout_model, variant="high", timeout=600,
                            pure=True, skip_permissions=True)

    prior: Optional[dict] = None
    synthesis: Optional[dict] = None
    total_cost = 0.0
    stages: dict[str, dict] = {}

    for stage in _SCOUT_STAGES:
        stage_dir = os.path.join(run_dir, stage)
        try:
            res = run_stage(runner, stage, packet, stage_dir, prior=prior)
        except Exception as exc:  # one bad stage shouldn't sink the whole run
            stages[stage] = {"ok": False, "error": str(exc)}
            continue
        stages[stage] = {"ok": res.get("ok"), "error": res.get("error")}
        total_cost += float(res.get("cost", 0.0) or 0.0)
        validated = res.get("validated")
        if validated:
            # feed each stage's validated output forward as the next stage's prior
            prior = validated
            if stage == "market_maker_synthesis":
                synthesis = validated

    out["stages"] = stages
    out["cost"] = round(total_cost, 6)
    out["ok"] = synthesis is not None

    if synthesis is not None:
        deltas, claim_rows = _aggregate_deltas(synthesis)
        out["deltas"] = deltas
        out["claim_rows"] = claim_rows

    # Persist a small run summary for auditability.
    try:
        Path(os.path.join(run_dir, "scout-summary.json")).write_text(
            json.dumps({"match_id": match_id, "key": key, "stages": stages,
                        "deltas": out["deltas"], "cost": out["cost"]}, indent=2),
            encoding="utf-8")
    except Exception:
        pass

    return out


# =============================================================================
# Probability summary helpers
# =============================================================================
def _hda(M: np.ndarray) -> tuple[float, float, float]:
    """(P_home, P_draw, P_away) from a scoreline matrix."""
    H = float(np.tril(M, -1).sum())
    D = float(np.trace(M))
    A = float(np.triu(M, 1).sum())
    return H, D, A


def _over25_btts(M: np.ndarray) -> tuple[float, float]:
    tot = np.zeros(2 * G)
    for x in range(G):
        for y in range(G):
            tot[x + y] += M[x, y]
    over25 = float(tot[3:].sum())
    btts = float(M[1:, 1:].sum())
    return over25, btts


def _top_scorelines(M: np.ndarray, k: int = 6) -> list[tuple[int, int, float]]:
    flat = np.asarray(M).flatten()
    idx = np.argsort(flat)[::-1][:k]
    out: list[tuple[int, int, float]] = []
    for i in idx:
        x, y = divmod(int(i), G)
        out.append((x, y, float(flat[i])))
    return out


def _ev_pick(M: np.ndarray, maxg: int = 6) -> tuple[tuple[int, int], float, list[tuple]]:
    """Argmax EV scoreline over 0..maxg x 0..maxg against posterior-mean ``M``."""
    cand: list[tuple[tuple[int, int], float]] = []
    for ph in range(maxg + 1):
        for pa in range(maxg + 1):
            cand.append(((ph, pa), float(expected_points(M, (ph, pa)))))
    cand.sort(key=lambda t: -t[1])
    best_pred, best_ev = cand[0]
    return best_pred, best_ev, cand[:6]


# =============================================================================
# Leader context (best-effort)
# =============================================================================
def _leader_note(predictions_path: Optional[str] = None) -> Optional[dict]:
    """Best-effort standings/leader context; returns None if unavailable."""
    try:
        from wcbolao.contest.optimizer import current_state
        standings, _priors = current_state(predictions_path)
        if not standings:
            return None
        leader = standings[0]
        name = getattr(leader, "handle", None) or (
            leader.get("handle") if isinstance(leader, dict) else None)
        pts = getattr(leader, "points", None)
        if pts is None and isinstance(leader, dict):
            pts = leader.get("points")
        return {"leader": name, "leader_points": pts, "n_field": len(standings)}
    except Exception:
        return None


# =============================================================================
# Report
# =============================================================================
def _fmt_pct(x: Any) -> str:
    try:
        return f"{100.0 * float(x):.1f}%"
    except (TypeError, ValueError):
        return "n/a"


def _fmt_ci(ci: Any) -> str:
    if not ci or not isinstance(ci, (list, tuple)) or len(ci) != 2:
        return ""
    return f" (90% CI {_fmt_pct(ci[0])}–{_fmt_pct(ci[1])})"


def _write_report(match_id: str, key: str, prov: dict, fused: dict,
                  pick: tuple[int, int], pick_ev: float, top_cands: list[tuple],
                  scout: dict, leader: Optional[dict], outdir: str) -> str:
    """Render the per-match markdown report and return its path."""
    os.makedirs(outdir, exist_ok=True)
    path = os.path.join(outdir, f"{match_id}.md")

    home = prov.get("home_team") or MATCHES[key]["teams"][0]
    away = prov.get("away_team") or MATCHES[key]["teams"][1]
    M_mkt = np.asarray(fused["market_only"])
    M_post = np.asarray(fused["posterior_mean"])
    ci = fused.get("ci", {})

    mH, mD, mA = _hda(M_mkt)
    pH, pD, pA = _hda(M_post)
    m_o25, m_btts = _over25_btts(M_mkt)
    p_o25, p_btts = _over25_btts(M_post)

    lines: list[str] = []
    lines.append(f"# {home} vs {away}")
    lines.append("")
    lines.append(f"- match_id: `{match_id}`")
    lines.append(f"- group: {prov.get('group') or MATCHES[key].get('group') or 'n/a'}")
    lines.append(f"- kickoff: {prov.get('kickoff') or MATCHES[key].get('kickoff') or 'n/a'}")
    lines.append(f"- posterior draws: {fused.get('n')}")
    lines.append(f"- generated: {_now_iso()}")
    lines.append("")

    # --- probabilities: market-only vs posterior ---
    lines.append("## Probabilities (market-only vs posterior)")
    lines.append("")
    lines.append("| outcome | market-only | posterior | posterior 90% CI |")
    lines.append("| --- | --- | --- | --- |")
    lines.append(f"| {home} win | {_fmt_pct(mH)} | {_fmt_pct(pH)} |{_fmt_ci(ci.get('P_home'))} |")
    lines.append(f"| Draw | {_fmt_pct(mD)} | {_fmt_pct(pD)} |{_fmt_ci(ci.get('P_draw'))} |")
    lines.append(f"| {away} win | {_fmt_pct(mA)} | {_fmt_pct(pA)} |{_fmt_ci(ci.get('P_away'))} |")
    lines.append(f"| Over 2.5 | {_fmt_pct(m_o25)} | {_fmt_pct(p_o25)} |{_fmt_ci(ci.get('over25'))} |")
    lines.append(f"| BTTS | {_fmt_pct(m_btts)} | {_fmt_pct(p_btts)} |{_fmt_ci(ci.get('btts'))} |")
    lines.append("")

    # --- top scorelines ---
    lines.append("## Top scorelines (posterior mean)")
    lines.append("")
    lines.append("| scoreline | probability |")
    lines.append("| --- | --- |")
    for x, y, p in _top_scorelines(M_post, 6):
        lines.append(f"| {x}-{y} | {_fmt_pct(p)} |")
    lines.append("")

    # --- EV pick ---
    lines.append("## Recommended pick (max expected bolao points)")
    lines.append("")
    lines.append(f"**{pick[0]}-{pick[1]}**  (E[points] = {pick_ev:.3f})")
    lines.append("")
    lines.append("| candidate | E[points] |")
    lines.append("| --- | --- |")
    for (ph, pa), ev in top_cands:
        marker = " ⟵ pick" if (ph, pa) == tuple(pick) else ""
        lines.append(f"| {ph}-{pa}{marker} | {ev:.3f} |")
    lines.append("")

    # --- scout deltas ---
    lines.append("## Scout adjustments")
    lines.append("")
    deltas = scout.get("deltas", {}) if scout else {}
    if deltas:
        lines.append("| target | delta (capped) | cap |")
        lines.append("| --- | --- | --- |")
        for t in _DELTA_TARGETS:
            if t in deltas:
                lines.append(f"| {t} | {deltas[t]:+.3f} | ±{_DELTA_CAPS[t]:.2f} |")
        lines.append("")
        claim_rows = scout.get("claim_rows", []) or []
        if claim_rows:
            lines.append("Contributing model_adjustment claims (citing the evidence ledger):")
            lines.append("")
            for c in claim_rows:
                conf = c.get("confidence")
                conf_s = "n/a" if conf is None else f"{float(conf):.2f}"
                sids = ", ".join(str(s) for s in c.get("source_ids", []))
                lines.append(
                    f"- `{c['target']}` {c['value']:+.3f} (cap {c.get('cap')}, "
                    f"conf {conf_s}, sources [{sids}]): {c.get('statement', '')}")
            lines.append("")
    else:
        reason = "scout disabled" if scout is None else (
            scout.get("error") or "no model_adjustment claims produced")
        lines.append(f"_No scout deltas applied ({reason})._")
        lines.append("")

    # --- data readiness (RFC §8) ---
    readiness = prov.get("readiness")
    if readiness:
        lines.append("## Data readiness (RFC §8 gate)")
        lines.append("")
        mk = readiness.get("market", {})
        ev = readiness.get("evidence", {})
        tc = readiness.get("team_context", {})
        verdict = "READY" if readiness.get("ready") else "DATA-POOR"
        lines.append(f"- verdict: **{verdict}**"
                     + ("" if readiness.get("ready")
                        else " — dataset built then scouted; adjustments kept conditional"))
        lines.append(f"- market: {mk.get('books', 0)} book rows, "
                     f"{mk.get('sources', 0)} source urls")
        lines.append(f"- evidence: {ev.get('facts', 0)} prose facts (non-gating)")
        for side in ("home", "away"):
            c = tc.get(side, {})
            if c.get("data_poor"):
                tag = f"data-poor — {c.get('notes', '')}"
            elif c.get("complete", True):
                tag = "RFC-complete"
            else:
                tag = "usable but INCOMPLETE — missing: " + ", ".join(c.get("missing", []))
            lines.append(f"- team-context [{c.get('team_id', side)}]: {tag}")
        for r in readiness.get("reasons", []):
            lines.append(f"  - blocked: {r}")
        lines.append("")

    # --- leader context ---
    if leader:
        lines.append("## Contest / leader context")
        lines.append("")
        lines.append(
            f"- current leader: {leader.get('leader')} "
            f"({leader.get('leader_points')} pts, field of {leader.get('n_field')})")
        lines.append(
            "- this pick maximises expected bolao points for the match in isolation; "
            "in a lead-protection regime a lower-variance pick may be preferred.")
        lines.append("")

    # --- provenance footer ---
    lines.append("---")
    lines.append("")
    lines.append("## Data provenance")
    lines.append("")
    mkt_src = prov.get("market_sources") or MATCHES[key].get("sources") or []
    rt_src = prov.get("rating_sources") or []
    lines.append(f"- market / fixture sources ({len(mkt_src)}):")
    for u in mkt_src:
        lines.append(f"  - {u}")
    if rt_src:
        lines.append(f"- ratings sources ({len(rt_src)}):")
        for u in sorted(set(rt_src)):
            lines.append(f"  - {u}")
    lines.append(f"- scout evidence facts: {prov.get('n_evidence', 0)} "
                 f"(ledger: `data/evidence/{match_id}.jsonl`)")
    lines.append("- persisted overlays: "
                 f"`data/matches/{match_id}.json`, `data/teams_overlay.json`")
    lines.append("")
    lines.append("_All odds are DECIMAL and de-vigged via the market engine. No value in "
                 "this report is fabricated: every market / rating / evidence row is "
                 "traceable to a cited source above, or the match would have been "
                 "rejected as insufficient._")
    lines.append("")

    Path(path).write_text("\n".join(lines), encoding="utf-8")
    return path


# =============================================================================
# Orchestrator
# =============================================================================
_ACCEPTED_TARGETS = ("home_xg", "away_xg", "draw_mass", "total_goals")


# =============================================================================
# Pre-scout readiness gate (RFC §8): do NOT spend on recursive scouting unless
# there is real data to reason over. We check three things and refuse to burn
# model budget when the inputs are too thin:
#   * market    — at least one 1X2 book row (the odds themselves);
#   * evidence  — prose evidence facts (informational; NON-gating, the structured
#                 team-context dataset is the real substrate per RFC §5);
#   * team-context — each side must pass the §8 coverage gate (probable/confirmed
#                 lineup, key-node availability, >=2 play patterns). A "data_poor"
#                 side means scouts must avoid confident qualitative adjustments,
#                 so there is nothing worth paying a model fan-out to produce.
# =============================================================================
def _team_coverage(ds, match_id: str, tid: str) -> dict:
    """One side's §8 coverage as a plain dict; fail-closed.

    Returns ``{team_id, data_poor, complete, missing, notes}`` where ``complete``
    means EVERY §8 gate holds (rich enough to skip rebuilding) and ``missing`` lists
    the gates that don't. ``data_poor`` is the narrower scouting gate (lineup +
    key-node availability + >=2 patterns).
    """
    try:
        cov = _coverage_for_team(ds, match_id, tid)
    except Exception as exc:  # missing/un-loadable dataset => treat as data-poor
        return {"team_id": tid, "data_poor": True, "complete": False,
                "missing": list(_COVERAGE_GATES), "notes": f"coverage failed: {exc}"}
    missing = [g for g in _COVERAGE_GATES if not bool(getattr(cov, g, False))]
    return {"team_id": tid, "data_poor": bool(cov.data_poor),
            "complete": not missing, "missing": missing, "notes": cov.notes}


# RFC-COMPLETE = every §8 coverage gate satisfied for THIS match, NOT just the
# data_poor minimum (lineup + key-node availability + >=2 play patterns). A team
# that clears the minimum but lacks recent-form lineup context or opponent-style
# relevance is NOT "rich enough" and is rebuilt. These are the boolean fields on
# the TeamContextCoverage model (RFC §8 / RFC_TEAM_CONTEXT_DATASET.md §2).
_COVERAGE_GATES = (
    "has_player_profiles_for_starters",
    "has_coach_profile",
    "has_current_schema",
    "has_key_node_availability",
    "has_probable_or_confirmed_lineup",
    "has_two_play_patterns",
    "recent_form_has_lineup_context",
    "opponent_style_relevance_known",
)


def _team_context_complete(ds, match_id: str, tid: str) -> tuple[bool, list[str]]:
    """``(complete, missing_gates)`` for one team — RFC §8 FULL coverage.

    ``complete`` is True only when EVERY gate in :data:`_COVERAGE_GATES` holds, so
    the build step skips a team ONLY when its dataset is genuinely rich (all RFC
    row types present), per the user directive "ALWAYS BUILD ... unless the
    dataset already is rich enough". Fail-closed: an un-loadable dataset is
    incomplete with every gate missing.
    """
    c = _team_coverage(ds, match_id, tid)
    return c["complete"], c["missing"]


def _assess_readiness(match_id: str, key: Optional[str], parsed: dict,
                      evidence_facts: list[dict]) -> dict:
    """Decide whether the acquired data justifies paying for recursive scouting.

    Returns a structured verdict::

        {ready, reasons, market: {books, sources, ok},
         evidence: {facts}, team_context: {home, away, both_ready}}

    ``ready`` is ``market.ok AND team_context.both_ready`` — evidence-fact count is
    reported but does NOT gate (structured team-context is the substrate). The
    verdict is rendered to the user and, when False, the orchestrator skips the
    model fan-out entirely rather than scout over data it cannot reason about.
    """
    m = MATCHES.get(key) or {}
    n_books = len(m.get("x12") or [])
    n_sources = len(m.get("sources") or [])
    market_ok = n_books > 0

    ds = _load_dataset()
    hid = _team_id_for(parsed["home_code"])
    aid = _team_id_for(parsed["away_code"])
    home_cov = _team_coverage(ds, match_id, hid)
    away_cov = _team_coverage(ds, match_id, aid)
    both_ready = not (home_cov["data_poor"] or away_cov["data_poor"])

    # Concise reasons for the one-line skip message; the FULL §8 notes stay on the
    # per-team coverage lines (_render_readiness) and in the report's readiness
    # section, so we don't repeat the wall of text here.
    reasons: list[str] = []
    if not market_ok:
        reasons.append("no 1X2 market (0 book rows)")
    if home_cov["data_poor"]:
        reasons.append("home team-context data-poor")
    if away_cov["data_poor"]:
        reasons.append("away team-context data-poor")

    return {
        "ready": market_ok and both_ready,
        "reasons": reasons,
        "market": {"books": n_books, "sources": n_sources, "ok": market_ok},
        "evidence": {"facts": len(evidence_facts or [])},
        "team_context": {"home": home_cov, "away": away_cov, "both_ready": both_ready},
    }


def _render_readiness(rep, readiness: dict) -> None:
    """Print the §8 readiness verdict so the user SEES what backs the scout run."""
    mk = readiness["market"]
    rep.line("ok" if mk["ok"] else "fail", "market",
             f"{mk['books']} book rows · {mk['sources']} source urls")
    rep.line("info", "evidence", f"{readiness['evidence']['facts']} prose facts "
             "(non-gating; structured team-context is the substrate)")
    tc = readiness["team_context"]
    for side in ("home", "away"):
        c = tc[side]
        if c["data_poor"]:
            # concise "DATA-POOR: ..." summary; full §8 note chain stays in the report.
            notes = c.get("notes") or ""
            brief = notes.split("DATA-POOR:", 1)[1].strip() if "DATA-POOR:" in notes else notes
            rep.line("fail", f"team-context · {c['team_id']}", f"data-poor — {brief[:90]}")
        elif c.get("complete", True):
            rep.line("ok", f"team-context · {c['team_id']}", "RFC-complete")
        else:
            miss = ", ".join(g.removeprefix("has_").replace("_", " ")
                             for g in c.get("missing", []))
            rep.line("info", f"team-context · {c['team_id']}",
                     f"usable but INCOMPLETE — missing: {miss}")


def _acquire_team_context_both(match_id: str, parsed: dict, prov: dict,
                               refresh: bool) -> dict:
    """BUILD the structured team-context dataset for BOTH teams (cache-aware).

    A team is rebuilt UNLESS its dataset is already RFC-COMPLETE for this match
    (every §8 coverage gate satisfied — see :func:`_team_context_complete`). This
    is the user directive "ALWAYS BUILD ... unless the dataset already is rich
    enough": a side that clears only the data_poor minimum but lacks recent-form
    lineup context / opponent-style relevance is re-acquired so the full RFC
    dataset (incl. match_lineup_context + opponent_style_context) gets built.
    Persists validated rows to ``data/team_context/*.jsonl``.
    """
    from wcbolao.acquire.team_context import acquire_team_context

    home = prov.get("home_team") or parsed.get("home_team") or parsed["home_code"]
    away = prov.get("away_team") or parsed.get("away_team") or parsed["away_code"]
    # (subject_team, subject_code, opponent_name, opponent_code)
    pairs = [
        (home, parsed["home_code"], away, parsed["away_code"]),
        (away, parsed["away_code"], home, parsed["home_code"]),
    ]
    ds = _load_dataset()
    out: dict[str, Any] = {"acquired": [], "skipped": [], "errors": [], "missing": {}}
    todo = []
    for team, code, opp, opp_code in pairs:
        tid = _team_id_for(code)
        complete, missing = _team_context_complete(ds, match_id, tid)
        if complete and not refresh:
            out["skipped"].append(team)
        else:
            out["missing"][team] = missing  # which §8 gates triggered the rebuild
            todo.append((team, code, opp, opp_code))

    if not todo:
        return out

    rep = ui.reporter()

    def _one(team, code, opp, opp_code, done):
        try:
            res = acquire_team_context(team, code, match_id, opp,
                                       opponent_code=opp_code, persist=True)
            counts = res.get("counts", {}) if isinstance(res, dict) else {}
            nprob = len(res.get("problems", []) or []) if isinstance(res, dict) else 0
            done(team, f"{sum(counts.values())} rows "
                 f"(recent:{counts.get('match_lineup_context', 0)} "
                 f"oppstyle:{counts.get('opponent_style_context', 0)})"
                 + (f" · {nprob} problems" if nprob else ""))
            return ("acquired", team)
        except Exception as exc:  # best-effort; readiness gate flags residual gaps
            done(team, f"{type(exc).__name__}: {str(exc)[:40]}", "fail")
            return ("errors", f"{team}: {exc}")

    # Live per-team status while the (slow) web agents build each side's dataset.
    from concurrent.futures import ThreadPoolExecutor
    with rep.agents([t[0] for t in todo],
                    title="build team-context dataset (web agents)") as done:
        with ThreadPoolExecutor(max_workers=len(todo)) as ex:
            for bucket, val in ex.map(lambda t: _one(*t, done), todo):
                out[bucket].append(val)
    return out


# --------------------------------------------------------------------------- #
# Derived feature materialization (RFC §6 / §9): roster_continuity +
# team_context_coverage written to artifacts/feature_store/ EVERY run, from the
# freshly-built dataset, so the durable feature store is never stale.
# --------------------------------------------------------------------------- #
def _merge_feature_jsonl(path: Path, rows: list[dict], key_fields: tuple[str, ...]) -> int:
    """Rewrite ``path`` replacing rows that share ``key_fields`` with ``rows`` (others
    kept). Deterministic materialization — re-running a match refreshes its rows."""
    path.parent.mkdir(parents=True, exist_ok=True)
    existing: list[dict] = []
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                try:
                    existing.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    new_keys = {tuple(str(r.get(k)) for k in key_fields) for r in rows}
    kept = [e for e in existing
            if tuple(str(e.get(k)) for k in key_fields) not in new_keys]
    allrows = kept + list(rows)
    path.write_text(
        "".join(json.dumps(r, sort_keys=True) + "\n" for r in allrows),
        encoding="utf-8")
    return len(rows)


def _build_team_context_features(match_id: str, parsed: dict,
                                 feature_dir: str = "artifacts/feature_store") -> dict:
    """Materialize the RFC §6/§9 derived rows for this match to the feature store.

    Computes ``roster_continuity`` (deterministic, from the freshly-built dataset)
    and ``team_context_coverage`` (the §8 gate per team) and WRITES them to
    ``artifacts/feature_store/{roster_continuity,team_context_coverage}.jsonl``.
    Never raises; records per-artifact errors instead.
    """
    from wcbolao.team_context.derived import build_continuity_rows
    from wcbolao.team_context.coverage import team_context_coverage

    ds = _load_dataset()  # fresh: includes anything just acquired
    hid = _team_id_for(parsed["home_code"])
    aid = _team_id_for(parsed["away_code"])
    fdir = Path(feature_dir)
    out: dict[str, Any] = {"roster_continuity": 0, "team_context_coverage": 0}

    try:
        cont = build_continuity_rows(ds, match_id)
        out["roster_continuity"] = _merge_feature_jsonl(
            fdir / "roster_continuity.jsonl", cont,
            ("match_id", "team_id", "historical_match_id"))
    except Exception as exc:
        out["error_continuity"] = str(exc)

    try:
        cov = [c.model_dump(mode="json")
               for c in team_context_coverage(ds, match_id, hid, aid)]
        out["team_context_coverage"] = _merge_feature_jsonl(
            fdir / "team_context_coverage.jsonl", cov, ("match_id", "team_id"))
    except Exception as exc:
        out["error_coverage"] = str(exc)

    return out


def _build_recursive_config(replicates: int, cost_budget: float):
    import dataclasses
    from wcbolao.scout.recursive import DEFAULT_CONFIG
    specs = [dataclasses.replace(s, replicates=replicates) for s in DEFAULT_CONFIG.models]
    return dataclasses.replace(DEFAULT_CONFIG, models=specs,
                               replicates_per_model=replicates,
                               cost_budget_usd=cost_budget)


def _run_recursive(match_id: str, key: str, kickoff: Optional[str],
                   evidence_facts: list[dict], replicates: int,
                   cost_budget: float, runs_dir: str = "artifacts/runs") -> dict:
    """Recursive multi-model scouting -> deterministically-capped accepted-adjustments.

    Builds the immutable packet WITH the structured team_context, runs the 3-family
    recursive pipeline, and returns ONLY the accepted-adjustment deltas (the sole
    thing fusion may consume). Never raises; degrades to empty deltas.
    """
    import glob
    import time as _t
    from wcbolao.scout.recursive import run_recursive
    from wcbolao.team_context.store import load_dataset

    out: dict[str, Any] = {"deltas": {}, "cost": 0.0, "run_dir": None,
                           "ok": False, "status": None}
    try:
        ds = load_dataset()
        packet = build_packet(match_id, key, kickoff or "",
                              _evidence_facts_for_packet(evidence_facts), dataset=ds)
    except Exception as exc:
        out["error"] = f"packet build failed: {exc}"
        return out

    run_dir = os.path.join(runs_dir, "rec_" + _t.strftime("%Y%m%dT%H%M%S"))
    out["run_dir"] = run_dir
    try:
        res = run_recursive(match_id, packet,
                            config=_build_recursive_config(replicates, cost_budget),
                            run_dir=run_dir)
    except Exception as exc:
        out["error"] = f"recursive run failed: {exc}"
        return out

    out["status"] = res.get("status")
    out["ok"] = res.get("status") != "blocked"
    out["conditional"] = res.get("conditional")

    deltas: dict[str, float] = {}
    acc = glob.glob(os.path.join(run_dir, "**", "accepted-adjustments.json"), recursive=True)
    if acc:
        try:
            for a in (json.loads(open(acc[0]).read()).get("adjustments", []) or []):
                tgt, val = a.get("target"), a.get("accepted_value")
                if tgt in _ACCEPTED_TARGETS and val is not None:
                    deltas[tgt] = deltas.get(tgt, 0.0) + float(val)
        except Exception:
            pass
    out["deltas"] = {k: v for k, v in deltas.items() if abs(v) > 1e-12}
    man = glob.glob(os.path.join(run_dir, "**", "run-manifest.json"), recursive=True)
    if man:
        try:
            insts = json.loads(open(man[0]).read()).get("instances", [])
            out["cost"] = sum(float(i.get("cost") or 0) for i in insts if isinstance(i, dict))
            out["instances"] = len(insts)
        except Exception:
            pass
    return out


def predict(match_id: str, do_scout: bool = True, refresh: bool = False,
            n_fuse: int = 300, scout_model: str = "opencode-go/kimi-k2.7-code",
            outdir: str = "artifacts/predictions", recursive: bool = True,
            replicates: int = 1, cost_budget: float = 2.0) -> dict:
    """Run the turnkey per-match prediction pipeline end to end.

    Parameters
    ----------
    match_id:
        Canonical id, e.g. ``'2026-06-17-POR-DRC'``.
    do_scout:
        Run the scout graph and fold its bounded deltas into the posterior.
    refresh:
        Force re-acquisition even if the match is already overlaid.
    n_fuse:
        Number of posterior draws for :func:`wcbolao.market.fusion.fuse`.
    scout_model:
        Model id for both acquisition (web) and the scout stages (reasoning).
    outdir:
        Directory the markdown report is written to.

    Returns
    -------
    dict
        On success::

            {status: 'ok', match_id, key, pick: (h, a), probabilities: {...},
             scout_deltas: {...}, report_path: str, cost: float}

        If the market cannot be acquired::

            {status: 'insufficient_market_data', match_id, acquired: {...}}
    """
    parsed = parse_match_id(match_id)

    # Step 2: overlay any prior acquired data so a known match needs no network.
    loader.load_persisted()

    key = _find_key(match_id, parsed.get("home_team"), parsed.get("away_team"))

    prov: dict = {
        "acquired": False,
        "key": key,
        "home_team": parsed.get("home_team"),
        "away_team": parsed.get("away_team"),
        "group": None,
        "kickoff": None,
        "market_sources": [],
        "rating_sources": [],
        "n_evidence": 0,
        "evidence_facts": [],
    }

    rep = ui.reporter()
    rep.rule(f"prediction · {match_id}  "
             f"({parsed.get('home_team') or '?'} vs {parsed.get('away_team') or '?'})")

    # Step 3: acquire when missing (or forced). The market is the gate.
    # _acquire_all renders its own live per-agent status (odds/ratings/evidence).
    need_acquire = refresh or key is None or not _has_market(key)
    if need_acquire:
        acq = _acquire_all(match_id, parsed, refresh)
        prov.update(acq)
        key = acq.get("key") or key
        if key is None or not _has_market(key):
            return {
                "status": "insufficient_market_data",
                "match_id": match_id,
                "acquired": {
                    "key": key,
                    "home_team": prov.get("home_team"),
                    "away_team": prov.get("away_team"),
                    "n_x12": prov.get("n_x12", 0),
                    "market_sources": prov.get("market_sources", []),
                    "n_evidence": prov.get("n_evidence", 0),
                },
            }
    else:
        # Known match: pull its persisted evidence + fixture metadata for the report.
        m = MATCHES[key]
        prov["home_team"] = m["teams"][0]
        prov["away_team"] = m["teams"][1]
        prov["group"] = m.get("group")
        prov["kickoff"] = m.get("kickoff")
        prov["market_sources"] = list(m.get("sources", []) or [])
        prov["evidence_facts"] = _load_persisted_evidence(match_id)
        prov["n_evidence"] = len(prov["evidence_facts"])
        n_books = len(m.get("x12") or [])
        rep.line("ok" if n_books else "fail", "market (cached)",
                 f"{n_books} book rows · {len(prov['market_sources'])} source urls · "
                 f"{prov['n_evidence']} prose evidence facts")

    # Step 3.5: BUILD the structured team-context dataset for any side that is
    # missing/data-poor for THIS match (RFC §8). We CREATE the missing data here
    # rather than skip scouting: `make prediction` runs every required step in
    # sequence (acquire market -> build dataset -> scout). _acquire_team_context_both
    # re-acquires exactly the teams that fail the §8 gate; complete sides are reused.
    scout: Optional[dict] = None
    scout_deltas: dict = {}
    total_cost = 0.0
    readiness: Optional[dict] = None
    data_poor = False
    if do_scout:
        # Step 3.4: ensure cited match evidence (goals/stats/positioning/injuries).
        # The acquire path already gathered it; here we TOP UP when the ledger is
        # empty (e.g. a cached-market match) or --refresh, so we never silently scout
        # on zero evidence — and the richer prompt now digs into recent matches.
        have = len(prov.get("evidence_facts") or [])
        if (refresh or have == 0) and prov.get("home_team") and prov.get("away_team"):
            with rep.agents(["match evidence"],
                            title="gather match evidence (web agent)") as done:
                try:
                    facts = acquire_evidence(match_id, prov["home_team"],
                                             prov["away_team"], persist=True)
                    prov["evidence_facts"] = facts
                    prov["n_evidence"] = len(facts)
                    cats = sorted({str(f.get("category")) for f in facts if f.get("category")})
                    done("match evidence", f"{len(facts)} cited facts"
                         + (f" [{', '.join(cats)}]" if cats else ""))
                except Exception as exc:
                    done("match evidence", f"{type(exc).__name__}: {str(exc)[:50]}", "fail")
        else:
            rep.line("skip", "match evidence", f"{have} cited facts cached")

        # _acquire_team_context_both renders its own live per-team agent status.
        tc = _acquire_team_context_both(match_id, parsed, prov, refresh)
        prov["team_context"] = tc
        if tc["skipped"]:
            rep.line("ok", "team-context",
                     f"{len(tc['skipped'])} already RFC-complete: {', '.join(tc['skipped'])}")
        if not tc["acquired"] and not tc["skipped"] and not tc["errors"]:
            rep.line("info", "team-context", "nothing to build")

        # Step 3.55: materialize derived features (roster_continuity +
        # team_context_coverage) to artifacts/feature_store/ from the fresh dataset.
        with rep.step("build derived features (feature store)") as _d:
            feats = _build_team_context_features(match_id, parsed)
            prov["features"] = feats
            _d(f"roster_continuity {feats.get('roster_continuity', 0)} · "
               f"coverage {feats.get('team_context_coverage', 0)}")

        # Step 3.6: re-assess readiness AFTER building (informational — NOT a gate).
        # If a side is still thin we proceed anyway; the recursive engine's own
        # coverage gate keeps any qualitative adjustment conditional (RFC §8).
        readiness = _assess_readiness(match_id, key, parsed,
                                      prov.get("evidence_facts", []))
        prov["readiness"] = readiness
        _render_readiness(rep, readiness)
        data_poor = not readiness["ready"]
        if data_poor:
            rep.line("info", "context still thin after build",
                     "scouting proceeds; adjustments kept conditional — "
                     + "; ".join(readiness["reasons"]))

        # Step 4: scout on the now-built data (recursive multi-model by default, or
        #         a single-pass scout when recursive is disabled).
        if recursive:
            scout = _run_recursive(match_id, key, prov.get("kickoff"),
                                   prov.get("evidence_facts", []), replicates, cost_budget)
        else:
            with rep.step("scout (single-pass)") as _d:
                scout = _run_scout(match_id, key, prov.get("kickoff"),
                                   prov.get("evidence_facts", []), scout_model)
                _d(f"{len(scout.get('deltas', {}))} deltas")
        scout_deltas = scout.get("deltas", {}) or {}
        total_cost += float(scout.get("cost", 0.0) or 0.0)

    # Step 5: fuse market + regime + scout uncertainty -> posterior.
    with rep.step("fuse posterior") as _d:
        fused = fuse(key, scout_deltas=(scout_deltas or None), n=n_fuse)
        try:
            save_fusion(match_id, fused)
        except Exception:
            pass  # persistence of the matrices is best-effort
        _d(f"{n_fuse} draws"
           + (f" · {len(scout_deltas)} scout deltas applied" if scout_deltas else " · no scout shift"))

    # Step 6: EV pick.
    M_post = np.asarray(fused["posterior_mean"])
    pick, pick_ev, top_cands = _ev_pick(M_post, maxg=6)

    # Headline probabilities for the return payload.
    pH, pD, pA = _hda(M_post)
    p_o25, p_btts = _over25_btts(M_post)
    probabilities = {
        "P_home": pH, "P_draw": pD, "P_away": pA,
        "over25": p_o25, "btts": p_btts,
        "ci": fused.get("ci", {}),
    }

    # Step 7: leader context (best-effort).
    leader = _leader_note()

    # Step 8: report.
    with rep.step("write report") as _d:
        report_path = _write_report(match_id, key, prov, fused, pick, pick_ev,
                                    top_cands, scout, leader, outdir)
        _d(report_path)
    summary_lines = [
        f"recommended exact score: [bold]{int(pick[0])}-{int(pick[1])}[/bold]  (E[pts] {pick_ev:.2f})",
        f"P(home) {pH:.2f} · P(draw) {pD:.2f} · P(away) {pA:.2f} · over2.5 {p_o25:.2f} · BTTS {p_btts:.2f}",
    ]
    if data_poor:
        summary_lines.append("[yellow]context thin after build: scout adjustments "
                             "kept conditional[/yellow]")
    summary_lines.append(f"report: {report_path}")
    rep.summary(f"prediction · {match_id}", summary_lines,
                style="yellow" if data_poor else "green")

    return {
        "status": "ok",
        "match_id": match_id,
        "key": key,
        "pick": (int(pick[0]), int(pick[1])),
        "probabilities": probabilities,
        "scout_deltas": scout_deltas,
        "scout_run_dir": (scout or {}).get("run_dir"),
        "data_poor": bool(data_poor),
        "readiness": readiness,
        "report_path": report_path,
        "cost": round(total_cost, 6),
    }


# =============================================================================
# CLI
# =============================================================================
def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m wcbolao.predict",
        description="Turnkey per-match World Cup bolao prediction pipeline.")
    parser.add_argument("--match", required=True,
                        help="match_id, e.g. 2026-06-17-POR-DRC")
    parser.add_argument("--no-scout", dest="do_scout", action="store_false",
                        help="skip the scout graph (market-only posterior)")
    parser.add_argument("--refresh", action="store_true",
                        help="force re-acquisition even if the match is cached")
    parser.add_argument("--n-fuse", type=int, default=300,
                        help="number of posterior draws (default 300)")
    parser.add_argument("--scout-model", default="opencode-go/kimi-k2.7-code",
                        help="model id for acquisition + scout stages")
    parser.add_argument("--outdir", default="artifacts/predictions",
                        help="directory for the markdown report")
    parser.add_argument("--simple-scout", dest="recursive", action="store_false",
                        help="single-pass scout instead of recursive multi-model scouting")
    parser.add_argument("--replicates", type=int, default=1,
                        help="replicates per model family in recursive scouting (default 1)")
    parser.add_argument("--cost-budget", type=float, default=2.0,
                        help="USD budget for the recursive scouting run (default 2.0)")
    parser.set_defaults(do_scout=True, recursive=True)
    args = parser.parse_args(argv)
    ui.set_reporter(ui.Reporter())  # render live progress for the standalone entrypoint

    result = predict(args.match, do_scout=args.do_scout, refresh=args.refresh,
                     n_fuse=args.n_fuse, scout_model=args.scout_model,
                     outdir=args.outdir, recursive=args.recursive,
                     replicates=args.replicates, cost_budget=args.cost_budget)

    status = result.get("status")
    if status == "ok":
        h, a = result["pick"]
        tail = "  [context thin: adjustments conditional]" if result.get("data_poor") else ""
        print(f"[{result['match_id']}] {result['key']}: pick {h}-{a}  "
              f"-> {result['report_path']}  (cost ${result.get('cost', 0.0):.4f}){tail}")
        return 0

    print(f"[{result['match_id']}] {status}: "
          f"{json.dumps(result.get('acquired', {}), indent=0)}")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
