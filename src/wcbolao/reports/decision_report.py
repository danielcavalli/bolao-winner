#!/usr/bin/env python3
"""RFC section 8 (decision report) + Validation Plan.

This module is the *consumer* layer: it does NOT re-derive any probability,
score, or optimizer objective itself. Everything is sourced from the fixed
package interfaces:

  - probabilities / credible intervals : ``wcbolao.market.fusion.fuse``
    (market-only matrix + full posterior mean + 5/95 CIs).
  - the environment (draw-regime) layer : ``wcbolao.market.environment.adjust``.
  - the recommended card + contest objectives (ev / catchup / leader) :
    ``wcbolao.contest.optimizer.optimize`` over a LEARNED field
    (``wcbolao.contest.opponents`` via ``optimizer.learn_field``).

When you LEAD the winner-take-all pool the PRIMARY (ACTIVE) objective is ``leader``
(maximise P(keep the lead)); ``ev`` and ``catchup`` are reported alongside for
context. Your standings come from the predictions CSV (handle from BOLAO_USER_HANDLE).

``generate_report`` writes three artifacts:

  artifacts/report.md      per-match market-only vs full-posterior table with
                           CIs, the recommended pick + active objective, a
                           rationale + variance note, and a 'no edge -> hug the
                           field' verdict when the layers agree and the
                           posterior is wide.
  artifacts/ablation.csv   one row per pipeline layer
                           {market_only, +environment, +scout, full_posterior,
                           full+contest} -> the recommended leader card plus the
                           user's ev_total and p_keep_lead. Layers that cannot be
                           built (e.g. no scout runs_dir) are labelled UNAVAILABLE.
  artifacts/sensitivity.csv sweeps {draw-regime strength, favourite-fade,
                           opponent chalkiness/shrinkage, lead margin} and reports
                           how the leader card / p_keep_lead moves.

Runtime is kept to a couple of minutes by holding the posterior sample count
(``n``) and the contest Monte-Carlo count (``n_sims``) modest.
"""
from __future__ import annotations

import csv
import glob
import json
import os
from pathlib import Path

import numpy as np

from wcbolao.data.matches import MATCHES
from wcbolao.market.engine import G, summ
from wcbolao.market.environment import adjust as _env_adjust, D_INFL as _ENV_D_INFL, FADE as _ENV_FADE
from wcbolao.market.fusion import (
    fuse,
    market_only_matrix,
    posterior_samples,
    _adjust as _param_adjust,  # parametric clone of environment.adjust
)
from wcbolao.contest.optimizer import (
    optimize,
    current_state,
    learn_field,
    _ev_card,
    PT,
    _enc,
    GG,
)

USER_HANDLE = os.environ.get("BOLAO_USER_HANDLE", "@you")

# modest, runtime-bounded defaults
DEFAULT_FUSE_N = 200      # posterior draws per match for the headline report
DEFAULT_N_SIMS = 1500     # contest Monte-Carlo sims
DEFAULT_LAYER_N = 120     # posterior draws when building per-layer matrices

# 'no edge -> hug the field' thresholds
_AGREE_TOL = 0.06         # market vs posterior H/D/A agreement tolerance
_WIDE_CI = 0.22           # P_draw CI width that counts as 'high uncertainty'


# =============================================================================
# slate
# =============================================================================
def load_slate(slate_path: str) -> list[dict]:
    """Return [{match_id, key, kickoff_et}] for the UPCOMING slate.

    SETTLED matches (those already scored in the predictions CSV) are excluded
    here via bilingual team-pair matching (RFC section 7) — a match that has
    been played must not remain in the future optimization slate.
    """
    from wcbolao.data.slate import upcoming_slate

    upcoming, _settled = upcoming_slate(slate_path)
    return [{"match_id": e["match_id"], "key": e["key"],
             "kickoff_et": e["kickoff_et"]} for e in upcoming]


def settled_excluded(slate_path: str) -> list[dict]:
    """Matches dropped from the slate because they are already played/settled."""
    from wcbolao.data.slate import upcoming_slate

    _upcoming, settled = upcoming_slate(slate_path)
    return settled


# =============================================================================
# scout deltas (optional) read from a scout runs_dir
# =============================================================================
_SCOUT_KEYS = ("home_xg", "away_xg", "draw_mass", "total_goals")


def _scout_deltas_for(match_id: str, runs_dir: str | None) -> dict | None:
    """Aggregate scout ``model_adjustment`` claims for a match from a runs_dir.

    A scout run writes, per match, a ``market_maker_synthesis`` stage whose
    ``claims`` carry ``model_adjustment`` entries with target in _SCOUT_KEYS plus
    a signed ``value`` and a ``cap``. We read ONLY that authoritative synthesis
    stage (later stages such as ``red_team_review`` critique it and would
    double-count), confidence-weight the values per target and clip to the
    per-claim cap. fusion.fuse applies its own hard caps on top, so this is a
    light pre-aggregation. Returns None when no scout evidence exists.
    """
    if not runs_dir:
        return None
    pattern = os.path.join(
        runs_dir, "**", "matches", match_id, "*", "structured-response.json"
    )
    files = sorted(glob.glob(pattern, recursive=True))
    if not files:
        # also try runs_dir already pointing at a single run
        pattern2 = os.path.join(
            runs_dir, "matches", match_id, "*", "structured-response.json"
        )
        files = sorted(glob.glob(pattern2))
    if not files:
        return None

    acc = {k: 0.0 for k in _SCOUT_KEYS}
    seen = False
    for path in files:
        try:
            with open(path) as fh:
                doc = json.load(fh)
        except (OSError, ValueError):
            continue
        if doc.get("stage") and doc.get("stage") != "market_maker_synthesis":
            continue  # only the authoritative synthesis stage; avoid double-count
        for c in doc.get("claims", []):
            if c.get("claim_class") != "model_adjustment":
                continue
            tgt = c.get("target")
            if tgt not in acc:
                continue
            val = c.get("value")
            if val is None:
                continue
            conf = c.get("confidence")
            conf = float(conf) if conf is not None else 1.0
            cap = c.get("cap")
            v = float(val) * conf
            if cap is not None:
                cap = abs(float(cap))
                v = float(np.clip(v, -cap, cap))
            acc[tgt] += v
            seen = True
    if not seen:
        return None
    return {k: v for k, v in acc.items() if abs(v) > 1e-12} or None


def _accepted_deltas_for(match_id: str, runs_dir: str | None) -> dict | None:
    """Prefer a recursive run's deterministically-capped accepted-adjustments.json
    over raw synthesis claims (RFC §10/§14: fusion consumes ONLY accepted adjustments)."""
    if not runs_dir:
        return None
    files = []
    for p in (os.path.join(runs_dir, "**", "recursive", "accepted-adjustments.json"),
              os.path.join(runs_dir, "recursive", "accepted-adjustments.json")):
        files += glob.glob(p, recursive=True)
    acc: dict = {}
    for path in sorted(set(files)):
        try:
            doc = json.loads(open(path).read())
        except Exception:
            continue
        if doc.get("match_id") != match_id:
            continue
        for a in doc.get("adjustments", []) or []:
            tgt, val = a.get("target"), a.get("accepted_value")
            if tgt in _SCOUT_KEYS and val is not None:
                acc[tgt] = acc.get(tgt, 0.0) + float(val)
    return {k: v for k, v in acc.items() if abs(v) > 1e-12} or None


# =============================================================================
# per-layer matrices (for the ablation)
# =============================================================================
def _market_matrices(keys):
    return {k: market_only_matrix(k) for k in keys}


def _environment_matrices(keys):
    """market-only + the calibrated (hard-coded) environment regime layer."""
    return {k: _env_adjust(market_only_matrix(k).copy()) for k in keys}


def _posterior_matrices(keys, scout_by_key=None, n=DEFAULT_LAYER_N, seed=0):
    """Full-posterior mean matrices (optionally with scout deltas applied)."""
    out = {}
    for i, k in enumerate(keys):
        deltas = (scout_by_key or {}).get(k)
        S = posterior_samples(k, scout_deltas=deltas, n=n, seed=seed + i)
        M = S.mean(axis=0)
        out[k] = M / M.sum()
    return out


def _hda(M):
    h = float(np.tril(M, -1).sum())
    d = float(np.trace(M))
    a = float(np.triu(M, 1).sum())
    return h, d, a


def _card_str(card, keys):
    return " | ".join(f"{_short(k)} {card[k][0]}:{card[k][1]}" for k in keys)


def _short(key):
    h, a = MATCHES[key]["teams"]
    return f"{h[:3].upper()}-{a[:3].upper()}"


# =============================================================================
# report.md
# =============================================================================
def _pick_label(pick):
    h, a = pick
    return f"{h}:{a} ({'home' if h > a else ('away' if a > h else 'draw')})"


def _fmt_ci(ci):
    return f"[{ci[0]:.2f}, {ci[1]:.2f}]"


def _match_section(slate_row, fused, leader, ev_res, catchup_res):
    key = slate_row["key"]
    h_team, a_team = MATCHES[key]["teams"]
    M_mkt = fused["market_only"]
    M_post = fused["posterior_mean"]
    ci = fused["ci"]

    mh, md, ma = _hda(M_mkt)
    ph, pd, pa = _hda(M_post)
    mkt_over = summ(M_mkt)["over25"]
    mkt_btts = summ(M_mkt)["btts"]
    post_over = summ(M_post)["over25"]
    post_btts = summ(M_post)["btts"]

    pick = leader["card"][key]
    ev_pick = ev_res["card"][key]
    catch_pick = catchup_res["card"][key]

    lines = []
    lines.append(f"## {h_team} vs {a_team}  ({slate_row['match_id']})")
    lines.append("")
    lines.append(f"Kickoff (ET): {slate_row['kickoff_et']}  ")
    lines.append("")
    lines.append("| quantity | market-only | full posterior | posterior 90% CI |")
    lines.append("|---|---|---|---|")
    lines.append(f"| P(home) | {mh:.3f} | {ph:.3f} | {_fmt_ci(ci['P_home'])} |")
    lines.append(f"| P(draw) | {md:.3f} | {pd:.3f} | {_fmt_ci(ci['P_draw'])} |")
    lines.append(f"| P(away) | {ma:.3f} | {pa:.3f} | {_fmt_ci(ci['P_away'])} |")
    lines.append(f"| over 2.5 | {mkt_over:.3f} | {post_over:.3f} | {_fmt_ci(ci['over25'])} |")
    lines.append(f"| BTTS | {mkt_btts:.3f} | {post_btts:.3f} | {_fmt_ci(ci['btts'])} |")
    lines.append("")

    # recommended pick + ACTIVE objective (leader is primary; user leads +8)
    lines.append(f"**Recommended pick (ACTIVE objective = leader / keep-the-lead): "
                 f"{_pick_label(pick)}**  ")
    lines.append(f"- ev objective would pick: {_pick_label(ev_pick)}  ")
    lines.append(f"- catchup objective would pick: {_pick_label(catch_pick)}  ")

    # rationale + variance note
    drift_h = ph - mh
    drift_d = pd - md
    rationale = (
        f"Posterior moves home {drift_h:+.3f} / draw {drift_d:+.3f} versus the "
        f"market-only book. The leader card favours {_pick_label(pick)} to "
        f"protect the +{leader.get('_lead', 0):.0f} lead rather than chase raw EV."
    )
    ci_width = ci["P_draw"][1] - ci["P_draw"][0]
    var_note = (
        f"Variance note: P(draw) 90% CI width = {ci_width:.2f} over n={fused['n']} "
        f"posterior draws; wider band => the regime/model-family uncertainty "
        f"dominates this fixture."
    )
    lines.append(f"- Rationale: {rationale}  ")
    lines.append(f"- {var_note}  ")

    # 'no edge -> hug the field' verdict
    agree = (abs(drift_h) <= _AGREE_TOL and abs(drift_d) <= _AGREE_TOL
             and abs((pa) - (ma)) <= _AGREE_TOL)
    wide = ci_width >= _WIDE_CI
    if agree and wide:
        lines.append(
            "- VERDICT: **no edge -> hug the field**. Market and full posterior "
            "agree within tolerance and the posterior is wide, so deviating from "
            "the chalk only adds variance without expected lead-protection gain."
        )
    else:
        lines.append(
            "- VERDICT: posterior diverges from the market (or uncertainty is "
            "tight enough) to justify the leader-mode pick above."
        )
    lines.append("")
    return "\n".join(lines)


def _write_report_md(path, slate, fused_by_key, leader, ev_res, catchup_res,
                     runs_dir):
    keys = [r["key"] for r in slate]
    head = []
    head.append("# Decision Report (RFC section 8)")
    head.append("")
    head.append(f"Pool: winner-take-all World Cup 2026 score-prediction bolao (8 players).  ")
    head.append(f"User: {USER_HANDLE} currently **LEADS** at "
                f"{leader['_user_points']:.0f} pts (+{leader.get('_lead', 0):.0f} over runner-up).  ")
    head.append(f"ACTIVE objective: **leader** (maximise P(keep the lead)). "
                f"Secondary: ev, catchup.  ")
    head.append("")
    head.append("Leader card (recommended): " + _card_str(leader["card"], keys) + "  ")
    head.append(f"- P(keep lead) = {leader['p_keep_lead']:.3f} | "
                f"user ev_total = {leader['ev_total']:.2f} | "
                f"P(finish first) = {leader['p_first']:.3f}  ")
    head.append(f"- ev-mode card ev_total = {ev_res['ev_total']:.2f}, "
                f"P(keep lead) = {ev_res['p_keep_lead']:.3f}  ")
    head.append(f"- catchup-mode card P(finish first) = {catchup_res['p_first']:.3f}, "
                f"P(keep lead) = {catchup_res['p_keep_lead']:.3f}  ")
    scout_state = "ON" if runs_dir else "OFF (no runs_dir supplied)"
    head.append(f"- scout layer: {scout_state}.  ")
    for s in leader.get("_settled_excluded", []) or []:
        h_t, a_t = MATCHES[s["key"]]["teams"]
        act = s.get("actual")
        head.append(f"- EXCLUDED (settled): {h_t} vs {a_t} "
                    f"finished {act[0]}-{act[1]} — already played, dropped from the slate.  ")
    head.append("")

    body = [_match_section(r, fused_by_key[r["key"]], leader, ev_res, catchup_res)
            for r in slate]

    with open(path, "w") as fh:
        fh.write("\n".join(head) + "\n" + "\n".join(body) + "\n")


# =============================================================================
# leader-card metrics on an arbitrary matrices dict (for the ablation)
# =============================================================================
def _leader_run(keys, matrices, priors, standings, n_sims, seed):
    res = optimize("leader", keys, matrices, priors, standings,
                   user_handle=USER_HANDLE, n_sims=n_sims, seed=seed)
    return res


def _card_metrics_on_matrices(card, keys, matrices, priors, standings,
                              n_sims, seed):
    """Evaluate a FIXED card's user ev_total + p_keep_lead under given matrices.

    Uses the optimizer's exported PT table + a fresh field simulation so the
    metric is comparable across ablation layers without re-optimising.
    """
    from wcbolao.contest.optimizer import _simulate, _standings_points, \
        _p_keep_lead, _p_first
    base_points = _standings_points(standings)
    user_base = base_points.get(USER_HANDLE, 0.0)
    models = learn_field(priors, user_handle=USER_HANDLE)
    out_idx, opp_max, opp_tie = _simulate(
        keys, matrices, models, base_points, USER_HANDLE, n_sims, seed)
    p_keep = _p_keep_lead(card, keys, out_idx, opp_max, user_base)
    p_first = _p_first(card, keys, out_idx, opp_max, opp_tie, user_base)
    ev_total = float(sum(
        float((PT[_enc(*card[k])] *
               (matrices[k].flatten() / (matrices[k].sum() or 1.0))).sum())
        for k in keys))
    return p_keep, p_first, ev_total


# =============================================================================
# ablation.csv
# =============================================================================
def _write_ablation_csv(path, keys, priors, standings, runs_dir, scout_by_key,
                        n_layer, n_sims, seed):
    """Rows = pipeline layers; cols = recommended leader card + summary metrics."""
    rows = []

    # 1) market-only
    M0 = _market_matrices(keys)
    r0 = _leader_run(keys, M0, priors, standings, n_sims, seed)
    rows.append(("market_only", r0["card"], r0, "available"))

    # 2) + environment (calibrated draw-regime / favourite-fade)
    M1 = _environment_matrices(keys)
    r1 = _leader_run(keys, M1, priors, standings, n_sims, seed)
    rows.append(("+environment", r1["card"], r1, "available"))

    # 3) + scout (only if runs_dir provided AND evidence found)
    if runs_dir and any(scout_by_key.get(k) for k in keys):
        M2 = _posterior_matrices(keys, scout_by_key=scout_by_key, n=n_layer, seed=seed)
        r2 = _leader_run(keys, M2, priors, standings, n_sims, seed)
        rows.append(("+scout", r2["card"], r2, "available"))
    else:
        rows.append(("+scout", None, None, "UNAVAILABLE (no runs_dir / no scout evidence)"))

    # 4) full posterior (no scout)
    M3 = _posterior_matrices(keys, scout_by_key=None, n=n_layer, seed=seed)
    r3 = _leader_run(keys, M3, priors, standings, n_sims, seed)
    rows.append(("full_posterior", r3["card"], r3, "available"))

    # 5) full + contest = the recommended (full posterior + scout if avail) leader card
    contest_scout = scout_by_key if (runs_dir and any(scout_by_key.get(k) for k in keys)) else None
    M4 = _posterior_matrices(keys, scout_by_key=contest_scout, n=n_layer, seed=seed)
    r4 = _leader_run(keys, M4, priors, standings, n_sims, seed)
    rows.append(("full+contest", r4["card"], r4, "available"))

    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["layer", "leader_card", "user_ev_total", "p_keep_lead",
                    "p_first", "status"])
        for name, card, res, status in rows:
            if card is None:
                w.writerow([name, "", "", "", "", status])
            else:
                w.writerow([
                    name,
                    _card_str(card, keys),
                    f"{res['ev_total']:.3f}",
                    f"{res['p_keep_lead']:.4f}",
                    f"{res['p_first']:.4f}",
                    status,
                ])
    return rows


# =============================================================================
# sensitivity.csv
# =============================================================================
def _regime_matrices(keys, d_infl, fade, n=DEFAULT_LAYER_N, seed=0):
    """market-only matrix run through the parametric regime clone at (d_infl, fade)."""
    out = {}
    for k in keys:
        M = market_only_matrix(k)
        out[k] = _param_adjust(M.copy(), d_infl, fade)
    return out


def _shift_lead(standings, margin):
    """Return a copy of standings where the user's lead over the runner-up is
    forced to exactly ``margin`` points (raising/lowering the field together)."""
    out = [dict(s) for s in standings]
    user = next((s for s in out if s["player_handle"] == USER_HANDLE), None)
    if user is None:
        return out
    others = [s for s in out if s["player_handle"] != USER_HANDLE]
    if not others:
        return out
    runner = max(others, key=lambda s: s["points"])
    cur_margin = user["points"] - runner["points"]
    delta = margin - cur_margin
    # move the whole field by -delta so the user's relative lead becomes `margin`
    for s in others:
        s["points"] = s["points"] - delta
    return out


def _write_sensitivity_csv(path, keys, priors, standings, n_layer, n_sims, seed):
    rows = []

    # --- draw-regime strength (d_infl) ---
    for d_infl in (1.00, 1.30, _ENV_D_INFL, 1.60):
        M = _regime_matrices(keys, d_infl, _ENV_FADE, n=n_layer, seed=seed)
        r = _leader_run(keys, M, priors, standings, n_sims, seed)
        rows.append(("draw_regime_strength", f"d_infl={d_infl:.2f}",
                     r["card"], r))

    # --- favourite fade ---
    for fade in (0.00, _ENV_FADE, 0.20):
        M = _regime_matrices(keys, _ENV_D_INFL, fade, n=n_layer, seed=seed)
        r = _leader_run(keys, M, priors, standings, n_sims, seed)
        rows.append(("favourite_fade", f"fade={fade:.2f}", r["card"], r))

    # --- opponent chalkiness / pooled shrinkage ---
    base_M = _environment_matrices(keys)
    for shrink in (0.2, 0.6, 0.9):
        from wcbolao.contest.optimizer import _simulate, _standings_points, \
            _p_keep_lead, _greedy, _p_first
        models = learn_field(priors, pooled_shrink=shrink, user_handle=USER_HANDLE)
        base_points = _standings_points(standings)
        user_base = base_points.get(USER_HANDLE, 0.0)
        out_idx, opp_max, opp_tie = _simulate(
            keys, base_M, models, base_points, USER_HANDLE, n_sims, seed)
        ev_card, _ = _ev_card(keys, base_M)
        obj = lambda c: _p_keep_lead(c, keys, out_idx, opp_max, user_base)
        card = _greedy(obj, ev_card, keys)
        pkeep = _p_keep_lead(card, keys, out_idx, opp_max, user_base)
        pfirst = _p_first(card, keys, out_idx, opp_max, opp_tie, user_base)
        ev_total = float(sum(
            float((PT[_enc(*card[k])] *
                   (base_M[k].flatten() / (base_M[k].sum() or 1.0))).sum())
            for k in keys))
        rows.append(("opponent_shrinkage", f"pooled_shrink={shrink:.2f}",
                     card, {"p_keep_lead": pkeep, "p_first": pfirst,
                            "ev_total": ev_total}))

    # --- lead margin ---
    for margin in (0, 4, 8, 16):
        st = _shift_lead(standings, margin)
        r = _leader_run(keys, base_M, priors, st, n_sims, seed)
        rows.append(("lead_margin", f"margin={margin}", r["card"], r))

    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["dimension", "setting", "leader_card", "p_keep_lead",
                    "p_first", "user_ev_total"])
        for dim, setting, card, res in rows:
            w.writerow([
                dim, setting, _card_str(card, keys),
                f"{res['p_keep_lead']:.4f}",
                f"{res['p_first']:.4f}",
                f"{res['ev_total']:.3f}",
            ])
    return rows


# =============================================================================
# top-level
# =============================================================================
def generate_report(slate_path: str = "data/slates/2026-06-16.yaml",
                    runs_dir: str | None = None,
                    outdir: str = "artifacts",
                    fuse_n: int = DEFAULT_FUSE_N,
                    n_sims: int = DEFAULT_N_SIMS,
                    layer_n: int = DEFAULT_LAYER_N,
                    seed: int = 0) -> dict:
    """Generate report.md, ablation.csv, sensitivity.csv under ``outdir``.

    Returns a dict of the written paths.
    """
    os.makedirs(outdir, exist_ok=True)
    slate = load_slate(slate_path)
    if not slate:
        raise ValueError(f"no resolvable upcoming matches in slate {slate_path!r}")
    keys = [r["key"] for r in slate]

    # learned field + REAL current standings (user leads +8)
    standings, priors = current_state()
    user_pts = next((s["points"] for s in standings
                     if s["player_handle"] == USER_HANDLE), 0.0)

    # scout deltas (optional)
    scout_by_key = {}
    for r in slate:
        d = _accepted_deltas_for(r["match_id"], runs_dir) or _scout_deltas_for(r["match_id"], runs_dir)
        if d:
            scout_by_key[r["key"]] = d

    # per-match fused probabilities + CIs (with scout deltas when present)
    fused_by_key = {}
    for r in slate:
        fused_by_key[r["key"]] = fuse(
            r["key"], scout_deltas=scout_by_key.get(r["key"]), n=fuse_n)

    # recommended matrices = full posterior (+ scout if available) for the cards
    rec_matrices = _posterior_matrices(
        keys, scout_by_key=scout_by_key or None, n=layer_n, seed=seed)

    leader = optimize("leader", keys, rec_matrices, priors, standings,
                      user_handle=USER_HANDLE, n_sims=n_sims, seed=seed)
    ev_res = optimize("ev", keys, rec_matrices, priors, standings,
                      user_handle=USER_HANDLE, n_sims=n_sims, seed=seed)
    catchup_res = optimize("catchup", keys, rec_matrices, priors, standings,
                           user_handle=USER_HANDLE, n_sims=n_sims, seed=seed)
    leader["_user_points"] = float(user_pts)
    leader["_settled_excluded"] = settled_excluded(slate_path)
    _runner_pts = max((s["points"] for s in standings
                       if s["player_handle"] != USER_HANDLE), default=0)
    leader["_lead"] = float(user_pts - _runner_pts)

    report_path = os.path.join(outdir, "report.md")
    ablation_path = os.path.join(outdir, "ablation.csv")
    sensitivity_path = os.path.join(outdir, "sensitivity.csv")

    _write_report_md(report_path, slate, fused_by_key, leader, ev_res,
                     catchup_res, runs_dir)
    _write_ablation_csv(ablation_path, keys, priors, standings, runs_dir,
                        scout_by_key, layer_n, n_sims, seed)
    _write_sensitivity_csv(sensitivity_path, keys, priors, standings,
                           layer_n, n_sims, seed)

    return {
        "report": report_path,
        "ablation": ablation_path,
        "sensitivity": sensitivity_path,
    }


def main(argv=None):
    import argparse

    ap = argparse.ArgumentParser(description="RFC section 8 decision report")
    ap.add_argument("--slate", default="data/slates/2026-06-16.yaml")
    ap.add_argument("--runs-dir", default=None,
                    help="scout runs dir (e.g. artifacts/runs); enables +scout layer")
    ap.add_argument("--outdir", default="artifacts")
    ap.add_argument("--fuse-n", type=int, default=DEFAULT_FUSE_N)
    ap.add_argument("--n-sims", type=int, default=DEFAULT_N_SIMS)
    ap.add_argument("--layer-n", type=int, default=DEFAULT_LAYER_N)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    paths = generate_report(
        slate_path=args.slate, runs_dir=args.runs_dir, outdir=args.outdir,
        fuse_n=args.fuse_n, n_sims=args.n_sims, layer_n=args.layer_n,
        seed=args.seed,
    )
    for name, p in paths.items():
        print(f"{name}: {p}")
    return paths


if __name__ == "__main__":
    main()
