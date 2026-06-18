#!/usr/bin/env python3
"""Contest optimizer (RFC section 6) over a LEARNED field (RFC section 7).

This module REPLACES the hand-tuned 'chalky friend' behavioural model
(``contest/leader.py``) with opponents whose pick behaviour is SAMPLED FROM
THEIR OWN LEARNED PRIORS (from ``contest/opponents.build_outputs``).

Pipeline:
  1. ``learn_field`` turns each opponent's prior into a parametric pick model,
     hard-shrunk toward the pooled (cross-player) prior because we only have
     ~16 settled matches per player.
  2. ``sample_opponent_card`` samples a full slate card for one opponent: per
     match a mixture of (a) their habitual top scorelines, reweighted to be
     plausible under the match posterior matrix, and (b) the match posterior
     itself, nudged toward their draw / total-goal tendencies. Implausible
     scorelines are never sampled (we gate on the posterior matrix mass).
  3. ``optimize`` runs the section-6 objectives:
       - 'ev'      : per-match argmax expected_points (no field needed)
       - 'catchup' : maximise P(user finishes strictly first)
       - 'leader'  : maximise P(user keeps the lead = stays top or ties top)
     both via Monte-Carlo coordinate-ascent greedy search over the user card,
     starting from the EV card, using the user's REAL current points from the
     ``standings`` argument.

All scoring goes through ``wcbolao.scoring.points`` (single source of truth).
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

from wcbolao.scoring import points as score_points
from wcbolao.contest.opponents import load_rows, build_outputs

G = 11  # scoreline grid 0..10 (matches engine.G)
GG = G * G
# Your pool handle. Set BOLAO_USER_HANDLE in your env (or a gitignored .env) to your
# real handle; the published default is a neutral placeholder so no PII is committed.
USER_HANDLE = os.environ.get("BOLAO_USER_HANDLE", "@you")
DEFAULT_PRED_PATH = "data/predictions/match_predictions_all_players.csv"


# ---------------------------------------------------------------------------
# small index helpers: a scoreline (h, a) <-> flat grid index
# ---------------------------------------------------------------------------
def _enc(h: int, a: int) -> int:
    return h * G + a


def _dec(i: int) -> tuple[int, int]:
    return divmod(int(i), G)


def _parse_scoreline(s: str) -> tuple[int, int] | None:
    """top_scorelines_json stores 'h:a' (colon). Be tolerant of '-' too."""
    sep = ":" if ":" in s else ("-" if "-" in s else None)
    if sep is None:
        return None
    try:
        h, a = s.split(sep)
        h, a = int(h), int(a)
    except (ValueError, TypeError):
        return None
    if 0 <= h < G and 0 <= a < G:
        return (h, a)
    return None


def _result(h: int, a: int) -> str:
    return "H" if h > a else ("A" if a > h else "D")


# ---------------------------------------------------------------------------
# precomputed points lookup table PT[pick_idx, outcome_idx]
# ---------------------------------------------------------------------------
def _points_table() -> np.ndarray:
    PT = np.zeros((GG, GG), dtype=np.int16)
    for pi in range(GG):
        pred = _dec(pi)
        for oi in range(GG):
            PT[pi, oi] = score_points(pred, _dec(oi))
    return PT


PT = _points_table()


# ---------------------------------------------------------------------------
# section 7: learn the field from priors (hard shrink to pooled)
# ---------------------------------------------------------------------------
def _pooled_prior(priors: list[dict], user_handle: str) -> dict:
    """Cross-player average prior (the shrink target), excluding the user."""
    opp = [p for p in priors if p["player_handle"] != user_handle]
    if not opp:
        opp = list(priors)
    n = len(opp)

    def avg(key, default):
        vals = []
        for p in opp:
            v = p.get(key, default)
            if v == "" or v is None:
                continue
            vals.append(float(v))
        return sum(vals) / len(vals) if vals else default

    # pooled top-scoreline distribution over the grid
    pooled_grid = np.zeros(GG)
    for p in opp:
        for sc, cnt in _top_scorelines(p):
            pooled_grid[_enc(*sc)] += cnt
    if pooled_grid.sum() > 0:
        pooled_grid /= pooled_grid.sum()
    else:
        pooled_grid[_enc(1, 1)] = 1.0

    return {
        "draw_pick_rate": avg("draw_pick_rate", 1 / 3),
        "home_pick_rate": avg("home_pick_rate", 1 / 3),
        "away_pick_rate": avg("away_pick_rate", 1 / 3),
        "avg_pred_total_goals": avg("avg_pred_total_goals", 2.6),
        "btts_pick_rate": avg("btts_pick_rate", 0.4),
        "grid": pooled_grid,
        "n_players": n,
    }


def _top_scorelines(prior: dict) -> list[tuple[tuple[int, int], int]]:
    raw = prior.get("top_scorelines_json", "[]")
    try:
        items = json.loads(raw) if isinstance(raw, str) else (raw or [])
    except (ValueError, TypeError):
        items = []
    out = []
    for entry in items:
        try:
            s, cnt = entry[0], int(entry[1])
        except (ValueError, TypeError, IndexError):
            continue
        sc = _parse_scoreline(s)
        if sc is not None and cnt > 0:
            out.append((sc, cnt))
    return out


def learn_field(priors: list[dict], pooled_shrink: float = 0.6,
                user_handle: str = USER_HANDLE) -> dict:
    """Build per-opponent pick models, shrunk toward the pooled prior.

    ``pooled_shrink`` is the weight placed on the pooled (cross-player) prior;
    with only ~16 matches per player we shrink hard (default 0.6 = majority
    pooled). The user handle is excluded from the returned models.

    Returns ``{handle: model}`` where model has keys:
      draw_rate, home_rate, away_rate, avg_total, grid (np.ndarray GG, sums 1).
    """
    s = float(np.clip(pooled_shrink, 0.0, 1.0))
    pooled = _pooled_prior(priors, user_handle)
    pg = pooled["grid"]

    models: dict[str, dict] = {}
    for p in priors:
        handle = p["player_handle"]
        if handle == user_handle:
            continue

        def own(key, fallback):
            v = p.get(key, fallback)
            return float(v) if v not in ("", None) else float(pooled[key])

        draw = (1 - s) * own("draw_pick_rate", pooled["draw_pick_rate"]) + s * pooled["draw_pick_rate"]
        home = (1 - s) * own("home_pick_rate", pooled["home_pick_rate"]) + s * pooled["home_pick_rate"]
        away = (1 - s) * own("away_pick_rate", pooled["away_pick_rate"]) + s * pooled["away_pick_rate"]
        tot = (1 - s) * own("avg_pred_total_goals", pooled["avg_pred_total_goals"]) \
            + s * pooled["avg_pred_total_goals"]

        # own habitual scoreline grid
        og = np.zeros(GG)
        for sc, cnt in _top_scorelines(p):
            og[_enc(*sc)] += cnt
        if og.sum() > 0:
            og /= og.sum()
        else:
            og = pg.copy()
        grid = (1 - s) * og + s * pg
        grid = grid / grid.sum() if grid.sum() > 0 else pg.copy()

        rs = draw + home + away
        if rs <= 0:
            draw = home = away = 1 / 3
        else:
            draw, home, away = draw / rs, home / rs, away / rs

        models[handle] = {
            "handle": handle,
            "draw_rate": float(draw),
            "home_rate": float(home),
            "away_rate": float(away),
            "avg_total": float(tot),
            "grid": grid,
        }
    return models


# ---------------------------------------------------------------------------
# section 7: sample one opponent's card for the slate
# ---------------------------------------------------------------------------
def _result_mass(M: np.ndarray) -> tuple[float, float, float]:
    h = np.tril(M, -1).sum()
    d = np.trace(M)
    a = np.triu(M, 1).sum()
    return float(h), float(d), float(a)


def _opponent_match_weights(model: dict, M: np.ndarray, plaus_floor: float = 1e-4) -> np.ndarray:
    """Per-match pick weights for one opponent over the GxG grid.

    Mixture of: their habitual scoreline grid reweighted by match plausibility,
    and the match posterior matrix, then nudged toward their draw/result and
    total-goal tendencies. Scorelines with negligible posterior mass are gated
    out so we never sample a wildly implausible result.
    """
    flat = M.flatten()
    flat = flat / flat.sum() if flat.sum() > 0 else np.ones(GG) / GG

    # plausibility gate: keep grid cells the model considers at all possible.
    plausible = flat >= plaus_floor

    # (a) habitual grid reweighted to be plausible for THIS match
    habit = model["grid"] * flat
    if habit.sum() > 0:
        habit = habit / habit.sum()
    else:
        habit = flat.copy()

    # (b) match posterior itself
    post = flat.copy()

    w = 0.5 * habit + 0.5 * post

    # nudge toward the opponent's result tendencies (H/D/A) -----------------
    pm = _result_mass(M)
    hd = np.array(pm)  # current home/draw/away mass under posterior
    hd = np.where(hd <= 0, 1e-9, hd)
    want = np.array([model["home_rate"], model["draw_rate"], model["away_rate"]])
    want = want / want.sum()
    res_scale = want / hd  # multiplicative correction per result class
    grid = w.reshape(G, G)
    for x in range(G):
        for y in range(G):
            r = 0 if x > y else (2 if y > x else 1)
            grid[x, y] *= res_scale[r]
    w = grid.flatten()

    # nudge toward their average total goals (gentle, multiplicative) -------
    cur_tot = float((flat * np.array([sum(_dec(i)) for i in range(GG)])).sum())
    target_tot = model["avg_total"]
    if cur_tot > 0:
        # tilt = exp(beta * (totalgoals - cur)); beta small, sign toward target
        beta = 0.15 * np.sign(target_tot - cur_tot)
        tot_idx = np.array([sum(_dec(i)) for i in range(GG)], dtype=float)
        w = w * np.exp(beta * (tot_idx - cur_tot))

    # gate implausible cells, renormalise ----------------------------------
    w = np.where(plausible, w, 0.0)
    if w.sum() <= 0:
        w = flat.copy()
    return w / w.sum()


def sample_opponent_card(model: dict, match_keys: list[str], matrices: dict,
                         rng: np.random.Generator) -> dict:
    """Sample one full card {match_key: (h, a)} for a single opponent."""
    card: dict[str, tuple[int, int]] = {}
    for k in match_keys:
        M = matrices[k]
        w = _opponent_match_weights(model, M)
        idx = int(rng.choice(GG, p=w))
        card[k] = _dec(idx)
    return card


# ---------------------------------------------------------------------------
# section 6: the contest optimizer
# ---------------------------------------------------------------------------
def _ev_card(match_keys: list[str], matrices: dict, maxg: int = 7) -> dict:
    """Per-match argmax expected_points over preds 0..maxg each side."""
    card = {}
    per_match = {}
    for k in match_keys:
        M = matrices[k]
        flat = M.flatten()
        flat = flat / flat.sum() if flat.sum() > 0 else np.ones(GG) / GG
        best, bev = (0, 0), -1.0
        for x in range(maxg + 1):
            for y in range(maxg + 1):
                ev = float((PT[_enc(x, y)] * flat).sum())
                if ev > bev:
                    bev, best = ev, (x, y)
        card[k] = best
        per_match[k] = bev
    return card, per_match


def _standings_points(standings: list[dict]) -> dict:
    return {s["player_handle"]: float(s["points"]) for s in standings}


def _simulate(match_keys, matrices, models, base_points, user_handle,
              n_sims, seed):
    """Monte-Carlo: sample true outcomes + each opponent's card.

    Returns arrays sized (n_sims,):
      out_idx[k]        : true outcome grid index per match, per sim
      opp_max[s]        : best opponent FINAL total this sim (base + slate)
      opp_tie[s]        : how many opponents are tied at that max
    Opponent slate points are precomputed per sim so the greedy user search
    only re-scores the (small) user card.
    """
    rng = np.random.default_rng(seed)
    nk = len(match_keys)

    # true outcomes per match
    out_idx = {}
    for k in match_keys:
        M = matrices[k]
        flat = M.flatten()
        flat = flat / flat.sum() if flat.sum() > 0 else np.ones(GG) / GG
        out_idx[k] = rng.choice(GG, size=n_sims, p=flat)

    handles = list(models.keys())
    n_opp = len(handles)
    # opponent slate totals (base + their sampled-card slate points)
    opp_final = np.zeros((n_opp, n_sims), dtype=float)
    for oi, h in enumerate(handles):
        opp_final[oi, :] = base_points.get(h, 0.0)
        model = models[h]
        # per-match: sample this opponent's pick for all sims, score vs outcome
        for k in match_keys:
            w = _opponent_match_weights(model, matrices[k])
            picks = rng.choice(GG, size=n_sims, p=w)
            opp_final[oi, :] += PT[picks, out_idx[k]]

    opp_max = opp_final.max(axis=0)
    opp_tie = (opp_final == opp_max).sum(axis=0)
    return out_idx, opp_max, opp_tie


def _user_slate_points(card, match_keys, out_idx):
    t = np.zeros(len(out_idx[match_keys[0]]), dtype=float)
    for k in match_keys:
        t += PT[_enc(*card[k]), out_idx[k]]
    return t


def _p_first(card, match_keys, out_idx, opp_max, opp_tie, user_base):
    """P(user finishes strictly first), ties split equity."""
    total = user_base + _user_slate_points(card, match_keys, out_idx)
    win = (total > opp_max).astype(float)
    tie = total == opp_max
    win[tie] = 1.0 / (opp_tie[tie] + 1.0)
    return float(win.mean())


def _p_keep_lead(card, match_keys, out_idx, opp_max, user_base):
    """P(user stays top OR ties top) — keeps the lead."""
    total = user_base + _user_slate_points(card, match_keys, out_idx)
    return float(np.mean(total >= opp_max))


def _greedy(objective, start_card, match_keys, maxg=7):
    """Coordinate-ascent over matches; each match tries preds 0..maxg^2."""
    card = dict(start_card)
    improved = True
    while improved:
        improved = False
        for k in match_keys:
            base = objective(card)
            best_pick, best_val = card[k], base
            for x in range(maxg + 1):
                for y in range(maxg + 1):
                    card[k] = (x, y)
                    v = objective(card)
                    if v > best_val + 1e-12:
                        best_val, best_pick = v, (x, y)
            card[k] = best_pick
            if best_val > base + 1e-12:
                improved = True
    return card


def optimize(mode: str, match_keys: list[str], matrices: dict,
             priors: list[dict], standings: list[dict],
             user_handle: str = USER_HANDLE, n_sims: int = 4000,
             seed: int = 0) -> dict:
    """Run a section-6 contest objective and return the recommended card.

    mode:
      'ev'      -> per-match expected-points argmax card (no field sim).
      'catchup' -> greedily maximise P(user finishes first).
      'leader'  -> greedily maximise P(user keeps the lead: stays/ties top),
                   using the user's REAL current points from ``standings``.
    """
    match_keys = list(match_keys)
    ev_card, ev_per_match = _ev_card(match_keys, matrices)
    ev_total = float(sum(ev_per_match[k] for k in match_keys))

    base_points = _standings_points(standings)
    user_base = base_points.get(user_handle, 0.0)

    if mode == "ev":
        card = ev_card
    elif mode in ("catchup", "leader"):
        models = learn_field(priors, user_handle=user_handle)
        out_idx, opp_max, opp_tie = _simulate(
            match_keys, matrices, models, base_points, user_handle, n_sims, seed)
        if mode == "catchup":
            obj = lambda c: _p_first(c, match_keys, out_idx, opp_max, opp_tie, user_base)
        else:
            obj = lambda c: _p_keep_lead(c, match_keys, out_idx, opp_max, user_base)
        card = _greedy(obj, ev_card, match_keys)
    else:
        raise ValueError(f"unknown mode: {mode!r}")

    # final metrics for the chosen card --------------------------------------
    if mode == "ev":
        models = learn_field(priors, user_handle=user_handle)
        out_idx, opp_max, opp_tie = _simulate(
            match_keys, matrices, models, base_points, user_handle, n_sims, seed)

    p_first = _p_first(card, match_keys, out_idx, opp_max, opp_tie, user_base)
    p_keep_lead = _p_keep_lead(card, match_keys, out_idx, opp_max, user_base)
    card_ev_total = float(sum(
        float((PT[_enc(*card[k])] * (matrices[k].flatten() /
              (matrices[k].sum() or 1.0))).sum()) for k in match_keys))

    per_match = [{
        "match": k,
        "pick": card[k],
        "ev": float((PT[_enc(*card[k])] *
                     (matrices[k].flatten() / (matrices[k].sum() or 1.0))).sum()),
    } for k in match_keys]

    return {
        "mode": mode,
        "card": card,
        "p_first": p_first,
        "p_keep_lead": p_keep_lead,
        "ev_total": card_ev_total,
        "per_match": per_match,
    }


# ---------------------------------------------------------------------------
# convenience: current state from the real predictions CSV
# ---------------------------------------------------------------------------
def current_state(predictions_path: str | None = None,
                  user_handle: str = USER_HANDLE):
    """Return (standings, priors) from the predictions CSV at ``predictions_path``.

    Standings are summed from the recorded points; priors are the per-opponent
    tendency features used to sample the field. ``user_handle`` marks which row is
    "you" so the field excludes it.
    """
    path = Path(predictions_path or DEFAULT_PRED_PATH)
    rows = load_rows(path)
    standings, priors, _mismatches = build_outputs(rows, user_handle)
    return standings, priors
