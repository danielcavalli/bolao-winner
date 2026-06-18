#!/usr/bin/env python3
"""
RFC section 5 — probability fusion + posterior sampling.

We stop treating ONE calibrated matrix as truth. Instead we propagate the
genuine uncertainty in the pipeline into a posterior over scoreline matrices:

  (a) model-family weight  w ~ Beta(8,8)  blending Dixon-Coles vs bivariate
      Poisson (correlation-structure model risk),
  (b) regime params       d_infl ~ Normal(1.30,0.12) truncated >=1, and
      fade ~ Normal(0.10,0.05) clipped to [0,0.25]  (the measured ~47%-draw
      WC2026 regime is treated as UNCERTAIN and shrunk, not slammed in),
  (c) lambda spread        bootstrap the x12 / ou25 book rows -> consensus
      -> fit_dc  (sampling variation in the de-vig consensus),
  (d) optional scout deltas (home_xg, away_xg, draw_mass, total_goals) applied
      within hard caps.

Each posterior draw is  _adjust(blended_matrix, d_infl, fade)  then scout
deltas, renormalised. `_adjust` is a parametric clone of
`wcbolao.market.environment.adjust` (which hard-codes D_INFL/FADE) so the
regime can vary per sample.

All randomness flows through a single numpy Generator(seed).
"""
from __future__ import annotations

import os

import numpy as np

from wcbolao.data.matches import MATCHES
from wcbolao.market.engine import (
    G,
    consensus_targets,
    fit_dc,
    fit_bp,
    dc_matrix,
    bp_matrix,
    summ,
)

# -------- scout-delta caps (RFC section 5) --------
_CAP_XG = 0.25        # abs cap on home_xg / away_xg / total_goals (in xG units)
_CAP_TOTAL = 0.25
_CAP_DRAW_MASS = 0.06  # abs cap on draw_mass shift


# =============================================================================
# Market-only ensemble matrix (no regime calibration, no posterior)
# =============================================================================
def market_only_matrix(match_key):
    """0.5 * (DC + BP) fitted to the Shin-devig consensus for `match_key`."""
    m = MATCHES[match_key]
    t = consensus_targets(m["x12"], m["ou25"])
    lh, la, rho, _ = fit_dc(t)
    l1, l2, l3, _ = fit_bp(t)
    M = 0.5 * (dc_matrix(lh, la, rho) + bp_matrix(l1, l2, l3))
    return M / M.sum()


# =============================================================================
# Parametric clone of environment.adjust (regime params per-sample)
# =============================================================================
def _adjust(M, d_infl, fade):
    """Inflate the draw diagonal by `d_infl` (capped at 0.6 total draw mass) and
    fade the favourite by `fade`, reallocating freed mass to draw + underdog.

    Mirrors wcbolao.market.environment.adjust but with explicit (d_infl, fade)
    instead of the module-level D_INFL / FADE constants.
    """
    D = np.trace(M)
    pH = np.tril(M, -1).sum()
    pA = np.triu(M, 1).sum()
    fav_home = pH >= pA
    off = pH + pA
    favm = pH if fav_home else pA
    dogm = pA if fav_home else pH
    newD = min(D * d_infl, 0.6)
    rest = 1.0 - newD
    # guard degenerate inputs (no off-diagonal / no draw mass)
    if off <= 1e-12 or D <= 1e-12 or favm <= 1e-12 or dogm <= 1e-12:
        return M / M.sum()
    favn = rest * (favm / off) * (1 - fade)
    dogn = rest - favn
    A = M.copy()
    for x in range(G):
        for y in range(G):
            if x == y:
                A[x, y] *= newD / D
            elif (x > y) == fav_home:
                A[x, y] *= favn / favm
            else:
                A[x, y] *= dogn / dogm
    return A / A.sum()


# =============================================================================
# Scout deltas
# =============================================================================
def _apply_scout_deltas(M, deltas, lh, la):
    """Apply capped scout adjustments to a normalised matrix.

    - home_xg / away_xg / total_goals: nudge the goal-rate of each side and
      re-tilt the totals distribution (lighter touch: reweight by a Poisson
      ratio at the shifted lambdas).
    - draw_mass: additive shift of total draw probability (capped), reallocated
      proportionally across off-diagonal cells.
    """
    if not deltas:
        return M
    dhx = float(np.clip(deltas.get("home_xg", 0.0), -_CAP_XG, _CAP_XG))
    dax = float(np.clip(deltas.get("away_xg", 0.0), -_CAP_XG, _CAP_XG))
    dtot = float(np.clip(deltas.get("total_goals", 0.0), -_CAP_TOTAL, _CAP_TOTAL))
    ddraw = float(np.clip(deltas.get("draw_mass", 0.0), -_CAP_DRAW_MASS, _CAP_DRAW_MASS))

    A = M.copy()

    # --- xG / total-goals tilt via Poisson likelihood-ratio reweighting ---
    # split a total-goals delta evenly across the two sides
    sh = dhx + 0.5 * dtot
    sa = dax + 0.5 * dtot
    if abs(sh) > 1e-12 or abs(sa) > 1e-12:
        lh2 = max(lh + sh, 1e-3)
        la2 = max(la + sa, 1e-3)
        ax = np.arange(G)
        from scipy.stats import poisson  # local import; engine already uses scipy

        wh = poisson.pmf(ax, lh2) / np.clip(poisson.pmf(ax, lh), 1e-15, None)
        wa = poisson.pmf(ax, la2) / np.clip(poisson.pmf(ax, la), 1e-15, None)
        A = A * np.outer(wh, wa)
        A = np.clip(A, 0.0, None)
        s = A.sum()
        if s > 0:
            A = A / s

    # --- draw-mass additive shift, capped, reallocated off-diagonal ---
    if abs(ddraw) > 1e-12:
        cur_d = float(np.trace(A))
        new_d = float(np.clip(cur_d + ddraw, 1e-6, 0.95))
        off_mass = 1.0 - cur_d
        new_off = 1.0 - new_d
        if off_mass > 1e-12:
            diag = np.eye(G, dtype=bool)
            scale_off = new_off / off_mass
            scale_diag = new_d / cur_d if cur_d > 1e-12 else 1.0
            A = np.where(diag, A * scale_diag, A * scale_off)

    s = A.sum()
    return A / s if s > 0 else M


# =============================================================================
# Posterior sampling
# =============================================================================
def posterior_samples(match_key, scout_deltas=None, n=400, seed=0):
    """Return (n, G, G) array of posterior scoreline matrices for `match_key`."""
    m = MATCHES[match_key]
    x12 = list(m["x12"])
    ou = list(m["ou25"])
    rng = np.random.default_rng(seed)

    # warm-start fit on the full consensus (speeds the per-sample bootstrap fit)
    t0 = consensus_targets(x12, ou)
    lh0, la0, rho0, _ = fit_dc(t0)
    l1_0, l2_0, l3_0, _ = fit_bp(t0)
    M_bp0 = bp_matrix(l1_0, l2_0, l3_0)  # BP is fit-stable; reuse the consensus BP

    nx, no = len(x12), len(ou)
    out = np.empty((n, G, G), dtype=float)

    for i in range(n):
        # (a) model-family blend weight
        w = float(rng.beta(8.0, 8.0))

        # (b) regime params (uncertain, shrunk)
        d_infl = float(rng.normal(1.30, 0.12))
        d_infl = max(d_infl, 1.0)
        fade = float(np.clip(rng.normal(0.10, 0.05), 0.0, 0.25))

        # (c) lambda spread via bootstrap over book rows -> consensus -> fit_dc
        rs = [x12[j] for j in rng.integers(0, nx, nx)]
        os_ = [ou[j] for j in rng.integers(0, no, no)]
        tb = consensus_targets(rs, os_)
        lh, la, rho, _ = fit_dc(tb, inits=((lh0, la0, rho0),), maxiter=600)
        M_dc = dc_matrix(lh, la, rho)

        # blended model-family matrix
        Mb = w * M_dc + (1.0 - w) * M_bp0
        Mb = Mb / Mb.sum()

        # regime adjustment
        Ma = _adjust(Mb, d_infl, fade)

        # (d) scout deltas (within caps); use this sample's lambdas for the tilt
        Ma = _apply_scout_deltas(Ma, scout_deltas, lh, la)

        out[i] = Ma

    return out


# =============================================================================
# Fuse -> headline summary + credible intervals
# =============================================================================
def _scoreline_label(x, y):
    return f"{int(x)}:{int(y)}"


def fuse(match_key, scout_deltas=None, n=400):
    """Fuse market-only + posterior samples into a summary dict with CIs."""
    M_market = market_only_matrix(match_key)
    samples = posterior_samples(match_key, scout_deltas=scout_deltas, n=n)
    post_mean = samples.mean(axis=0)
    post_mean = post_mean / post_mean.sum()

    # per-sample headline stats
    P_home = np.array([np.tril(S, -1).sum() for S in samples])
    P_away = np.array([np.triu(S, 1).sum() for S in samples])
    P_draw = np.array([np.trace(S) for S in samples])
    over25 = np.empty(len(samples))
    btts = np.empty(len(samples))
    for i, S in enumerate(samples):
        s = summ(S)
        over25[i] = s["over25"]
        btts[i] = s["btts"]

    def ci(arr):
        lo, hi = np.percentile(arr, [5, 95])
        return (float(lo), float(hi))

    ci_dict = {
        "P_home": ci(P_home),
        "P_draw": ci(P_draw),
        "P_away": ci(P_away),
        "over25": ci(over25),
        "btts": ci(btts),
    }

    # top-5 scorelines by posterior-mean probability -> per-cell CI
    flat = post_mean.flatten()
    top_idx = np.argsort(flat)[::-1][:5]
    for idx in top_idx:
        x, y = divmod(int(idx), G)
        cell = samples[:, x, y]
        ci_dict[_scoreline_label(x, y)] = ci(cell)

    return {
        "market_only": M_market,
        "posterior_mean": post_mean,
        "ci": ci_dict,
        "n": int(n),
    }


# =============================================================================
# Persistence
# =============================================================================
def _id_to_key(match_id):
    """Resolve a slate match_id (e.g. '2026-06-16-FRA-SEN') to a MATCHES key.

    Reads the slate yaml if available; otherwise falls back to matching on the
    3-letter team codes embedded in the id.
    """
    import glob

    for path in sorted(glob.glob("data/slates/*.yaml")):
        try:
            import yaml  # optional dependency
            with open(path) as fh:
                spec = yaml.safe_load(fh)
            for entry in spec.get("matches", []):
                if entry.get("match_id") == match_id and entry.get("key") in MATCHES:
                    return entry["key"]
        except Exception:
            break

    # fallback: match by team-code prefix (first 3 letters, case-insensitive)
    parts = match_id.split("-")
    codes = [p for p in parts if p.isalpha()]
    if len(codes) >= 2:
        ch, ca = codes[-2].lower(), codes[-1].lower()
        for key, m in MATCHES.items():
            h, a = m["teams"]
            if h[:3].lower() == ch and a[:3].lower() == ca:
                return key
    raise KeyError(f"cannot resolve match_id {match_id!r} to a MATCHES key")



def save_fusion(match_id, fused, outdir="artifacts/probabilities"):
    """Write market-only/<id>.csv and posterior/<id>.npz."""
    mkt_dir = os.path.join(outdir, "market-only")
    post_dir = os.path.join(outdir, "posterior")
    os.makedirs(mkt_dir, exist_ok=True)
    os.makedirs(post_dir, exist_ok=True)

    M = np.asarray(fused["market_only"])
    mkt_path = os.path.join(mkt_dir, f"{match_id}.csv")
    np.savetxt(
        mkt_path,
        M,
        delimiter=",",
        fmt="%.8f",
        header=",".join(f"away{j}" for j in range(M.shape[1])),
        comments="",
    )

    post_mean = np.asarray(fused["posterior_mean"])
    post_path = os.path.join(post_dir, f"{match_id}.npz")
    # store the mean plus a few percentile matrices derived from a fresh draw
    samples = posterior_samples(_id_to_key(match_id), n=fused["n"])
    p10 = np.percentile(samples, 10, axis=0)
    p50 = np.percentile(samples, 50, axis=0)
    p90 = np.percentile(samples, 90, axis=0)
    np.savez_compressed(
        post_path,
        posterior_mean=post_mean,
        market_only=M,
        p10=p10,
        p50=p50,
        p90=p90,
        n=np.array(fused["n"]),
    )
    return {"market_only": mkt_path, "posterior": post_path}


if __name__ == "__main__":
    key = "France vs Senegal"
    f = fuse(key, n=200)
    print("market-only draw  :", float(np.trace(f["market_only"])))
    print("posterior   draw  :", float(np.trace(f["posterior_mean"])))
    print("CI P_draw         :", f["ci"]["P_draw"])
    save_fusion("2026-06-16-FRA-SEN", f)
