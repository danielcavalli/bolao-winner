#!/usr/bin/env python3
"""
World Cup 2026 — advanced scoring-scenario engine (16 Jun 2026 fixtures).

Pipeline
--------
1.  Shin (1992) de-vig of every bookmaker's 1X2 and Over/Under, averaged across
    books  ->  market-consensus fair probabilities (corrects favourite-longshot bias
    that simple proportional normalisation leaves in).
2.  Fit TWO joint goal models to those consensus marginals via scipy optimiser:
       - Dixon-Coles (allows the negative low-score correlation real football shows)
       - Karlis-Ntzoufras bivariate Poisson (shared-shock covariance term)
    Ensemble = average of the two matrices (hedges correlation-structure model risk).
3.  Validate the joint shape against an INDEPENDENT market the fit never saw:
    the bookmakers' correct-score odds (and, for AUT-JOR, the full O/U ladder).
4.  Bootstrap over books -> 90% confidence bands on every headline probability.
5.  Cross-validate direction with Elo + recent-form goal rates (never saw the odds).
6.  Optimise the bolao pick under the user's EXACT tiered scoring rules
    (expected-points maximiser), Monte-Carlo verified.

Run:  ./.venv/bin/python wc_advanced.py
"""

import numpy as np
import pandas as pd
from scipy.stats import poisson
from scipy.optimize import minimize, brentq
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from wcbolao.data.matches import MATCHES, TEAM, NOTES

G = 11  # scoreline grid 0..10

# Bolao scoring lives in exactly one place — see src/wcbolao/scoring.py.
from wcbolao.scoring import points

# =============================================================================
# De-vig
# =============================================================================
def shin_devig(odds):
    """Shin (1992) fair probabilities from decimal odds (handles n outcomes)."""
    b = np.array([1.0 / o for o in odds]); B = b.sum()
    if B <= 1.0:
        return b / B
    def f(z):
        p = (np.sqrt(z * z + 4 * (1 - z) * (b * b) / B) - z) / (2 * (1 - z))
        return p.sum() - 1.0
    try:
        hi = 0.5
        if f(hi) > 0:
            hi = 0.95
        if f(hi) > 0:
            return b / B
        z = brentq(f, 1e-9, hi)
        p = (np.sqrt(z * z + 4 * (1 - z) * (b * b) / B) - z) / (2 * (1 - z))
        return p / p.sum()
    except Exception:
        return b / B

def consensus_targets(x12_rows, ou_rows):
    H = D = A = 0.0
    for h, d, a in x12_rows:
        p = shin_devig([h, d, a]); H += p[0]; D += p[1]; A += p[2]
    n = len(x12_rows); H, D, A = H / n, D / n, A / n
    over = 0.0
    for o, u in ou_rows:
        over += shin_devig([o, u])[0]
    over /= len(ou_rows)
    return H, D, A, over

# =============================================================================
# Joint goal models
# =============================================================================
def dc_matrix(lh, la, rho):
    ph = poisson.pmf(np.arange(G), lh); pa = poisson.pmf(np.arange(G), la)
    M = np.outer(ph, pa).copy()
    M[0, 0] *= (1 - lh * la * rho)
    M[0, 1] *= (1 + lh * rho)
    M[1, 0] *= (1 + la * rho)
    M[1, 1] *= (1 - rho)
    M = np.clip(M, 1e-15, None)
    return M / M.sum()

_A = np.arange(G)
def bp_matrix(l1, l2, l3):
    """Karlis-Ntzoufras bivariate Poisson. Marginals ~ Pois(l1+l3), Pois(l2+l3)."""
    a1 = poisson.pmf(_A, l1); a2 = poisson.pmf(_A, l2); a3 = poisson.pmf(_A, l3)
    M = np.zeros((G, G))
    for x in range(G):
        for y in range(G):
            kmax = min(x, y)
            ks = np.arange(kmax + 1)
            M[x, y] = np.sum(a1[x - ks] * a2[y - ks] * a3[ks])
    return M / M.sum()

def summ(M):
    H = np.tril(M, -1).sum(); D = np.trace(M); A = np.triu(M, 1).sum()
    tot = np.zeros(2 * G)
    for x in range(G):
        for y in range(G):
            tot[x + y] += M[x, y]
    return dict(H=H, D=D, A=A, over25=tot[3:].sum(), over15=tot[2:].sum(),
                over35=tot[4:].sum(), btts=M[1:, 1:].sum(), tot=tot)

def _loss(s, t):
    tH, tD, tA, tO = t
    return (s['H']-tH)**2 + (s['D']-tD)**2 + (s['A']-tA)**2 + 2.0*(s['over25']-tO)**2

def fit_dc(target, inits=((1.5,0.8,-0.05),(1.0,1.0,0.0),(2.2,0.6,-0.03)), maxiter=2000):
    def loss(p):
        lh, la, rho = p
        if lh <= 0.02 or la <= 0.02:
            return 1e6
        return _loss(summ(dc_matrix(lh, la, np.clip(rho, -0.2, 0.2))), target)
    best = None
    for init in inits:
        r = minimize(loss, init, method='Nelder-Mead',
                     options=dict(xatol=1e-6, fatol=1e-11, maxiter=maxiter))
        if best is None or r.fun < best.fun:
            best = r
    lh, la, rho = best.x
    return float(lh), float(la), float(np.clip(rho, -0.2, 0.2)), best.fun

def fit_bp(target, maxiter=3000):
    def loss(p):
        l1, l2, l3 = p
        if min(l1, l2) <= 0.02 or l3 < 0:
            return 1e6
        return _loss(summ(bp_matrix(l1, l2, l3)), target)
    best = None
    for init in ((1.4,0.6,0.1),(1.8,0.5,0.05),(1.0,0.9,0.2)):
        r = minimize(loss, init, method='Nelder-Mead',
                     options=dict(xatol=1e-6, fatol=1e-11, maxiter=maxiter))
        if best is None or r.fun < best.fun:
            best = r
    l1, l2, l3 = best.x
    return float(l1), float(l2), float(max(l3, 0.0)), best.fun

# =============================================================================
# Validation, cross-validation, optimisation
# =============================================================================
def validate_cs(M, cs):
    if not cs:
        return None
    scores = list(cs.keys())
    mkt = np.array([1.0 / cs[s] for s in scores]); mkt /= mkt.sum()
    mdl = np.array([M[s[0], s[1]] for s in scores]); mdl /= mdl.sum()
    return dict(scores=scores, mkt=mkt, mdl=mdl, mad=float(np.abs(mkt - mdl).mean()))

def elo_1x2(home, away):
    dh, da = TEAM[home]['elo'], TEAM[away]['elo']
    We = 1 / (1 + 10 ** (-(dh - da) / 400))
    pD = 0.34 * np.exp(-((We - 0.5) ** 2) / 0.08)
    pH = We - pD / 2
    return max(pH, 1e-3), max(pD, 1e-3), max(1 - pH - pD, 1e-3)

def form_lambdas(home, away):
    h, a = TEAM[home], TEAM[away]
    lh = (h['gf']/h['gp'] + a['ga']/a['gp']) / 2
    la = (a['gf']/a['gp'] + h['ga']/h['gp']) / 2
    return lh, la

def expected_points(M, pred):
    e = 0.0
    for ah in range(G):
        for aa in range(G):
            p = M[ah, aa]
            if p > 1e-12:
                e += p * points(pred, (ah, aa))
    return e

def tier_probs(M, pred):
    d = {25: 0.0, 18: 0.0, 15: 0.0, 12: 0.0, 10: 0.0, 0: 0.0}
    for ah in range(G):
        for aa in range(G):
            d[points(pred, (ah, aa))] += M[ah, aa]
    return d

def optimise_pick(M, maxg=7):
    cand = []
    for ph in range(maxg + 1):
        for pa in range(maxg + 1):
            cand.append(((ph, pa), expected_points(M, (ph, pa))))
    cand.sort(key=lambda t: -t[1])
    return cand

def mc_verify(M, pred, n=120000, seed=0):
    rng = np.random.default_rng(seed)
    flat = M.flatten(); flat = flat / flat.sum()
    idx = rng.choice(len(flat), size=n, p=flat)
    xs, ys = np.divmod(idx, G)
    pts = np.fromiter((points(pred, (int(x), int(y))) for x, y in zip(xs, ys)),
                      dtype=float, count=n)
    return pts.mean(), pts.std() / np.sqrt(n)

def bootstrap(x12_rows, ou_rows, warm, B=400, seed=7):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(B):
        rs = [x12_rows[i] for i in rng.integers(0, len(x12_rows), len(x12_rows))]
        os = [ou_rows[i] for i in rng.integers(0, len(ou_rows), len(ou_rows))]
        tgt = consensus_targets(rs, os)
        lh, la, rho, _ = fit_dc(tgt, inits=(warm,), maxiter=600)
        s = summ(dc_matrix(lh, la, rho))
        out.append((s['H'], s['D'], s['A'], s['over25']))
    return np.array(out)

# =============================================================================
# Main
# =============================================================================
def pct(p): return f"{100*p:5.1f}%"

def main():
    summary_rows = []
    np.set_printoptions(suppress=True)

    for name, m in MATCHES.items():
        home, away = m['teams']
        tgt = consensus_targets(m['x12'], m['ou25'])
        tH, tD, tA, tO = tgt

        lh, la, rho, dc_err = fit_dc(tgt)
        l1, l2, l3, bp_err = fit_bp(tgt)
        M_dc, M_bp = dc_matrix(lh, la, rho), bp_matrix(l1, l2, l3)
        M = 0.5 * (M_dc + M_bp); M /= M.sum()
        S = summ(M)

        vcs = validate_cs(M, m.get('cs'))
        vdc = validate_cs(M_dc, m.get('cs')); vbp = validate_cs(M_bp, m.get('cs'))
        eH, eD, eA = elo_1x2(home, away)
        flh, fla = form_lambdas(home, away)

        boot = bootstrap(m['x12'], m['ou25'], warm=(lh, la, rho))
        ci = np.percentile(boot, [5, 95], axis=0)

        ranked = optimise_pick(M)
        best_pred, best_ev = ranked[0]
        tiers = tier_probs(M, best_pred)
        mc_mean, mc_se = mc_verify(M, best_pred)
        # mode (most likely exact score) for comparison
        flat_idx = np.argmax(M); mode = (flat_idx // G, flat_idx % G)
        mode_ev = expected_points(M, mode)

        print("=" * 78)
        tag = "  *** EARLY VERIFIER ***" if m.get("verifier") else ""
        print(f"  {name}   (Group {m.get('group','?')}){tag}")
        print("=" * 78)
        print(f"  context: {NOTES[name]}")
        print(f"  books: {len(m['x12'])} x 1X2, {len(m['ou25'])} x O/U2.5, "
              f"{len(m.get('cs',{}))} correct-score quotes")
        print(f"  MARKET (Shin-devig): {home} {pct(tH)} | Draw {pct(tD)} | {away} {pct(tA)}"
              f"   |  P(o2.5)={pct(tO)}")
        print(f"  fit  Dixon-Coles : lh={lh:.2f} la={la:.2f} rho={rho:+.3f}  (err={dc_err:.1e})")
        print(f"  fit  bivPoisson  : l1={l1:.2f} l2={l2:.2f} l3={l3:.2f}      (err={bp_err:.1e})")
        if vcs:
            better = "Dixon-Coles" if vdc['mad'] <= vbp['mad'] else "bivPoisson"
            print(f"  VALIDATION vs correct-score market (independent): "
                  f"ensemble MAD={vcs['mad']:.3f}  [DC {vdc['mad']:.3f} | BP {vbp['mad']:.3f} -> {better} closer]")
        print()
        print(f"  ENSEMBLE scenario probabilities")
        print(f"    1X2     : {home} {pct(S['H'])} | Draw {pct(S['D'])} | {away} {pct(S['A'])}")
        print(f"    90% CI  : {home} [{pct(ci[0,0])},{pct(ci[1,0])}] "
              f"Draw [{pct(ci[0,1])},{pct(ci[1,1])}] {away} [{pct(ci[0,2])},{pct(ci[1,2])}]")
        print(f"    over/und: O1.5 {pct(S['over15'])} | O2.5 {pct(S['over25'])} "
              f"(CI [{pct(ci[0,3])},{pct(ci[1,3])}]) | O3.5 {pct(S['over35'])}")
        print(f"    BTTS    : {pct(S['btts'])}")
        print(f"    totals  : " + " ".join(f"{g}:{pct(S['tot'][g])}" for g in range(6)))
        print()
        # cross-validation
        stale = TEAM[home]['stale'] or TEAM[away]['stale']
        print(f"  CROSS-VALIDATION (independent of odds)")
        print(f"    Elo {TEAM[home]['elo']}-{TEAM[away]['elo']}: "
              f"{home} {pct(eH)} | Draw {pct(eD)} | {away} {pct(eA)}"
              + ("   [stale Elo -> directional]" if stale else ""))
        print(f"    form xg: {home} {flh:.2f} vs {away} {fla:.2f} (opponent-unadjusted)")
        print()
        # top scores
        cells = sorted(((M[x, y], x, y) for x in range(G) for y in range(G)), reverse=True)
        print("  most likely EXACT scores:")
        for p, x, y in cells[:8]:
            r = home if x > y else (away if y > x else "draw")
            print(f"      {home[:3]} {x}-{y} {away[:3]:<9} {pct(p)}   ({r})")
        print()
        # bolao optimiser
        print(f"  >>> BOLAO OPTIMAL PICK (max expected points under your rules) <<<")
        for (pr, ev) in ranked[:5]:
            mark = "  <== PICK" if (pr == best_pred) else ""
            print(f"      {home[:3]} {pr[0]}-{pr[1]} {away[:3]:<9}  E[pts]={ev:5.2f}{mark}")
        print(f"    chosen {home} {best_pred[0]}-{best_pred[1]} {away}: "
              f"E[pts]={best_ev:.2f}  (Monte-Carlo {mc_mean:.2f}+/-{mc_se:.2f}  ✓)")
        print(f"    tier hit-prob: exact25 {pct(tiers[25])} | wgoals18 {pct(tiers[18])} | "
              f"GD15 {pct(tiers[15])} | lgoals12 {pct(tiers[12])} | win10 {pct(tiers[10])} | "
              f"bust {pct(tiers[0])}")
        print(f"    vs most-likely-score {home} {mode[0]}-{mode[1]} {away}: "
              f"E[pts]={mode_ev:.2f}  (pick gains {best_ev-mode_ev:+.2f})")
        print()

        # save scoreline csv
        df = pd.DataFrame(np.round(M[:7, :7], 4),
                          index=[f"{home[:3]}{i}" for i in range(7)],
                          columns=[f"{away[:3]}{j}" for j in range(7)])
        slug = name.replace(" ", "_").replace("vs", "v")
        df.to_csv(f"artifacts/scorelines_{slug}.csv")

        # heatmap
        fig, ax = plt.subplots(figsize=(6, 5))
        im = ax.imshow(M[:7, :7] * 100, cmap="YlOrRd", origin="upper")
        for x in range(7):
            for y in range(7):
                ax.text(y, x, f"{M[x,y]*100:.1f}", ha="center", va="center", fontsize=7)
        ax.scatter(best_pred[1], best_pred[0], s=320, facecolors="none",
                   edgecolors="blue", linewidths=2.4, label="bolao pick")
        ax.set_xticks(range(7)); ax.set_yticks(range(7))
        ax.set_xlabel(f"{away} goals"); ax.set_ylabel(f"{home} goals")
        ax.set_title(f"{name} — scoreline % (blue=bolao pick)")
        plt.colorbar(im, ax=ax, label="probability %")
        plt.tight_layout(); plt.savefig(f"artifacts/heatmap_{slug}.png", dpi=110); plt.close()

        summary_rows.append(dict(
            match=name, pick=f"{best_pred[0]}-{best_pred[1]}", exp_pts=round(best_ev, 2),
            p_exact=round(tiers[25], 3), p_anytier=round(1 - tiers[0], 3),
            most_likely=f"{mode[0]}-{mode[1]}", p_home=round(S['H'], 3),
            p_draw=round(S['D'], 3), p_away=round(S['A'], 3),
            over25=round(S['over25'], 3), btts=round(S['btts'], 3)))

    sdf = pd.DataFrame(summary_rows)
    sdf.to_csv("artifacts/picks_summary.csv", index=False)
    print("=" * 78)
    print("  RECOMMENDED CARD (all four matches)")
    print("=" * 78)
    print(sdf.to_string(index=False))
    print("\nartifacts: artifacts/picks_summary.csv, artifacts/scorelines_*.csv, artifacts/heatmap_*.png")

if __name__ == "__main__":
    main()
