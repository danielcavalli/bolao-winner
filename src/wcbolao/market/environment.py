#!/usr/bin/env python3
"""
FINAL synthesis: environment-calibrated matrices + pool-leverage optimisation.

Adds the missing piece the GPT post-mortem exposed — TOURNAMENT-ENVIRONMENT
calibration — on top of the market model and the win-probability optimiser.

Measured WC2026 environment (15 games, 11-15 Jun 2026, real results):
   draws 7/15 = 46.7% | favourite won 6/15 = 40% | underdog 2/15 = 13% | 2.80 g/g
Baseline (market-implied) draw rate over our 5 games ~ 19.5%.

We do NOT slam the model to 47% (n=15 is small AND sharp books have seen these
games too). We apply a SHRUNK adjustment: draw mass x1.45 (-> ~28% avg draw, i.e.
~1/3 of the way from market to observed) plus a 12% relative favourite haircut,
mass reallocated to the draw and the underdog. Then we re-optimise for P(win pool).

Run:  ./.venv/bin/python wc_final.py
"""
import numpy as np
from wcbolao.contest.field import (build_matrices, field_weights, simulate_field, p_win,
                           chalk_card, ev_card, leverage_card, fmt_card, dec, enc, G)

D_INFL = 1.45   # draw-mass multiplier (shrunk from observed 47% toward market)
FADE   = 0.12   # relative favourite haircut, reallocated to draw + underdog

def adjust(M):
    D = np.trace(M)
    pH = np.tril(M, -1).sum(); pA = np.triu(M, 1).sum()
    fav_home = pH >= pA
    off = pH + pA
    favm = pH if fav_home else pA
    dogm = pA if fav_home else pH
    newD = min(D * D_INFL, 0.6); rest = 1 - newD
    favn = rest * (favm / off) * (1 - FADE)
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

def draw_p(M): return float(np.trace(M))
def fav_p(M):
    pH = np.tril(M, -1).sum(); pA = np.triu(M, 1).sum()
    return float(max(pH, pA))

def main():
    mats = build_matrices()
    adj = {n: (adjust(M), t) for n, (M, t) in mats.items()}
    names = list(mats)

    print("ENVIRONMENT CALIBRATION (draw x%.2f, favourite -%.0f%%):" % (D_INFL, FADE*100))
    print(f"{'match':<22} | {'draw%':>14} | {'favourite win%':>16}")
    print("-" * 60)
    for n in names:
        print(f"{n:<22} | {100*draw_p(mats[n][0]):5.1f} -> {100*draw_p(adj[n][0]):5.1f} "
              f"| {100*fav_p(mats[n][0]):6.1f} -> {100*fav_p(adj[n][0]):6.1f}")
    print()

    chalk = chalk_card(adj)
    ev = ev_card(adj)
    print("On ENVIRONMENT-ADJUSTED outcomes:")
    print("  CHALK (most-likely): " + fmt_card(chalk, adj))
    print("  EV (exp-pts max):    " + fmt_card(ev, adj))
    print()

    fparams = dict(beta=1.6, aggr=0.7, draw_damp=0.45, upset_damp=0.6)
    print(f"{'pool':>6} | {'CHALK':>14} | {'EV':>14} | {'LEVERAGE (win-max)':>16}")
    print("-" * 70)
    final_lev = None
    for n_opp in (4, 8, 16, 30):
        nm, out, oppmax, opptie, field = simulate_field(adj, n_opp, fparams)
        pc = p_win(chalk, nm, out, oppmax, opptie)
        pe = p_win(ev, nm, out, oppmax, opptie)
        lev = leverage_card(ev, nm, out, oppmax, opptie)
        pl = p_win(lev, nm, out, oppmax, opptie)
        fair = 1 / (n_opp + 1)
        print(f"{n_opp+1:>3}p  | {100*pc:5.1f}% x{pc/fair:4.2f} | {100*pe:5.1f}% x{pe/fair:4.2f} "
              f"| {100*pl:5.1f}% x{pl/fair:4.2f}")
        if n_opp == 8:
            final_lev = lev
            print("        -> leverage card: " + fmt_card(lev, adj))
    print()

    # explain the final leverage card vs the field
    print("FINAL LEVERAGE CARD — pick vs crowd vs reality:")
    nm, out, oppmax, opptie, field = simulate_field(adj, 8, fparams)
    for n in names:
        fw = field[n]
        pick = final_lev[n]; pi = enc(*pick)
        h, a = adj[n][1]
        M = adj[n][0]
        ptrue = M[pick[0], pick[1]]
        share = fw[pi]
        lev = ptrue / share if share > 1e-6 else float('inf')
        crowd = np.argmax(fw); cx, cy = dec(int(crowd))
        flag = "CONTRARIAN" if share < 0.12 else "with crowd"
        print(f"  {h[:3]} {pick[0]}-{pick[1]} {a[:3]:<4}: "
              f"true {100*ptrue:4.1f}% | crowd picks it {100*share:4.1f}% "
              f"| leverage x{lev:3.1f} | {flag}  (crowd's top: {cx}-{cy})")

    # save
    import csv
    with open("final_picks.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["match", "leverage_pick", "ev_pick", "chalk_pick",
                                       "adj_draw%", "adj_fav%"])
        for n in names:
            w.writerow([n, f"{final_lev[n][0]}-{final_lev[n][1]}",
                        f"{ev[n][0]}-{ev[n][1]}", f"{chalk[n][0]}-{chalk[n][1]}",
                        round(100*draw_p(adj[n][0]), 1), round(100*fav_p(adj[n][0]), 1)])
    print("\nsaved final_picks.csv")

if __name__ == "__main__":
    main()
