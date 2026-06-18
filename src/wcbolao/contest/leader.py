#!/usr/bin/env python3
"""
LEADER mode: protect a cumulative lead in an 8-player, chalky-field bolao.

Objective flips from "win this slate" to "DON'T get leapfrogged": maximise
P( no opponent outscores you on this slate by more than your current lead L ).
Equivalent per sim:  user_slate + L >= max_opponent_slate.

For a leader the optimum is to HUG the (chalky) field — mirror their modal picks
so you can't lose ground — NOT to take contrarian draws (those are a catch-up
tool that only adds leapfrog risk when you're ahead).

Outcomes use the environment-calibrated matrices (our best estimate of reality);
opponents pick from a CHALKY/SAFE behavioural model.

Run:  ./.venv/bin/python wc_leader.py
"""
import numpy as np
from wcbolao.contest.field import (build_matrices, simulate_field, my_total,
                           fmt_card, dec, enc, G)
from wcbolao.market.environment import adjust

N_OPP = 7                       # 8 players total
CHALKY = dict(beta=2.2, aggr=0.2, draw_damp=0.40, upset_damp=0.40)
LEAD_SCENARIOS = (0, 5, 8, 10, 20)

def p_protect(card, names, out, oppmax, L):
    return float(np.mean(my_total(card, names, out) + L >= oppmax))

def opt_protect(start, names, out, oppmax, L, cap=6):
    card = dict(start); improved = True
    while improved:
        improved = False
        for nm in names:
            base = p_protect(card, names, out, oppmax, L)
            best, bv = card[nm], base
            for x in range(cap + 1):
                for y in range(cap + 1):
                    card[nm] = (x, y)
                    v = p_protect(card, names, out, oppmax, L)
                    if v > bv + 1e-9:
                        bv, best = v, (x, y)
            card[nm] = best
            if bv > base + 1e-9:
                improved = True
    return card

def main():
    mats = build_matrices()
    adj = {n: (adjust(M), t) for n, (M, t) in mats.items()}
    names = list(mats)
    nm, out, oppmax, opptie, field = simulate_field(adj, N_OPP, CHALKY)

    # what the chalky crowd most likely plays (the "hug" target)
    hug = {n: dec(int(np.argmax(field[n]))) for n in names}
    print("CHALKY FIELD — each game's most popular pick (your hug target):")
    for n in names:
        fw = field[n]; top = np.argsort(fw)[::-1][:3]
        h, a = adj[n][1]
        s = ", ".join(f"{dec(int(i))[0]}-{dec(int(i))[1]} ({100*fw[i]:.0f}%)" for i in top)
        print(f"   {n:<22} {h[:3]}-{a[:3]}: {s}")
    print(f"\n   HUG card: {fmt_card(hug, adj)}\n")

    print("P(KEEP YOUR LEAD) by how big your cumulative lead L is (pts), 8 players:")
    print(f"{'lead L':>7} | {'HUG-the-field':>14} | {'protect-optimal card':>40}")
    print("-" * 78)
    for L in LEAD_SCENARIOS:
        opt = opt_protect(hug, names, out, oppmax, L)
        ph = p_protect(hug, names, out, oppmax, L)
        po = p_protect(opt, names, out, oppmax, L)
        print(f"{L:>7} | {100*ph:6.1f}%      | {100*po:5.1f}%  {fmt_card(opt, adj)}")
    print("\n  L=0 means 'dead heat, slimmest lead'; ties keep the lead for you.")
    print("  Note how the protect-optimal card collapses onto the hug card as L grows.")

    # contrast: the contrarian leverage card is BAD here
    from wcbolao.contest.field import leverage_card, ev_card, p_win
    lev = leverage_card(ev_card(adj), names, out, oppmax, opptie)
    print(f"\n  For contrast, the CONTRARIAN leverage card's P(keep lead) at L=10: "
          f"{100*p_protect(lev, names, out, oppmax, 10):.1f}%  "
          f"vs HUG {100*p_protect(hug, names, out, oppmax, 10):.1f}%  "
          f"-> hugging is safer when you're ahead.")

if __name__ == "__main__":
    main()
