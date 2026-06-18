#!/usr/bin/env python3
"""
Bolao TOURNAMENT optimiser — maximise P(win the pool), not expected points.

Winner-take-all + cheap downside => everyone plays chalk => you must DIFFERENTIATE.
This simulates the whole table:
  1. true scoreline of each match ~ the ensemble model (wc_advanced).
  2. the FIELD: each friend submits a card drawn from a behavioural model
     (chalk-concentrated, blowout-hungry, draw-averse -> "aggressive friends").
  3. score everyone under the user's tiered rules; you "win" a sim if your total
     beats every friend (ties split equity).
Then greedy-optimise YOUR card to maximise P(win), and compare three strategies:
   CHALK (most-likely score) | EV (expected-points max) | LEVERAGE (win-max).

The field model is a clearly-labelled BEHAVIOURAL ASSUMPTION (not data) and is
tunable: beta=chalk concentration, aggr=blowout appetite, draw/upset damping.

Run:  ./.venv/bin/python wc_tournament.py
"""
import numpy as np
from wcbolao.data.matches import MATCHES
from wcbolao.market.engine import (consensus_targets, fit_dc, fit_bp, dc_matrix, bp_matrix,
                         points, expected_points, G)

GG = G * G
def dec(i): return divmod(i, G)            # index -> (home, away)
def enc(x, y): return x * G + y

# ---- build ensemble scoreline matrices (same engine as wc_advanced) ----------
def build_matrices():
    mats = {}
    for name, m in MATCHES.items():
        tgt = consensus_targets(m['x12'], m['ou25'])
        lh, la, rho, _ = fit_dc(tgt)
        l1, l2, l3, _ = fit_bp(tgt)
        M = 0.5 * (dc_matrix(lh, la, rho) + bp_matrix(l1, l2, l3))
        mats[name] = (M / M.sum(), m['teams'])
    return mats

# ---- per-match points lookup table: PT[pick_idx, outcome_idx] -----------------
def points_table():
    PT = np.zeros((GG, GG))
    for pi in range(GG):
        px, py = dec(pi)
        for oi in range(GG):
            ox, oy = dec(oi)
            PT[pi, oi] = points((px, py), (ox, oy))
    return PT
PT = points_table()

# ---- behavioural FIELD model (what an aggressive friend picks) ----------------
def field_weights(M, beta=1.6, aggr=0.7, draw_damp=0.45, upset_damp=0.6, cap=6):
    pH = np.tril(M, -1).sum(); pA = np.triu(M, 1).sum()
    fav_home = pH >= pA
    W = np.zeros_like(M)
    for x in range(G):
        for y in range(G):
            if x > cap or y > cap:
                continue
            w = M[x, y] ** beta
            if x == y:
                w *= draw_damp                      # friends avoid draws
            elif (x > y) == fav_home:
                w *= (1 + aggr * max(0, abs(x - y) - 1))   # crave a favourite blowout
            else:
                w *= upset_damp                     # rarely back the upset
            W[x, y] = w
    return (W / W.sum()).flatten()

# ---- simulate the table; return per-sim outcome idx + opponents' best total ---
def simulate_field(mats, n_opp, fparams, S=60000, seed=1):
    rng = np.random.default_rng(seed)
    names = list(mats)
    out = {}; oppmax = np.zeros(S); opptie = np.zeros(S, dtype=int)
    opp_total = np.zeros((n_opp, S))
    field = {}
    for name in names:
        M = mats[name][0]
        flat = M.flatten() / M.sum()
        out[name] = rng.choice(GG, size=S, p=flat)               # true outcome / sim
        field[name] = field_weights(M, **fparams)
    for name in names:                                            # opponents' picks
        picks = rng.choice(GG, size=(n_opp, S), p=field[name])    # (opp, sim)
        opp_total += PT[picks, out[name][None, :]]
    oppmax = opp_total.max(axis=0)
    opptie = (opp_total == oppmax).sum(axis=0)
    return names, out, oppmax, opptie, field

def my_total(card, names, out):
    t = np.zeros(len(out[names[0]]))
    for name in names:
        t += PT[enc(*card[name]), out[name]]
    return t

def p_win(card, names, out, oppmax, opptie):
    t = my_total(card, names, out)
    win = (t > oppmax).astype(float)
    tie = (t == oppmax)
    win[tie] = 1.0 / (opptie[tie] + 1)
    return win.mean()

# ---- strategies ---------------------------------------------------------------
def chalk_card(mats):
    return {n: dec(int(np.argmax(M.flatten()))) for n, (M, _) in mats.items()}

def ev_card(mats):
    card = {}
    for n, (M, _) in mats.items():
        best, bev = None, -1
        for x in range(8):
            for y in range(8):
                ev = expected_points(M, (x, y))
                if ev > bev:
                    bev, best = ev, (x, y)
        card[n] = best
    return card

def leverage_card(start, names, out, oppmax, opptie, cap=6):
    card = dict(start)
    improved = True
    while improved:
        improved = False
        for name in names:
            base = p_win(card, names, out, oppmax, opptie)
            best_pick, best_pw = card[name], base
            for x in range(cap + 1):
                for y in range(cap + 1):
                    card[name] = (x, y)
                    pw = p_win(card, names, out, oppmax, opptie)
                    if pw > best_pw + 1e-9:
                        best_pw, best_pick = pw, (x, y)
            card[name] = best_pick
            if best_pick != start.get(name) or best_pw > base + 1e-9:
                if best_pw > base + 1e-9:
                    improved = True
    return card

# ---- main ---------------------------------------------------------------------
def fmt_card(card, mats):
    return " | ".join(f"{mats[n][1][0][:3]} {p[0]}-{p[1]} {mats[n][1][1][:3]}"
                      for n, p in card.items())

def main():
    mats = build_matrices()
    names = list(mats)
    fparams = dict(beta=1.6, aggr=0.7, draw_damp=0.45, upset_damp=0.6)

    chalk = chalk_card(mats)
    ev = ev_card(mats)
    print("FIELD MODEL (aggressive friends): "
          f"beta={fparams['beta']} aggr={fparams['aggr']} "
          f"draw_damp={fparams['draw_damp']} upset_damp={fparams['upset_damp']}\n")
    print("CHALK card (most-likely score):  " + fmt_card(chalk, mats))
    print("EV card (expected-pts max):      " + fmt_card(ev, mats))
    print()

    # show field concentration per match
    print("WHERE THE CROWD PILES IN (field pick share, top 3) — gaps = your edge:")
    for n in names:
        fw = field_weights(mats[n][0], **fparams)
        top = np.argsort(fw)[::-1][:3]
        h, a = mats[n][1]
        s = ", ".join(f"{h[:3]} {dec(int(i))[0]}-{dec(int(i))[1]} {a[:3]} {100*fw[i]:.0f}%"
                      for i in top)
        print(f"   {n:<22}: {s}")
    print()

    print(f"{'pool size':>10} | {'CHALK':>22} | {'EV':>22} | {'LEVERAGE (win-max)':>30}")
    print("-" * 95)
    for n_opp in (4, 8, 16, 30):
        names_, out, oppmax, opptie, field = simulate_field(mats, n_opp, fparams)
        pc = p_win(chalk, names_, out, oppmax, opptie)
        pe = p_win(ev, names_, out, oppmax, opptie)
        lev = leverage_card(ev, names_, out, oppmax, opptie)
        pl = p_win(lev, names_, out, oppmax, opptie)
        fair = 1.0 / (n_opp + 1)
        print(f"{n_opp+1:>4} players | chalk {100*pc:5.1f}% (x{pc/fair:4.2f}) | "
              f"EV {100*pe:5.1f}% (x{pe/fair:4.2f}) | leverage {100*pl:5.1f}% (x{pl/fair:4.2f})")
        if n_opp in (8, 30):
            print(f"             leverage card: {fmt_card(lev, mats)}")
    print("\n(xN = how many times better than a random/fair share of 1/(players).)")
    print("Bigger pool -> the leverage (contrarian) card pulls further ahead of chalk.")

if __name__ == "__main__":
    main()
