#!/usr/bin/env python3
"""
MARKET-MAKER layer: build each team's potential bottom-up from roster/style scouting,
then measure where it DIVERGES from the market price (= edge) and the field (= leverage).

The market model is a market TAKER (it can't know more than the books). This layer
applies BOUNDED, CITED adjustments to the market-implied expected goals (lambda),
each grounded in a real scouting fact (creation-channel availability, roster-context
of recent results, style matchup). Magnitudes are modelling judgments (labelled as
such), capped at ~+/-15% so we never spin a narrative far from the real price -- the
discipline GPT lacked. We then re-price and compare.

Run:  ./.venv/bin/python wc_marketmaker.py
"""
import numpy as np
from wcbolao.data.matches import MATCHES
from wcbolao.market.engine import (consensus_targets, fit_dc, fit_bp, dc_matrix, bp_matrix,
                         summ, expected_points, points, G)
from wcbolao.contest.field import dec, enc

# --- bottom-up adjustments (multiplier on each team's attacking lambda) ---------
# Each grounded in the scout reports; magnitudes are bounded modelling judgments.
MM = {
 "France vs Senegal": dict(hm=0.97, am=1.04,
   rh="Mbappe goal-cold in warm-ups (0 in 2); Senegal compact low block limits clean looks",
   ra="Mane hot + France 'leaves space on transition'; Senegal scored 2 v USA, real counter threat"),
 "Iraq vs Norway": dict(hm=0.95, am=1.05,
   rh="Iraq low individual quality, sits deep; only a set-piece threat",
   ra="Haaland vs 35yo GK 'past his best' + outmatched CBs = mismatch/blowout upside (tempered by Haaland's flat, heat-hit Morocco game)"),
 "Argentina vs Algeria": dict(hm=0.88, am=0.90,
   rh="Messi on managed minutes (hamstring) -> less able to unlock a packed block; Algeria conceded 2 in last 6",
   ra="Algeria attack OVERSTATED: 4-0 Bolivia was a rotated B-team (Mahrez/Bentaleb benched, Amoura a sub); 1-0 NED was xG-against-the-run; Bennacer omitted, Mahrez cool -> sits deep, low output"),
 "Austria vs Jordan": dict(hm=1.00, am=0.90,
   rh="Sabitzer hot but creation over-concentrated (Baumgartner out); offset by Jordan's leaky recent defense",
   ra="Jordan top scorer Al-Naimat OUT; lone outlet Tamari; 5-2-3 low block -> minimal output"),
}

def market_lambdas(m):
    tgt = consensus_targets(m['x12'], m['ou25'])
    lh, la, rho, _ = fit_dc(tgt)
    l1, l2, l3, _ = fit_bp(tgt)
    return (lh, la, rho), (l1, l2, l3)

def ens(dc, bp):
    M = 0.5 * (dc_matrix(*dc) + bp_matrix(*bp)); return M / M.sum()

def scale_bp(bp, hm, am):
    l1, l2, l3 = bp
    return (max(0.02, hm*(l1+l3)-l3), max(0.02, am*(l2+l3)-l3), l3)

def draw_p(M): return float(np.trace(M))
def fav_p(M):
    h = np.tril(M, -1).sum(); a = np.triu(M, 1).sum(); return float(max(h, a))
def ev_pick(M):
    best, bev = None, -1
    for x in range(7):
        for y in range(7):
            e = expected_points(M, (x, y))
            if e > bev: bev, best = e, (x, y)
    return best, bev
def top_score(M):
    i = int(np.argmax(M)); return dec(i), float(M.flatten()[i])

def main():
    print(f"{'match':<22} | {'lambda (mkt -> bottom-up)':<26} | {'draw%':>13} | {'fav win%':>14}")
    print("-" * 92)
    rows = []
    for name, m in MATCHES.items():
        if name not in MM:
            continue
        dc, bp = market_lambdas(m)
        lh, la, rho = dc
        a = MM[name]
        mm_dc = (lh*a['hm'], la*a['am'], rho)
        mm_bp = scale_bp(bp, a['hm'], a['am'])
        Mk = ens(dc, bp); Mm = ens(mm_dc, mm_bp)
        h, t = m['teams']
        print(f"{name:<22} | {lh:.2f},{la:.2f} -> {mm_dc[0]:.2f},{mm_dc[1]:.2f}"
              f"{'':<3}| {100*draw_p(Mk):4.1f} ->{100*draw_p(Mm):5.1f} "
              f"| {100*fav_p(Mk):5.1f} ->{100*fav_p(Mm):5.1f}")
        rows.append((name, m['teams'], Mk, Mm, a))
    print()

    for name, (h, tm), Mk, Mm, a in rows:
        tk, pk = top_score(Mk); tt, pt = top_score(Mm)
        evk, _ = ev_pick(Mk); evm, _ = ev_pick(Mm)
        ddraw = 100*(draw_p(Mm)-draw_p(Mk)); dfav = 100*(fav_p(Mm)-fav_p(Mk))
        verdict = "EDGE" if (abs(ddraw) >= 3 or abs(dfav) >= 4) else "~market"
        print(f"### {name}   [{verdict}]")
        print(f"   driver(home {a['hm']:.2f}x): {a['rh']}")
        print(f"   driver(away {a['am']:.2f}x): {a['ra']}")
        print(f"   market most-likely {h[:3]} {tk[0]}-{tk[1]} {tm[1][:3]} ({100*pk:.0f}%) "
              f"| bottom-up {h[:3]} {tt[0]}-{tt[1]} {tm[1][:3]} ({100*pt:.0f}%)")
        print(f"   market EV-pick {evk[0]}-{evk[1]} | bottom-up EV-pick {evm[0]}-{evm[1]} "
              f"| draw {ddraw:+.1f}pp, fav-win {dfav:+.1f}pp")
        print()

if __name__ == "__main__":
    main()
