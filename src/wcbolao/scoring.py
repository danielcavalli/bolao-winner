"""Bolao scoring rules — the SINGLE SOURCE OF TRUTH (RFC "Scoring Rules").

Mutually exclusive; only the highest applicable tier counts:

  25  exact score
  18  correct winner + winner's goals
  15  correct goal difference  (a non-exact correct DRAW lands here: GD == 0)
  12  correct loser's goals
  10  correct winner
   0  wrong result (a draw pick vs a decisive result scores 0, and vice-versa)

Every module that scores a prediction imports `points` from here.
"""
from __future__ import annotations


def result(home_goals: int, away_goals: int) -> str:
    if home_goals == away_goals:
        return "D"
    return "H" if home_goals > away_goals else "A"


def points(pred, actual) -> int:
    ph, pa = pred
    ah, aa = actual
    if (ph, pa) == (ah, aa):
        return 25
    pr, ar = result(ph, pa), result(ah, aa)
    if pr != ar:
        return 0
    if ar == "D":
        return 15                       # non-exact draw: goal difference correct at 0
    if ar == "H":
        wgp, lgp, wga, lga = ph, pa, ah, aa
    else:
        wgp, lgp, wga, lga = pa, ph, aa, ah
    if wgp == wga:
        return 18
    if (ph - pa) == (ah - aa):
        return 15
    if lgp == lga:
        return 12
    return 10
