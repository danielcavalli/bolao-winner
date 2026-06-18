"""RFC section 8 calibration metrics — measured against REAL actuals.

This module scores the *human field* (the 8 bolao players) on the settled
matches in the predictions CSV, using only the scoring source of truth and the
real recorded results. For every player it reports:

  * bolao-score regret vs an oracle that always plays the actual exact score
    (the oracle scores the maximum 25 on every match, so per-match regret is
    ``25 - player_points`` and the reported figure is the mean over the
    player's settled matches);
  * exact_hit_rate  — share of matches scored at the 25 (exact) tier;
  * result_hit_rate — share of matches whose 1X2 winner/draw call was right
    (any tier >= 10, i.e. non-zero points);
  * brier_1x2 — multi-class Brier score treating each pick as a DEGENERATE
    one-hot forecast over {H, D, A} vs the one-hot actual result;
  * rps_1x2 — ranked probability score over the ordered categories (H, D, A)
    of the same degenerate forecast vs the actual.

The Brier / RPS here calibrate the HUMAN field: a human's prediction implies a
1.0 probability mass on exactly one of the three outcomes, so these reduce to a
hard-classification calibration of the pool's 1X2 calls.

compute_market_calibration(matrices_by_match, actuals) is exposed for FUTURE
use: it scores the market/posterior probability MATRICES (logloss / Brier / RPS
over scoreline or 1x2) against actuals. It is *pending odds for the settled past
matches* — the predictions CSV carries no per-match book lines for matches 1..16,
so the market-side calibration cannot be run on history yet; it is wired so that
once those matrices exist (e.g. from a scout/market run over settled fixtures)
the model-vs-field comparison the RFC calls for becomes a one-call diff.
"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from wcbolao.scoring import points as score_points, result as score_result
from wcbolao.data.predictions import load_predictions

DEFAULT_OUTDIR = "artifacts"
OUTCOMES = ("H", "D", "A")  # ordered for the ranked-probability score
ORACLE_POINTS = 25  # the always-exact oracle scores the maximum tier every match


# --------------------------------------------------------------------------- #
# parsing helpers
# --------------------------------------------------------------------------- #
def _int(value) -> int | None:
    """Parse a possibly-empty CSV cell into an int (None if blank/unparseable)."""
    if value is None:
        return None
    s = str(value).strip()
    if s == "":
        return None
    try:
        return int(s)
    except ValueError:
        try:
            return int(float(s))
        except ValueError:
            return None


def _onehot(outcome: str) -> np.ndarray:
    """One-hot vector over OUTCOMES for a single 1X2 result label."""
    v = np.zeros(len(OUTCOMES), dtype=float)
    v[OUTCOMES.index(outcome)] = 1.0
    return v


# --------------------------------------------------------------------------- #
# pure metric primitives (forecast p over OUTCOMES, actual outcome label)
# --------------------------------------------------------------------------- #
def brier_1x2(p: np.ndarray, actual: str) -> float:
    """Multi-class Brier score: mean squared error of p vs the one-hot actual.

    Range [0, 2]; 0 is a perfect (correct, confident) forecast.
    """
    p = np.asarray(p, dtype=float)
    return float(np.sum((p - _onehot(actual)) ** 2))


def rps_1x2(p: np.ndarray, actual: str) -> float:
    """Ranked probability score over the ORDERED categories (H, D, A).

    Sum over the first K-1 categories of the squared cumulative error. Range
    [0, K-1]; 0 is perfect. Penalises a wrong call by ordinal distance, so an
    H-pick on an A-result costs more than an H-pick on a D-result.
    """
    p = np.asarray(p, dtype=float)
    a = _onehot(actual)
    cum_p = np.cumsum(p)
    cum_a = np.cumsum(a)
    return float(np.sum((cum_p - cum_a)[:-1] ** 2))


# --------------------------------------------------------------------------- #
# field (human) calibration from the predictions CSV
# --------------------------------------------------------------------------- #
def _settled_player_rows(rows: list[dict]) -> dict[str, list[dict]]:
    """Group settled prediction rows (both prediction & actual present) by handle."""
    by_player: dict[str, list[dict]] = {}
    for r in rows:
        ph, pa = _int(r.get("pred_home_goals")), _int(r.get("pred_away_goals"))
        ah, aa = _int(r.get("actual_home_goals")), _int(r.get("actual_away_goals"))
        if None in (ph, pa, ah, aa):
            continue
        handle = r.get("player_handle") or ""
        by_player.setdefault(handle, []).append(
            {
                "display_name": r.get("player_display_name") or "",
                "pred": (ph, pa),
                "actual": (ah, aa),
            }
        )
    return by_player


def player_calibration(rows: list[dict]) -> list[dict]:
    """One calibration record per player over their settled matches."""
    by_player = _settled_player_rows(rows)
    out: list[dict] = []
    for handle in sorted(by_player):
        recs = by_player[handle]
        n = len(recs)
        regrets, exact, result_hit, briers, rpss = [], 0, 0, [], []
        total_points = 0
        for rec in recs:
            pred, actual = rec["pred"], rec["actual"]
            pts = score_points(pred, actual)
            total_points += pts
            regrets.append(ORACLE_POINTS - pts)
            if pts == 25:
                exact += 1
            pr, ar = score_result(*pred), score_result(*actual)
            if pr == ar:
                result_hit += 1
            briers.append(brier_1x2(_onehot(pr), ar))
            rpss.append(rps_1x2(_onehot(pr), ar))
        out.append(
            {
                "player_handle": handle,
                "player_display_name": recs[0]["display_name"],
                "field": "1x2",
                "matches": n,
                "total_points": total_points,
                "oracle_points": ORACLE_POINTS * n,
                "regret_total": ORACLE_POINTS * n - total_points,
                "regret_mean": float(np.mean(regrets)),
                "exact_hit_rate": exact / n,
                "result_hit_rate": result_hit / n,
                "brier_1x2": float(np.mean(briers)),
                "rps_1x2": float(np.mean(rpss)),
            }
        )
    # rank by regret_mean ascending (lower regret = closer to the oracle)
    out.sort(key=lambda r: r["regret_mean"])
    return out


# --------------------------------------------------------------------------- #
# market / model calibration — FUTURE use (pending odds for settled matches)
# --------------------------------------------------------------------------- #
def _matrix_1x2(M: np.ndarray) -> np.ndarray:
    """Collapse a GxG scoreline matrix to a 1X2 (H, D, A) probability vector."""
    M = np.asarray(M, dtype=float)
    h = float(np.tril(M, -1).sum())  # home goals > away goals
    a = float(np.triu(M, 1).sum())   # away goals > home goals
    d = float(np.trace(M))           # diagonal: draws
    return np.array([h, d, a], dtype=float)


def compute_market_calibration(
    matrices_by_match: dict[str, np.ndarray],
    actuals: dict[str, tuple[int, int]],
) -> dict:
    """Calibrate model probability MATRICES against actual scorelines.

    PENDING ODDS: the settled past matches (1..16) carry no book lines in the
    predictions CSV, so there are no posterior matrices for them yet; this is
    wired for the day those matrices exist (a scout/market run over settled
    fixtures). It is intentionally not invoked by generate_calibration().

    Parameters
    ----------
    matrices_by_match : dict[match_key -> GxG np.ndarray summing to 1]
        Joint scoreline distribution per match (e.g. dc_matrix / bp_matrix / a
        blended posterior from the market engine).
    actuals : dict[match_key -> (home_goals, away_goals)]
        Real final scores.

    Returns
    -------
    dict with per-match records and field-level means for:
      * scoreline_logloss : -log P(actual exact scoreline)
      * scoreline_brier   : 1 - 2*p(actual) + sum p^2 (multi-class Brier on the grid)
      * 1x2_logloss / 1x2_brier / 1x2_rps : on the collapsed (H,D,A) vector
    """
    eps = 1e-12
    per_match: list[dict] = []
    keys = sorted(k for k in matrices_by_match if k in actuals)
    for key in keys:
        M = np.asarray(matrices_by_match[key], dtype=float)
        ah, aa = actuals[key]
        g = M.shape[0]
        # scoreline metrics (clip the index into the grid)
        ih, ia = min(ah, g - 1), min(aa, g - 1)
        p_exact = float(M[ih, ia])
        sl_logloss = -float(np.log(max(p_exact, eps)))
        sl_brier = float(1.0 - 2.0 * p_exact + np.sum(M ** 2))
        # 1x2 metrics
        p1x2 = _matrix_1x2(M)
        ar = score_result(ah, aa)
        p_out = float(p1x2[OUTCOMES.index(ar)])
        per_match.append(
            {
                "match_key": key,
                "actual": (ah, aa),
                "scoreline_logloss": sl_logloss,
                "scoreline_brier": sl_brier,
                "1x2_logloss": -float(np.log(max(p_out, eps))),
                "1x2_brier": brier_1x2(p1x2, ar),
                "1x2_rps": rps_1x2(p1x2, ar),
            }
        )

    def _mean(field: str) -> float:
        return float(np.mean([r[field] for r in per_match])) if per_match else float("nan")

    return {
        "n_matches": len(per_match),
        "per_match": per_match,
        "scoreline_logloss": _mean("scoreline_logloss"),
        "scoreline_brier": _mean("scoreline_brier"),
        "1x2_logloss": _mean("1x2_logloss"),
        "1x2_brier": _mean("1x2_brier"),
        "1x2_rps": _mean("1x2_rps"),
    }


# --------------------------------------------------------------------------- #
# orchestration
# --------------------------------------------------------------------------- #
_FIELDS = [
    "player_handle",
    "player_display_name",
    "field",
    "matches",
    "total_points",
    "oracle_points",
    "regret_total",
    "regret_mean",
    "exact_hit_rate",
    "result_hit_rate",
    "brier_1x2",
    "rps_1x2",
]


def generate_calibration(
    predictions_path: str | None = None, outdir: str = DEFAULT_OUTDIR
) -> list[dict]:
    """Compute field calibration from real actuals and write artifacts/calibration.csv."""
    rows = load_predictions(predictions_path) if predictions_path else load_predictions()
    records = player_calibration(rows)

    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    dest = out / "calibration.csv"
    with dest.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=_FIELDS)
        w.writeheader()
        for rec in records:
            w.writerow({k: rec[k] for k in _FIELDS})
    return records


def main() -> None:
    records = generate_calibration()
    print(f"{'player':<16}{'mtch':>5}{'regret':>9}{'exact':>8}{'result':>8}{'brier':>8}{'rps':>8}")
    for r in records:
        print(
            f"{r['player_handle']:<16}{r['matches']:>5}{r['regret_mean']:>9.3f}"
            f"{r['exact_hit_rate']:>8.3f}{r['result_hit_rate']:>8.3f}"
            f"{r['brier_1x2']:>8.3f}{r['rps_1x2']:>8.3f}"
        )
    print(f"\nwrote {DEFAULT_OUTDIR}/calibration.csv  ({len(records)} players)")


if __name__ == "__main__":
    main()
