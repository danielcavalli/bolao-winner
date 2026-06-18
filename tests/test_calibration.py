"""RFC section 8 acceptance: field calibration over real actuals."""
import csv
import math
from pathlib import Path

import numpy as np

from wcbolao.reports.calibration import (
    brier_1x2,
    rps_1x2,
    player_calibration,
    generate_calibration,
    compute_market_calibration,
)
from wcbolao.data.predictions import load_predictions

CSV = Path(__file__).parent.parent / "data" / "predictions" / "match_predictions_all_players.csv"

_RATE_FIELDS = ("exact_hit_rate", "result_hit_rate")
_METRIC_FIELDS = ("regret_mean", "brier_1x2", "rps_1x2")


def _finite(x: float) -> bool:
    return isinstance(x, float) and math.isfinite(x)


def test_one_record_per_player():
    rows = load_predictions(str(CSV))
    records = player_calibration(rows)
    expected = {r["player_handle"] for r in rows}
    assert {r["player_handle"] for r in records} == expected
    assert len(records) == len(expected)


def test_metrics_finite_and_in_range():
    records = player_calibration(load_predictions(str(CSV)))
    assert records
    for r in records:
        for f in _METRIC_FIELDS:
            assert _finite(r[f]), (f, r)
        for f in _RATE_FIELDS:
            assert 0.0 <= r[f] <= 1.0, (f, r)
        # oracle always scores 25; regret is non-negative and at most 25
        assert 0.0 <= r["regret_mean"] <= 25.0
        assert r["regret_total"] == r["oracle_points"] - r["total_points"]
        assert r["matches"] > 0
        # Brier in [0, 2], RPS in [0, K-1] = [0, 2] for 3 ordered outcomes
        assert 0.0 <= r["brier_1x2"] <= 2.0
        assert 0.0 <= r["rps_1x2"] <= 2.0


def test_generate_writes_csv_with_row_per_player(tmp_path):
    records = generate_calibration(predictions_path=str(CSV), outdir=str(tmp_path))
    dest = tmp_path / "calibration.csv"
    assert dest.is_file()
    with dest.open(newline="", encoding="utf-8") as f:
        out_rows = list(csv.DictReader(f))
    assert len(out_rows) == len(records)
    assert len(out_rows) == len({r["player_handle"] for r in load_predictions(str(CSV))})
    for row in out_rows:
        assert row["player_handle"].startswith("@")
        for f in _METRIC_FIELDS:
            assert _finite(float(row[f]))
        for f in _RATE_FIELDS:
            assert 0.0 <= float(row[f]) <= 1.0


def test_brier_and_rps_primitives():
    # perfect confident forecast -> zero error
    assert brier_1x2(np.array([1.0, 0.0, 0.0]), "H") == 0.0
    assert rps_1x2(np.array([1.0, 0.0, 0.0]), "H") == 0.0
    # fully wrong, ordinally distant (H pick, A actual): max-ish penalties
    assert brier_1x2(np.array([1.0, 0.0, 0.0]), "A") == 2.0
    assert rps_1x2(np.array([1.0, 0.0, 0.0]), "A") == 2.0
    # H pick on a draw is ordinally closer than H pick on an away win
    assert rps_1x2(np.array([1.0, 0.0, 0.0]), "D") < rps_1x2(np.array([1.0, 0.0, 0.0]), "A")


def test_market_calibration_future_hook():
    # synthetic 3x3 matrices + actuals exercise the pending-odds market path
    m1 = np.array([[0.1, 0.2, 0.1], [0.1, 0.1, 0.05], [0.1, 0.1, 0.05]])
    m1 = m1 / m1.sum()
    matrices = {"X": m1}
    actuals = {"X": (1, 0)}
    res = compute_market_calibration(matrices, actuals)
    assert res["n_matches"] == 1
    for f in ("scoreline_logloss", "scoreline_brier", "1x2_logloss", "1x2_brier", "1x2_rps"):
        assert _finite(res[f])
    assert compute_market_calibration({}, {})["n_matches"] == 0
