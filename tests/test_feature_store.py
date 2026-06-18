"""RFC section 4 acceptance: the JSONL feature store materializes real, re-scored rows."""
import csv
import json
from pathlib import Path

from wcbolao.contest.feature_store import (
    build_feature_store,
    player_prediction_rows,
    fixture_market_rows,
)
from wcbolao.data.predictions import load_predictions

CSV = Path(__file__).parent.parent / "data" / "predictions" / "match_predictions_all_players.csv"


def _csv_row_count() -> int:
    with CSV.open(newline="", encoding="utf-8-sig") as f:
        return sum(1 for _ in csv.DictReader(f))


def test_player_prediction_row_count_matches_csv():
    rows = player_prediction_rows(load_predictions(str(CSV)))
    assert len(rows) == _csv_row_count()


def test_computed_points_equal_recorded_points():
    rows = player_prediction_rows(load_predictions(str(CSV)))
    assert rows  # non-empty
    for r in rows:
        # every settled prediction must re-score identically under the scoring source of truth
        if r["computed_points"] is not None and r["recorded_points"] is not None:
            assert r["computed_points"] == r["recorded_points"], r
        # the CSV is fully settled, so both should be present for all rows
        assert r["computed_points"] == r["recorded_points"]


def test_fixture_market_has_rows():
    assert len(fixture_market_rows()) > 0


def test_build_writes_jsonl_files(tmp_path):
    outdir = tmp_path / "fs"
    counts = build_feature_store(
        predictions_path=str(CSV), runs_dir="artifacts/runs", outdir=str(outdir)
    )

    assert counts["player_prediction"] == _csv_row_count()
    assert counts["fixture_market"] > 0
    assert counts["match_result"] >= 0

    pp = (outdir / "player_prediction.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(pp) == counts["player_prediction"]
    first = json.loads(pp[0])
    for key in ("player_handle", "match_no", "predicted", "actual", "computed_points"):
        assert key in first

    fm = [json.loads(l) for l in (outdir / "fixture_market.jsonl").read_text().splitlines()]
    assert all(r["devig"] == "shin" for r in fm)
    assert all(r["market"] in ("1x2", "ou25") for r in fm)


def test_scout_adjustment_rows_when_runs_present(tmp_path):
    runs = Path("artifacts/runs")
    counts = build_feature_store(
        predictions_path=str(CSV), runs_dir=str(runs), outdir=str(tmp_path / "fs")
    )
    if not runs.is_dir():
        return
    path = tmp_path / "fs" / "scout_adjustment.jsonl"
    if counts.get("scout_adjustment", 0) == 0:
        return
    rows = [json.loads(l) for l in path.read_text().splitlines()]
    for r in rows:
        assert "match_id" in r and "target" in r and "value" in r
        assert r["reviewer"] in (None, "red_team")
