"""RFC section 4 — JSONL-first market-maker feature store.

Materializes real, cited data into ``artifacts/feature_store/*.jsonl``. Every row
type is derived from a fixed package interface (no fabricated values):

  player_prediction.jsonl  <- load_predictions(); points recomputed via scoring.points
  fixture_market.jsonl     <- MATCHES book rows (1x2 + ou25), de-vig method = shin
  match_result.jsonl       <- settled matches in the predictions CSV (dedup per match_no)
  scout_adjustment.jsonl   <- scout run model_adjustment claims, with red_team reviewer flag

Run as a module:  python -m wcbolao.contest.feature_store
"""
from __future__ import annotations

import json
from pathlib import Path

from wcbolao.scoring import points as score_points
from wcbolao.data.matches import MATCHES
from wcbolao.data.predictions import load_predictions, settled_match_numbers

DEFAULT_OUTDIR = "artifacts/feature_store"


# --------------------------------------------------------------------------- #
# helpers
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


def _write_jsonl(path: Path, rows: list[dict]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, sort_keys=True))
            f.write("\n")
    return len(rows)


# --------------------------------------------------------------------------- #
# row builders
# --------------------------------------------------------------------------- #
def player_prediction_rows(rows: list[dict]) -> list[dict]:
    """One row per CSV prediction; recomputes points via the scoring source of truth."""
    out: list[dict] = []
    for r in rows:
        ph = _int(r.get("pred_home_goals"))
        pa = _int(r.get("pred_away_goals"))
        ah = _int(r.get("actual_home_goals"))
        aa = _int(r.get("actual_away_goals"))
        recorded = _int(r.get("points"))

        predicted = [ph, pa] if ph is not None and pa is not None else None
        actual = [ah, aa] if ah is not None and aa is not None else None

        if predicted is not None and actual is not None:
            computed = score_points((ph, pa), (ah, aa))
        else:
            computed = None

        out.append({
            "player_handle": r.get("player_handle"),
            "player_display_name": r.get("player_display_name"),
            "match_no": _int(r.get("match_no")),
            "prediction": r.get("prediction"),
            "predicted": predicted,
            "actual": actual,
            "recorded_points": recorded,
            "computed_points": computed,
            "home_team": r.get("home_team"),
            "away_team": r.get("away_team"),
        })
    return out


def fixture_market_rows() -> list[dict]:
    """One row per book line in MATCHES — the 1x2 ladder and the over/under 2.5 ladder.

    De-vig method is recorded as 'shin' (the consensus de-vig used by the market engine).
    """
    out: list[dict] = []
    for key, m in MATCHES.items():
        for line in m.get("x12", []):
            out.append({
                "match_key": key,
                "market": "1x2",
                "odds": [float(o) for o in line],
                "devig": "shin",
            })
        for line in m.get("ou25", []):
            out.append({
                "match_key": key,
                "market": "ou25",
                "odds": [float(o) for o in line],
                "devig": "shin",
            })
    return out


def match_result_rows(rows: list[dict]) -> list[dict]:
    """Settled matches (those with an actual score), deduplicated to one row per match_no."""
    settled = set(settled_match_numbers(rows))
    seen: set[str] = set()
    out: list[dict] = []
    for r in rows:
        mno = r.get("match_no")
        if mno not in settled or mno in seen:
            continue
        ah = _int(r.get("actual_home_goals"))
        aa = _int(r.get("actual_away_goals"))
        if ah is None or aa is None:
            continue
        seen.add(mno)
        out.append({
            "match_no": _int(mno),
            "home_team": r.get("home_team"),
            "away_team": r.get("away_team"),
            "actual": [ah, aa],
            "date": r.get("match_datetime"),
        })
    return out


def _load_structured(stage_dir: Path) -> dict | None:
    f = stage_dir / "structured-response.json"
    if not f.is_file():
        return None
    try:
        return json.loads(f.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None


def scout_adjustment_rows(runs_dir: str | Path) -> list[dict]:
    """Emit each model_adjustment claim from every scout run's market_maker_synthesis.

    reviewer is set to 'red_team' when a red_team_review structured-response exists
    for the same match, otherwise None.
    """
    runs_root = Path(runs_dir)
    if not runs_root.is_dir():
        return []

    out: list[dict] = []
    for run_dir in sorted(p for p in runs_root.iterdir() if p.is_dir()):
        matches_root = run_dir / "matches"
        if not matches_root.is_dir():
            continue
        for match_dir in sorted(p for p in matches_root.iterdir() if p.is_dir()):
            synth = _load_structured(match_dir / "market_maker_synthesis")
            if not synth:
                continue
            match_id = synth.get("match_id") or match_dir.name
            reviewed = (match_dir / "red_team_review" / "structured-response.json").is_file()
            reviewer = "red_team" if reviewed else None
            for claim in synth.get("claims", []):
                if claim.get("claim_class") != "model_adjustment":
                    continue
                out.append({
                    "match_id": match_id,
                    "target": claim.get("target"),
                    "value": claim.get("value"),
                    "cap": claim.get("cap"),
                    "confidence": claim.get("confidence"),
                    "market_known": claim.get("market_known"),
                    "source_ids": claim.get("source_ids", []),
                    "reviewer": reviewer,
                })
    return out


# --------------------------------------------------------------------------- #
# orchestration
# --------------------------------------------------------------------------- #
def build_feature_store(
    predictions_path: str | None = None,
    runs_dir: str | None = None,
    outdir: str = DEFAULT_OUTDIR,
) -> dict:
    """Materialize every available row type into ``outdir`` and return row counts."""
    rows = load_predictions(predictions_path) if predictions_path else load_predictions()
    out = Path(outdir)

    counts: dict[str, int] = {}
    counts["player_prediction"] = _write_jsonl(
        out / "player_prediction.jsonl", player_prediction_rows(rows)
    )
    counts["fixture_market"] = _write_jsonl(
        out / "fixture_market.jsonl", fixture_market_rows()
    )
    counts["match_result"] = _write_jsonl(
        out / "match_result.jsonl", match_result_rows(rows)
    )
    if runs_dir is not None:
        counts["scout_adjustment"] = _write_jsonl(
            out / "scout_adjustment.jsonl", scout_adjustment_rows(runs_dir)
        )
    return counts


def main() -> None:
    runs_dir = "artifacts/runs"
    if not Path(runs_dir).is_dir():
        runs_dir = None
    counts = build_feature_store(runs_dir=runs_dir)
    for name, n in counts.items():
        print(f"{name:>20}: {n:>5} rows -> {DEFAULT_OUTDIR}/{name}.jsonl")


if __name__ == "__main__":
    main()
