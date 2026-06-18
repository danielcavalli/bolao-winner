#!/usr/bin/env python3
"""Learn opponent priors from the pool's real historical predictions (RFC §7).

Deterministic: ingest match_predictions_all_players.csv, reproduce standings, RE-DERIVE
every awarded point from `wcbolao.scoring` as a validation check, and emit per-player
tendency features. Settled matches update standings/priors but are excluded from any
future optimization slate by downstream code.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
from collections import Counter, defaultdict
from pathlib import Path

from wcbolao.scoring import points as score_points, result  # single source of truth

DEFAULT_INPUT = "data/predictions/match_predictions_all_players.csv"
# Set BOLAO_USER_HANDLE to your real pool handle; default is a neutral placeholder.
DEFAULT_USER = os.environ.get("BOLAO_USER_HANDLE", "@you")
MISMATCH_FIELDS = [
    "match_no", "player_handle", "prediction",
    "actual_score", "recorded_points", "computed_points",
]


def load_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:   # utf-8-sig: strip BOM
        return list(csv.DictReader(handle))


def build_outputs(rows: list[dict[str, str]], user_handle: str):
    standings: dict[str, dict] = {}
    stats: dict[str, Counter] = defaultdict(Counter)
    score_counts: dict[str, Counter] = defaultdict(Counter)
    predictions_by_match: dict[str, dict[str, tuple[int, int]]] = defaultdict(dict)
    result_by_match: dict[str, dict[str, str]] = defaultdict(dict)
    mismatches: list[dict] = []

    for row in rows:
        handle = row["player_handle"]
        pred = (int(row["pred_home_goals"]), int(row["pred_away_goals"]))
        actual = (int(row["actual_home_goals"]), int(row["actual_away_goals"]))
        recorded = int(row["points"])
        computed = score_points(pred, actual)
        if computed != recorded:
            mismatches.append({
                "match_no": row["match_no"], "player_handle": handle,
                "prediction": row["prediction"], "actual_score": row["actual_score"],
                "recorded_points": recorded, "computed_points": computed,
            })

        player = standings.setdefault(handle, {
            "player_handle": handle, "player_display_name": row["player_display_name"],
            "points": 0, "matches": 0,
        })
        player["points"] += recorded
        player["matches"] += 1

        pr, ar = result(*pred), result(*actual)
        stats[handle]["draw_picks"] += pr == "D"
        stats[handle]["home_picks"] += pr == "H"
        stats[handle]["away_picks"] += pr == "A"
        stats[handle]["total_goals"] += pred[0] + pred[1]
        stats[handle]["btts"] += pred[0] > 0 and pred[1] > 0
        stats[handle]["exact_hits"] += pred == actual
        stats[handle]["result_hits"] += pr == ar
        score_counts[handle][row["prediction"]] += 1
        predictions_by_match[row["match_no"]][handle] = pred
        result_by_match[row["match_no"]][handle] = pr

    priors: list[dict] = []
    for handle, standing in standings.items():
        n = standing["matches"]
        same_score = same_result = comparable = 0
        if handle != user_handle:
            for match_no, picks in predictions_by_match.items():
                if user_handle in picks and handle in picks:
                    comparable += 1
                    same_score += picks[user_handle] == picks[handle]
                    same_result += result_by_match[match_no][user_handle] == result_by_match[match_no][handle]
        priors.append({
            **standing,
            "draw_pick_rate": round(stats[handle]["draw_picks"] / n, 4),
            "home_pick_rate": round(stats[handle]["home_picks"] / n, 4),
            "away_pick_rate": round(stats[handle]["away_picks"] / n, 4),
            "avg_pred_total_goals": round(stats[handle]["total_goals"] / n, 4),
            "btts_pick_rate": round(stats[handle]["btts"] / n, 4),
            "exact_hit_rate": round(stats[handle]["exact_hits"] / n, 4),
            "result_hit_rate": round(stats[handle]["result_hits"] / n, 4),
            "same_score_as_user_rate": round(same_score / comparable, 4) if comparable else "",
            "same_result_as_user_rate": round(same_result / comparable, 4) if comparable else "",
            "top_scorelines_json": json.dumps(score_counts[handle].most_common(5), ensure_ascii=True),
        })

    standings_rows = sorted(standings.values(), key=lambda r: (-r["points"], r["player_handle"]))
    priors.sort(key=lambda r: (-r["points"], r["player_handle"]))
    return standings_rows, priors, mismatches


def write_csv(path: Path, rows: list[dict], fieldnames: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows and fieldnames is None:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames or list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default=DEFAULT_INPUT)
    parser.add_argument("--user-handle", default=DEFAULT_USER)
    parser.add_argument("--standings-output", default="artifacts/standings.csv")
    parser.add_argument("--priors-output", default="artifacts/opponent_priors.csv")
    parser.add_argument("--mismatches-output", default="artifacts/scoring_mismatches.csv")
    args = parser.parse_args()

    rows = load_rows(Path(args.input))
    standings, priors, mismatches = build_outputs(rows, args.user_handle)
    write_csv(Path(args.standings_output), standings)
    write_csv(Path(args.priors_output), priors)
    write_csv(Path(args.mismatches_output), mismatches, fieldnames=MISMATCH_FIELDS)

    leader = standings[0] if standings else None
    runner_up = standings[1] if len(standings) > 1 else None
    if leader and runner_up:
        print(f"leader={leader['player_handle']} points={leader['points']} "
              f"lead={leader['points'] - runner_up['points']} over={runner_up['player_handle']}")
    print(f"rows={len(rows)} players={len(standings)} mismatches={len(mismatches)}")
    print(f"wrote {args.standings_output}, {args.priors_output}, {args.mismatches_output}")
    return 1 if mismatches else 0


if __name__ == "__main__":
    raise SystemExit(main())
