# Examples

Synthetic sample data so the strategy code and tests run without any private pool data.

## `sample_predictions.csv`

A **fully fictional** 8-player pool over 5 fictional matches (players `@you`, `@rival`,
`@carla`, …; teams "Lions", "Eagles", …). It has the same columns as a real pool export:

```
match_no, match_datetime, home_code, home_team, away_code, away_team,
actual_home_goals, actual_away_goals, actual_score,
player_display_name, player_handle, pred_home_goals, pred_away_goals,
prediction, points
```

The `points` column is computed by the project's own scoring rules
(`wcbolao.scoring.points`), so the file has zero scoring mismatches and deterministic
standings (`@you` leads with 112, +32 over `@rival`). The contest tests
(`tests/test_opponents.py`, `tests/test_optimizer.py`) load this file directly.

### Try it

```bash
# learn opponent priors + standings from the sample
python -m wcbolao opponents --input examples/sample_predictions.csv --user-handle @you

# or copy it into the (gitignored) data dir the make targets expect
mkdir -p data/predictions
cp examples/sample_predictions.csv data/predictions/match_predictions_all_players.csv
```

To use your own pool, replace the CSV with your real export (kept under the gitignored
`data/`) and set `BOLAO_USER_HANDLE` to your handle.
