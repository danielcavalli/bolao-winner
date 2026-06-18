"""RFC Acceptance: ingest pool predictions and reproduce standings.

Runs against the committed SYNTHETIC sample (examples/sample_predictions.csv) so
the suite is self-contained — no private pool data required.
"""
from pathlib import Path
from wcbolao.contest.opponents import load_rows, build_outputs

CSV = Path(__file__).parent.parent / "examples" / "sample_predictions.csv"


def test_standings_reproduced_and_priors_for_all_players():
    rows = load_rows(CSV)
    standings, priors, mismatches = build_outputs(rows, "@you")

    # the sample is designed so @you leads the 8-player pool
    assert standings[0]["player_handle"] == "@you"
    assert standings[0]["points"] == 112
    assert standings[1]["player_handle"] == "@diego"
    assert standings[0]["points"] - standings[1]["points"] == 32

    # one prior row per player, with the learned tendency features present
    assert len(priors) == 8
    for pr in priors:
        for feat in ("draw_pick_rate", "exact_hit_rate", "avg_pred_total_goals"):
            assert feat in pr

    # the sample's recorded points match the scoring rules exactly (no mismatches)
    assert mismatches == []
