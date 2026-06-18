"""The bolao scoring rule, pinned (RFC 'Scoring Rules'). Single source of truth."""
from wcbolao.scoring import points


def test_exact_score():
    assert points((2, 1), (2, 1)) == 25


def test_winner_plus_winner_goals():
    assert points((3, 0), (3, 1)) == 18      # home win, winner scored 3 both, not exact


def test_goal_difference():
    assert points((2, 0), (3, 1)) == 15      # +2 both, winner goals differ


def test_losers_goals():
    assert points((4, 1), (3, 1)) == 12      # loser scored 1 both; winner & GD differ


def test_correct_winner_only():
    assert points((1, 0), (3, 1)) == 10


def test_wrong_result_scores_zero():
    assert points((2, 1), (1, 1)) == 0       # picked home win, was a draw


def test_nonexact_draw_is_goal_difference_tier():
    assert points((1, 1), (2, 2)) == 15      # correct draw, GD == 0


def test_draw_pick_vs_decisive_is_zero():
    assert points((1, 1), (2, 1)) == 0
