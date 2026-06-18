#!/usr/bin/env python3
"""Tests for the contest optimizer over a learned field (RFC 6 + 7)."""
from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pytest

from wcbolao.data.matches import MATCHES

# Self-contained: learn the field from the committed synthetic sample, not the
# (gitignored) private pool CSV.
SAMPLE_CSV = str(Path(__file__).parent.parent / "examples" / "sample_predictions.csv")
from wcbolao.market.engine import (consensus_targets, fit_dc, fit_bp,
                                   dc_matrix, bp_matrix)
from wcbolao.contest.optimizer import (
    learn_field, sample_opponent_card, optimize, current_state, G, GG, _dec,
)

SLATE = [
    "Iran vs New Zealand",
    "France vs Senegal",
    "Iraq vs Norway",
    "Argentina vs Algeria",
    "Austria vs Jordan",
]


def _build_matrices(keys):
    mats = {}
    for k in keys:
        m = MATCHES[k]
        tgt = consensus_targets(m["x12"], m["ou25"])
        lh, la, rho, _ = fit_dc(tgt)
        l1, l2, l3, _ = fit_bp(tgt)
        M = 0.5 * (dc_matrix(lh, la, rho) + bp_matrix(l1, l2, l3))
        mats[k] = M / M.sum()
    return mats


@pytest.fixture(scope="module")
def state():
    standings, priors = current_state(SAMPLE_CSV, user_handle="@you")
    return standings, priors


@pytest.fixture(scope="module")
def matrices():
    return _build_matrices(SLATE)


def test_learn_field_one_model_per_non_user(state):
    _standings, priors = state
    models = learn_field(priors)
    # 8 players, exclude the user => 7 opponents
    assert len(models) == 7
    assert "@you" not in models
    for h, m in models.items():
        assert m["grid"].shape == (GG,)
        assert m["grid"].sum() == pytest.approx(1.0, abs=1e-9)
        assert np.all(m["grid"] >= 0)
        assert m["draw_rate"] + m["home_rate"] + m["away_rate"] == pytest.approx(1.0, abs=1e-6)


def test_sample_opponent_card_plausible(state, matrices):
    _standings, priors = state
    models = learn_field(priors)
    rng = np.random.default_rng(0)
    h = next(iter(models))
    card = sample_opponent_card(models[h], SLATE, matrices, rng)
    assert set(card.keys()) == set(SLATE)
    for k, (a, b) in card.items():
        assert 0 <= a < G and 0 <= b < G
        # sampled scoreline must carry non-negligible posterior mass
        assert matrices[k][a, b] > 0


def test_optimize_ev_one_pick_per_match(state, matrices):
    standings, priors = state
    res = optimize("ev", SLATE, matrices, priors, standings, n_sims=1500, seed=1)
    assert res["mode"] == "ev"
    assert set(res["card"].keys()) == set(SLATE)
    for k, pick in res["card"].items():
        assert isinstance(pick, tuple) and len(pick) == 2
    assert len(res["per_match"]) == len(SLATE)
    assert res["ev_total"] > 0


def test_optimize_leader_prob_in_range(state, matrices):
    standings, priors = state
    res = optimize("leader", SLATE, matrices, priors, standings, n_sims=1500, seed=2)
    assert 0.0 <= res["p_keep_lead"] <= 1.0
    assert 0.0 <= res["p_first"] <= 1.0
    assert set(res["card"].keys()) == set(SLATE)


def test_optimize_catchup_prob_in_range(state, matrices):
    standings, priors = state
    res = optimize("catchup", SLATE, matrices, priors, standings, n_sims=1500, seed=3)
    assert 0.0 <= res["p_first"] <= 1.0


def test_huge_lead_keeps_lead(state, matrices):
    _standings, priors = state
    # synthetic standings: the user is impossibly far ahead.
    standings = [
        {"player_handle": "@you", "player_display_name": "You", "points": 100000, "matches": 16},
        {"player_handle": "@rival", "player_display_name": "Rival", "points": 10, "matches": 16},
    ]
    res = optimize("leader", SLATE, matrices, priors, standings, n_sims=1000, seed=4)
    assert res["p_keep_lead"] == pytest.approx(1.0, abs=1e-9)


def test_unknown_mode_raises(state, matrices):
    standings, priors = state
    with pytest.raises(ValueError):
        optimize("bogus", SLATE, matrices, priors, standings, n_sims=10)
