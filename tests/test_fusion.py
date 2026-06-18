"""Tests for wcbolao.market.fusion (RFC section 5 probability fusion)."""
import numpy as np
import pytest

from wcbolao.market.fusion import (
    market_only_matrix,
    posterior_samples,
    fuse,
    _adjust,
)

KEY = "France vs Senegal"
N = 120  # modest for test runtime


def _is_prob_matrix(M):
    assert M.ndim == 2 and M.shape[0] == M.shape[1]
    assert np.all(M >= -1e-12)
    assert abs(M.sum() - 1.0) < 1e-6


def test_market_only_is_probability_matrix():
    M = market_only_matrix(KEY)
    _is_prob_matrix(M)


def test_posterior_mean_is_probability_matrix():
    f = fuse(KEY, n=N)
    _is_prob_matrix(f["market_only"])
    _is_prob_matrix(f["posterior_mean"])
    assert f["n"] == N


def test_posterior_samples_shape_and_normalised():
    S = posterior_samples(KEY, n=N, seed=0)
    assert S.shape == (N, market_only_matrix(KEY).shape[0], market_only_matrix(KEY).shape[1])
    assert np.all(S >= -1e-12)
    sums = S.reshape(N, -1).sum(axis=1)
    assert np.allclose(sums, 1.0, atol=1e-6)


def test_posterior_samples_deterministic_with_seed():
    a = posterior_samples(KEY, n=40, seed=7)
    b = posterior_samples(KEY, n=40, seed=7)
    assert np.array_equal(a, b)


def test_ci_brackets_mean_for_draw():
    f = fuse(KEY, n=N)
    lo, hi = f["ci"]["P_draw"]
    mean_draw = float(np.trace(f["posterior_mean"]))
    assert lo <= mean_draw <= hi
    assert lo <= hi


def test_positive_draw_delta_raises_draw_probability():
    base = fuse(KEY, n=N)
    nudged = fuse(KEY, scout_deltas={"draw_mass": 0.06}, n=N)
    p_base = float(np.trace(base["posterior_mean"]))
    p_nudge = float(np.trace(nudged["posterior_mean"]))
    assert p_nudge > p_base


def test_adjust_preserves_normalisation_and_inflates_draw():
    M = market_only_matrix(KEY)
    A = _adjust(M, d_infl=1.45, fade=0.12)
    _is_prob_matrix(A)
    # inflation (d_infl > 1) should not reduce draw mass
    assert np.trace(A) >= np.trace(M) - 1e-9
