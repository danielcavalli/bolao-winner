"""RFC §14 deterministic cap enforcement tests (offline; no subprocess/network)."""
from __future__ import annotations

import math

import pytest

from wcbolao.scout.caps import (
    SourceTier,
    compute_deterministic_cap,
    enforce_adjustment,
)
from wcbolao.scout.contracts import ADJ_CAPS, SourceType


# --------------------------------------------------------------------------- #
# compute_deterministic_cap                                                   #
# --------------------------------------------------------------------------- #
def test_tier1_injury_evidence_permits_larger_xg_cap():
    cap = compute_deterministic_cap(
        "home_xg", [SourceTier.tier_1_primary], market_known=False
    )
    assert cap == ADJ_CAPS[SourceType.official_lineup]["xg"]  # the larger cap, 0.25
    assert cap > ADJ_CAPS[SourceType.analyst_preview]["xg"]


def test_tier4_preview_only_gets_small_cap():
    cap = compute_deterministic_cap(
        "home_xg", [SourceTier.tier_4_preview], market_known=False
    )
    assert cap == ADJ_CAPS[SourceType.analyst_preview]["xg"]  # small cap, 0.10
    assert cap < ADJ_CAPS[SourceType.official_lineup]["xg"]


def test_tier5_weak_earns_zero():
    assert compute_deterministic_cap(
        "home_xg", [SourceTier.tier_5_weak], market_known=False
    ) == 0.0


def test_no_supporting_tier_earns_zero():
    assert compute_deterministic_cap("home_xg", [], market_known=False) == 0.0


def test_market_known_earns_zero_even_with_tier1():
    assert compute_deterministic_cap(
        "home_xg", [SourceTier.tier_1_primary], market_known=True
    ) == 0.0


def test_best_tier_wins_when_mixed_support():
    cap = compute_deterministic_cap(
        "away_xg",
        [SourceTier.tier_5_weak, SourceTier.tier_1_primary, SourceTier.tier_4_preview],
        market_known=False,
    )
    assert cap == ADJ_CAPS[SourceType.official_lineup]["xg"]


def test_draw_mass_uses_draw_axis():
    cap = compute_deterministic_cap(
        "draw_mass", [SourceTier.tier_1_primary], market_known=False
    )
    assert cap == ADJ_CAPS[SourceType.official_lineup]["draw_pp"]
    # draw axis magnitudes are smaller than the xG axis
    assert cap < ADJ_CAPS[SourceType.official_lineup]["xg"]


def test_tier_strings_accepted_like_enum():
    cap_enum = compute_deterministic_cap(
        "home_xg", [SourceTier.tier_3_reporting], market_known=False
    )
    cap_str = compute_deterministic_cap(
        "home_xg", ["tier_3_reporting"], market_known=False
    )
    assert cap_enum == cap_str == ADJ_CAPS[SourceType.match_report]["xg"]


# --------------------------------------------------------------------------- #
# enforce_adjustment                                                          #
# --------------------------------------------------------------------------- #
def test_tier4_support_clips_to_small_deterministic_cap():
    # value 0.20 declared_cap 0.25 but only tier_4 support -> clipped to 0.10.
    claim = {"target": "home_xg", "value": 0.20, "cap": 0.25, "confidence": 0.9}
    out = enforce_adjustment(claim, [SourceTier.tier_4_preview])
    assert out["declared_value"] == 0.20
    assert out["declared_cap"] == 0.25
    assert out["deterministic_cap"] == ADJ_CAPS[SourceType.analyst_preview]["xg"]
    assert out["accepted_value"] == ADJ_CAPS[SourceType.analyst_preview]["xg"]  # 0.10
    assert out["accepted_value"] < out["declared_value"]


def test_market_known_forces_zero_accepted_value():
    claim = {
        "target": "home_xg",
        "value": 0.20,
        "cap": 0.25,
        "confidence": 1.0,
        "market_known": True,
    }
    out = enforce_adjustment(claim, [SourceTier.tier_1_primary])
    assert out["accepted_value"] == 0.0
    assert out["market_known"] is True
    assert out["confidence_factor"] == 0.0


def test_tier1_injury_evidence_permits_larger_cap_on_home_xg():
    claim = {"target": "home_xg", "value": 0.22, "cap": 0.25, "confidence": 0.95}
    out = enforce_adjustment(claim, [SourceTier.tier_1_primary])
    # full 0.22 survives because deterministic cap is 0.25
    assert out["deterministic_cap"] == 0.25
    assert out["accepted_value"] == pytest.approx(0.22)
    assert out["confidence_factor"] > 0.0


def test_accepted_value_never_exceeds_deterministic_cap():
    for tier in SourceTier:
        for value in (-0.9, -0.2, 0.0, 0.13, 0.5, 1.0):
            for cap in (None, 0.05, 0.25, 0.9):
                claim = {"target": "away_xg", "value": value, "cap": cap}
                out = enforce_adjustment(claim, [tier])
                assert abs(out["accepted_value"]) <= out["deterministic_cap"] + 1e-9
                if cap is not None:
                    assert abs(out["accepted_value"]) <= abs(cap) + 1e-9


def test_negative_value_clipped_symmetrically():
    claim = {"target": "home_xg", "value": -0.40, "cap": 0.25}
    out = enforce_adjustment(claim, [SourceTier.tier_1_primary])
    assert out["accepted_value"] == pytest.approx(-0.25)


def test_declared_cap_none_bounded_by_deterministic_cap():
    claim = {"target": "home_xg", "value": 0.50}  # no declared cap
    out = enforce_adjustment(claim, [SourceTier.tier_3_reporting])
    assert out["declared_cap"] is None
    assert out["accepted_value"] == pytest.approx(
        ADJ_CAPS[SourceType.match_report]["xg"]
    )


def test_weak_support_zeroes_value_and_confidence():
    claim = {"target": "home_xg", "value": 0.10, "cap": 0.10, "confidence": 0.9}
    out = enforce_adjustment(claim, [SourceTier.tier_5_weak])
    assert out["deterministic_cap"] == 0.0
    assert out["accepted_value"] == 0.0
    assert out["confidence_factor"] == 0.0


def test_confidence_downweighted_by_weak_tier_even_when_value_survives():
    # tier_4 ceiling (0.5) is below the model's declared 0.9 -> downweighted.
    claim = {"target": "home_xg", "value": 0.05, "cap": 0.10, "confidence": 0.9}
    out = enforce_adjustment(claim, [SourceTier.tier_4_preview])
    assert out["accepted_value"] == pytest.approx(0.05)
    assert out["confidence_factor"] == pytest.approx(0.5)


def test_output_record_shape():
    claim = {"target": "home_xg", "value": 0.05, "cap": 0.10, "confidence": 0.8}
    out = enforce_adjustment(claim, [SourceTier.tier_2_data])
    assert set(out) == {
        "target",
        "declared_value",
        "declared_cap",
        "deterministic_cap",
        "accepted_value",
        "confidence_factor",
        "market_known",
    }
    assert 0.0 <= out["confidence_factor"] <= 1.0
    assert not math.isnan(out["accepted_value"])
