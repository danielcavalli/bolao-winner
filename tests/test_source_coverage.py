"""RFC §3 source-quality tiers + RFC §2 coverage gate (deterministic, no network).

All packets here are synthetic dicts shaped like ``build_packet`` output; nothing
hits the network or spawns a subprocess.
"""
from wcbolao.scout.source_quality import (
    CoverageStatus,
    SourceTier,
    TIER_POLICY,
    assign_tier,
    build_source_coverage_report,
    tier_can_support_fact,
    tier_can_support_availability_change,
    write_coverage_report,
)


# --------------------------------------------------------------------------- #
# synthetic packet helpers                                                    #
# --------------------------------------------------------------------------- #
def _src(i, url, stype, publisher="pub"):
    return {
        "id": i,
        "url": url,
        "publisher": publisher,
        "retrieved_at": "2026-06-16T00:00:00Z",
        "evidence": "note",
        "source_type": stype,
    }


def _market():
    return {
        "p_home": 0.55,
        "p_draw": 0.25,
        "p_away": 0.20,
        "p_over25": 0.52,
        "lambda_home": 1.6,
        "lambda_away": 0.9,
        "n_books_1x2": 5,
    }


def _full_packet():
    """A packet covering every required class -> should proceed."""
    return {
        "match_id": "2026-06-16-ARG-ALG",
        "input_sha256": "deadbeef",
        "teams": ["Argentina", "Algeria"],
        "market": _market(),
        "sources": [
            _src(0, "https://oddschecker.com/x", "odds_screen"),
            _src(1, "https://fifa.com/lineups", "official_lineup"),
            _src(2, "https://www.espn.com/report", "match_report"),
            _src(3, "https://fbref.com/stats", "stats_page"),
            _src(4, "https://example-blog.com/preview", "analyst_preview"),
        ],
        "team_context": {
            "home": {
                "coach_profile": {"name": "X"},
                "team_schema": {"formation": "4-3-3"},
                "play_patterns": ["high press"],
                "probable_lineup": {"xi": ["a"]},
                "availability": [{"player": "p", "status": "fit"}],
                "roster_continuity": [{"player": "p", "started": True}],
            },
            "away": {},
        },
    }


# --------------------------------------------------------------------------- #
# assign_tier                                                                  #
# --------------------------------------------------------------------------- #
def test_assign_tier_fifa_is_tier_1():
    s = _src(0, "https://www.fifa.com/tournaments/lineups", "official_lineup")
    assert assign_tier(s) is SourceTier.tier_1_primary


def test_assign_tier_official_lineup_type_is_tier_1():
    s = _src(0, "https://random-host.example/xi", "official_lineup")
    assert assign_tier(s) is SourceTier.tier_1_primary


def test_assign_tier_espn_and_bookmaker_are_tier_2():
    assert assign_tier(_src(0, "https://www.espn.com/m", "match_report")) is SourceTier.tier_2_data
    assert assign_tier(_src(1, "https://fbref.com/x", "stats_page")) is SourceTier.tier_2_data
    assert assign_tier(_src(2, "https://oddschecker.com/x", "odds_screen")) is SourceTier.tier_2_data
    # odds_screen / stats_page are tier_2 even on an unknown host
    assert assign_tier(_src(3, "https://unknown.example/odds", "odds_screen")) is SourceTier.tier_2_data


def test_assign_tier_reputable_report_is_tier_3():
    s = _src(0, "https://www.bbc.co.uk/sport/injury", "injury_report")
    assert assign_tier(s) is SourceTier.tier_3_reporting
    # match_report on an unknown reputable-ish host falls to tier_3 by type
    s2 = _src(1, "https://news.example/report", "match_report")
    assert assign_tier(s2) is SourceTier.tier_3_reporting


def test_assign_tier_analyst_preview_is_tier_4():
    s = _src(0, "https://news.example/preview", "analyst_preview")
    assert assign_tier(s) is SourceTier.tier_4_preview


def test_assign_tier_preview_blog_host_is_tier_4():
    s = _src(0, "https://tactical-blog.example/predicted-xi", "match_report")
    assert assign_tier(s) is SourceTier.tier_4_preview


def test_assign_tier_random_blog_is_tier_5():
    s = _src(0, "https://somerandomsite.example/page", "other")
    assert assign_tier(s) is SourceTier.tier_5_weak


def test_assign_tier_social_is_tier_5():
    s = _src(0, "https://twitter.com/someone/status/1", "other")
    assert assign_tier(s) is SourceTier.tier_5_weak


def test_assign_tier_garbage_input_is_tier_5():
    assert assign_tier({}) is SourceTier.tier_5_weak
    assert assign_tier({"url": None, "source_type": "???"}) is SourceTier.tier_5_weak


# --------------------------------------------------------------------------- #
# TIER_POLICY                                                                  #
# --------------------------------------------------------------------------- #
def test_tier_policy_fact_support():
    for t in (SourceTier.tier_1_primary, SourceTier.tier_2_data, SourceTier.tier_3_reporting):
        assert tier_can_support_fact(t) is True
    for t in (SourceTier.tier_4_preview, SourceTier.tier_5_weak):
        assert tier_can_support_fact(t) is False


def test_tier_policy_availability_change_floor_is_tier_3():
    assert tier_can_support_availability_change(SourceTier.tier_1_primary) is True
    assert tier_can_support_availability_change(SourceTier.tier_3_reporting) is True
    assert tier_can_support_availability_change(SourceTier.tier_4_preview) is False
    assert tier_can_support_availability_change(SourceTier.tier_5_weak) is False


def test_tier_policy_tactical_style_tier_3_to_4_small_caps():
    assert TIER_POLICY[SourceTier.tier_3_reporting]["supports_tactical_style"] is True
    assert TIER_POLICY[SourceTier.tier_4_preview]["supports_tactical_style"] is True
    # tier_4 is small-caps only
    assert TIER_POLICY[SourceTier.tier_4_preview]["cap_multiplier"] < 1.0
    # tier_5 -> low-confidence inference / unknown only, no cap
    assert TIER_POLICY[SourceTier.tier_5_weak].get("low_confidence_only") is True
    assert TIER_POLICY[SourceTier.tier_5_weak]["cap_multiplier"] == 0.0


# --------------------------------------------------------------------------- #
# coverage gate                                                               #
# --------------------------------------------------------------------------- #
def test_full_packet_proceeds():
    report = build_source_coverage_report(_full_packet(), standings={"settled": []})
    assert report["status"] == CoverageStatus.proceed.value
    assert report["missing_classes"] == []
    # every source carries an assigned tier
    assert len(report["source_tiers"]) == 5
    tiers = {st["tier"] for st in report["source_tiers"]}
    assert SourceTier.tier_1_primary.value in tiers


def test_packet_without_market_odds_is_blocked():
    p = _full_packet()
    # drop the odds source AND the market summary so the market class is absent
    p["sources"] = [s for s in p["sources"] if s["source_type"] != "odds_screen"]
    p.pop("market")
    report = build_source_coverage_report(p, standings={"settled": []})
    assert report["status"] == CoverageStatus.blocked.value
    assert "market_odds" in report["missing_high_impact"]
    assert report["classes"]["market_odds"]["present"] is False


def test_packet_missing_availability_is_blocked():
    p = _full_packet()
    p["sources"] = [
        s for s in p["sources"] if s["source_type"] not in ("official_lineup", "injury_report")
    ]
    p["team_context"] = {"home": {}, "away": {}}
    report = build_source_coverage_report(p)
    assert report["status"] == CoverageStatus.blocked.value
    assert "team_availability" in report["missing_high_impact"]


def test_packet_missing_soft_class_is_conditional():
    p = _full_packet()
    # high-impact classes intact; drop only contest state (no standings)
    report = build_source_coverage_report(p, standings=None)
    assert report["status"] == CoverageStatus.conditional_unknown.value
    assert "contest_state" in report["missing_classes"]
    assert report["missing_high_impact"] == []


def test_market_summary_alone_satisfies_market_class():
    p = _full_packet()
    # remove the odds_screen source but keep the market summary
    p["sources"] = [s for s in p["sources"] if s["source_type"] != "odds_screen"]
    report = build_source_coverage_report(p, standings={"settled": []})
    assert report["classes"]["market_odds"]["present"] is True
    assert report["status"] == CoverageStatus.proceed.value


def test_write_coverage_report_roundtrips(tmp_path):
    import json

    report = build_source_coverage_report(_full_packet(), standings={"settled": []})
    out = tmp_path / "nested" / "source-coverage-report.json"
    written = write_coverage_report(report, str(out))
    assert out.exists()
    reloaded = json.loads(out.read_text())
    assert reloaded["status"] == report["status"]
    assert written == str(out)
