"""Tests for wcbolao.data.codes: FIFA tri-code map + match_id parser."""
import pytest

from wcbolao.data.codes import TEAM_CODES, parse_match_id


def test_parse_por_drc():
    p = parse_match_id("2026-06-17-POR-DRC")
    assert p["date"] == "2026-06-17"
    assert p["home_code"] == "POR"
    assert p["away_code"] == "DRC"
    assert p["home_team"] == "Portugal"
    assert p["away_team"] == "DR Congo"


def test_cod_alias_is_dr_congo():
    # Both DRC and ISO COD must resolve to the same canonical name.
    assert TEAM_CODES["DRC"] == "DR Congo"
    assert TEAM_CODES["COD"] == "DR Congo"
    p = parse_match_id("2026-06-20-POR-COD")
    assert p["away_team"] == "DR Congo"


def test_common_field_codes_present():
    expected = {
        "POR": "Portugal",
        "FRA": "France",
        "SEN": "Senegal",
        "ARG": "Argentina",
        "ALG": "Algeria",
        "NOR": "Norway",
        "IRQ": "Iraq",
        "AUT": "Austria",
        "JOR": "Jordan",
        "IRN": "Iran",
        "NZL": "New Zealand",
        "BRA": "Brazil",
    }
    for code, name in expected.items():
        assert TEAM_CODES[code] == name


def test_unknown_code_yields_none_but_parse_succeeds():
    p = parse_match_id("2026-06-18-XYZ-POR")
    assert p["date"] == "2026-06-18"
    assert p["home_code"] == "XYZ"
    assert p["home_team"] is None          # unknown -> None
    assert p["away_team"] == "Portugal"    # known still resolves


def test_two_letter_code_tolerated():
    p = parse_match_id("2026-06-18-US-NZ")
    assert p["home_code"] == "US"
    assert p["away_code"] == "NZ"
    assert p["home_team"] == "United States"
    assert p["away_team"] == "New Zealand"


def test_case_and_whitespace_tolerant():
    p = parse_match_id("  2026-06-17-por-drc  ")
    assert p["home_team"] == "Portugal"
    assert p["away_team"] == "DR Congo"
    assert p["home_code"] == "POR"


def test_codes_resolve_to_existing_dataset_names():
    # Names must line up with wcbolao.data.matches so the loader overlay matches.
    from wcbolao.data.matches import TEAM

    for code in ("FRA", "SEN", "ARG", "ALG", "NOR", "IRQ", "AUT", "JOR", "IRN", "NZL"):
        assert TEAM_CODES[code] in TEAM


def test_invalid_format_raises():
    with pytest.raises(ValueError):
        parse_match_id("2026-06-17-POR")          # missing away code
    with pytest.raises(ValueError):
        parse_match_id("not-a-match-id")
    with pytest.raises(ValueError):
        parse_match_id("2026-6-7-POR-DRC")        # non-zero-padded date
