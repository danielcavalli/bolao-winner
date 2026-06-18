"""
FIFA 3-letter team-code -> team-name map for the World Cup 2026 field.

Used by the turnkey per-match pipeline to turn a match_id like
'2026-06-17-POR-DRC' into resolvable team names BEFORE the fixture-acquisition
agent runs. Codes are the standard FIFA tri-codes plus common aliases/variants
(e.g. POR->Portugal, both DRC and COD -> 'DR Congo', ALG->Algeria).

Names here MUST match the keys/labels used by wcbolao.data.matches (TEAM / MATCHES)
wherever those teams already exist (e.g. 'New Zealand', 'DR Congo'), so the loader
overlay lines up with the existing engine.

If a code is unknown, parse_match_id resolves the name to None and leaves it to
the fixture-acquisition agent to determine the true team.
"""

from __future__ import annotations

import re
from typing import Dict, Optional


# code (UPPER) -> canonical team name.
# Covers the WC2026 field plus aliases. Multiple codes may map to one name.
TEAM_CODES: Dict[str, str] = {
    # ---- Hosts ----
    "USA": "United States",
    "MEX": "Mexico",
    "CAN": "Canada",

    # ---- UEFA ----
    "POR": "Portugal",
    "FRA": "France",
    "ESP": "Spain",
    "ENG": "England",
    "GER": "Germany",
    "DEU": "Germany",          # ISO alpha-3 alias
    "NED": "Netherlands",
    "NLD": "Netherlands",      # ISO alpha-3 alias
    "HOL": "Netherlands",      # legacy "Holland" alias
    "BEL": "Belgium",
    "ITA": "Italy",
    "CRO": "Croatia",
    "SUI": "Switzerland",
    "SWI": "Switzerland",
    "AUT": "Austria",
    "NOR": "Norway",
    "DEN": "Denmark",
    "DNK": "Denmark",          # ISO alpha-3 alias
    "SWE": "Sweden",
    "POL": "Poland",
    "SRB": "Serbia",
    "TUR": "Turkey",
    "TUR2": "Turkey",
    "TUE": "Turkey",
    "UKR": "Ukraine",
    "SCO": "Scotland",
    "WAL": "Wales",
    "CZE": "Czechia",
    "SVK": "Slovakia",
    "SVN": "Slovenia",
    "HUN": "Hungary",
    "ROU": "Romania",
    "ROM": "Romania",          # legacy IOC-style alias
    "GRE": "Greece",
    "IRL": "Republic of Ireland",
    "ISL": "Iceland",
    "FIN": "Finland",
    "ALB": "Albania",
    "BIH": "Bosnia and Herzegovina",
    "GEO": "Georgia",
    "RUS": "Russia",

    # ---- CONMEBOL ----
    "ARG": "Argentina",
    "BRA": "Brazil",
    "URU": "Uruguay",
    "URY": "Uruguay",          # ISO alpha-3 alias
    "COL": "Colombia",
    "ECU": "Ecuador",
    "PAR": "Paraguay",
    "PRY": "Paraguay",         # ISO alpha-3 alias
    "PER": "Peru",
    "CHI": "Chile",
    "CHL": "Chile",            # ISO alpha-3 alias
    "VEN": "Venezuela",
    "BOL": "Bolivia",

    # ---- CONCACAF ----
    "CRC": "Costa Rica",
    "PAN": "Panama",
    "HON": "Honduras",
    "HND": "Honduras",         # ISO alpha-3 alias
    "JAM": "Jamaica",
    "SLV": "El Salvador",
    "GUA": "Guatemala",
    "HAI": "Haiti",
    "HTI": "Haiti",            # ISO alpha-3 alias
    "TRI": "Trinidad and Tobago",
    "CUW": "Curacao",
    "CUR": "Curacao",
    "SUR": "Suriname",

    # ---- CAF ----
    "SEN": "Senegal",
    "MAR": "Morocco",
    "MOR": "Morocco",          # common informal alias
    "EGY": "Egypt",
    "TUN": "Tunisia",
    "ALG": "Algeria",
    "DZA": "Algeria",          # ISO alpha-3 alias
    "NGA": "Nigeria",
    "NIG": "Nigeria",          # ambiguous-but-common; Niger is rare in this field
    "GHA": "Ghana",
    "CIV": "Ivory Coast",
    "CMR": "Cameroon",
    "RSA": "South Africa",
    "ZAF": "South Africa",     # ISO alpha-3 alias
    "MLI": "Mali",
    "DRC": "DR Congo",
    "COD": "DR Congo",         # ISO alpha-3 (Congo, Dem. Rep.)
    "CGO": "Congo",            # Congo-Brazzaville (distinct nation)
    "CPV": "Cape Verde",
    "CIN": "Ivory Coast",      # informal alias seen in some feeds (Cote d'Ivoire)
    "ANG": "Angola",
    "GAB": "Gabon",
    "GUI": "Guinea",
    "BFA": "Burkina Faso",
    "ZAM": "Zambia",
    "UGA": "Uganda",
    "BEN": "Benin",
    "GAM": "Gambia",
    "MTN": "Mauritania",

    # ---- AFC ----
    "JPN": "Japan",
    "KOR": "South Korea",
    "AUS": "Australia",
    "IRN": "Iran",
    "IRR": "Iran",
    "IRQ": "Iraq",
    "KSA": "Saudi Arabia",
    "SAU": "Saudi Arabia",     # ISO alpha-3 alias
    "QAT": "Qatar",
    "UAE": "United Arab Emirates",
    "JOR": "Jordan",
    "UZB": "Uzbekistan",
    "OMA": "Oman",
    "OMN": "Oman",             # ISO alpha-3 alias
    "BHR": "Bahrain",
    "PRK": "North Korea",
    "CHN": "China",
    "IDN": "Indonesia",
    "INA": "Indonesia",        # legacy IOC-style alias
    "VIE": "Vietnam",
    "VNM": "Vietnam",          # ISO alpha-3 alias
    "THA": "Thailand",
    "IND": "India",

    # ---- OFC ----
    "NZL": "New Zealand",
    "NCL": "New Caledonia",
    "FIJ": "Fiji",
    "SOL": "Solomon Islands",
}


# Reverse-style canonical aliasing for two-letter / loose codes that appear in
# informal feeds. These are deliberately conservative: only unambiguous ones.
_SHORT_CODES: Dict[str, str] = {
    "US": "United States",
    "UK": "England",       # informal; UK football usually means England
    "NZ": "New Zealand",
    "SA": "South Africa",
    "UAE": "United Arab Emirates",
}


def _resolve_code(code: Optional[str]) -> Optional[str]:
    """Resolve a single team code to a name, or None if unknown.

    Tolerant of 2-3 letter codes and surrounding whitespace/case.
    """
    if not code:
        return None
    c = code.strip().upper()
    if not c:
        return None
    if c in TEAM_CODES:
        return TEAM_CODES[c]
    if c in _SHORT_CODES:
        return _SHORT_CODES[c]
    return None


# match_id format: 'YYYY-MM-DD-HHH-AAA' where HHH/AAA are 2-3 letter team codes.
_MATCH_RE = re.compile(
    r"^\s*(?P<date>\d{4}-\d{2}-\d{2})-(?P<home>[A-Za-z]{2,3})-(?P<away>[A-Za-z]{2,3})\s*$"
)


def parse_match_id(match_id: str) -> Dict[str, Optional[str]]:
    """Parse a match_id like '2026-06-17-POR-DRC'.

    Returns a dict::

        {
            "date": "2026-06-17",
            "home_code": "POR",
            "away_code": "DRC",
            "home_team": "Portugal",
            "away_team": "DR Congo",
        }

    Codes are resolved via TEAM_CODES (case/whitespace tolerant, 2-3 letters).
    An unknown code yields a None team name but the parse still succeeds, so the
    fixture-acquisition agent can resolve the true team downstream.

    Raises ValueError only when the structural format is invalid (so the caller
    can distinguish "bad id" from "unknown team").
    """
    if not isinstance(match_id, str):
        raise ValueError(f"match_id must be a string, got {type(match_id).__name__}")

    m = _MATCH_RE.match(match_id)
    if not m:
        raise ValueError(
            f"invalid match_id {match_id!r}; expected 'YYYY-MM-DD-HHH-AAA'"
        )

    home_code = m.group("home").upper()
    away_code = m.group("away").upper()

    return {
        "date": m.group("date"),
        "home_code": home_code,
        "away_code": away_code,
        "home_team": _resolve_code(home_code),
        "away_team": _resolve_code(away_code),
    }
