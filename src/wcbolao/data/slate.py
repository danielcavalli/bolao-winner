"""Resolve the upcoming slate and EXCLUDE already-settled matches (RFC section 7).

A match in the predictions CSV that has an actual score is settled state: it
updates standings/priors but must NOT remain in the future optimization slate.
Team names differ by language (English in MATCHES, Portuguese in the pool CSV),
so matching is done on accent-stripped canonical aliases, not raw strings — this
is what previously let the settled Iran 2-2 New Zealand leak in as a live pick.
"""
from __future__ import annotations
import unicodedata
from pathlib import Path

import yaml

from wcbolao.data.matches import MATCHES
from wcbolao.data.predictions import load_predictions

# canonical alias map (English <-> Portuguese). Extend as new teams appear.
_ALIASES = {
    "iran": "iran", "ira": "iran",
    "new zealand": "new_zealand", "nova zelandia": "new_zealand", "nz": "new_zealand",
    "france": "france", "franca": "france",
    "senegal": "senegal",
    "iraq": "iraq", "iraque": "iraq",
    "norway": "norway", "noruega": "norway",
    "argentina": "argentina",
    "algeria": "algeria", "argelia": "algeria",
    "austria": "austria",
    "jordan": "jordan", "jordania": "jordan",
    "mexico": "mexico", "south africa": "south_africa", "africa do sul": "south_africa",
}


def _strip(s: str) -> str:
    n = unicodedata.normalize("NFD", s or "")
    return "".join(c for c in n if unicodedata.category(c) != "Mn").lower().strip()


def canon(name: str) -> str:
    s = _strip(name)
    return _ALIASES.get(s, s.replace(" ", "_"))


def load_slate_entries(slate_path: str) -> list[dict]:
    spec = yaml.safe_load(Path(slate_path).read_text())
    out = []
    for m in spec.get("matches", []):
        key = m.get("key")
        if key in MATCHES:
            out.append({
                "match_id": m.get("match_id", key), "key": key,
                "kickoff_et": m.get("kickoff_et", ""),
                "teams": list(MATCHES[key]["teams"]),
            })
    return out


def settled_results(rows) -> dict:
    """frozenset({canon home, canon away}) -> {actual:(h,a), match_no, date}."""
    res = {}
    for r in rows:
        if not r.get("actual_score"):
            continue
        try:
            ah, aa = int(r["actual_home_goals"]), int(r["actual_away_goals"])
        except (KeyError, ValueError):
            continue
        pair = frozenset({canon(r["home_team"]), canon(r["away_team"])})
        res[pair] = {"actual": (ah, aa), "match_no": r.get("match_no"),
                     "date": r.get("match_datetime", "")}
    return res


def split_slate(entries, rows):
    """-> (upcoming, settled); settled entries carry an 'actual' field."""
    settled_map = settled_results(rows)
    upcoming, settled = [], []
    for e in entries:
        pair = frozenset({canon(t) for t in e["teams"]})
        if pair in settled_map:
            settled.append({**e, **settled_map[pair]})
        else:
            upcoming.append(e)
    return upcoming, settled


def upcoming_slate(slate_path: str, predictions_path: str | None = None):
    rows = load_predictions(predictions_path) if predictions_path else load_predictions()
    return split_slate(load_slate_entries(slate_path), rows)
