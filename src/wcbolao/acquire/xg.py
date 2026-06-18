"""DETERMINISTIC, FREE per-match xG for national-team matches.

Why this module exists
----------------------
``match_lineup_context`` rows need real ``xg_for`` / ``xg_against``. The web agent
used to be told to write ``0.0`` when it could not find xG — a fabrication smell
(a completed match almost never has a true 0.0 xG), and Wikipedia (the agent's
usual recent-form source) carries NO xG at all. As of ~Jan 2026 the old free xG
source (FBref/Understat via Opta) was stripped, so the agent has no clean page to
read xG from anyway. See ``docs/DATA_SOURCES.md``.

This module backfills REAL xG deterministically from two FREE sources, with NO
LLM in the loop (so there is nothing to fabricate):

  * **ESPN hidden API** (``site.api.espn.com``) — live + recent national-team
    matches, incl. WC2026. The match ``summary`` endpoint exposes ``expectedGoals``.
    This is the practical path for WC2026 recent form (friendlies/qualifiers/WC).
  * **StatsBomb Open Data** (``github.com/statsbomb/open-data``) — per-shot xG for
    HISTORICAL national-team tournaments (men's WC 2022/2018, Euro 2024/2020, Copa
    2024, AFCON 2023, Women's WC 2023). Team xG = sum of that team's shot xG. Used
    as priors for those tournaments; it does NOT contain WC2026 or recent friendlies.

Everything network-touching goes through an injected ``get`` callable
(``url -> parsed JSON``) so tests never hit the network — the same dependency-
injection contract the rest of ``wcbolao.acquire`` uses. The default getter is a
tiny ``urllib`` JSON fetch.

Honesty contract: if no real xG can be sourced, the value is left as ``None``
(never 0.0), and a note explains why. A backfilled value always carries the source
URL it came from in the row's ``source_ids``.
"""
from __future__ import annotations

import json
import re
import urllib.request
from typing import Any, Callable, Optional

# url -> parsed JSON (dict/list). Injected so tests stay offline.
JsonGetter = Callable[[str], Any]

ESPN_SOCCER_BASE = "https://site.api.espn.com/apis/site/v2/sports/soccer"

# ESPN "league" slugs that carry national-team matches. Only ``fifa.world`` is
# web-verified for WC2026; the others are the conventional ESPN slugs for the
# competitions a team's recent form is drawn from. A wrong/empty slug just yields
# no event (the fetch is swallowed per-league), so listing extras is low-risk.
ESPN_NT_LEAGUES: tuple[str, ...] = (
    "fifa.world",        # FIFA World Cup (verified live for 2026)
    "fifa.friendly",     # international friendlies
    "fifa.worldq.conmebol", "fifa.worldq.uefa", "fifa.worldq.concacaf",
    "fifa.worldq.afc", "fifa.worldq.caf", "fifa.worldq.ofc",
    "fifa.nations",      # UEFA Nations League
)

STATSBOMB_BASE = "https://raw.githubusercontent.com/statsbomb/open-data/master/data"

DEFAULT_TIMEOUT = 20


# --------------------------------------------------------------------------- #
# default getter
# --------------------------------------------------------------------------- #
def http_get_json(url: str, timeout: int = DEFAULT_TIMEOUT) -> Any:
    """Fetch ``url`` and parse JSON. The default :data:`JsonGetter`.

    Sends a browser-ish User-Agent (some hosts 403 the python-urllib default).
    Raises on network / decode error — callers swallow per-source so one dead
    endpoint never aborts a backfill.
    """
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (wcbolao)"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310 (trusted hosts)
        return json.loads(resp.read().decode("utf-8"))


# --------------------------------------------------------------------------- #
# name normalization / matching
# --------------------------------------------------------------------------- #
_NORM_RE = re.compile(r"[^a-z0-9]+")


def _norm(name: str) -> str:
    return _NORM_RE.sub(" ", (name or "").strip().lower()).strip()


def _competitor_names(comp: dict) -> list[str]:
    """All name spellings ESPN gives for a competitor's team (for fuzzy matching)."""
    team = comp.get("team", {}) if isinstance(comp, dict) else {}
    out = []
    for key in ("displayName", "shortDisplayName", "name", "location", "abbreviation"):
        v = team.get(key)
        if v:
            out.append(_norm(str(v)))
    return out


def _competitor_matches(comp: dict, want: str) -> bool:
    """True if ESPN competitor ``comp`` is the team ``want`` (normalized, lenient)."""
    w = _norm(want)
    if not w:
        return False
    for n in _competitor_names(comp):
        if n == w or (len(w) >= 4 and (w in n or n in w)):
            return True
    return False


# --------------------------------------------------------------------------- #
# ESPN xG
# --------------------------------------------------------------------------- #
def _find_xg_in_stats(stats: Any) -> Optional[float]:
    """Pull an xG value out of an ESPN team ``statistics`` list, or None.

    ESPN labels the stat ``expectedGoals`` (sometimes shown as ``xG``). We check
    the common key fields case-insensitively and read ``displayValue``/``value``.
    """
    if not isinstance(stats, list):
        return None
    for s in stats:
        if not isinstance(s, dict):
            continue
        labels = [str(s.get(k, "")).lower() for k in
                  ("name", "abbreviation", "label", "displayName")]
        if any(l in ("expectedgoals", "xg") for l in labels):
            raw = s.get("displayValue", s.get("value"))
            try:
                return float(str(raw).strip())
            except (TypeError, ValueError):
                return None
    return None


def _team_id(comp_or_block: dict) -> Optional[str]:
    team = comp_or_block.get("team", {}) if isinstance(comp_or_block, dict) else {}
    tid = team.get("id")
    return str(tid) if tid is not None else None


def _sum_player_xg(summary: dict, team_id: Optional[str], team_name_norm: str) -> Optional[float]:
    """Fallback: sum athlete-level expectedGoals for one team from boxscore.players."""
    players = (summary.get("boxscore", {}) or {}).get("players")
    if not isinstance(players, list):
        return None
    for block in players:
        if not isinstance(block, dict):
            continue
        bid = _team_id(block)
        names = _competitor_names(block)
        if not ((team_id and bid == team_id) or (team_name_norm and team_name_norm in names)):
            continue
        # block.statistics: list of stat groups, each with keys[]/labels[] + athletes[]
        total = 0.0
        found = False
        for group in block.get("statistics", []) or []:
            keys = [str(k).lower() for k in group.get("keys", [])] or \
                   [str(k).lower() for k in group.get("labels", [])]
            try:
                idx = next(i for i, k in enumerate(keys) if k in ("expectedgoals", "xg"))
            except StopIteration:
                continue
            for ath in group.get("athletes", []) or []:
                vals = ath.get("stats", [])
                if idx < len(vals):
                    try:
                        total += float(str(vals[idx]).strip())
                        found = True
                    except (TypeError, ValueError):
                        pass
        if found:
            return round(total, 3)
    return None


def parse_espn_summary_xg(summary: dict, subj: dict, opp: dict) -> Optional[dict]:
    """Extract ``{xg_for, xg_against}`` for the subject team from an ESPN summary.

    ``subj`` / ``opp`` are the scoreboard *competitor* dicts (carry team id + names).
    Tries team-level ``expectedGoals`` first, then an athlete-level sum. Returns
    None unless BOTH sides' xG are found (a half-filled row would be misleading).
    """
    if not isinstance(summary, dict):
        return None
    teams = (summary.get("boxscore", {}) or {}).get("teams")
    subj_id, opp_id = _team_id(subj), _team_id(opp)
    subj_norm = next(iter(_competitor_names(subj)), "")
    opp_norm = next(iter(_competitor_names(opp)), "")

    xg_for = xg_against = None
    if isinstance(teams, list):
        for block in teams:
            if not isinstance(block, dict):
                continue
            bid = _team_id(block)
            xg = _find_xg_in_stats(block.get("statistics"))
            bnames = _competitor_names(block)
            is_subj = (subj_id and bid == subj_id) or (subj_norm and subj_norm in bnames)
            is_opp = (opp_id and bid == opp_id) or (opp_norm and opp_norm in bnames)
            if is_subj and xg_for is None:
                xg_for = xg
            elif is_opp and xg_against is None:
                xg_against = xg

    if xg_for is None:
        xg_for = _sum_player_xg(summary, subj_id, subj_norm)
    if xg_against is None:
        xg_against = _sum_player_xg(summary, opp_id, opp_norm)

    if xg_for is None or xg_against is None:
        return None
    return {"xg_for": float(xg_for), "xg_against": float(xg_against)}


def espn_match_xg(date: str, team_name: str, *,
                  get: Optional[JsonGetter] = None,
                  leagues: tuple[str, ...] = ESPN_NT_LEAGUES) -> Optional[dict]:
    """Real xG for ``team_name``'s match on ``date`` (YYYY-MM-DD) from ESPN, or None.

    Scans each league's scoreboard for ``date``, finds the event ``team_name``
    played, then reads ``expectedGoals`` from that event's summary. Returns
    ``{"xg_for", "xg_against", "source_url", "opponent", "league", "event_id"}`` or
    None if the match / its xG cannot be found. Network errors per league are
    swallowed so one dead slug never aborts the search.
    """
    if get is None:
        get = http_get_json
    ymd = (date or "").replace("-", "").strip()
    if len(ymd) != 8 or not ymd.isdigit() or not team_name:
        return None

    for league in leagues:
        sb_url = f"{ESPN_SOCCER_BASE}/{league}/scoreboard?dates={ymd}"
        try:
            board = get(sb_url)
        except Exception:
            continue
        if not isinstance(board, dict):
            continue
        for ev in board.get("events", []) or []:
            comps = (ev.get("competitions") or [{}])
            competitors = comps[0].get("competitors", []) if comps else []
            subj = next((c for c in competitors if _competitor_matches(c, team_name)), None)
            if subj is None:
                continue
            opp = next((c for c in competitors if c is not subj), None)
            event_id = ev.get("id")
            if opp is None or event_id is None:
                continue
            sum_url = f"{ESPN_SOCCER_BASE}/{league}/summary?event={event_id}"
            try:
                summary = get(sum_url)
            except Exception:
                continue
            parsed = parse_espn_summary_xg(summary, subj, opp)
            if parsed is None:
                continue
            opp_name = (opp.get("team", {}) or {}).get("displayName")
            return {
                "xg_for": parsed["xg_for"], "xg_against": parsed["xg_against"],
                "source_url": sum_url, "opponent": opp_name,
                "league": league, "event_id": str(event_id),
            }
    return None


# --------------------------------------------------------------------------- #
# StatsBomb Open Data xG (historical NT tournaments only)
# --------------------------------------------------------------------------- #
def statsbomb_team_xg_from_events(events: list, home_team: str, away_team: str) -> Optional[dict]:
    """Sum per-shot StatsBomb xG into team xG from a match's events list.

    Each shot event has ``shot.statsbomb_xg`` and a ``team.name``. Returns
    ``{home_team: xg, away_team: xg}`` keyed by the passed names, or None if the
    events don't reference both teams.
    """
    if not isinstance(events, list):
        return None
    totals: dict[str, float] = {}
    for ev in events:
        if not isinstance(ev, dict) or ev.get("type", {}).get("name") != "Shot":
            continue
        xg = (ev.get("shot", {}) or {}).get("statsbomb_xg")
        team = (ev.get("team", {}) or {}).get("name")
        if xg is None or not team:
            continue
        try:
            totals[_norm(team)] = totals.get(_norm(team), 0.0) + float(xg)
        except (TypeError, ValueError):
            continue
    h, a = _norm(home_team), _norm(away_team)
    if h not in totals and a not in totals:
        return None
    return {home_team: round(totals.get(h, 0.0), 3),
            away_team: round(totals.get(a, 0.0), 3)}


def statsbomb_find_match(matches: list, home_team: str, away_team: str,
                         date: Optional[str] = None) -> Optional[dict]:
    """Find the match dict (home vs away, either order) in a StatsBomb matches list."""
    if not isinstance(matches, list):
        return None
    h, a = _norm(home_team), _norm(away_team)
    for m in matches:
        if not isinstance(m, dict):
            continue
        mh = _norm((m.get("home_team", {}) or {}).get("home_team_name", ""))
        ma = _norm((m.get("away_team", {}) or {}).get("away_team_name", ""))
        pair = {mh, ma}
        if {h, a} <= pair or (h in pair and a in pair):
            if date and m.get("match_date") and not str(m["match_date"]).startswith(date):
                continue
            return m
    return None


def statsbomb_match_xg(home_team: str, away_team: str, *,
                       date: Optional[str] = None,
                       get: Optional[JsonGetter] = None) -> Optional[dict]:
    """Best-effort historical team xG for a match from StatsBomb open data, or None.

    Walks ``competitions.json`` -> each ``matches/<comp>/<season>.json`` to locate
    the fixture, then sums shot xG from ``events/<match_id>.json``. Covers only the
    tournaments in StatsBomb's free index (no WC2026 / recent friendlies). Network
    errors are swallowed -> None. ``get`` is injected for tests.
    """
    if get is None:
        get = http_get_json
    try:
        comps = get(f"{STATSBOMB_BASE}/competitions.json")
    except Exception:
        return None
    if not isinstance(comps, list):
        return None
    seen: set[tuple] = set()
    for c in comps:
        if not isinstance(c, dict):
            continue
        cid, sid = c.get("competition_id"), c.get("season_id")
        if cid is None or sid is None or (cid, sid) in seen:
            continue
        seen.add((cid, sid))
        try:
            matches = get(f"{STATSBOMB_BASE}/matches/{cid}/{sid}.json")
        except Exception:
            continue
        m = statsbomb_find_match(matches, home_team, away_team, date)
        if not m:
            continue
        mid = m.get("match_id")
        try:
            events = get(f"{STATSBOMB_BASE}/events/{mid}.json")
        except Exception:
            return None
        xg = statsbomb_team_xg_from_events(events, home_team, away_team)
        if xg is None:
            return None
        return {
            "xg_for": xg[home_team], "xg_against": xg[away_team],
            "source_url": f"https://github.com/statsbomb/open-data/blob/master/data/events/{mid}.json",
            "competition_id": cid, "season_id": sid, "match_id": mid,
        }
    return None


# --------------------------------------------------------------------------- #
# enrichment over match_lineup_context rows
# --------------------------------------------------------------------------- #
def _needs_xg(row: dict, treat_zero_as_unknown: bool) -> bool:
    for k in ("xg_for", "xg_against"):
        v = row.get(k)
        if v is None:
            return True
        if treat_zero_as_unknown:
            try:
                if float(v) == 0.0:
                    return True
            except (TypeError, ValueError):
                return True
    return False


def enrich_match_lineup_context_rows(
    rows: list[dict], team_name: str, *,
    get: Optional[JsonGetter] = None,
    leagues: tuple[str, ...] = ESPN_NT_LEAGUES,
    use_statsbomb: bool = False,
    statsbomb_get: Optional[JsonGetter] = None,
    treat_zero_as_unknown: bool = True,
) -> tuple[list[dict], list[str]]:
    """Backfill REAL xG into ``match_lineup_context`` rows in place; return (rows, notes).

    For each row whose ``xg_for``/``xg_against`` is missing (None — or 0.0 when
    ``treat_zero_as_unknown``), look up real xG by the row's ``date`` and the
    subject ``team_name``: ESPN first, then StatsBomb if ``use_statsbomb``. On a
    hit, set both xG values and append the source URL to ``source_ids`` (deduped).
    On a miss, the row is left UNCHANGED (xG stays null/placeholder — never invented)
    and a note records why. Rows that already carry real xG are skipped untouched.

    Fully defensive: any unexpected error on a single row is captured as a note,
    never raised — xG backfill must never sink an acquisition.
    """
    notes: list[str] = []
    if not rows:
        return rows, notes
    for row in rows:
        if not isinstance(row, dict) or not _needs_xg(row, treat_zero_as_unknown):
            continue
        date = str(row.get("date") or "")
        hist_id = row.get("historical_match_id", "?")
        try:
            hit = espn_match_xg(date, team_name, get=get, leagues=leagues)
            src = "ESPN"
            if hit is None and use_statsbomb:
                opp = row.get("opponent_team_id", "")
                hit = statsbomb_match_xg(team_name, str(opp), date=date or None,
                                         get=statsbomb_get)
                src = "StatsBomb"
            if hit is None:
                notes.append(f"{hist_id}: no free xG found (ESPN"
                             f"{'/StatsBomb' if use_statsbomb else ''}) for "
                             f"{team_name} on {date or '?'} — left null")
                continue
            row["xg_for"] = hit["xg_for"]
            row["xg_against"] = hit["xg_against"]
            sids = list(row.get("source_ids") or [])
            if hit["source_url"] not in sids:
                sids.append(hit["source_url"])
            row["source_ids"] = sids
            notes.append(f"{hist_id}: xG {hit['xg_for']}-{hit['xg_against']} "
                         f"from {src} ({hit['source_url']})")
        except Exception as exc:  # never let backfill crash acquisition
            notes.append(f"{hist_id}: xG backfill error: {exc}")
    return rows, notes


__all__ = [
    "JsonGetter",
    "http_get_json",
    "espn_match_xg",
    "parse_espn_summary_xg",
    "statsbomb_match_xg",
    "statsbomb_team_xg_from_events",
    "statsbomb_find_match",
    "enrich_match_lineup_context_rows",
    "ESPN_NT_LEAGUES",
]
