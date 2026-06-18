"""Acquire a match's fixture + betting market off the live web, then persist.

This module is the TURNKEY *market acquisition* step: given a canonical
``match_id`` like ``'2026-06-17-POR-DRC'`` and human hints for the two teams, it
drives an OpenCode WEB agent (``google_search`` + ``webfetch``) to confirm the
real World Cup 2026 fixture and gather DECIMAL 1X2 / Over-Under 2.5 /
correct-score odds from the vetted "GOOD" sources, then validates the result
through :func:`wcbolao.acquire.contracts.validate_market` (the anti-fabrication
gate) and persists it to ``data/matches/<match_id>.json`` via the loader so the
existing engine / fusion / optimizer see the new match without editing
``matches.py``.

Network is reached ONLY through the injected ``runner``.  Unit tests pass a
``FakeRunner`` whose ``.run()`` returns a canned :class:`RunnerResult`-like
object, so nothing here touches the network under test.
"""
from __future__ import annotations

from typing import Optional

from wcbolao.acquire.contracts import MarketData, validate_market
from wcbolao.data.loader import save_match_overlay
from wcbolao.scout.runner import OpenCodeRunner, extract_json

# Vetted, fetchable sources (prior manual research). Blocked/403 books are
# deliberately omitted so the agent doesn't waste a fetch on them.
GOOD_SOURCES = (
    "oddsshark.com",
    "covers.com",
    "dimers.com",
    "sportsgambler.com",
    "kickoff.co.uk",
    "espn.com",
    "fifa.com",
    "inside.fifa.com",
    "en.wikipedia.org",
)


def build_prompt(match_id: str, home_hint: str, away_hint: str, date: str) -> str:
    """Build the acquisition prompt for the OpenCode WEB agent.

    The prompt instructs the agent to actually invoke ``google_search`` and
    ``webfetch``, to (1) confirm the real fixture, (2) gather DECIMAL 1X2 odds
    from as many books as possible plus Over/Under 2.5 and correct-score odds
    from the GOOD sources (citing URLs), to convert American odds to decimal,
    and to mark anything not found as NOT FOUND rather than guessing.  It
    requires the reply to be ONLY strict JSON matching :class:`MarketData`.
    """
    good = ", ".join(GOOD_SOURCES)
    return f"""You are a sports-betting data ACQUISITION agent. You have web tools.
You MUST actually call the `google_search` and `webfetch` tools to find REAL,
currently-published data. Do NOT answer from memory and NEVER fabricate odds,
scores, ratings, venues or URLs. If a value cannot be found on the live web,
output null (or "NOT FOUND" for a string), and leave the corresponding odds
list/dict empty — but NEVER invent a number.

TARGET MATCH (FIFA World Cup 2026):
  match_id : {match_id}
  date     : {date}
  home team: {home_hint}
  away team: {away_hint}

TASKS:
  1. Confirm the REAL fixture: the two teams, their group letter, the kickoff
     (ISO-8601 if possible) and the venue. Use fifa.com / inside.fifa.com /
     en.wikipedia.org to verify the teams and group.
  2. Gather DECIMAL 1X2 (home / draw / away) odds from AS MANY sportsbooks as
     you can find — one [home, draw, away] triple PER BOOK.
  3. Gather Over/Under 2.5 goals odds as [over, under] pairs (one per book).
  4. Gather correct-score odds as a map of "h-a" (e.g. "2-1") -> decimal odds.

SOURCES — prefer these GOOD/fetchable domains (others are often 403-blocked):
  {good}
Cite the real URL of every source you actually fetched in `sources`.

ODDS FORMAT — all odds MUST be DECIMAL (European). If a page shows AMERICAN
odds, convert: favourite (negative N) -> 1 + 100/abs(N); underdog (positive N)
-> 1 + N/100. Drop any price that would be <= 1.01 (that is a parse error).

OUTPUT — reply with ONLY strict JSON, no prose, no markdown fences, exactly:
{{
  "match_id": "{match_id}",
  "home_team": "<confirmed home team>",
  "away_team": "<confirmed away team>",
  "group": "<group letter or null>",
  "kickoff": "<ISO kickoff or null>",
  "x12":  [[home, draw, away], ...],
  "ou25": [[over, under], ...],
  "cs":   {{"2-1": 9.0, "1-0": 7.5}},
  "sources": ["https://...", ...]
}}
If you found NO odds at all, still return the object with "x12": [] and the
confirmed teams. Remember: any 1X2 odds present REQUIRE at least one source URL.
"""


def _build_runner() -> OpenCodeRunner:
    """Construct the default WEB-enabled runner (pure=False -> web tools on)."""
    return OpenCodeRunner(
        model="opencode-go/kimi-k2.7-code",
        variant="high",
        timeout=600,
        pure=False,
        skip_permissions=True,
    )


def _to_overlay_entry(market: MarketData) -> dict:
    """Build the MATCHES-shaped overlay entry for the loader from a MarketData."""
    return {
        "match_id": market.match_id,
        "teams": [market.home_team, market.away_team],
        "group": market.group,
        "kickoff": market.kickoff,
        "x12": [list(t) for t in market.x12],
        "ou25": [list(p) for p in market.ou25],
        "cs": dict(market.cs),
        "sources": list(market.sources),
    }


def acquire_market(
    match_id: str,
    home_hint: str,
    away_hint: str,
    date: str,
    runner: Optional[object] = None,
    persist: bool = True,
    artifact_dir: Optional[str] = None,
) -> MarketData:
    """Acquire a match's fixture + market off the web and (optionally) persist.

    Drives ``runner`` with :func:`build_prompt`, extracts JSON from the reply,
    validates it through :func:`validate_market` (which rejects fabricated /
    unsourced / numerically-impossible odds), and — when ``persist`` — writes a
    MATCHES-shaped overlay to ``data/matches/<match_id>.json``.

    If ``runner`` is ``None`` a WEB-enabled :class:`OpenCodeRunner` is built
    (``pure=False`` so ``google_search``/``webfetch`` are available).

    On a no-odds-found run the object is still returned (empty ``x12``) so the
    caller can degrade gracefully.  Malformed / unsourced odds raise
    ``pydantic.ValidationError`` via the contract.
    """
    if runner is None:
        runner = _build_runner()

    prompt = build_prompt(match_id, home_hint, away_hint, date)
    result = runner.run(prompt, artifact_dir=artifact_dir)

    payload = extract_json(result.text)
    if not isinstance(payload, dict):
        raise ValueError(
            f"acquire_market({match_id}): agent returned no parseable JSON object")

    # Ensure the canonical id is carried through even if the agent dropped it.
    payload.setdefault("match_id", match_id)

    market = validate_market(payload)  # raises on fabricated / unsourced odds

    if persist:
        save_match_overlay(match_id, _to_overlay_entry(market))

    return market
