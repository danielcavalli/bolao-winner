"""Acquire team Elo / FIFA rank / recent form off the web via an OpenCode agent.

This is the ratings half of the TURNKEY acquisition pipeline. Given a list of team
names it asks a *web-enabled* OpenCode agent (google_search + webfetch) to fetch,
per team:

  * current **Elo** (eloratings.net, or the Wikipedia ``Module:SportsRankings/data/
    World_Football_Elo_Ratings`` mirror),
  * current **FIFA ranking** (inside.fifa.com / Wikipedia),
  * the **last 6-10 results** with scores, summed into ``gf`` / ``ga`` over ``gp``
    games played,

with a cited ``sources`` list of real URLs. Anything not found is returned as
``null`` (and Elo that looks out of date / NOT FOUND is flagged ``stale=true``) —
the agent is instructed NEVER to fabricate a rating.

The agent's JSON is run through :func:`wcbolao.acquire.contracts.validate_ratings`
(the anti-fabrication gate) before anything can be persisted, and if ``persist`` is
set the validated ratings are merged into ``data/teams_overlay.json`` via
:func:`wcbolao.data.loader.save_team_overlay`, so the loader can overlay them onto
``TEAM`` at runtime without editing ``matches.py``.

WEB ACCESS: the OpenCode runner only exposes ``google_search`` / ``webfetch`` when
run **without** ``--pure``; the default :class:`OpenCodeRunner` is ``pure=True``.
Therefore the default runner built here is constructed ``pure=False,
skip_permissions=True`` so acquisition can actually reach the network. Tests inject a
``FakeRunner`` instead and never touch the network.
"""
from __future__ import annotations

from typing import Any, Optional

from wcbolao.acquire.contracts import TeamRating, validate_ratings
from wcbolao.data.loader import save_team_overlay
from wcbolao.scout.runner import OpenCodeRunner, extract_json

# Default acquisition model. MUST be web-enabled -> pure=False, skip_permissions=True.
DEFAULT_MODEL = "opencode-go/kimi-k2.7-code"
DEFAULT_VARIANT = "high"
DEFAULT_TIMEOUT = 600

# Keys carried per team rating (provenance-bearing).
_RATING_KEYS = ("elo", "fifa", "stale", "gf", "ga", "gp", "sources")


def default_runner() -> OpenCodeRunner:
    """Build the WEB-enabled acquisition runner (pure=False so web tools are live)."""
    return OpenCodeRunner(
        model=DEFAULT_MODEL,
        variant=DEFAULT_VARIANT,
        timeout=DEFAULT_TIMEOUT,
        pure=False,            # CRITICAL: web tools (google_search/webfetch) need plugins
        skip_permissions=True,
    )


def build_prompt(team_names: list[str]) -> str:
    """Build the strict-JSON acquisition prompt for the given teams.

    The prompt forces the agent to actually call the web tools, to cite real URLs,
    and to emit ``null`` / ``stale=true`` rather than invent any number.
    """
    teams_block = "\n".join(f"  - {name}" for name in team_names)
    example_name = team_names[0] if team_names else "Team Name"
    return f"""\
You are a football data acquisition agent. You MUST use the `google_search` and
`webfetch` tools to find REAL, CURRENTLY-PUBLISHED data. Do NOT answer from memory
and NEVER fabricate any number — if you cannot verify a value on a real page, return
null for it (and set "stale": true).

For EACH of these national teams, acquire three things:
{teams_block}

1. Current world-football Elo rating (integer). Prefer https://www.eloratings.net/
   or the Wikipedia mirror page that renders
   "Module:SportsRankings/data/World_Football_Elo_Ratings"
   (e.g. https://en.wikipedia.org/wiki/World_Football_Elo_Ratings ). If the Elo you
   find is clearly out of date, cannot be confirmed, or is NOT FOUND, set "elo": null
   and "stale": true.
2. Current FIFA / FIFA World Ranking position (integer). Prefer
   https://inside.fifa.com/fifa-world-ranking/men or the Wikipedia FIFA World
   Rankings page. If NOT FOUND, set "fifa": null.
3. The team's last 6 to 10 completed matches WITH SCORES (most recent first). Sum
   goals scored into "gf", goals conceded into "ga", and the number of those matches
   into "gp". Use ESPN, Wikipedia per-team result tables, or another fetchable source
   you cite. If you can verify NO recent results, use "gf": 0, "ga": 0, "gp": 0.

For every team, include a "sources" list of the REAL URLs you actually fetched
(eloratings.net / wikipedia / inside.fifa.com / espn.com etc.). A team with a
non-null "elo" MUST have at least one source URL.

Return ONLY a single JSON object (no prose, no markdown fences) mapping each team
name EXACTLY as written above to an object with these keys:
  "elo"    : integer or null
  "fifa"   : integer or null
  "stale"  : boolean
  "gf"     : integer
  "ga"     : integer
  "gp"     : integer
  "sources": list of URL strings

Example shape (values illustrative only — go fetch the real ones):
{{
  "{example_name}": {{
    "elo": 1820, "fifa": 22, "stale": false,
    "gf": 14, "ga": 6, "gp": 8,
    "sources": ["https://www.eloratings.net/", "https://en.wikipedia.org/wiki/..."]
  }}
}}
"""


def _coerce_rating(raw: Any) -> dict:
    """Coerce one raw per-team object into a clean, contract-shaped dict.

    Missing keys fall back to safe defaults (null Elo/FIFA, zeroed form, empty
    sources). Values are passed through to the pydantic contract, which is the real
    type gate — this only fills holes so a sparse agent reply still validates.
    """
    obj = dict(raw) if isinstance(raw, dict) else {}
    return {
        "elo": obj.get("elo"),
        "fifa": obj.get("fifa"),
        "stale": bool(obj.get("stale", False)),
        "gf": int(obj.get("gf") or 0),
        "ga": int(obj.get("ga") or 0),
        "gp": int(obj.get("gp") or 0),
        "sources": list(obj.get("sources") or []),
    }


def _rating_to_dict(name: str, rating: TeamRating) -> dict:
    """Render a validated :class:`TeamRating` back to a plain JSON-friendly dict."""
    return {
        "elo": rating.elo,
        "fifa": rating.fifa,
        "stale": rating.stale,
        "gf": rating.gf,
        "ga": rating.ga,
        "gp": rating.gp,
        "sources": list(rating.sources),
    }


def acquire_ratings(
    team_names: list[str],
    runner: Optional[Any] = None,
    persist: bool = True,
) -> dict:
    """Acquire Elo / FIFA rank / recent form for ``team_names`` via a web agent.

    Parameters
    ----------
    team_names:
        National team names exactly as they should key the result (and the
        ``TEAM`` overlay).
    runner:
        An object with ``.run(prompt, artifact_dir=None) -> result`` where
        ``result.text`` is the agent's reply. Defaults to a WEB-enabled
        :class:`OpenCodeRunner` (``pure=False``). Tests inject a FakeRunner so no
        network access occurs.
    persist:
        If true, merge the validated ratings into ``data/teams_overlay.json`` via
        :func:`wcbolao.data.loader.save_team_overlay`.

    Returns
    -------
    dict
        ``{name: {elo, fifa, stale, gf, ga, gp, sources}}`` for every requested
        team. ``elo`` / ``fifa`` are ``int`` or ``None``; missing teams are filled
        with a stale, zeroed placeholder so the caller always gets every team back.

    Raises
    ------
    ValueError
        If the agent returns no parseable JSON object.
    pydantic.ValidationError
        If the (coerced) ratings breach the acquire contract.
    """
    if runner is None:
        runner = default_runner()

    prompt = build_prompt(team_names)
    result = runner.run(prompt)
    text = getattr(result, "text", "") or ""

    parsed = extract_json(text)
    if not isinstance(parsed, dict):
        raise ValueError(
            "ratings acquisition: agent returned no JSON object "
            f"(got {type(parsed).__name__})")

    # Accept either a bare {name: {...}} mapping or a {"teams": {...}} wrapper.
    if "teams" in parsed and isinstance(parsed.get("teams"), dict):
        parsed = parsed["teams"]

    coerced: dict[str, dict] = {}
    for name in team_names:
        coerced[name] = _coerce_rating(parsed.get(name))
    # Keep any extra teams the agent returned beyond what was asked (best effort).
    for name, raw in parsed.items():
        if name not in coerced:
            coerced[name] = _coerce_rating(raw)

    validated = validate_ratings(coerced)
    out = {name: _rating_to_dict(name, rating)
           for name, rating in validated.teams.items()}

    if persist and out:
        save_team_overlay(out)

    return out
