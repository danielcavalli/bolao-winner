"""Acquire CITED scout evidence facts via an OpenCode WEB agent.

This is the turnkey "go find the team news" step of the per-match pipeline. Given a
``match_id`` and the two team names, it drives an OpenCode agent that actually uses
the web tools ``google_search`` + ``webfetch`` (only available when the runner is
constructed ``pure=False``) to gather, per team, cited facts on:

  * injuries / absences (who is out, suspended, doubtful);
  * the primary creation nodes (the players who make the chances) and their form;
  * tactical style (how the side plays);
  * roster context (which key players actually feature).

Every returned fact is a provenance-locked row::

    {match_id, team, statement, url, publisher, retrieved_at, source_type}

and is validated through :func:`wcbolao.acquire.contracts.validate_evidence_list`
before it can be trusted. The agent is told NEVER to fabricate: anything it cannot
source must be omitted rather than invented (an unsourced fact has no ``url`` and so
fails validation anyway — the anti-fabrication gate is structural, not advisory).

If ``persist`` is set the validated ledger is appended to
``data/evidence/<match_id>.jsonl`` (one JSON object per line), the version-controlled,
user-correctable evidence file that ``build_packet`` / the scout stack reads.

The ``runner`` is dependency-injected so tests never touch the network: a tiny
``FakeRunner`` whose ``.run()`` returns a canned ``RunnerResult``-like object is enough.
The default (production) runner is constructed ``pure=False, skip_permissions=True`` so
the web tools are actually available.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

from wcbolao.acquire.contracts import validate_evidence_list
from wcbolao.scout.contracts import SourceType
from wcbolao.scout.runner import OpenCodeRunner, extract_json

# Default web-capable acquisition model. MUST run pure=False so google_search/webfetch
# plugins are enabled (the OpenCodeRunner disables plugins when pure=True). Deepseek
# V4 Flash is fast + self-limiting (kimi-k2.7-code over-browses the multi-category
# match-intelligence task and times out), matching the team_context acquirer default.
DEFAULT_MODEL = "opencode-go/deepseek-v4-flash"
DEFAULT_VARIANT = "high"
DEFAULT_TIMEOUT = 600

EVIDENCE_DIR = "data/evidence"

# The field set kept from each agent row. The first 7 are provenance-critical and
# locked by EvidenceFact; the rest are OPTIONAL structured detail (carried through
# when the agent supplies them, dropped silently when absent).
_FACT_FIELDS = ("match_id", "team", "statement", "url", "publisher",
                "retrieved_at", "source_type",
                "category", "match_ref", "match_date", "players",
                "minute", "metric", "value")

_VALID_SOURCE_TYPES = ", ".join(st.value for st in SourceType)


def default_runner(timeout: int = DEFAULT_TIMEOUT) -> OpenCodeRunner:
    """Construct the production web-capable runner (pure=False -> web tools enabled)."""
    return OpenCodeRunner(
        model=DEFAULT_MODEL,
        variant=DEFAULT_VARIANT,
        timeout=timeout,
        pure=False,              # CRITICAL: enables google_search + webfetch
        skip_permissions=True,
    )


def build_prompt(match_id: str, home_team: str, away_team: str) -> str:
    """The acquisition prompt: USE the web, return ONLY a strict JSON list, never fabricate."""
    return f"""You are a football (soccer) match analyst gathering DEEP, CITED, web-sourced
intelligence for an upcoming World Cup match. You MUST actually use your web tools
`google_search` and `webfetch` to find the information — do not rely on memory, and
NEVER invent facts, scorers, statistics, or URLs.

MATCH
  match_id: {match_id}
  home team: {home_team}
  away team: {away_team}

TASK — for EACH team ({home_team} and {away_team}), dig into BOTH the upcoming match
context AND the team's LAST ~3-5 competitive matches. Gather cited facts in these
categories (set the `category` field to the tag in brackets):

  [goal]        Every goal in those recent matches: who SCORED, who ASSISTED, the
                minute, and HOW it was created (the build-up / play — e.g. "cutback
                from the right after an overlap", "set-piece near-post flick",
                "counter after winning the ball in midfield"). One fact per goal.
  [stat]        Match statistics that support a conclusion: xG for/against, possession
                %, shots, shots on target, big chances, field tilt, PPDA. Put the
                number in `metric`/`value` (e.g. metric "xg", value "2.4").
  [positioning] Where players operated / heatmap tendencies: which channels the team
                attacked (left/right/central half-spaces), how high the fullbacks
                pushed, where the playmaker received, the in/out-of-possession shape.
                (Describe the tendency in words + tags — do NOT invent pixel heatmaps.)
  [injury]      Who is OUT, suspended, or doubtful for the upcoming match.
  [form]        Recent results and the roster/context behind them (who actually played).
  [style]       How the side sets up and plays.
  [roster]      Which key players are expected to actually feature.

GOOD SOURCES (all FREE; prefer fetchable):
  * xG / shots / match stats: espn.com match stats (it exposes xG), fotmob.com match
    pages. NOTE: fbref.com and understat.com NO LONGER carry xG (Opta pulled it in
    Jan 2026) and Wikipedia never did — do NOT cite them for xG. If you cannot find a
    page that shows REAL xG, OMIT the [stat] xG fact rather than guessing a number.
  * goals + build-up: espn.com / bbc.com / en.wikipedia.org match reports, official
    match centres, fotmob.com.
  * positioning / heatmap tendencies: fotmob.com, sofascore.com average-position maps
    (describe the tendency in words; never invent pixel coordinates).
  * injuries / suspensions: transfermarkt.com (suspension pages), espn.com, fifa.com,
    federation sites, kickoff.co.uk.
  * previews / probable XI: espn.com, goal.com, kickoff.co.uk, sportsgambler.com.
  Avoid sites that 403 (oddschecker, oddsportal, flashscore) — if one blocks you, try
  the next source rather than giving up on the category.

OUTPUT — return ONLY a JSON array (a list), NOTHING else. No prose, no code fence, no
trailing commentary. Each element is an object; the FIRST SEVEN keys are REQUIRED, the
rest are OPTIONAL structured detail (include them when the category makes them relevant):
  {{
    "match_id": "{match_id}",
    "team": "<exactly '{home_team}' or '{away_team}'>",
    "statement": "<one concise, factual claim — readable on its own>",
    "url": "<the REAL source URL you actually fetched>",
    "publisher": "<the publishing site/outlet>",
    "retrieved_at": "<ISO-8601 timestamp of when you fetched it>",
    "source_type": "<one of: {_VALID_SOURCE_TYPES}>",
    "category": "<goal|stat|positioning|injury|form|style|roster>",
    "match_ref": "<which match: an id/date for recent matches, or 'upcoming'>",
    "match_date": "<YYYY-MM-DD of the match the fact describes, if known>",
    "players": ["<player names involved>"],
    "minute": "<goal/event minute, e.g. '34' or '90+2'>",
    "metric": "<for [stat] facts: xg|possession_pct|shots|shots_on_target|big_chances|...>",
    "value": "<the metric value, e.g. '2.4' or '61%'>"
  }}

RULES
  * Every fact MUST have a real `url` you actually visited. If you cannot source a
    claim, DO NOT include it — omit it rather than fabricating a URL or a statistic.
  * Never invent scorers, minutes, xG, possession, or quotes. Leave optional fields
    out when you don't have them; keep them as strings when you do.
  * `source_type` MUST be one of: {_VALID_SOURCE_TYPES} (use `match_report` for goal
    facts, `stats_page` for [stat]/[positioning] facts).
  * Aim for DEPTH: several [goal] and [stat] facts per team beat one vague summary.
  * Return [] only if you genuinely found nothing — but with web access that should
    almost never happen for a senior international side.

Return ONLY the JSON array now."""


def _coerce_to_list(parsed: Any) -> list[dict]:
    """Accept either a bare JSON list or a wrapped {"facts"/"evidence"/"sources": [...]}."""
    if isinstance(parsed, list):
        return parsed
    if isinstance(parsed, dict):
        for key in ("facts", "evidence", "sources", "items", "data"):
            inner = parsed.get(key)
            if isinstance(inner, list):
                return inner
    raise ValueError(
        f"agent did not return a JSON list of evidence facts (got {type(parsed).__name__})")


_STR_FIELDS = ("category", "match_ref", "match_date", "minute", "metric", "value")


def _project_fields(item: dict) -> dict:
    """Keep the kept fields, coercing the OPTIONAL ones to lenient types.

    The optional structured fields are coerced (numbers -> strings, a lone player
    name -> a one-element list) so a single odd value the agent emits (e.g.
    ``minute: 34`` as an int, or ``players: "Messi"``) can never raise inside the
    ATOMIC :func:`validate_evidence_list` and sink the whole ledger. Required
    provenance fields pass through unchanged.
    """
    out: dict[str, Any] = {}
    for k in _FACT_FIELDS:
        if k not in item or item[k] is None:
            continue
        v = item[k]
        if k == "players":
            if isinstance(v, str):
                v = [v]
            elif isinstance(v, list):
                v = [str(p) for p in v]
            else:
                continue
        elif k in _STR_FIELDS:
            v = str(v)
        out[k] = v
    return out


def persist_evidence(match_id: str, facts: list[dict],
                     evidence_dir: str = EVIDENCE_DIR) -> str:
    """Write validated facts to ``<evidence_dir>/<match_id>.jsonl`` (one object per line).

    Overwrites any existing ledger for this match so repeated acquisitions are
    idempotent (the file is the user-correctable source of truth). Returns the path.
    """
    d = Path(evidence_dir)
    d.mkdir(parents=True, exist_ok=True)
    path = d / f"{match_id}.jsonl"
    with path.open("w", encoding="utf-8") as fh:
        for fact in facts:
            fh.write(json.dumps(fact, ensure_ascii=False))
            fh.write("\n")
    return str(path)


def acquire_evidence(match_id: str, home_team: str, away_team: str,
                     runner: Optional[Any] = None, persist: bool = True,
                     evidence_dir: str = EVIDENCE_DIR) -> list[dict]:
    """Acquire cited scout evidence facts for a match via an OpenCode WEB agent.

    Drives ``runner`` (web-capable, ``pure=False`` by default) to gather per-team cited
    facts on injuries/absences, creation nodes + form, tactical style and roster context.
    The agent's text is parsed to a JSON list, projected to the contract-locked fields,
    and validated via :func:`validate_evidence_list` (any malformed/unsourced row raises).

    Parameters
    ----------
    match_id, home_team, away_team
        Identify the fixture; the agent is told to tag each fact with one of the names.
    runner
        Injected runner with a ``.run(prompt) -> result(.text)`` method. Defaults to the
        production web-capable runner (``pure=False, skip_permissions=True``). Tests pass
        a ``FakeRunner`` so no network call happens.
    persist
        If True, write the validated ledger to ``data/evidence/<match_id>.jsonl``.

    Returns
    -------
    list[dict]
        The validated facts as plain JSON-friendly dicts, each with the keys
        ``{match_id, team, statement, url, publisher, retrieved_at, source_type}``.
    """
    if runner is None:
        runner = default_runner()

    prompt = build_prompt(match_id, home_team, away_team)
    result = runner.run(prompt)
    text = getattr(result, "text", "") or ""

    parsed = extract_json(text)
    if parsed is None:
        try:
            parsed = json.loads(text.strip())
        except Exception as exc:  # pragma: no cover - defensive
            raise ValueError(
                f"could not parse JSON evidence list from agent output: {exc}") from exc

    raw_items = _coerce_to_list(parsed)
    projected = [_project_fields(item) for item in raw_items if isinstance(item, dict)]

    # Anti-fabrication gate: raises on any unsourced/malformed row.
    validated = validate_evidence_list(projected)
    # exclude_defaults: a legacy prose fact dumps exactly the 7 provenance fields;
    # a rich fact additionally carries whichever structured fields were supplied.
    facts = [v.model_dump(mode="json", exclude_defaults=True) for v in validated]

    if persist:
        persist_evidence(match_id, facts, evidence_dir=evidence_dir)

    return facts
