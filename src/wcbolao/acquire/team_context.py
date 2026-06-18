"""Acquire a STRUCTURED team-context BUNDLE for ONE team via a WEB agent.

This is the acquisition front-door for the team-context dataset described in
``RFC_TEAM_CONTEXT_DATASET.md``. Where ``wcbolao.acquire.evidence`` gathers loose
cited *prose* facts, this module gathers the durable, *structured* rows scouts
adjudicate instead of rediscovering football context every run:

    team_identity, coach_profile, player_profile[], team_schema,
    play_pattern[], lineup_snapshot (probable), availability_snapshot[]

for a single team, in ONE OpenCode web-agent call (``pure=False`` so
``google_search`` + ``webfetch`` are LIVE — the runner disables those plugins when
``pure=True``). The agent is told to research the real web and return ONE JSON
object whose player_id slugs are SELF-CONSISTENT across player_profile / lineup /
availability / play_pattern (RFC section 3 hard rule: no player may be referenced
unless it exists in player_profile), to cite real source URLs on every factual
row, to use only the controlled-vocabulary enums, and to emit
``row_status="unknown"`` / low confidence rather than fabricate when it finds
nothing (RFC Constraints / NO FABRICATION).

The agent text is parsed with :func:`extract_json`; each row is validated through
``wcbolao.team_context.contracts`` (the anti-fabrication gate). Invalid rows are
DROPPED and LOGGED as problems rather than crashing the whole acquisition, and the
RFC section 3 cross-row rule (every referenced player_id resolves to a
player_profile) is enforced here so a play_pattern / lineup / availability row that
points at a non-existent player is REPORTED as a problem, never silently accepted.

If ``persist`` is set, validated rows are appended (deduped by stable id, stale
rows preserved) to ``data/team_context/<rowtype>.jsonl`` via
``wcbolao.team_context.store.merge_rows`` — the version-controlled, scout-readable
dataset that ``source_collect`` consumes.

The ``runner`` is dependency-injected so tests never touch the network: a tiny
``FakeRunner`` whose ``.run()`` returns a canned ``RunnerResult``-like object is
enough. The default (production) runner is built ``pure=False, skip_permissions=True``.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Optional

from wcbolao.scout.runner import OpenCodeRunner, extract_json
from wcbolao.team_context import contracts as _contracts
from wcbolao.team_context import store as _store

# Default web-capable acquisition model. MUST run pure=False so google_search /
# webfetch plugins are enabled (OpenCodeRunner disables plugins when pure=True).
DEFAULT_MODEL = "opencode-go/deepseek-v4-flash"  # fast + self-limiting; kimi-high over-browses the full-squad bundle and times out
DEFAULT_VARIANT = "high"
DEFAULT_TIMEOUT = 900

TEAM_CONTEXT_DIR = _store.DEFAULT_DIR  # "data/team_context"

# The bundle keys this acquisition emits, mapped to (rowtype, is_list).
# Order matters: profiles before rows that reference player_ids so the
# cross-reference check below always has the identity table ready.
_BUNDLE_SCHEMA: tuple[tuple[str, str, bool], ...] = (
    ("team_identity", "team_identity", False),
    ("coach_profile", "coach_profile", False),
    ("player_profile", "player_profile", True),
    ("team_schema", "team_schema", False),
    ("play_pattern", "play_pattern", True),
    ("lineup_snapshot", "lineup_snapshot", False),
    ("availability_snapshot", "availability_snapshot", True),
    # Search-heavy recent-form + opponent-style rows (RFC §2). These lift a team
    # from the data_poor minimum to FULL §8 coverage so it stops being rebuilt.
    ("match_lineup_context", "match_lineup_context", True),
    ("opponent_style_context", "opponent_style_context", True),
)

# Best-effort rowtypes: an agent that finds no recent-form / opponent-style data
# omits these — that is a COVERAGE gap (the §8 completeness gate rebuilds the team
# next run), NOT a hard acquisition problem. The 7 core rowtypes remain required.
_OPTIONAL_ROWTYPES = frozenset({"match_lineup_context", "opponent_style_context"})

# Controlled vocabularies surfaced into the prompt (CRITICAL ENUMS).
_AVAIL_STATUS = "available, doubtful, minutes_managed, suspended, injured, omitted, unknown"
_MINUTES_BAND = "0, 1-30, 31-60, 61-90, unknown"
_ROLE_FIT = "natural, acceptable, makeshift, unknown"
_LINEUP_TYPE = "confirmed, probable, historical"
_PHASE = "build_up, chance_creation, transition, press, set_piece, rest_defense"
_FRAGILITY = "low, medium, high"
_ROW_STATUS = "confirmed, probable, inferred, stale, unknown"
_ROSTER_STRENGTH = "full, rotated, weakened, unknown"


# --------------------------------------------------------------------------- #
# id normalization (RFC section 3)
# --------------------------------------------------------------------------- #
_SLUG_RE = re.compile(r"[^a-z0-9]+")


def team_id_for(fifa_code: str) -> str:
    """Canonical team_id: fifa_code lowercased (RFC section 3 entity normalization)."""
    return (fifa_code or "").strip().lower()


def player_slug(name: str) -> str:
    """Stable player_id slug from a player name (RFC section 3, stable across rows)."""
    s = (name or "").strip().lower()
    s = _SLUG_RE.sub("-", s).strip("-")
    return s


def default_runner(timeout: int = DEFAULT_TIMEOUT) -> OpenCodeRunner:
    """Construct the production web-capable runner (pure=False -> web tools enabled)."""
    return OpenCodeRunner(
        model=DEFAULT_MODEL,
        variant=DEFAULT_VARIANT,
        timeout=timeout,
        pure=False,              # CRITICAL: enables google_search + webfetch
        skip_permissions=True,
    )


# --------------------------------------------------------------------------- #
# prompt
# --------------------------------------------------------------------------- #
def build_prompt(team_name: str, fifa_code: str, match_id: str,
                 opponent_name: str, opponent_code: str = "") -> str:
    """The acquisition prompt: USE the web, return ONE strict JSON bundle, never fabricate."""
    tid = team_id_for(fifa_code)
    opp_tid = team_id_for(opponent_code) or "<opponent fifa code lowercased>"
    return f"""You are a football (soccer) scout building a STRUCTURED team-context dataset for an
upcoming World Cup match. You MUST actually use your web tools `google_search` and
`webfetch` to research real, current information — do NOT rely on memory, and NEVER
invent players, positions, roles, formations, or tactical patterns.

SUBJECT TEAM
  team_name: {team_name}
  fifa_code: {fifa_code}
  team_id:   {tid}        (canonical id — use EXACTLY this string for every team_id)
  upcoming match_id: {match_id}
  upcoming opponent: {opponent_name}

GOAL
Return ONE JSON OBJECT describing {team_name}'s real tactical context so scouts can
adjudicate structured rows instead of rediscovering football context from prose.

COMPLETION BUDGET (READ THIS — most failures come from over-browsing and never answering)
  * Make AT MOST ~12 web searches/fetches TOTAL. Prefer FEW RICH sources: the team's
    Wikipedia page / squad list covers most player_profile rows at once; ONE
    predicted-XI preview covers the lineup; ONE tactical preview covers schema + plays;
    the team's "recent results"/fixtures page covers the recent-form rows at once.
  * Cover the LIKELY STARTING XI plus ~3 key bench players — do NOT research the full
    26-man squad.
  * RECENT FORM + OPPONENT STYLE (do NOT skip these — they are what makes the dataset
    complete): research {team_name}'s LAST ~5 competitive matches (date, competition,
    result, formation, who STARTED) -> match_lineup_context; and how stylistically
    similar each of those past opponents is to the upcoming opponent {opponent_name}
    -> opponent_style_context. One fixtures/results page usually covers all five.
  * Do not chase perfection: for any field you cannot confirm in your first couple of
    fetches, set it to "unknown"/[] and move on.
  * Your FINAL message MUST be the single JSON object below — EMIT IT BEFORE YOU RUN
    OUT OF TURN. Partial JSON with some "unknown" fields is FAR better than no output.

PLAYER IDENTITY RULE (critical)
  * Assign each player a stable `player_id` = slug of their full name: lowercase,
    spaces/accents/punctuation -> single hyphens (e.g. "Lionel Messi" -> "lionel-messi").
  * REUSE the SAME player_id everywhere: in player_profile, lineup_snapshot,
    availability_snapshot, and play_pattern core/supporting lists.
  * NEVER reference a player in lineup, availability, or a play_pattern unless that
    same player_id ALSO appears in player_profile. If unsure, omit the player.

OUTPUT — return ONLY this JSON object (no prose, no code fence, no trailing text):
{{
  "team_identity": {{
    "team_id": "{tid}", "team_name": "{team_name}", "fifa_code": "{fifa_code}",
    "confederation": "<UEFA|CONMEBOL|CONCACAF|CAF|AFC|OFC>",
    "source_ids": ["<url>", ...], "row_status": "confirmed|probable|inferred|stale|unknown",
    "confidence": <0..1>, "retrieved_at": "<ISO-8601>"
  }},
  "coach_profile": {{
    "team_id": "{tid}", "coach_name": "<name>", "coach_id": "<slug of coach name>",
    "tenure_start": "<YYYY or ISO date>",
    "preferred_formations": ["4-3-3", ...],
    "pressing_preference": "<short>", "build_up_preference": "<short>",
    "defensive_block_preference": "<short>", "rotation_tendency": "<short>",
    "source_ids": ["<url>", ...], "row_status": "...", "confidence": <0..1>,
    "freshness": "<short>", "retrieved_at": "<ISO-8601>"
  }},
  "player_profile": [
    {{
      "player_id": "<name-slug>", "player_name": "<full name>", "team_id": "{tid}",
      "club": "<current club>", "natural_positions": ["CB", ...],
      "secondary_positions": [...], "footedness": "right|left|both|unknown",
      "age": <int>, "role_tags": ["primary_creator", ...],
      "source_ids": ["<url>", ...], "row_status": "...", "confidence": <0..1>,
      "retrieved_at": "<ISO-8601>"
    }}
  ],
  "team_schema": {{
    "team_id": "{tid}", "schema_id": "{tid}-base",
    "formation_family": "<e.g. 4-3-3>",
    "in_possession_shape": "<short>", "out_of_possession_shape": "<short>",
    "pressing_height": "<high|mid|low>", "tempo": "<short>",
    "chance_creation_modes": ["central_playmaker", ...],
    "defensive_risk_modes": [...], "set_piece_profile": "<short>",
    "source_ids": ["<url>", ...], "row_status": "...", "confidence": <0..1>,
    "retrieved_at": "<ISO-8601>"
  }},
  "play_pattern": [
    {{
      "team_id": "{tid}", "play_id": "{tid}-<short-slug>", "play_name": "<short>",
      "phase": "<one of: {_PHASE}>", "description": "<short>",
      "core_player_ids": ["<name-slug present in player_profile>", ...],
      "supporting_player_ids": [...], "required_roles": [...],
      "fragility": "<one of: {_FRAGILITY}>", "failure_mode": "<short>",
      "source_ids": ["<url>", ...], "row_status": "...", "confidence": <0..1>,
      "retrieved_at": "<ISO-8601>"
    }}
  ],
  "lineup_snapshot": {{
    "match_id": "{match_id}", "team_id": "{tid}",
    "lineup_type": "probable",
    "formation": "<e.g. 4-3-3>",
    "players": [
      {{
        "player_id": "<name-slug present in player_profile>", "shirt_name": "<short>",
        "natural_position": "<e.g. CB>", "deployed_position": "<e.g. LB>",
        "deployed_role": "<short>", "side_zone": "<left|center|right>",
        "is_key_node": <true|false>, "role_fit": "<one of: {_ROLE_FIT}>"
      }}
    ],
    "timestamp": "<ISO-8601>",
    "source_ids": ["<url>", ...], "row_status": "...", "confidence": <0..1>
  }},
  "availability_snapshot": [
    {{
      "match_id": "{match_id}", "player_id": "<name-slug present in player_profile>",
      "team_id": "{tid}",
      "status": "<one of: {_AVAIL_STATUS}>",
      "expected_minutes_band": "<one of: {_MINUTES_BAND}>",
      "evidence_timestamp": "<ISO-8601>",
      "source_ids": ["<url>", ...], "row_status": "...", "confidence": <0..1>
    }}
  ],
  "match_lineup_context": [
    {{
      "historical_match_id": "<stable id, e.g. 2026-06-10-{tid}-xyz or YYYY-MM-DD-slug>",
      "team_id": "{tid}", "opponent_team_id": "<that match's opponent fifa code, lowercased>",
      "date": "<YYYY-MM-DD>", "competition": "<short, e.g. World Cup / friendly / qualifier>",
      "actual_result": "<e.g. 2-1 (from {team_name}'s perspective)>",
      "xg_for": <REAL xG as float, or null if you cannot source real xG>, "xg_against": <REAL xG as float, or null>,
      "formation": "<e.g. 4-3-3>",
      "starter_player_ids": ["<name-slug>", ...],
      "sub_player_ids": ["<name-slug>", ...],
      "key_node_status": {{"<name-slug>": "started|absent|minutes_managed", ...}},
      "source_ids": ["<url>", ...], "row_status": "...", "confidence": <0..1>,
      "retrieved_at": "<ISO-8601>"
    }}
  ],
  "opponent_style_context": [
    {{
      "team_id": "{tid}", "opponent_team_id": "<that past opponent's fifa code, lowercased>",
      "match_id": "<the historical_match_id above where this opponent was faced>",
      "opponent_style_tags": ["low_block", "counter_attacking", "high_press", ...],
      "opponent_strength_band": "<short, e.g. elite|strong|mid|weak>",
      "opponent_roster_strength": "<one of: {_ROSTER_STRENGTH}>",
      "style_similarity_to_next_opponent": <0..1 — how much this past opponent's style resembles {opponent_name} ({opp_tid})>,
      "source_ids": ["<url>", ...], "row_status": "...", "confidence": <0..1>,
      "retrieved_at": "<ISO-8601>"
    }}
  ]
}}

CONTROLLED VOCABULARIES (use ONLY these values; "unknown" is allowed)
  availability status: {_AVAIL_STATUS}
  expected_minutes_band: {_MINUTES_BAND}
  role_fit: {_ROLE_FIT}
  lineup_type: {_LINEUP_TYPE}
  play phase: {_PHASE}
  fragility: {_FRAGILITY}
  opponent_roster_strength: {_ROSTER_STRENGTH}
  row_status: {_ROW_STATUS}

RECENT-FORM / OPPONENT player ids: in match_lineup_context and opponent_style_context
you MAY reference historical or opponent players by name-slug even if they are not in
{team_name}'s player_profile — the player-resolution rule applies ONLY to the current
squad rows (lineup_snapshot, availability_snapshot, play_pattern).

FREE SOURCES — which page actually carries each field (all free; prefer fetchable):
  * identity / squad / shirt #s / confederation: en.wikipedia.org (team + "2026 FIFA
    World Cup squads"), fifa.com / inside.fifa.com (authoritative squad lists).
  * player position + footedness + age + club: transfermarkt.com player profiles
    (the `foot` field is the reliable footedness source). Do NOT expect footedness
    from fifa.com or espn — use Transfermarkt (or leave "unknown").
  * probable lineup + formation: a predicted-XI preview (espn.com, goal.com, kickoff)
    or fotmob.com / whoscored.com match pages; fifa.com once XIs are confirmed.
  * deployed vs natural position (role_fit / deployed_position): compare the player's
    NATURAL position (Transfermarkt) to where the preview/heatmap shows them DEPLOYED
    (fotmob/sofascore average-position maps). A natural CB at LB => role_fit makeshift.
  * injuries / suspensions: transfermarkt.com (suspension pages), espn/fifa team news,
    federation sites. Suspensions also follow from yellow/red accumulation.
  * recent-form xG (match_lineup_context.xg_for/against): xG is HARD to source — FBref
    and Understat NO LONGER carry it and Wikipedia never did. Try espn.com match stats
    (it exposes xG) or a stats page that actually shows xG. If you cannot find REAL xG,
    set xg_for/xg_against to null — NEVER write 0.0 as a stand-in (deterministic code
    backfills real xG from ESPN/StatsBomb afterwards).
  * team strength bands: eloratings.net + FIFA world ranking.
  * tactical schema / play patterns: cite an analysis page (theanalyst.com /
    fifatrainingcentre.com / betweentheposts.net) — these are INFERRED, so use modest
    confidence and row_status="inferred", never present them as hard fact.
  Avoid sites that reliably 403 (oddschecker, oddsportal, flashscore); if one blocks
  you, move to the next source rather than fabricating.

NO-FABRICATION RULES
  * Every factual row MUST cite >=1 REAL `source_ids` URL you actually fetched.
  * If you cannot source a row, set "row_status": "unknown" with a low "confidence"
    and EMPTY source_ids — never invent a player, position, pattern, or URL.
  * The probable lineup should be ELEVEN players if you can source it; otherwise emit
    whatever you can source and set row_status="probable" or "unknown" accordingly.

Return ONLY the JSON object now."""


# --------------------------------------------------------------------------- #
# parsing + validation
# --------------------------------------------------------------------------- #
def _parse_bundle(text: str) -> dict:
    """Parse the agent text into the bundle dict (tolerant of fences/prose)."""
    parsed = extract_json(text)
    if parsed is None:
        try:
            parsed = json.loads((text or "").strip())
        except Exception as exc:  # pragma: no cover - defensive
            raise ValueError(
                f"could not parse JSON bundle from agent output: {exc}") from exc
    if not isinstance(parsed, dict):
        raise ValueError(
            f"agent did not return a JSON object bundle (got {type(parsed).__name__})")
    return parsed


# validate_<rowtype> dispatch into the contracts module.
def _validate_row(rowtype: str, payload: dict):
    fn = getattr(_contracts, f"validate_{rowtype}", None)
    if not callable(fn):  # pragma: no cover - contracts always exposes these
        raise ValueError(f"no validator for rowtype {rowtype!r}")
    return fn(payload)


def _to_dict(obj: Any) -> dict:
    """Coerce a validated pydantic row to a plain JSON-friendly dict."""
    dump = getattr(obj, "model_dump", None)
    if callable(dump):
        return dump(mode="json")
    return dict(obj) if isinstance(obj, dict) else dict(vars(obj))


import threading as _threading

# Serializes the read-modify-write merge so two team acquisitions can run in
# parallel (slow web calls overlap) without racing on the shared JSONL files.
_PERSIST_LOCK = _threading.Lock()


def acquire_team_context(team_name: str, fifa_code: str, match_id: str,
                         opponent_name: str, runner: Optional[Any] = None,
                         persist: bool = True,
                         team_context_dir: str = TEAM_CONTEXT_DIR,
                         opponent_code: str = "",
                         enrich_xg: bool = True,
                         xg_get: Optional[Any] = None) -> dict:
    """Acquire ALL team-context row types for ONE team via a single WEB agent call.

    Drives ``runner`` (web-capable, ``pure=False`` by default) to research and return
    ONE JSON bundle of structured rows for ``team_name``. Each row is validated through
    ``wcbolao.team_context.contracts``; INVALID rows are DROPPED and recorded in
    ``problems`` (never crash the run). The RFC section 3 hard rule — no player
    referenced by lineup / availability / play_pattern unless it exists in
    player_profile — is enforced here: an offending row is reported as a problem.

    Parameters
    ----------
    team_name, fifa_code, match_id, opponent_name
        Identify the subject team + the upcoming fixture/opponent.
    runner
        Injected runner with ``.run(prompt) -> result(.text)``. Defaults to the
        production web-capable runner (``pure=False, skip_permissions=True``). Tests
        pass a ``FakeRunner`` so no network call happens.
    persist
        If True, append validated rows (deduped by stable id, stale rows preserved)
        to ``data/team_context/<rowtype>.jsonl``.
    enrich_xg
        If True (default), backfill REAL xG into ``match_lineup_context`` rows whose
        xG is null or a 0.0 placeholder, deterministically from ESPN (and optionally
        StatsBomb) via :mod:`wcbolao.acquire.xg`. Best-effort: never raises, never
        adds a ``problem`` — only records human-readable ``xg_notes``.
    xg_get
        Optional injected ``url -> JSON`` getter for the xG backfill (tests pass a
        fake so no network call happens). Defaults to a real ``urllib`` fetch.

    Returns
    -------
    dict
        ::

            {
              "team_id": ..., "match_id": ...,
              "rows": {rowtype: [validated_row_dict, ...], ...},
              "counts": {rowtype: <int>, ...},
              "problems": [<str>, ...],
              "source_ledger": [<url>, ...],
              "persisted": {rowtype: <written_count>, ...} | {},
              "xg_notes": [<str>, ...],   # what the xG backfill did / could not do
            }
    """
    if runner is None:
        runner = default_runner()

    tid = team_id_for(fifa_code)
    prompt = build_prompt(team_name, fifa_code, match_id, opponent_name, opponent_code)
    result = runner.run(prompt)
    text = getattr(result, "text", "") or ""

    bundle = _parse_bundle(text)

    problems: list[str] = []
    rows: dict[str, list[dict]] = {rowtype: [] for _, rowtype, _ in _BUNDLE_SCHEMA}

    # ---- validate every row type, dropping + logging invalid rows --------- #
    for bundle_key, rowtype, is_list in _BUNDLE_SCHEMA:
        raw = bundle.get(bundle_key)
        if raw is None:
            if rowtype not in _OPTIONAL_ROWTYPES:
                problems.append(f"{rowtype}: missing from agent bundle")
            continue
        candidates = raw if is_list else [raw]
        if not isinstance(candidates, list):
            problems.append(
                f"{rowtype}: expected {'list' if is_list else 'object'}, "
                f"got {type(raw).__name__}")
            continue
        for i, item in enumerate(candidates):
            if not isinstance(item, dict):
                problems.append(
                    f"{rowtype}[{i}]: expected JSON object, got {type(item).__name__}")
                continue
            try:
                validated = _validate_row(rowtype, item)
            except Exception as exc:  # contract breach -> drop + log, never crash
                problems.append(f"{rowtype}[{i}]: contract validation failed: {exc}")
                continue
            rows[rowtype].append(_to_dict(validated))

    # ---- RFC section 3 HARD RULE: referenced players must resolve --------- #
    known_players = {str(r.get("player_id")) for r in rows["player_profile"]
                     if r.get("player_id") is not None}

    def _flag_missing(rowtype: str, ref_pids: list[str], where: str) -> None:
        for pid in ref_pids:
            if str(pid) not in known_players:
                problems.append(
                    f"{rowtype} {where} references player_id {str(pid)!r} "
                    "with no player_profile row")

    for i, pat in enumerate(rows["play_pattern"]):
        pids = [p for p in (pat.get("core_player_ids") or [])] + \
               [p for p in (pat.get("supporting_player_ids") or [])]
        _flag_missing("play_pattern", pids,
                      f"{str(pat.get('play_id', i))!r}")

    lineup = rows["lineup_snapshot"]
    if lineup:
        lp = lineup[0]
        pids = [pl.get("player_id") for pl in (lp.get("players") or [])
                if isinstance(pl, dict) and pl.get("player_id")]
        _flag_missing("lineup_snapshot", pids,
                      f"{str(lp.get('match_id'))}/{str(lp.get('team_id'))}")

    for av in rows["availability_snapshot"]:
        pid = av.get("player_id")
        if pid is not None:
            _flag_missing("availability_snapshot", [pid],
                          f"{str(av.get('match_id'))}/{str(pid)}")

    # ---- backfill REAL xG into recent-form rows (deterministic, free) ----- #
    # Replaces null / 0.0-placeholder xG with ESPN expectedGoals (and optionally
    # StatsBomb) so match_lineup_context carries sourced xG instead of fabrications.
    # Best-effort: any failure is recorded as a note, never a problem/crash. Runs
    # BEFORE the ledger so backfilled source URLs are counted.
    xg_notes: list[str] = []
    if enrich_xg and rows["match_lineup_context"]:
        try:
            from wcbolao.acquire import xg as _xg
            _, xg_notes = _xg.enrich_match_lineup_context_rows(
                rows["match_lineup_context"], team_name, get=xg_get)
        except Exception as exc:  # never let xG backfill sink acquisition
            xg_notes = [f"xg enrichment skipped: {exc}"]

    # ---- source ledger: union of every cited source url ------------------- #
    ledger: list[str] = []
    seen: set[str] = set()
    for rowtype, rowlist in rows.items():
        for r in rowlist:
            for sid in (r.get("source_ids") or []):
                s = str(sid)
                if s and s not in seen:
                    seen.add(s)
                    ledger.append(s)

    counts = {rowtype: len(rowlist) for rowtype, rowlist in rows.items()}

    # ---- persist (dedup by id; stale rows preserved by merge_rows) -------- #
    persisted: dict[str, int] = {}
    if persist:
        with _PERSIST_LOCK:  # parallel team acquisitions serialize the merge
            for rowtype, rowlist in rows.items():
                if not rowlist:
                    continue
                try:
                    persisted[rowtype] = _store.merge_rows(
                        rowtype, rowlist, dir=team_context_dir)
                except Exception as exc:  # never let persistence crash acquisition
                    problems.append(f"{rowtype}: persist failed: {exc}")

    return {
        "team_id": tid,
        "match_id": match_id,
        "rows": rows,
        "counts": counts,
        "problems": problems,
        "source_ledger": ledger,
        "persisted": persisted,
        "xg_notes": xg_notes,
    }


__all__ = [
    "acquire_team_context",
    "build_prompt",
    "default_runner",
    "team_id_for",
    "player_slug",
    "DEFAULT_MODEL",
    "TEAM_CONTEXT_DIR",
]
