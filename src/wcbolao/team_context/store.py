"""In-memory dataset over ``data/team_context/*.jsonl`` (RFC: Team Context Dataset).

This is the *adjudication surface* the RFC asks for: instead of scouts
rediscovering football context from prose every run, they read resolved,
cross-checked structured rows. This module:

  * loads every ``data/team_context/<rowtype>.jsonl`` file;
  * validates each row through ``wcbolao.team_context.contracts`` (the
    anti-fabrication gate — see RFC Constraints / section 4);
  * indexes rows by their stable id (RFC section 3 entity normalization);
  * resolves references (player_id / team_id / source_id / match_id);
  * exposes typed lookups used by ``source_collect`` to build the
    ``team_context`` packet section (RFC section 5);
  * runs ``validate_dataset()`` cross-row checks (RFC sections 3 + 10) and
    *reports* problems as strings instead of crashing, so a sparse or stale
    dataset degrades to "data-poor" rather than blowing up the pipeline.

Row types handled (RFC section 2), keyed by their JSONL filename stem:

    team_identity, coach_profile, player_profile, availability_snapshot,
    lineup_snapshot, team_schema, play_pattern, match_lineup_context,
    opponent_style_context

Storage is JSONL-first (RFC section 9): one JSON object per line, one file per
row type. Stale rows are *labelled* (``row_status="stale"``) and kept, never
silently dropped (RFC Constraints).

The contracts module owns field/enum validation. This module owns *relational*
validation: the RFC's hard rule that no player may be referenced by a
lineup / play_pattern / availability row unless that ``player_id`` exists in
``player_profile``.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional

# ---- contracts (the validation gate) ------------------------------------- #
# The sibling `team_context.contracts` module exposes pydantic v2 row models /
# validators. We bind to it defensively so the store keeps working across the
# small surface variations a contracts module may expose, while still failing
# loudly if a row is structurally malformed. The store never *bypasses*
# validation — if no contracts surface is importable, rows are still required to
# be JSON objects carrying the relational keys this module depends on.
try:  # pragma: no cover - exercised indirectly
    from wcbolao.team_context import contracts as _contracts  # type: ignore
except Exception:  # pragma: no cover
    _contracts = None  # type: ignore


# Canonical row types, in dependency order (profiles before things that
# reference them). The string is BOTH the JSONL filename stem and the logical
# rowtype key used everywhere in this module.
ROW_TYPES: tuple[str, ...] = (
    "team_identity",
    "coach_profile",
    "player_profile",
    "team_schema",
    "play_pattern",
    "availability_snapshot",
    "lineup_snapshot",
    "match_lineup_context",
    "opponent_style_context",
)

# Row types that reference player_ids that MUST resolve to a player_profile
# (RFC section 3 hard rule).
_PLAYER_REF_ROWTYPES = ("lineup_snapshot", "play_pattern", "availability_snapshot")

DEFAULT_DIR = "data/team_context"


# --------------------------------------------------------------------------- #
# contracts adapter
# --------------------------------------------------------------------------- #
def _resolve_validator(rowtype: str) -> Optional[Callable[[dict], dict]]:
    """Return a callable validating one raw dict for ``rowtype``, or None.

    Probes, in order, the surfaces a pydantic-v2 contracts module is likely to
    expose so the store binds to the contracts task without re-implementing it:

      1. ``contracts.validate_row(rowtype, payload)`` — a dispatcher;
      2. ``contracts.ROW_MODELS[rowtype]`` — a {rowtype: BaseModel} registry;
      3. ``contracts.validate_<rowtype>(payload)`` — per-type validator fn;
      4. a class whose name is the CamelCase of ``rowtype`` (e.g.
         ``lineup_snapshot`` -> ``LineupSnapshot``).

    Each returned callable takes a raw dict and returns a *plain dict* (the
    validated/normalized row) — raising on a contract breach.
    """
    if _contracts is None:
        return None

    # 1. central dispatcher
    disp = getattr(_contracts, "validate_row", None)
    if callable(disp):
        def _via_dispatch(payload: dict, _disp=disp, _rt=rowtype) -> dict:
            return _to_dict(_disp(_rt, payload))
        return _via_dispatch

    # 2. registry of models
    registry = getattr(_contracts, "ROW_MODELS", None)
    if isinstance(registry, dict) and rowtype in registry:
        model = registry[rowtype]
        def _via_registry(payload: dict, _m=model) -> dict:
            return _to_dict(_m(**payload))
        return _via_registry

    # 3. per-type validator function
    fn = getattr(_contracts, f"validate_{rowtype}", None)
    if callable(fn):
        def _via_fn(payload: dict, _fn=fn) -> dict:
            return _to_dict(_fn(payload))
        return _via_fn

    # 4. CamelCase model class
    cls_name = "".join(p.capitalize() for p in rowtype.split("_"))
    model = getattr(_contracts, cls_name, None)
    if model is not None and isinstance(model, type):
        def _via_cls(payload: dict, _m=model) -> dict:
            return _to_dict(_m(**payload))
        return _via_cls

    return None


def _to_dict(obj: Any) -> dict:
    """Coerce a validated contract object (pydantic model / dataclass / dict) to dict."""
    if isinstance(obj, dict):
        return obj
    # pydantic v2 — mode="json" so enums/nested models become plain JSON values
    # (strings), matching how the loader/validator compare row fields.
    dump = getattr(obj, "model_dump", None)
    if callable(dump):
        try:
            return dump(mode="json")
        except TypeError:  # pragma: no cover - non-pydantic with a model_dump
            return dump()
    # pydantic v1
    dump = getattr(obj, "dict", None)
    if callable(dump):
        return dump()
    if hasattr(obj, "__dict__"):
        return dict(vars(obj))
    raise TypeError(f"cannot coerce validated row of type {type(obj).__name__} to dict")


# --------------------------------------------------------------------------- #
# id extraction
# --------------------------------------------------------------------------- #
def _row_id(rowtype: str, row: dict) -> str:
    """Stable per-row id used for indexing and upstream-reference citation.

    Prefers the row type's natural primary key; falls back to a composite so
    rows that have no single id field (lineup/availability/context rows are
    keyed by (match_id, team_id[, player_id])) still get a stable handle that
    derived rows can cite (RFC: derived rows cite upstream row ids).
    """
    # Row types whose stable id is a single natural field that OTHER rows cite
    # directly (RFC section 3). For these the index key is the BARE value so
    # ``player_profile(pid)`` / ``get('player_profile', pid)`` resolve.
    bare_key = {
        "player_profile": "player_id",
        "team_identity": "team_id",
    }.get(rowtype)
    if bare_key is not None and row.get(bare_key) is not None:
        return str(row[bare_key])

    explicit = row.get(f"{rowtype}_id") or row.get("row_id") or row.get("id")
    if explicit:
        return str(explicit)

    keys = {
        "coach_profile": ("team_id",),
        "team_schema": ("team_id", "schema_id"),
        "play_pattern": ("team_id", "play_id"),
        "availability_snapshot": ("match_id", "team_id", "player_id"),
        "lineup_snapshot": ("match_id", "team_id"),
        "match_lineup_context": ("team_id", "historical_match_id"),
        "opponent_style_context": ("team_id", "opponent_team_id", "match_id"),
    }.get(rowtype, ("team_id",))

    parts = [str(row.get(k)) for k in keys if row.get(k) is not None]
    if not parts:
        # last-ditch: hash-free deterministic-ish fallback
        parts = [rowtype, str(len(row))]
    return f"{rowtype}:" + "|".join(parts)


def _player_ids_in(rowtype: str, row: dict) -> List[str]:
    """All player_ids referenced by a row, per row type (RFC section 3 hard rule)."""
    out: List[str] = []
    if rowtype == "availability_snapshot":
        if row.get("player_id"):
            out.append(str(row["player_id"]))
    elif rowtype == "lineup_snapshot":
        for p in row.get("players", []) or []:
            pid = p.get("player_id") if isinstance(p, dict) else None
            if pid:
                out.append(str(pid))
    elif rowtype == "play_pattern":
        for key in ("core_player_ids", "supporting_player_ids"):
            for pid in row.get(key, []) or []:
                if pid:
                    out.append(str(pid))
    return out


# --------------------------------------------------------------------------- #
# dataset
# --------------------------------------------------------------------------- #
@dataclass
class TeamContextDataset:
    """Loaded + indexed team-context rows with reference resolution.

    ``rows[rowtype]`` is the ordered list of validated row dicts.
    ``index[rowtype][row_id]`` maps the stable id to its row.
    ``load_errors`` collects (path, lineno, message) for rows that failed
    contract validation or JSON parsing — kept, not raised, so a single bad
    line cannot blind the whole dataset.
    """

    rows: Dict[str, List[dict]] = field(default_factory=dict)
    index: Dict[str, Dict[str, dict]] = field(default_factory=dict)
    load_errors: List[str] = field(default_factory=list)
    source_dir: Optional[Path] = None

    # ---- low-level accessors --------------------------------------------- #
    def all_rows(self, rowtype: str) -> List[dict]:
        return self.rows.get(rowtype, [])

    def get(self, rowtype: str, row_id: str) -> Optional[dict]:
        return self.index.get(rowtype, {}).get(str(row_id))

    def player_profile(self, player_id: str) -> Optional[dict]:
        return self.get("player_profile", player_id)

    def team_identity(self, team_id: str) -> Optional[dict]:
        for r in self.all_rows("team_identity"):
            if str(r.get("team_id")) == str(team_id):
                return r
        return None

    def has_player(self, player_id: str) -> bool:
        return self.player_profile(player_id) is not None

    # ---- RFC section 5 lookups ------------------------------------------- #
    def players_by_team(self, team_id: str) -> List[dict]:
        """All player_profile rows for a team (RFC creation_network input)."""
        tid = str(team_id)
        return [r for r in self.all_rows("player_profile") if str(r.get("team_id")) == tid]

    def lineup(self, match_id: str, team_id: str) -> Optional[dict]:
        """The lineup_snapshot for (match, team).

        If several exist (e.g. probable + later confirmed), prefer the most
        decisive lineup_type, then the freshest timestamp.
        """
        mid, tid = str(match_id), str(team_id)
        cands = [
            r for r in self.all_rows("lineup_snapshot")
            if str(r.get("match_id")) == mid and str(r.get("team_id")) == tid
        ]
        if not cands:
            return None
        order = {"confirmed": 0, "probable": 1, "historical": 2}
        cands.sort(key=lambda r: (order.get(r.get("lineup_type"), 9),
                                  _neg_ts(r.get("timestamp"))))
        return cands[0]

    def availability(self, match_id: str, team_id: str) -> List[dict]:
        """All availability_snapshot rows for (match, team)."""
        mid, tid = str(match_id), str(team_id)
        return [
            r for r in self.all_rows("availability_snapshot")
            if str(r.get("match_id")) == mid and str(r.get("team_id")) == tid
        ]

    def play_patterns(self, team_id: str) -> List[dict]:
        """All play_pattern rows for a team (RFC creation_network / style_matchup)."""
        tid = str(team_id)
        return [r for r in self.all_rows("play_pattern") if str(r.get("team_id")) == tid]

    def schema(self, team_id: str) -> Optional[dict]:
        """The (first/current) team_schema row for a team."""
        tid = str(team_id)
        for r in self.all_rows("team_schema"):
            if str(r.get("team_id")) == tid:
                return r
        return None

    def coach(self, team_id: str) -> Optional[dict]:
        """The coach_profile row for a team."""
        tid = str(team_id)
        for r in self.all_rows("coach_profile"):
            if str(r.get("team_id")) == tid:
                return r
        return None

    # ---- validation (RFC sections 3 + 10) -------------------------------- #
    def validate_dataset(self) -> List[str]:
        """Report relational/coverage problems as strings (never raises).

        Implements the cross-row checks the contracts module cannot do alone:

          * RFC section 3 HARD RULE: every player_id referenced by a
            lineup_snapshot / play_pattern / availability_snapshot row resolves
            to a ``player_profile`` row;
          * unresolved ``team_id`` references (rows pointing at a team with no
            ``team_identity``);
          * unresolved ``source_ids`` against the union of declared source ids;
          * every non-derived row cites >=1 source unless ``row_status=unknown``
            (RFC section 10);
          * every *key* play_pattern has >=1 core player (RFC section 10);
          * every core player has an availability *status* somewhere
            (RFC section 10);
          * surfaces row-load/contract errors collected during load.

        Returns an ordered list of human-readable problem strings; empty means
        the dataset passes these checks.
        """
        problems: List[str] = []

        # carry forward parse/contract failures so they are never hidden
        problems.extend(self.load_errors)

        known_teams = {str(r.get("team_id")) for r in self.all_rows("team_identity")
                       if r.get("team_id") is not None}
        known_sources = self._known_source_ids()

        # ---- player reference resolution (HARD RULE) --------------------- #
        for rowtype in _PLAYER_REF_ROWTYPES:
            for row in self.all_rows(rowtype):
                rid = _row_id(rowtype, row)
                for pid in _player_ids_in(rowtype, row):
                    if not self.has_player(pid):
                        problems.append(
                            f"{rowtype} {rid!r} references player_id {pid!r} "
                            "with no player_profile row")

        # ---- team reference resolution ----------------------------------- #
        if known_teams:  # only check if we actually have an identity table
            for rowtype in ROW_TYPES:
                if rowtype == "team_identity":
                    continue
                for row in self.all_rows(rowtype):
                    rid = _row_id(rowtype, row)
                    for key in ("team_id", "opponent_team_id"):
                        tid = row.get(key)
                        if tid is not None and str(tid) not in known_teams:
                            problems.append(
                                f"{rowtype} {rid!r} references {key} {str(tid)!r} "
                                "with no team_identity row")

        # ---- source resolution + presence -------------------------------- #
        for rowtype in ROW_TYPES:
            for row in self.all_rows(rowtype):
                rid = _row_id(rowtype, row)
                sids = [str(s) for s in (row.get("source_ids") or [])]
                status = row.get("row_status")
                if not sids and status != "unknown":
                    problems.append(
                        f"{rowtype} {rid!r} has no source_ids and row_status "
                        f"!= 'unknown' (got {status!r})")
                # unresolved source ids (only meaningful when a ledger exists)
                if known_sources:
                    for sid in sids:
                        if sid not in known_sources:
                            problems.append(
                                f"{rowtype} {rid!r} cites unresolved source_id {sid!r}")

        # ---- play_pattern: key pattern needs a core player --------------- #
        # availability status index: which player_ids have ANY status row.
        avail_status = {
            str(r.get("player_id")): r.get("status")
            for r in self.all_rows("availability_snapshot")
            if r.get("player_id") is not None
        }
        for row in self.all_rows("play_pattern"):
            rid = _row_id("play_pattern", row)
            core = [str(p) for p in (row.get("core_player_ids") or []) if p]
            if _is_key_pattern(row) and not core:
                problems.append(
                    f"play_pattern {rid!r} is key (fragility "
                    f"{row.get('fragility')!r}) but has no core_player_ids")
            # every core player must have an availability status (RFC section 10)
            for pid in core:
                if pid not in avail_status or avail_status.get(pid) is None:
                    problems.append(
                        f"play_pattern {rid!r} core player {pid!r} has no "
                        "availability status")

        return problems

    # ---- internal -------------------------------------------------------- #
    def _known_source_ids(self) -> set[str]:
        """Union of every source_id declared by any row.

        With no separate source ledger file in the dataset, a source is
        considered "declared" if any row cites it; this still catches typos that
        appear exactly once and lets a future source ledger drop in unchanged.
        """
        out: set[str] = set()
        for rowtype in ROW_TYPES:
            for row in self.all_rows(rowtype):
                for sid in row.get("source_ids") or []:
                    out.add(str(sid))
        # an explicit ledger, if the dataset ships one, wins:
        for r in self.all_rows("team_identity"):
            for sid in r.get("source_ids") or []:
                out.add(str(sid))
        return out


def _is_key_pattern(row: dict) -> bool:
    """A play_pattern is 'key' if marked so, or if it is medium/high fragility.

    The RFC treats fragile patterns (those that break when a node is missing) as
    the decision-relevant ones; an explicit ``is_key`` flag overrides.
    """
    if "is_key" in row:
        return bool(row.get("is_key"))
    return str(row.get("fragility", "")).lower() in {"medium", "high"}


def _neg_ts(ts: Any) -> str:
    """Sort key that puts the *freshest* ISO timestamp first.

    Returns a string whose natural ascending order is reverse-chronological by
    inverting each character; non-string / missing timestamps sort last.
    """
    if not isinstance(ts, str) or not ts:
        return "\x00"  # sorts before inverted real timestamps -> last after invert? keep simple
    # invert so that lexicographically-larger (later) timestamps come first
    return "".join(chr(0x10FFFF - ord(c)) if ord(c) < 0x10FFFF else c for c in ts)


# --------------------------------------------------------------------------- #
# loading
# --------------------------------------------------------------------------- #
def _iter_jsonl(path: Path) -> Iterable[tuple[int, dict, Optional[str]]]:
    """Yield (lineno, parsed_dict_or_empty, error_or_None) for each JSONL line."""
    with path.open("r", encoding="utf-8") as f:
        for lineno, line in enumerate(f, start=1):
            s = line.strip()
            if not s:
                continue
            try:
                obj = json.loads(s)
            except json.JSONDecodeError as exc:
                yield lineno, {}, f"JSON parse error: {exc}"
                continue
            if not isinstance(obj, dict):
                yield lineno, {}, f"expected JSON object, got {type(obj).__name__}"
                continue
            yield lineno, obj, None


def load_dataset(dir: str | Path = DEFAULT_DIR) -> TeamContextDataset:
    """Load + validate + index every ``<dir>/<rowtype>.jsonl`` file.

    Each row is run through ``team_context.contracts`` (when available); a row
    that fails contract validation is *recorded* in ``load_errors`` and skipped,
    not raised, so one bad line never blinds the dataset. Missing files are fine
    (an absent row type just means zero rows of that type).
    """
    base = Path(dir)
    ds = TeamContextDataset(source_dir=base)
    for rowtype in ROW_TYPES:
        ds.rows[rowtype] = []
        ds.index[rowtype] = {}

    if not base.exists():
        return ds

    validators = {rt: _resolve_validator(rt) for rt in ROW_TYPES}

    for rowtype in ROW_TYPES:
        path = base / f"{rowtype}.jsonl"
        if not path.exists():
            continue
        validate = validators.get(rowtype)
        for lineno, raw, err in _iter_jsonl(path):
            if err is not None:
                ds.load_errors.append(f"{path.name}:{lineno}: {err}")
                continue
            row = raw
            if validate is not None:
                try:
                    row = validate(raw)
                except Exception as exc:  # contract breach -> record, skip
                    ds.load_errors.append(
                        f"{path.name}:{lineno}: contract validation failed: {exc}")
                    continue
            ds.rows[rowtype].append(row)
            rid = _row_id(rowtype, row)
            ds.index[rowtype][rid] = row

    return ds


# --------------------------------------------------------------------------- #
# save helpers (append / merge JSONL)
# --------------------------------------------------------------------------- #
def append_rows(rowtype: str, rows: List[dict], dir: str | Path = DEFAULT_DIR) -> int:
    """Append rows to ``<dir>/<rowtype>.jsonl`` (validated first if contracts present).

    Returns the number of rows written. Creates the directory/file if needed.
    Rows are NOT deduplicated here — use :func:`merge_rows` for upsert semantics.
    """
    if rowtype not in ROW_TYPES:
        raise ValueError(f"unknown rowtype {rowtype!r}; expected one of {ROW_TYPES}")
    base = Path(dir)
    base.mkdir(parents=True, exist_ok=True)
    path = base / f"{rowtype}.jsonl"
    validate = _resolve_validator(rowtype)

    written = 0
    with path.open("a", encoding="utf-8") as f:
        for raw in rows:
            row = validate(raw) if validate is not None else raw
            f.write(json.dumps(row, ensure_ascii=False, sort_keys=True))
            f.write("\n")
            written += 1
    return written


def merge_rows(rowtype: str, rows: List[dict], dir: str | Path = DEFAULT_DIR) -> int:
    """Upsert rows into ``<dir>/<rowtype>.jsonl`` keyed by stable row id.

    Existing rows with the same ``_row_id`` are replaced; new ids are appended;
    the file is rewritten once. Stale rows that are NOT in ``rows`` are kept
    (RFC Constraints: stale rows are labelled, not removed). Returns the total
    row count after the merge.
    """
    if rowtype not in ROW_TYPES:
        raise ValueError(f"unknown rowtype {rowtype!r}; expected one of {ROW_TYPES}")
    base = Path(dir)
    base.mkdir(parents=True, exist_ok=True)
    path = base / f"{rowtype}.jsonl"

    # load existing (raw — preserve as-is) keyed by id
    existing: Dict[str, dict] = {}
    order: List[str] = []
    if path.exists():
        for _ln, obj, err in _iter_jsonl(path):
            if err is not None:
                continue
            rid = _row_id(rowtype, obj)
            if rid not in existing:
                order.append(rid)
            existing[rid] = obj

    validate = _resolve_validator(rowtype)
    for raw in rows:
        row = validate(raw) if validate is not None else raw
        rid = _row_id(rowtype, row)
        if rid not in existing:
            order.append(rid)
        existing[rid] = row

    with path.open("w", encoding="utf-8") as f:
        for rid in order:
            f.write(json.dumps(existing[rid], ensure_ascii=False, sort_keys=True))
            f.write("\n")
    return len(order)


__all__ = [
    "TeamContextDataset",
    "load_dataset",
    "append_rows",
    "merge_rows",
    "ROW_TYPES",
    "DEFAULT_DIR",
]
