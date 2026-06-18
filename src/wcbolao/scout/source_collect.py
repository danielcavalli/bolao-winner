"""Stage 1 `source_collect` (RFC §2.1): DETERMINISTIC collector.

Assembles, per match, an input packet = match metadata + market prior (Shin-devig +
Dixon-Coles fit from wc_data) + the cited evidence ledger for that match's teams.
The agent stages may ONLY cite source_ids that appear here -> provenance is closed.
"""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
from typing import Any, Optional

import yaml

from wcbolao.data.matches import MATCHES
from wcbolao.data.codes import TEAM_CODES
from wcbolao.market.engine import consensus_targets, fit_dc


def load_facts(path: str) -> list[dict]:
    facts = []
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if line:
            facts.append(json.loads(line))
    return facts


def market_summary(m: dict) -> dict:
    pH, pD, pA, pO = consensus_targets(m["x12"], m["ou25"])
    lh, la, rho, err = fit_dc((pH, pD, pA, pO))
    return {"p_home": round(pH, 3), "p_draw": round(pD, 3), "p_away": round(pA, 3),
            "p_over25": round(pO, 3), "lambda_home": round(lh, 2), "lambda_away": round(la, 2),
            "n_books_1x2": len(m["x12"])}


# --------------------------------------------------------------------------- #
# Team-context section (RFC_TEAM_CONTEXT_DATASET.md section 5)                 #
# --------------------------------------------------------------------------- #
# Map team display name -> canonical team_id. The RFC (section 3) defines the
# canonical team_id as fifa_code-lowercased. We invert TEAM_CODES (code->name)
# so e.g. "Argentina" -> "ARG" -> "arg". The dataset's own team_identity rows
# win when present (so a dataset that uses a different canonical id still
# resolves), with the fifa-code slug as a deterministic fallback.
_NAME_TO_FIFA_CODE: dict[str, str] = {name: code for code, name in TEAM_CODES.items()}


def _fallback_team_id(team_name: str) -> str:
    """RFC section-3 canonical team_id fallback: fifa_code-lowercased.

    When the FIFA code is unknown, slug the team name so the id is still stable
    and lowercase (never raises — an unresolved team just degrades to empty
    team-context, which keeps the packet building).
    """
    code = _NAME_TO_FIFA_CODE.get(team_name)
    if code:
        return code.lower()
    return team_name.strip().lower().replace(" ", "-")


def _resolve_team_id(dataset: Any, team_name: str) -> str:
    """Resolve a display name to the dataset's canonical team_id.

    Prefers a ``team_identity`` row whose ``team_name`` or ``fifa_code`` matches
    (so the dataset's own canonical id is honoured), else falls back to the
    RFC section-3 fifa_code-lowercased slug.
    """
    fallback = _fallback_team_id(team_name)
    if dataset is None:
        return fallback
    code = _NAME_TO_FIFA_CODE.get(team_name)
    try:
        rows = dataset.all_rows("team_identity")
    except Exception:
        return fallback
    for r in rows or []:
        if str(r.get("team_name")) == team_name:
            return str(r.get("team_id"))
        if code is not None and str(r.get("fifa_code")).upper() == code.upper():
            return str(r.get("team_id"))
    # also accept the fallback id itself if a row already uses it
    for r in rows or []:
        if str(r.get("team_id")) == fallback:
            return fallback
    return fallback


def _team_block(dataset: Any, match_id: str, team_name: str) -> dict:
    """Build the RFC section-5 per-team team_context block.

    Reads ONLY already-loaded/validated rows from the dataset and the derived
    roster_continuity + coverage gate. Every lookup is best-effort: any missing
    piece degrades to {}/[] so nothing in the packet pipeline breaks.
    """
    block: dict[str, Any] = {
        "team_id": _resolve_team_id(dataset, team_name),
        "coach_profile": {},
        "team_schema": {},
        "probable_lineup": {},
        "availability": [],
        "play_patterns": [],
        "roster_continuity": [],
        "coverage": {},
    }
    if dataset is None:
        return block

    tid = block["team_id"]
    try:
        block["coach_profile"] = dataset.coach(tid) or {}
    except Exception:
        pass
    try:
        block["team_schema"] = dataset.schema(tid) or {}
    except Exception:
        pass
    try:
        block["probable_lineup"] = dataset.lineup(match_id, tid) or {}
    except Exception:
        pass
    try:
        block["availability"] = list(dataset.availability(match_id, tid) or [])
    except Exception:
        pass
    try:
        block["play_patterns"] = list(dataset.play_patterns(tid) or [])
    except Exception:
        pass

    # derived: roster_continuity rows for THIS team in THIS match
    try:
        from wcbolao.team_context.derived import build_continuity_rows

        cont = build_continuity_rows(dataset, match_id)
        block["roster_continuity"] = [
            r for r in cont if str(r.get("team_id")) == str(tid)
        ]
    except Exception:
        block["roster_continuity"] = []

    # derived: coverage gate for THIS team
    try:
        from wcbolao.team_context.coverage import coverage_for_team

        cov = coverage_for_team(dataset, match_id, tid)
        block["coverage"] = (
            cov.model_dump(mode="json") if hasattr(cov, "model_dump") else dict(cov)
        )
    except Exception:
        block["coverage"] = {}

    return block


def team_context_section(
    match_id: str,
    home_team: str,
    away_team: str,
    dataset: Optional[Any] = None,
) -> dict:
    """RFC section-5 ``team_context`` block: {"home": {...}, "away": {...}}.

    ``dataset`` is a loaded ``TeamContextDataset``. When omitted, it is loaded
    best-effort from the default JSONL dir; if that dir is absent/empty the
    blocks come back structurally complete but empty, so the predict flow keeps
    working unchanged. Each side carries coach_profile, team_schema,
    probable_lineup, availability, play_patterns, roster_continuity and the
    coverage gate — all sourced from validated/derived rows (no fabrication).
    """
    if dataset is None:
        try:
            from wcbolao.team_context.store import load_dataset

            dataset = load_dataset()
        except Exception:
            dataset = None

    return {
        "home": _team_block(dataset, match_id, home_team),
        "away": _team_block(dataset, match_id, away_team),
    }


def build_packet(match_id: str, key: str, kickoff: str, facts: list[dict],
                 dataset: Optional[Any] = None) -> dict:
    m = MATCHES[key]
    home, away = m["teams"]
    mfacts = [f for f in facts if f["match_id"] == match_id]

    sources: list[dict] = []
    seen: dict[tuple, int] = {}

    def src_id(f) -> int:
        k = (f["url"], f["evidence"])
        if k not in seen:
            seen[k] = len(sources)
            sources.append({"id": len(sources), "url": f["url"], "publisher": f["publisher"],
                            "retrieved_at": f["retrieved_at"], "evidence": f["evidence"],
                            "source_type": f["source_type"]})
        return seen[k]

    team_evidence: dict[str, list] = {home: [], away: []}
    for f in mfacts:
        sid = src_id(f)
        team_evidence.setdefault(f["team"], []).append(
            {"statement": f["statement"], "source_ids": [sid]})

    packet = {
        "match_id": match_id, "key": key, "kickoff_et": kickoff,
        "teams": [home, away], "group": m.get("group"),
        "market": market_summary(m),
        "sources": sources,
        "team_evidence": team_evidence,
        "n_evidence_facts": len(mfacts),
    }
    # RFC section 5: optionally attach the structured team-context block when a
    # dataset is supplied. Additive only — when no dataset is given the packet is
    # byte-for-byte the legacy shape, so existing provenance/hash tests hold.
    if dataset is not None:
        packet["team_context"] = team_context_section(match_id, home, away, dataset)
    packet["input_sha256"] = hashlib.sha256(
        json.dumps(packet, sort_keys=True).encode()).hexdigest()
    return packet


def collect_slate(slate_path: str) -> tuple[dict, list[dict]]:
    spec = yaml.safe_load(Path(slate_path).read_text())
    facts = load_facts(spec["facts"])
    packets = []
    for entry in spec["matches"]:
        packets.append(build_packet(entry["match_id"], entry["key"],
                                    entry.get("kickoff_et", ""), facts))
    return spec, packets
