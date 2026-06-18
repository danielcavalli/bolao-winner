"""Agent stages of the scout graph (RFC §2) with the validation gate.

Each stage: build a versioned prompt from the input packet -> OpenCode runner ->
extract JSON -> wrap with canonical provenance (sources fixed by source_collect, so
the agent can only CITE the ledger, never invent it) -> validate against ScoutOutput
-> on failure, ONE repair attempt feeding the validation error back -> persist
prompt/raw/parsed/validation artifacts. Unsourced facts and over-cap adjustments FAIL.
"""
from __future__ import annotations
import json
from pathlib import Path
from typing import Optional

from pydantic import ValidationError

from .runner import OpenCodeRunner, extract_json, RunnerError
from .contracts import validate_scout_payload, ScoutOutput, ADJ_CAPS

PROMPT_VERSION = "v1"

_COMMON = """You are stage `{stage}` of an auditable football market-maker pipeline.
You receive an INPUT PACKET: the betting-market price (already efficient) plus CITED
team evidence. Reason ONLY from the packet. Do not browse. Do not invent facts.

Return ONLY a single JSON object (no prose, no code fences) with EXACTLY these keys:
{{"claims": [...], "features": {{...}}, "uncertainty": "low|medium|high", "red_flags": [...]}}

Each claim object: {{"claim_class": "fact|inference|model_adjustment|unknown",
  "statement": str, "source_ids": [int,...], "target": str|null, "value": float|null,
  "cap": float|null, "confidence": float|null, "market_known": bool|null}}

RULES (validation will REJECT violations):
- A "fact" claim MUST cite source_ids that index into packet.sources. If you cannot
  cite the ledger, use "inference" or "unknown" instead — never an unsourced fact.
- "market_known": true if the betting price likely already reflects this signal.
- A "model_adjustment" needs target in {{home_xg, away_xg, draw_mass, total_goals}},
  a numeric "value" (goals for xg/total, probability-points for draw_mass), a "cap",
  and "confidence" in [0,1]. |value| MUST be <= cap. Caps by evidence quality:
  analyst_preview <=0.10 xg / 0.03 draw; injury_report/official_lineup <=0.25 / 0.06;
  odds_screen 0.00 (never re-adjust market info). Never flip favourite<->underdog on
  qualitative evidence alone. If market_known is true, keep |value| near 0.
INPUT PACKET:
{packet}

TASK: {task}
"""

_TASKS = {
 "creation_network":
   "For EACH team identify how chances are created (central playmaker / wide / set-piece / "
   "transition / pressing / target-forward / individual / distributed) and FLAG single-"
   "point-of-failure creation nodes and whether they are fit/in-form/available. "
   "REASON PRIMARILY from the STRUCTURED rows in packet.team_context[home|away]: use "
   "play_patterns (each play_pattern's phase, core_player_ids, supporting_player_ids, "
   "fragility, failure_mode) and the player_profile / probable_lineup rows they reference "
   "to ground the creation nodes — do NOT rediscover this from prose when a structured row "
   "exists. CITE the team-context row ids you relied on inside each claim's statement "
   "(e.g. the play_id / player_id), in addition to any packet source_ids. If a team's "
   "coverage shows data_poor (or play_patterns are absent), avoid confident creation-"
   "dependency claims and emit inference/unknown instead. Output facts (cited), inferences, "
   "and unknowns. features should include per-team {creation_dependency, key_nodes, "
   "node_status}. No model_adjustment claims in this stage.",
 "roster_ledger":
   "For EACH team, reconcile the expected starting XI against availability evidence and focus "
   "on the KEY creation nodes (the chance-creation engine, not squad depth). "
   "REASON PRIMARILY from the STRUCTURED rows in packet.team_context[home|away]: the "
   "probable_lineup (lineup_snapshot players + their deployed_position / role_fit / "
   "is_key_node), the availability rows (availability_snapshot status / expected_minutes_band), "
   "and the derived roster_continuity rows (starter_overlap, key_node_overlap, "
   "play_pattern_preservation, continuity_score). Adjudicate these rows rather than "
   "rediscovering the XI from prose; only fall back to packet team_evidence where a structured "
   "row is missing. Decide which key creation-nodes are AVAILABLE versus MISSING, and rate how "
   "intact the side is via roster_continuity in [0,1] (1.0 = full strength, lower as more key "
   "nodes are out / uncertain), preferring the derived continuity_score when present. CITE the "
   "team-context row ids you used (player_id / match_id+team_id of the lineup / availability / "
   "roster_continuity rows) in each claim's statement, plus any packet source_ids. If a team's "
   "coverage is data_poor (no probable/confirmed lineup, no key-node availability, or missing "
   "play patterns), DO NOT assert confident continuity — use inference/unknown and flag it. "
   "Output facts (cited to source_ids), inferences for anything you reason rather than read, "
   "and unknowns where evidence is absent — never an unsourced fact. features MUST be per-team "
   "{available_key_nodes:[str], missing_key_nodes:[str], continuity:float in [0,1]}. "
   "No model_adjustment claims in this stage.",
 "opponent_context":
   "Re-weight the RECENT-RESULT evidence per team by the QUALITY/STYLE/ROSTER-STATE of the "
   "opponent each result came against: a 4-0 over a rotated B-team or a low-block minnow is "
   "LOW weight; a tight win over a peer at full strength is HIGH weight. "
   "REASON PRIMARILY from the STRUCTURED rows reachable via packet.team_context: the "
   "match_lineup_context rows (historical formation, starter_player_ids, key_node_status, "
   "xg_for/against) and the opponent_style_context rows (opponent_style_tags, "
   "opponent_strength_band, opponent_roster_strength, style_similarity_to_next_opponent) "
   "rather than reconstructing opponent quality from prose. For EACH team summarise whether "
   "the form is signal or mirage and why, anchoring each judgement to those rows. CITE the "
   "team-context row ids (historical_match_id / match_id+opponent_team_id of the context rows) "
   "in each claim's statement, plus any packet source_ids. If coverage is data_poor or the "
   "opponent-style relevance is marked unknown, down-weight confidence and prefer "
   "inference/unknown. Output facts (cited), inferences, and unknowns; never an unsourced "
   "fact. features MUST be per-team {form_quality:'strong'|'solid'|'flattering'|'misleading'"
   "|'unknown', discount_notes:[str]} where discount_notes explain which results were "
   "up/down-weighted and why. No model_adjustment claims in this stage.",
 "style_matchup":
   "Analyze THIS specific fixture as a stylistic interaction (not team-by-team): pressing "
   "mismatch, low-block resistance, transition/counter exposure, set-piece edge, and opener "
   "conservatism (early-tournament caution suppressing goals). "
   "REASON PRIMARILY from the STRUCTURED rows in packet.team_context[home|away]: each side's "
   "team_schema (formation_family, in/out-of-possession shape, pressing_height, tempo, "
   "chance_creation_modes, defensive_risk_modes, set_piece_profile), its play_patterns "
   "(phase / fragility / required_roles), and the DEPLOYED roles in probable_lineup "
   "(deployed_position, deployed_role, role_fit) — interact the two schemas rather than "
   "inferring style from prose. Translate that read into SCORELINE-SHAPE hints. CITE the "
   "team-context row ids you used (schema_id / play_id / the lineup row) in each hint's "
   "justification, plus any packet source_ids. If either team's coverage is data_poor, keep "
   "the shape hints near 0 and mark the justification as inference/unknown. Output facts "
   "(cited), inferences, and unknowns; never an unsourced fact, and cite or clearly mark as "
   "inference the justification for each hint. features MUST be {blowout_tail:float in [-1,1] "
   "(+ = fatter rout tail / one-sided shape, - = compressed), draw_pressure:float in [-1,1] "
   "(+ = stalemate-prone, - = anti-draw), total_goals_lean:float in [-1,1] (+ = over, "
   "- = under)}. These are SHAPE hints only — the synthesis stage later turns them into "
   "bounded deltas, so do NOT emit model_adjustment claims here.",
 "market_maker_synthesis":
   "Convert the evidence + the prior creation_network features (in the packet under "
   "'prior') into BOUNDED model_adjustment claims for home_xg, away_xg, draw_mass and/or "
   "total_goals, each citing source_ids, declaring cap, confidence and market_known. Keep "
   "every adjustment within caps; set market_known=true (and value near 0) for anything "
   "the price already reflects. Add red_flags for any signal you suspect is already priced.",
 "red_team_review":
   "You are an ADVERSARIAL reviewer (different model family). Challenge the prior "
   "market_maker_synthesis (in packet 'prior') for: narrative overreach, double-counting "
   "market-known info, unsupported causality, and excessive adjustment size. Output "
   "inference/unknown claims and red_flags; propose tightened caps via model_adjustment "
   "claims with target like 'cap:home_xg' only if justified. Be skeptical by default.",
}


def build_prompt(stage: str, packet: dict, prior: Optional[dict] = None) -> str:
    pk = dict(packet)
    if prior is not None:
        pk = {**packet, "prior": prior}
    return _COMMON.format(stage=stage, packet=json.dumps(pk, indent=1), task=_TASKS[stage])


def _wrap(agent_obj: dict, packet: dict, stage: str, model: str, team=None) -> dict:
    return {
        "stage": stage, "match_id": packet["match_id"], "team": team,
        "model": model, "prompt_version": PROMPT_VERSION,
        "input_sha256": packet["input_sha256"],
        "sources": packet["sources"],                 # canonical ledger, fixed
        "claims": agent_obj.get("claims", []),
        "features": agent_obj.get("features", {}),
        "uncertainty": agent_obj.get("uncertainty", "high"),
        "red_flags": agent_obj.get("red_flags", []),
    }


def run_stage(runner: OpenCodeRunner, stage: str, packet: dict, artifact_dir: str,
              prior: Optional[dict] = None) -> dict:
    """Returns {ok, stage, model, validated(dict)|None, error, cost}. Persists artifacts."""
    d = Path(artifact_dir); d.mkdir(parents=True, exist_ok=True)
    (d / "input-packet.json").write_text(json.dumps({**packet, **({"prior": prior} if prior else {})}, indent=1))
    prompt = build_prompt(stage, packet, prior)

    def attempt(extra: str = "") -> tuple[Optional[ScoutOutput], str, dict, float]:
        res = runner.run(prompt + extra, artifact_dir=str(d))
        (d / "structured-response.raw.json").write_text(res.text)
        obj = extract_json(res.text)
        if obj is None:
            return None, "no JSON object in model output", {}, res.cost
        wrapped = _wrap(obj, packet, stage, runner.model)
        (d / "structured-response.json").write_text(json.dumps(wrapped, indent=2))
        try:
            validated = validate_scout_payload(wrapped)
            return validated, "", wrapped, res.cost
        except ValidationError as e:
            return None, str(e), wrapped, res.cost

    total_cost = 0.0
    try:
        validated, err, wrapped, cost = attempt()
        total_cost += cost
        if validated is None and err:                 # one repair pass
            repair = ("\n\nYOUR PREVIOUS OUTPUT FAILED VALIDATION:\n" + err[:800] +
                      "\nReturn corrected JSON only. Fix unsourced facts (use inference/"
                      "unknown), missing source_ids, and any |value|>cap.")
            validated, err, wrapped, cost = attempt(repair)
            total_cost += cost
    except RunnerError as e:
        (d / "schema-validation.json").write_text(json.dumps({"ok": False, "error": str(e)}))
        return {"ok": False, "stage": stage, "model": runner.model, "validated": None,
                "error": f"runner: {e}", "cost": total_cost}

    ok = validated is not None
    (d / "schema-validation.json").write_text(json.dumps(
        {"ok": ok, "error": None if ok else err[:800]}, indent=2))
    return {"ok": ok, "stage": stage, "model": runner.model,
            "validated": (validated.model_dump() if ok else None),
            "error": None if ok else err[:400], "cost": round(total_cost, 6)}
