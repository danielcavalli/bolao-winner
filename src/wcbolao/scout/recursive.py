"""RFC §4/§5 recursive LM scouting orchestrator — THE INTEGRATOR.

This module wires the Phase-A primitives (source-quality coverage gate,
deterministic caps, runner-stdin hardening, claim graph, follow-up adjudication)
into one auditable, replayable run:

    run_recursive(match_id, packet, config, run_dir, runner_factory) -> summary

Pipeline (RFC §4..§12, §15):

  0. Write ONE immutable ``input-packet.json``; compute ``packet_sha256``. Every
     scout instance reasons over the SAME packet (asserted by hash). FAIL CLOSED
     via :func:`build_source_coverage_report`: a ``blocked`` packet runs NO
     models. ``conditional_unknown`` proceeds but the result is flagged.
  1. Fan the four evidence stages (roster_ledger, creation_network,
     opponent_context, style_matchup) over each model FAMILY × replicates against
     the immutable packet (prompt via stdin + ``--file`` packet attachment).
     ``market_maker_synthesis`` does NOT run in this pass (RFC §5).
  2. :func:`build_claim_graph` -> claim-graph.json + consensus.json +
     disagreements.json (RFC §6/§7).
  3. :func:`select_followups` -> bounded adjudication calls (RFC §8) collecting
     accepted / rejected clusters + source-refresh-requests.json (RFC §9).
  4. ADJUDICATED SYNTHESIS (RFC §10): one ``market_maker_synthesis`` over the
     accepted/rejected clusters + unresolved high-impact unknowns + red flags +
     coverage report. For EVERY proposed ``model_adjustment``, CODE applies
     :func:`enforce_adjustment` (deterministic cap from supporting tiers). The
     model proposes; code decides the cap.
  5. RED-TEAM (RFC §11) with a DIFFERENT family than synthesis; a high-impact
     flag downgrades / marks the run conditional.
  6. Write accepted-adjustments.json + run-manifest.json (RFC §15).

Reproducibility: every instance persists prompt / raw stdout / parsed output /
validation / model id / cost / tokens under the §15 layout. Cost & call budgets
(RFC §12) are enforced throughout; the run stops on budget exhaustion or when
enough family agreement exists.

Nothing here invents a new claim-graph or cap policy — it reuses the fixed
Phase-A modules. The only network is the runner, which tests replace with an
injected ``runner_factory`` (no subprocess, no network).
"""
from __future__ import annotations

import hashlib
import json
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

from pydantic import ValidationError

from wcbolao.scout.adjudication import (
    build_adjudication_prompt,
    parse_adjudication,
    source_refresh_request,
)
from wcbolao.scout.caps import enforce_adjustment
from wcbolao.scout.claim_graph import build_claim_graph, select_followups
from wcbolao.scout.contracts import ClaimClass, validate_scout_payload
from wcbolao.scout.runner import OpenCodeRunner, RunnerError, extract_json
from wcbolao.scout.source_quality import (
    SourceTier,
    assign_tier,
    build_source_coverage_report,
)
from wcbolao.scout.stages import PROMPT_VERSION, build_prompt
from wcbolao import ui


# --------------------------------------------------------------------------- #
# Core types (RFC §4).                                                        #
# --------------------------------------------------------------------------- #
@dataclass
class ModelSpec:
    """One model family in the scouting panel (RFC §4)."""

    model: str
    variant: str = "high"
    family: str = ""
    role: str = "scout"
    replicates: int = 2
    timeout: int = 600
    max_retries: int = 2

    def __post_init__(self) -> None:
        if not self.family:
            # derive a stable family token from the model id (after provider /).
            tail = self.model.split("/")[-1]
            self.family = tail.split("-")[0] or tail

    @property
    def provider_slug(self) -> str:
        """Filesystem-safe ``provider_model`` slug for the §15 artifact layout."""
        return _slug(self.model)


@dataclass
class RecursiveScoutConfig:
    """RFC §4 recursive scout configuration + RFC §12 budget controls."""

    models: list[ModelSpec]
    stages: tuple[str, ...] = (
        "roster_ledger",
        "creation_network",
        "opponent_context",
        "style_matchup",
    )
    replicates_per_model: int = 2
    max_depth: int = 2
    max_followup_questions: int = 5
    disagreement_threshold: float = 0.5
    decision_impact_threshold: float = 0.0
    cost_budget_usd: float = 5.0
    # RFC §12: hard ceiling on model calls per match (defence-in-depth alongside
    # the cost budget). 0 / None -> derive from the panel size.
    max_model_calls: Optional[int] = None
    # Max concurrent model calls in the fan-out + follow-ups (perf; the calls are
    # independent over an immutable packet). 1 == sequential.
    max_parallel: int = 6


def _default_models() -> list[ModelSpec]:
    """RFC §4 recommended first config: 3 families × 2 replicates."""
    return [
        ModelSpec(
            model="opencode-go/deepseek-v4-flash",
            variant="high",
            family="deepseek",
            role="breadth",
            replicates=2,
        ),
        ModelSpec(
            model="opencode-go/kimi-k2.7-code",
            variant="high",
            family="kimi",
            role="structured_scout",
            replicates=2,
        ),
        ModelSpec(
            model="openai/gpt-5.5",
            variant="high",
            family="openai",
            role="synthesis_quality",
            replicates=2,
        ),
    ]


# RFC §4 / §12 recommended conservative default: 3 families × 2 reps,
# max_depth 2, one synthesis + one red-team unless high-impact disagreement
# remains, max 5 follow-up questions.
DEFAULT_CONFIG = RecursiveScoutConfig(
    models=_default_models(),
    replicates_per_model=2,
    max_depth=2,
    max_followup_questions=5,
    disagreement_threshold=0.5,
    decision_impact_threshold=0.0,
    cost_budget_usd=5.0,
)


@dataclass
class ScoutRunInstance:
    """One ``stage × family × replicate`` execution record (RFC §4/§15)."""

    stage: str
    model: str
    replicate: int
    depth: int
    artifact_dir: str
    validated_output: Optional[dict]
    cost: float
    status: str
    family: str = ""
    error: Optional[str] = None
    tokens: dict = field(default_factory=dict)


# --------------------------------------------------------------------------- #
# Budget tracker (RFC §12).                                                    #
# --------------------------------------------------------------------------- #
class _Budget:
    """Tracks cumulative model calls + cost against the configured ceilings."""

    def __init__(self, max_calls: int, max_cost: float):
        self.max_calls = max_calls
        self.max_cost = max_cost
        self.calls = 0
        self.cost = 0.0
        self._lock = threading.Lock()  # fan-out / follow-ups charge concurrently

    def can_spend(self) -> bool:
        with self._lock:
            return self.calls < self.max_calls and self.cost < self.max_cost

    def charge(self, cost: float) -> None:
        with self._lock:
            self.calls += 1
            self.cost += float(cost or 0.0)

    def reserve(self) -> bool:
        """Atomically claim ONE call slot if budget remains (parallel-safe).

        Replaces the check-then-act ``can_spend()`` + ``charge()`` dance on the
        concurrent fan-out / follow-up paths: under a real (I/O-bound) runner the
        worker threads release the GIL inside ``runner.run``, so a plain
        ``can_spend()`` read lets every queued thunk pass the gate before any of
        them charges — blowing ``max_model_calls``. ``reserve()`` increments the
        call count under the lock, so at most ``max_calls`` slots are ever handed
        out. Pair with :meth:`add_cost` (records spend without re-counting).
        """
        with self._lock:
            if self.calls < self.max_calls and self.cost < self.max_cost:
                self.calls += 1
                return True
            return False

    def add_cost(self, cost: float) -> None:
        """Record spend for an already-reserved call (does NOT bump the count)."""
        with self._lock:
            self.cost += float(cost or 0.0)

    def summary(self) -> dict:
        return {
            "model_calls": self.calls,
            "max_model_calls": self.max_calls,
            "cost_usd": round(self.cost, 6),
            "cost_budget_usd": self.max_cost,
            "exhausted": not self.can_spend(),
        }


# --------------------------------------------------------------------------- #
# parallelism: independent model calls over an immutable packet run concurrently
# --------------------------------------------------------------------------- #
def _parallel(thunks: list, max_workers: int, on_done=None) -> list:
    """Run independent thunks concurrently (model calls are subprocess I/O-bound,
    so threads yield real wall-clock parallelism), preserving INPUT order.
    ``on_done`` (if given) is invoked once per completed thunk, for progress."""
    n = len(thunks)
    if n == 0:
        return []
    workers = max(1, min(int(max_workers or 1), n))
    if workers == 1:
        out: list = []
        for t in thunks:
            out.append(t())
            if on_done:
                on_done()
        return out
    results: list = [None] * n
    with ThreadPoolExecutor(max_workers=workers) as ex:
        fut_to_i = {ex.submit(t): i for i, t in enumerate(thunks)}
        for fut in as_completed(fut_to_i):
            results[fut_to_i[fut]] = fut.result()
            if on_done:
                on_done()
    return results


# --------------------------------------------------------------------------- #
# runner_factory (RFC §4): real by default, injectable for tests.             #
# --------------------------------------------------------------------------- #
def default_runner_factory(spec: ModelSpec) -> OpenCodeRunner:
    """Build a real :class:`OpenCodeRunner` for a model spec (RFC §4)."""
    return OpenCodeRunner(
        model=spec.model,
        variant=spec.variant,
        timeout=spec.timeout,
        max_retries=spec.max_retries,
    )


# --------------------------------------------------------------------------- #
# small fs / json helpers.                                                     #
# --------------------------------------------------------------------------- #
def _slug(value: str) -> str:
    """Filesystem-safe slug: ``provider/model`` -> ``provider_model`` (RFC §15)."""
    return (
        str(value)
        .replace("/", "_")
        .replace(":", "_")
        .replace(" ", "_")
        .strip("_")
    )


def _write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True, default=_json_default))


def _json_default(obj: Any) -> Any:
    if isinstance(obj, set):
        return sorted(obj, key=str)
    if hasattr(obj, "value"):
        return obj.value
    return str(obj)


def _packet_sha256(packet: dict) -> str:
    """Deterministic packet hash (same convention as ``build_packet``)."""
    existing = packet.get("input_sha256") if isinstance(packet, dict) else None
    if isinstance(existing, str) and existing:
        return existing
    return hashlib.sha256(
        json.dumps(packet, sort_keys=True, default=_json_default).encode()
    ).hexdigest()


def _wrap_output(agent_obj: dict, packet: dict, stage: str, model: str) -> dict:
    """Wrap raw model JSON with canonical provenance (mirrors stages._wrap).

    The ledger is fixed by the packet so the model can only CITE sources, never
    invent them. Validation then enforces provenance + caps.
    """
    return {
        "stage": stage,
        "match_id": packet.get("match_id"),
        "team": None,
        "model": model,
        "prompt_version": PROMPT_VERSION,
        "input_sha256": packet.get("input_sha256"),
        "sources": packet.get("sources", []),
        "claims": agent_obj.get("claims", []) if isinstance(agent_obj, dict) else [],
        "features": agent_obj.get("features", {}) if isinstance(agent_obj, dict) else {},
        "uncertainty": (
            agent_obj.get("uncertainty", "high") if isinstance(agent_obj, dict) else "high"
        ),
        "red_flags": agent_obj.get("red_flags", []) if isinstance(agent_obj, dict) else [],
    }


# --------------------------------------------------------------------------- #
# One scout instance (RFC §5): run + validate + persist (success AND failure). #
# --------------------------------------------------------------------------- #
def _run_instance(
    runner: Any,
    spec: ModelSpec,
    stage: str,
    packet: dict,
    packet_path: Path,
    artifact_dir: Path,
    replicate: int,
    depth: int,
    budget: _Budget,
    prior: Optional[dict] = None,
) -> ScoutRunInstance:
    """Run ONE stage for ONE family/replicate over the IMMUTABLE packet.

    Prompt is delivered via stdin; the packet is attached via ``--file``. The
    raw stdout, parsed output, wrapped output and schema-validation result are
    persisted under ``artifact_dir`` (RFC §15) for BOTH success and failure.
    """
    artifact_dir.mkdir(parents=True, exist_ok=True)
    prompt = build_prompt(stage, packet, prior)
    (artifact_dir / "prompt.txt").write_text(prompt)

    if not budget.reserve():  # atomically claim a call slot (parallel-safe)
        meta = {
            "ok": False,
            "stage": stage,
            "model": spec.model,
            "error": "budget exhausted before call",
        }
        _write_json(artifact_dir / "schema-validation.json", meta)
        return ScoutRunInstance(
            stage=stage,
            model=spec.model,
            replicate=replicate,
            depth=depth,
            artifact_dir=str(artifact_dir),
            validated_output=None,
            cost=0.0,
            status="skipped_budget",
            family=spec.family,
            error="budget exhausted",
        )

    cost = 0.0
    tokens: dict = {}
    try:
        res = runner.run(
            prompt,
            artifact_dir=str(artifact_dir),
            attach_files=[str(packet_path)],
        )
        cost = float(getattr(res, "cost", 0.0) or 0.0)
        tokens = dict(getattr(res, "tokens", {}) or {})
        budget.add_cost(cost)  # slot already reserved; record spend only
        text = getattr(res, "text", "") or ""
        (artifact_dir / "structured-response.raw.json").write_text(text)
        obj = extract_json(text)
    except RunnerError as exc:
        budget.add_cost(0.0)  # reserved call consumed; failed runs cost nothing
        _write_json(
            artifact_dir / "schema-validation.json",
            {"ok": False, "stage": stage, "model": spec.model, "error": f"runner: {exc}"},
        )
        return ScoutRunInstance(
            stage=stage,
            model=spec.model,
            replicate=replicate,
            depth=depth,
            artifact_dir=str(artifact_dir),
            validated_output=None,
            cost=cost,
            status="runner_error",
            family=spec.family,
            error=str(exc),
            tokens=tokens,
        )

    if obj is None:
        _write_json(
            artifact_dir / "schema-validation.json",
            {"ok": False, "stage": stage, "model": spec.model,
             "error": "no JSON object in model output"},
        )
        return ScoutRunInstance(
            stage=stage,
            model=spec.model,
            replicate=replicate,
            depth=depth,
            artifact_dir=str(artifact_dir),
            validated_output=None,
            cost=cost,
            status="no_json",
            family=spec.family,
            error="no JSON object in model output",
            tokens=tokens,
        )

    wrapped = _wrap_output(obj, packet, stage, spec.model)
    _write_json(artifact_dir / "structured-response.json", wrapped)

    try:
        validated = validate_scout_payload(wrapped)
        _write_json(
            artifact_dir / "schema-validation.json",
            {"ok": True, "stage": stage, "model": spec.model, "error": None,
             "cost": round(cost, 6), "tokens": tokens},
        )
        return ScoutRunInstance(
            stage=stage,
            model=spec.model,
            replicate=replicate,
            depth=depth,
            artifact_dir=str(artifact_dir),
            validated_output=validated.model_dump(),
            cost=cost,
            status="ok",
            family=spec.family,
            tokens=tokens,
        )
    except ValidationError as exc:
        _write_json(
            artifact_dir / "schema-validation.json",
            {"ok": False, "stage": stage, "model": spec.model,
             "error": str(exc)[:800], "cost": round(cost, 6)},
        )
        return ScoutRunInstance(
            stage=stage,
            model=spec.model,
            replicate=replicate,
            depth=depth,
            artifact_dir=str(artifact_dir),
            validated_output=None,
            cost=cost,
            status="validation_error",
            family=spec.family,
            error=str(exc)[:400],
            tokens=tokens,
        )


def _instance_dict(inst: ScoutRunInstance) -> dict:
    """Shape a ScoutRunInstance for build_claim_graph (it reads validated_output)."""
    return {
        "stage": inst.stage,
        "model": inst.model,
        "family": inst.family,
        "replicate": inst.replicate,
        "validated_output": inst.validated_output,
    }


# --------------------------------------------------------------------------- #
# Claim-graph serialisation (sets -> sorted lists for JSON determinism).      #
# --------------------------------------------------------------------------- #
def _serialise_node(node: dict) -> dict:
    out: dict = {}
    for k, v in node.items():
        if k.startswith("_"):
            continue
        if isinstance(v, set):
            out[k] = sorted(v, key=str)
        else:
            out[k] = v
    return out


def _serialise_graph(graph: dict) -> dict:
    nodes = graph.get("nodes", {}) if isinstance(graph, dict) else {}
    return {
        "claim_ids": list(graph.get("claim_ids", [])) if isinstance(graph, dict) else [],
        "nodes": {cid: _serialise_node(n) for cid, n in nodes.items()},
    }


def _consensus_view(graph: dict) -> dict:
    """RFC §7 consensus.json: per-cluster family-agreement summary."""
    nodes = graph.get("nodes", {})
    clusters = []
    for cid in graph.get("claim_ids", []):
        n = nodes.get(cid, {})
        clusters.append({
            "claim_id": cid,
            "claim_class": n.get("claim_class"),
            "canonical_statement": n.get("canonical_statement"),
            "families_supporting": sorted(n.get("families_supporting", []), key=str),
            "families_contradicting": sorted(n.get("families_contradicting", []), key=str),
            "n_families_supporting": len(n.get("families_supporting", [])),
            "source_ids": sorted(n.get("source_ids", []), key=str) if not isinstance(
                n.get("source_ids"), list) else n.get("source_ids"),
            "source_tiers": n.get("source_tiers", []),
            "market_known": n.get("market_known"),
            "decision_targets": n.get("decision_targets", []),
            "confidence_score": n.get("confidence_score"),
            "disagreement_score": n.get("disagreement_score"),
            "needs_followup": n.get("needs_followup"),
        })
    clusters.sort(key=lambda c: (-(c["confidence_score"] or 0.0), c["claim_id"]))
    return {"clusters": clusters, "n_clusters": len(clusters)}


def _disagreement_view(graph: dict, threshold: float) -> dict:
    """RFC §7 disagreements.json: clusters where families contradict."""
    nodes = graph.get("nodes", {})
    disputed = []
    for cid in graph.get("claim_ids", []):
        n = nodes.get(cid, {})
        ds = float(n.get("disagreement_score") or 0.0)
        if ds <= 0.0 and not n.get("families_contradicting"):
            continue
        disputed.append({
            "claim_id": cid,
            "canonical_statement": n.get("canonical_statement"),
            "disagreement_score": ds,
            "families_supporting": sorted(n.get("families_supporting", []), key=str),
            "families_contradicting": sorted(n.get("families_contradicting", []), key=str),
            "decision_targets": n.get("decision_targets", []),
            "high_impact": ds >= threshold and bool(n.get("decision_targets")),
        })
    disputed.sort(key=lambda c: (-c["disagreement_score"], c["claim_id"]))
    return {"disagreements": disputed, "n_disagreements": len(disputed)}


# --------------------------------------------------------------------------- #
# Supporting-tier resolution for cap enforcement (RFC §10/§14).               #
# --------------------------------------------------------------------------- #
def _tiers_for_source_ids(source_ids: Any, packet_sources: list[dict]) -> list[SourceTier]:
    """Resolve packet source ids -> their assigned SourceTiers (RFC §3)."""
    tiers: list[SourceTier] = []
    n = len(packet_sources)
    for sid in source_ids or []:
        try:
            i = int(sid)
        except (TypeError, ValueError):
            continue
        if 0 <= i < n:
            tiers.append(assign_tier(packet_sources[i]))
    return tiers


# --------------------------------------------------------------------------- #
# Adjudicated synthesis input (RFC §10) packed as a recursive packet 'prior'. #
# --------------------------------------------------------------------------- #
def _synthesis_prior(
    accepted_clusters: list[dict],
    rejected_clusters: list[dict],
    unresolved_unknowns: list[dict],
    red_flags: list[str],
    coverage: dict,
) -> dict:
    return {
        "accepted_claim_clusters": accepted_clusters,
        "rejected_claim_clusters": rejected_clusters,
        "unresolved_high_impact_unknowns": unresolved_unknowns,
        "red_flags": red_flags,
        "source_coverage_report": coverage,
    }


def _collect_red_flags(instances: list[ScoutRunInstance]) -> list[str]:
    flags: list[str] = []
    for inst in instances:
        out = inst.validated_output or {}
        for rf in out.get("red_flags", []) or []:
            if rf not in flags:
                flags.append(str(rf))
    return flags


# --------------------------------------------------------------------------- #
# The orchestrator (RFC §4/§5/§10/§11/§12/§15).                               #
# --------------------------------------------------------------------------- #
def run_recursive(
    match_id: str,
    packet: dict,
    config: RecursiveScoutConfig = DEFAULT_CONFIG,
    run_dir: Optional[str] = None,
    runner_factory: Optional[Callable[[ModelSpec], Any]] = None,
) -> dict:
    """Run the full recursive scouting pipeline for one match (RFC §4..§15).

    Returns a summary dict. On a ``blocked`` coverage gate it returns
    ``{"status": "blocked", "coverage": ...}`` WITHOUT running any scout (RFC §2,
    fail-closed). ``conditional_unknown`` proceeds but flags ``conditional=True``.

    ``runner_factory(spec)->runner`` is injectable: tests pass a FakeRunnerFactory
    returning canned ScoutOutput JSON per ``(stage, family)`` so no network /
    subprocess is touched. ``runner`` must expose
    ``run(prompt, artifact_dir=None, attach_files=None)`` returning an object with
    ``.text`` / ``.cost`` (and optionally ``.tokens``).
    """
    runner_factory = runner_factory or default_runner_factory

    base = Path(run_dir) if run_dir else Path("artifacts/runs/_adhoc")
    match_dir = base / "matches" / _slug(match_id)
    recursive_dir = match_dir / "recursive"
    recursive_dir.mkdir(parents=True, exist_ok=True)
    rep = ui.reporter()
    rep.rule(f"recursive scouting · {match_id}")

    # ---- 0. immutable packet + hash (RFC §5.1) ----------------------------- #
    packet_path = match_dir / "input-packet.json"
    _write_json(packet_path, packet)
    packet_sha256 = _packet_sha256(packet)
    packet_sources = packet.get("sources", []) if isinstance(packet, dict) else []

    _write_json(recursive_dir / "config.json", _config_view(config))

    # ---- 0b. coverage gate — FAIL CLOSED (RFC §2) -------------------------- #
    coverage = build_source_coverage_report(packet)
    _write_json(base / "source-coverage-report.json", coverage)
    _write_json(recursive_dir / "source-coverage-report.json", coverage)

    if coverage.get("status") == "blocked":
        rep.line("fail", "coverage gate",
                 "BLOCKED — missing " + str(coverage.get("missing_high_impact")))
        summary = {
            "match_id": match_id,
            "packet_sha256": packet_sha256,
            "status": "blocked",
            "coverage": coverage,
            "coverage_status": coverage.get("status"),
            "instances": 0,
            "accepted_adjustments": [],
            "conditional": False,
        }
        _write_json(recursive_dir / "run-manifest.json", summary)
        return summary

    conditional = coverage.get("status") == "conditional_unknown"
    rep.line("skip" if conditional else "ok", "coverage gate",
             coverage.get("status") + ("  (proceeding; recommendation conditional)" if conditional else ""))

    # ---- budget (RFC §12) -------------------------------------------------- #
    panel = config.models or []
    reps = [s.replicates or config.replicates_per_model for s in panel]
    n_evidence_calls = len(config.stages) * sum(reps)
    # + headroom for follow-ups, synthesis, red-team, and a single recursion.
    default_max_calls = (
        n_evidence_calls
        + config.max_followup_questions
        + 2  # synthesis + red-team
        + 2  # recursion headroom
    )
    max_calls = config.max_model_calls or default_max_calls
    budget = _Budget(max_calls=max_calls, max_cost=config.cost_budget_usd)

    # cache one runner per spec (panel is fixed for the whole run).
    runners: dict[str, Any] = {spec.model: runner_factory(spec) for spec in panel}

    # ---- 1. fan-out evidence stages (RFC §5) — PARALLEL over independent calls #
    # Every instance attaches the SAME immutable packet (guarded once up front);
    # each writes to a disjoint artifact dir, so the calls run concurrently.
    assert _packet_sha256(packet) == packet_sha256, "packet mutated before fan-out"

    def _instance_thunk(spec, stage, inst_dir, rep):
        return lambda: _run_instance(
            runner=runners[spec.model], spec=spec, stage=stage, packet=packet,
            packet_path=packet_path, artifact_dir=inst_dir, replicate=rep,
            depth=0, budget=budget)

    fanout_thunks = []
    for stage in config.stages:
        stage_dir = recursive_dir / stage
        for spec in panel:
            n_reps = spec.replicates or config.replicates_per_model
            for replicate in range(1, n_reps + 1):
                inst_dir = stage_dir / spec.provider_slug / f"rep-{replicate}"
                fanout_thunks.append(_instance_thunk(spec, stage, inst_dir, replicate))
    with rep.fanout(len(fanout_thunks), "scouting (stage×family×rep)") as _adv:
        instances: list[ScoutRunInstance] = _parallel(
            fanout_thunks, getattr(config, "max_parallel", 6), on_done=_adv)
    rep.line("ok", "fan-out",
             f"{sum(1 for i in instances if i.validated_output is not None)}/{len(instances)} valid scout outputs")

    inst_dicts = [_instance_dict(i) for i in instances if i.validated_output is not None]

    # ---- 2. claim graph + consensus + disagreements (RFC §6/§7) ------------ #
    graph = build_claim_graph(inst_dicts)
    serial_graph = _serialise_graph(graph)
    _write_json(recursive_dir / "claim-graph.json", serial_graph)

    consensus = _consensus_view(graph)
    _write_json(recursive_dir / "consensus.json", consensus)

    disagreements = _disagreement_view(graph, config.disagreement_threshold)
    _write_json(recursive_dir / "disagreements.json", disagreements)
    rep.line("ok", "claim graph",
             f"{len(graph.get('nodes', {}))} clusters · {disagreements.get('n_disagreements', 0)} disagreements")

    # ---- 3. bounded follow-up adjudication (RFC §8/§9) --------------------- #
    followup_ids = select_followups(graph)[: config.max_followup_questions]
    (
        accepted_cluster_ids,
        rejected_cluster_ids,
        refresh_requests,
        adjudications,
    ) = _run_followups(
        followup_ids=followup_ids,
        graph=graph,
        packet=packet,
        packet_sources=packet_sources,
        match_id=match_id,
        runners=runners,
        panel=panel,
        budget=budget,
        config=config,
        followups_dir=recursive_dir / "followups",
    )

    _write_json(recursive_dir / "adjudication.json", {"adjudications": adjudications})
    _write_json(base / "source-refresh-requests.json", {"requests": refresh_requests})
    _write_json(recursive_dir / "source-refresh-requests.json", {"requests": refresh_requests})
    rep.line("ok", "follow-ups",
             f"{len(followup_ids)} adjudicated · {len(refresh_requests)} source-refresh requests")

    nodes = graph.get("nodes", {})
    accepted_clusters = [_serialise_node(nodes[c]) for c in accepted_cluster_ids if c in nodes]
    rejected_clusters = [_serialise_node(nodes[c]) for c in rejected_cluster_ids if c in nodes]

    # unresolved high-impact unknowns = disagreement clusters not accepted/rejected
    unresolved = [
        _serialise_node(nodes[d["claim_id"]])
        for d in disagreements["disagreements"]
        if d["high_impact"]
        and d["claim_id"] not in accepted_cluster_ids
        and d["claim_id"] not in rejected_cluster_ids
        and d["claim_id"] in nodes
    ]

    red_flags = _collect_red_flags(instances)

    # ---- 4. adjudicated synthesis (RFC §10) -------------------------------- #
    synthesis_prior = _synthesis_prior(
        accepted_clusters, rejected_clusters, unresolved, red_flags, coverage
    )
    synth_inst, synth_spec = _run_named_stage(
        stage="market_maker_synthesis",
        prefer_role="synthesis_quality",
        panel=panel,
        runners=runners,
        packet=packet,
        packet_path=packet_path,
        prior=synthesis_prior,
        out_dir=recursive_dir / "synthesis",
        budget=budget,
    )

    accepted_adjustments = _enforce_synthesis_adjustments(
        synth_inst, packet_sources
    )
    rep.line("ok", "synthesis", f"{len(accepted_adjustments)} proposed adjustments (caps applied)")

    # ---- 5. red-team with a DIFFERENT family (RFC §11) --------------------- #
    redteam_prior = {
        "synthesis": (synth_inst.validated_output if synth_inst else None),
        "accepted_adjustments": accepted_adjustments,
        "accepted_claim_clusters": accepted_clusters,
        "source_coverage_report": coverage,
    }
    redteam_inst, redteam_spec = _run_named_stage(
        stage="red_team_review",
        prefer_role=None,
        exclude_family=(synth_spec.family if synth_spec else None),
        panel=panel,
        runners=runners,
        packet=packet,
        packet_path=packet_path,
        prior=redteam_prior,
        out_dir=recursive_dir / "red-team",
        budget=budget,
    )

    redteam_high_impact = _red_team_high_impact(redteam_inst)
    if redteam_high_impact:
        # RFC §11: downgrade — mark conditional and halve accepted magnitudes.
        conditional = True
        for adj in accepted_adjustments:
            adj["accepted_value"] = round(adj["accepted_value"] * 0.5, 6)
            adj["red_team_downgraded"] = True
    rep.line("fail" if redteam_high_impact else "ok", "red-team",
             "high-impact issue → conditional + halved" if redteam_high_impact
             else "no high-impact issue")

    # ---- 6. accepted-adjustments.json + run-manifest.json (RFC §15) -------- #
    accepted_doc = {
        "match_id": match_id,
        "packet_sha256": packet_sha256,
        "coverage_status": coverage.get("status"),
        "conditional": bool(conditional),
        "adjustments": accepted_adjustments,
    }
    _write_json(recursive_dir / "accepted-adjustments.json", accepted_doc)
    _nz = [a for a in accepted_adjustments if abs(a.get("accepted_value") or 0) > 1e-12]
    _b = budget.summary()
    rep.summary(
        "recursive scouting complete",
        [f"instances: {len(inst_dicts)}/{len(instances)} valid · {_b['model_calls']} calls · ${_b['cost_usd']:.4f}",
         f"coverage: {coverage.get('status')}" + ("  ·  CONDITIONAL" if conditional else ""),
         f"accepted adjustments: {len(_nz)} non-zero of {len(accepted_adjustments)}"
         + ("  (all market-known → no posterior shift)" if not _nz else "")]
        + [f"  {a['target']} = {a['accepted_value']:+.3f}  (cap {a.get('deterministic_cap')})" for a in _nz[:6]],
        style="yellow" if conditional else "green")

    manifest = {
        "match_id": match_id,
        "packet_sha256": packet_sha256,
        "coverage_status": coverage.get("status"),
        "conditional": bool(conditional),
        "status": "completed",
        "config": _config_view(config),
        "instances": [_manifest_instance(i) for i in instances],
        "n_instances": len(instances),
        "n_valid_instances": len(inst_dicts),
        "followups": followup_ids,
        "accepted_cluster_ids": accepted_cluster_ids,
        "rejected_cluster_ids": rejected_cluster_ids,
        "source_refresh_requests": refresh_requests,
        "synthesis_model": synth_spec.model if synth_spec else None,
        "red_team_model": redteam_spec.model if redteam_spec else None,
        "red_team_high_impact": redteam_high_impact,
        "budget": budget.summary(),
        "n_accepted_adjustments": len(accepted_adjustments),
    }
    _write_json(recursive_dir / "run-manifest.json", manifest)
    _write_json(base / "run-manifest.json", manifest)

    return {
        "match_id": match_id,
        "packet_sha256": packet_sha256,
        "status": "completed",
        "coverage_status": coverage.get("status"),
        "conditional": bool(conditional),
        "instances": len(instances),
        "valid_instances": len(inst_dicts),
        "n_clusters": consensus["n_clusters"],
        "n_disagreements": disagreements["n_disagreements"],
        "followups": followup_ids,
        "accepted_adjustments": accepted_adjustments,
        "source_refresh_requests": refresh_requests,
        "budget": budget.summary(),
        "run_dir": str(match_dir),
    }


# --------------------------------------------------------------------------- #
# Follow-up adjudication loop (RFC §8/§9).                                     #
# --------------------------------------------------------------------------- #
def _run_followups(
    followup_ids: list[str],
    graph: dict,
    packet: dict,
    packet_sources: list[dict],
    match_id: str,
    runners: dict,
    panel: list[ModelSpec],
    budget: _Budget,
    config: RecursiveScoutConfig,
    followups_dir: Path,
) -> tuple[list[str], list[str], list[dict], list[dict]]:
    """Run a bounded adjudication call per selected disputed cluster (RFC §8).

    Stops early when the budget is exhausted (RFC §12). A
    ``needs_source_refresh`` verdict (or no runner) emits an RFC §9 refresh
    request instead of hallucinating.
    """
    accepted: list[str] = []
    rejected: list[str] = []
    refresh_requests: list[dict] = []
    adjudications: list[dict] = []
    nodes = graph.get("nodes", {})

    # adjudicator family: prefer the highest-quality synthesis family if present.
    adj_spec = _pick_spec(panel, prefer_role="synthesis_quality")

    valid_ids = [cid for cid in followup_ids if cid in nodes]

    def _adjudicate(cid: str) -> dict:
        """Adjudicate ONE disputed cluster (disjoint out_dir -> parallel-safe)."""
        cluster = _serialise_node(nodes[cid])
        out_dir = followups_dir / cid
        out_dir.mkdir(parents=True, exist_ok=True)
        prior_claims = _cluster_prior_claims(cluster)
        prompt = build_adjudication_prompt(cluster, packet_sources, prior_claims)
        (out_dir / "prompt.txt").write_text(prompt)

        if adj_spec is None or not budget.reserve():  # claim slot atomically
            req = source_refresh_request(cluster, match_id, None)
            _write_json(out_dir / "adjudication.json", {
                "claim_id": cid, "adjudication": "needs_source_refresh",
                "reason": "budget exhausted or no adjudicator", "refresh_request": req})
            return {"cid": cid, "kind": "needs_source_refresh", "refresh": req,
                    "record": {"claim_id": cid, "adjudication": "needs_source_refresh"}}

        runner = runners[adj_spec.model]
        try:
            res = runner.run(prompt, artifact_dir=str(out_dir), attach_files=None)
            budget.add_cost(float(getattr(res, "cost", 0.0) or 0.0))
            text = getattr(res, "text", "") or ""
            (out_dir / "structured-response.raw.json").write_text(text)
            verdict = parse_adjudication(text)
        except (RunnerError, ValueError) as exc:
            budget.add_cost(0.0)
            req = source_refresh_request(cluster, match_id, None)
            _write_json(out_dir / "adjudication.json", {
                "claim_id": cid, "adjudication": "needs_source_refresh",
                "reason": f"adjudication failed: {exc}", "refresh_request": req})
            return {"cid": cid, "kind": "needs_source_refresh", "refresh": req,
                    "record": {"claim_id": cid, "adjudication": "needs_source_refresh"}}

        record = {"claim_id": cid, **verdict}
        _write_json(out_dir / "adjudication.json", record)
        refresh = None
        if verdict["adjudication"] == "needs_source_refresh":
            refresh = source_refresh_request({**cluster, **verdict}, match_id, None)
        return {"cid": cid, "kind": verdict["adjudication"], "refresh": refresh,
                "record": record}

    # run the bounded adjudication batch concurrently, then aggregate IN ORDER.
    for r in _parallel([(lambda c=cid: _adjudicate(c)) for cid in valid_ids],
                       getattr(config, "max_parallel", 6)):
        adjudications.append(r["record"])
        if r.get("refresh"):
            refresh_requests.append(r["refresh"])
        if r["kind"] == "accepted":
            accepted.append(r["cid"])
        elif r["kind"] == "rejected":
            rejected.append(r["cid"])
        # 'uncertain' -> leave unresolved (a high-impact unknown).

    return accepted, rejected, refresh_requests, adjudications


def _cluster_prior_claims(cluster: dict) -> list[dict]:
    """Compact prior-claim views from a cluster's supporting/contradicting refs."""
    out: list[dict] = []
    for kind, key in (("support", "supporting_instances"),
                      ("contradict", "contradicting_instances")):
        for ref in cluster.get(key, []) or []:
            if isinstance(ref, dict):
                out.append({
                    "claim_id": cluster.get("claim_id"),
                    "claim_class": ref.get("claim_class"),
                    "statement": cluster.get("canonical_statement"),
                    "family": ref.get("family"),
                    "stance": kind,
                })
    if not out:
        out.append({
            "claim_id": cluster.get("claim_id"),
            "claim_class": cluster.get("claim_class"),
            "statement": cluster.get("canonical_statement"),
        })
    return out


# --------------------------------------------------------------------------- #
# Named single-instance stages: synthesis (§10) + red-team (§11).             #
# --------------------------------------------------------------------------- #
def _pick_spec(
    panel: list[ModelSpec],
    prefer_role: Optional[str] = None,
    exclude_family: Optional[str] = None,
) -> Optional[ModelSpec]:
    """Pick one model spec for a single-instance stage (deterministic)."""
    candidates = [
        s for s in panel
        if exclude_family is None or s.family != exclude_family
    ]
    if not candidates:
        candidates = list(panel)
    if prefer_role:
        for s in candidates:
            if s.role == prefer_role:
                return s
    return candidates[0] if candidates else None


def _run_named_stage(
    stage: str,
    panel: list[ModelSpec],
    runners: dict,
    packet: dict,
    packet_path: Path,
    prior: dict,
    out_dir: Path,
    budget: _Budget,
    prefer_role: Optional[str] = None,
    exclude_family: Optional[str] = None,
) -> tuple[Optional[ScoutRunInstance], Optional[ModelSpec]]:
    """Run ONE instance of a named stage (synthesis / red-team) with a prior."""
    spec = _pick_spec(panel, prefer_role=prefer_role, exclude_family=exclude_family)
    if spec is None:
        return None, None
    inst = _run_instance(
        runner=runners[spec.model],
        spec=spec,
        stage=stage,
        packet=packet,
        packet_path=packet_path,
        artifact_dir=out_dir / spec.provider_slug,
        replicate=1,
        depth=1,
        budget=budget,
        prior=prior,
    )
    return inst, spec


# --------------------------------------------------------------------------- #
# Deterministic cap enforcement of synthesis adjustments (RFC §10/§14).       #
# --------------------------------------------------------------------------- #
def _enforce_synthesis_adjustments(
    synth_inst: Optional[ScoutRunInstance],
    packet_sources: list[dict],
) -> list[dict]:
    """For EVERY proposed model_adjustment, CODE computes the cap (RFC §10/§14).

    The model proposes target/value/cap/confidence/market_known + supporting
    source ids; :func:`enforce_adjustment` derives the deterministic cap from the
    supporting source tiers and clips the accepted value into it. The model can
    never widen its own cap.
    """
    if synth_inst is None or synth_inst.validated_output is None:
        return []

    out = synth_inst.validated_output
    claims = out.get("claims", []) or []
    adjustments: list[dict] = []

    for claim in claims:
        if not isinstance(claim, dict):
            continue
        if claim.get("claim_class") != ClaimClass.model_adjustment.value:
            continue

        source_ids = claim.get("source_ids", []) or []
        supporting_tiers = _tiers_for_source_ids(source_ids, packet_sources)
        enforced = enforce_adjustment(claim, supporting_tiers)

        adjustments.append({
            "target": enforced["target"],
            "accepted_value": enforced["accepted_value"],
            "deterministic_cap": enforced["deterministic_cap"],
            "declared_value": enforced["declared_value"],
            "declared_cap": enforced["declared_cap"],
            "confidence": enforced["confidence_factor"],
            "market_known": enforced["market_known"],
            "supporting_claim_ids": [claim.get("statement", "")[:80]],
            "supporting_source_ids": sorted(
                {int(s) for s in source_ids if _is_int(s)}
            ),
        })
    return adjustments


def _red_team_high_impact(redteam_inst: Optional[ScoutRunInstance]) -> bool:
    """RFC §11: did the red-team raise a high-impact issue?

    A high-impact flag is any red_flag OR a tightening ``cap:*`` model_adjustment.
    """
    if redteam_inst is None or redteam_inst.validated_output is None:
        return False
    out = redteam_inst.validated_output
    if out.get("red_flags"):
        return True
    for claim in out.get("claims", []) or []:
        if not isinstance(claim, dict):
            continue
        target = str(claim.get("target") or "")
        if claim.get("claim_class") == ClaimClass.model_adjustment.value and target.startswith("cap:"):
            return True
    return False


# --------------------------------------------------------------------------- #
# Manifest / config serialisation.                                            #
# --------------------------------------------------------------------------- #
def _config_view(config: RecursiveScoutConfig) -> dict:
    return {
        "models": [
            {
                "model": s.model,
                "variant": s.variant,
                "family": s.family,
                "role": s.role,
                "replicates": s.replicates,
                "timeout": s.timeout,
                "max_retries": s.max_retries,
            }
            for s in (config.models or [])
        ],
        "stages": list(config.stages),
        "replicates_per_model": config.replicates_per_model,
        "max_depth": config.max_depth,
        "max_followup_questions": config.max_followup_questions,
        "disagreement_threshold": config.disagreement_threshold,
        "decision_impact_threshold": config.decision_impact_threshold,
        "cost_budget_usd": config.cost_budget_usd,
        "max_model_calls": config.max_model_calls,
    }


def _manifest_instance(inst: ScoutRunInstance) -> dict:
    return {
        "stage": inst.stage,
        "model": inst.model,
        "family": inst.family,
        "replicate": inst.replicate,
        "depth": inst.depth,
        "status": inst.status,
        "cost": round(inst.cost, 6),
        "tokens": inst.tokens,
        "artifact_dir": inst.artifact_dir,
        "ok": inst.validated_output is not None,
        "error": inst.error,
    }


def _is_int(value: Any) -> bool:
    try:
        int(value)
        return True
    except (TypeError, ValueError):
        return False
