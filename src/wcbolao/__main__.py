"""Unified CLI (RFC Validation Plan).

  opponents       ingest real pool predictions -> standings + opponent priors
  build-features  materialize the JSONL feature store
  fuse            posterior fusion per upcoming match -> artifacts/probabilities
  optimize        recommended card under ev | catchup | leader
  report          full decision report (report.md + ablation + sensitivity)
  probe-model     probe an opencode provider/model is reachable/billable
  run             scout stage graph -> red-team -> artifact tree
  validate-run    re-validate a saved run's persisted scout outputs
"""
from __future__ import annotations
import argparse
import json
import time
from pathlib import Path

from .scout.runner import probe_model, OpenCodeRunner, FatalError, RetryableError
from .scout.source_collect import collect_slate
from .scout.stages import run_stage
from .scout.contracts import validate_scout_payload
from .contest import opponents as opp

RUNS = Path("artifacts/runs")
DEFAULT_SLATE = "data/slates/2026-06-16.yaml"


def cmd_opponents(args) -> int:
    rows = opp.load_rows(Path(args.input))
    standings, priors, mismatches = opp.build_outputs(rows, args.user_handle)
    opp.write_csv(Path("artifacts/standings.csv"), standings)
    opp.write_csv(Path("artifacts/opponent_priors.csv"), priors)
    opp.write_csv(Path("artifacts/scoring_mismatches.csv"), mismatches, fieldnames=opp.MISMATCH_FIELDS)
    if len(standings) >= 2:
        lead = standings[0]["points"] - standings[1]["points"]
        print(f"leader={standings[0]['player_handle']} points={standings[0]['points']} "
              f"lead=+{lead} over={standings[1]['player_handle']}")
    print(f"players={len(standings)} rows={len(rows)} scoring_mismatches={len(mismatches)} "
          f"-> artifacts/standings.csv, artifacts/opponent_priors.csv")
    return 1 if mismatches else 0


def cmd_features(args) -> int:
    from .contest.feature_store import build_feature_store
    counts = build_feature_store(runs_dir=args.runs_dir)
    print("feature_store:", json.dumps(counts))
    return 0


def cmd_fuse(args) -> int:
    from .data.slate import upcoming_slate
    from .market.fusion import fuse, save_fusion
    up, settled = upcoming_slate(args.slate)
    for s in settled:
        print(f"  (settled, skipped) {s['key']} -> {s['actual'][0]}-{s['actual'][1]}")
    for e in up:
        f = fuse(e["key"], n=args.n)
        save_fusion(e["match_id"], f)
        ci = f["ci"]
        print(f"{e['match_id']:<22} P(draw) post CI {ci['P_draw'][0]:.2f}-{ci['P_draw'][1]:.2f} "
              f"over2.5 CI {ci['over25'][0]:.2f}-{ci['over25'][1]:.2f}  -> artifacts/probabilities/")
    return 0


def cmd_optimize(args) -> int:
    from .data.slate import upcoming_slate
    from .reports.decision_report import _posterior_matrices
    from .contest.optimizer import optimize, current_state
    up, _settled = upcoming_slate(args.slate)
    keys = [e["key"] for e in up]
    standings, priors = current_state()
    matrices = _posterior_matrices(keys, n=args.n)
    res = optimize(args.mode, keys, matrices, priors, standings, n_sims=args.n_sims)
    print(f"mode={res['mode']}  (user leads; standings from real pool data)")
    for pm in res["per_match"]:
        print(f"  {pm['match']:<24} pick {pm['pick'][0]}:{pm['pick'][1]}  ev={pm['ev']:.2f}")
    print(f"  ev_total={res['ev_total']:.2f}  p_keep_lead={res.get('p_keep_lead')}  "
          f"p_first={res.get('p_first')}")
    return 0


def cmd_report(args) -> int:
    from .reports.decision_report import generate_report
    paths = generate_report(slate_path=args.slate, runs_dir=args.runs_dir, outdir="artifacts",
                            n_sims=args.n_sims)
    for k, v in paths.items():
        print(f"{k}: {v}")
    return 0


def cmd_refresh(args) -> int:
    """Re-derive everything from the living results CSV: update the CSV, run this.

    Settled matches drop from the slate automatically (they have actual scores),
    so standings, opponent priors, and the recommendation all reflect the latest
    results in one shot.
    """
    cmd_opponents(argparse.Namespace(input=opp.DEFAULT_INPUT, user_handle=opp.DEFAULT_USER))
    from .reports.decision_report import generate_report
    paths = generate_report(slate_path=args.slate, runs_dir=args.runs_dir, outdir="artifacts",
                            n_sims=args.n_sims)
    print("refreshed from the living results CSV:")
    for k, v in paths.items():
        print(f"  {k}: {v}")
    return 0


def cmd_predict(args) -> int:
    """Turnkey single-match prediction: acquire -> team-context -> recursive scout -> fuse."""
    from . import ui
    ui.set_reporter(ui.Reporter())  # render live progress (NullReporter otherwise)
    from .predict import predict
    res = predict(args.match, do_scout=args.do_scout, refresh=args.refresh, n_fuse=args.n_fuse,
                  recursive=getattr(args, "recursive", True),
                  replicates=getattr(args, "replicates", 1),
                  cost_budget=getattr(args, "cost_budget", 2.0))
    if res.get("status") != "ok":
        print(f"status={res.get('status')}  match={res.get('match_id')}")
        if res.get("acquired"):
            print("  acquired:", json.dumps(res["acquired"]))
        return 1
    return 0


def cmd_validate_team_context(args) -> int:
    """Load the structured team-context dataset and report cross-row problems (RFC §10)."""
    from .team_context.store import load_dataset
    ds = load_dataset()
    counts = {rt: len(rows) for rt, rows in getattr(ds, "rows", {}).items() if rows}
    problems = ds.validate_dataset()
    print(f"team_context: {sum(counts.values())} rows  {json.dumps(counts)}")
    print(f"problems: {len(problems)}")
    for p in problems[:25]:
        print("  !", p)
    return 1 if problems else 0


def cmd_recursive_run(args) -> int:
    """Recursive multi-model scouting for one match (RFC_RECURSIVE_LM_SCOUTING)."""
    from . import ui
    ui.set_reporter(ui.Reporter())  # live fan-out progress + summary
    import dataclasses
    import time as _time
    import yaml
    from .scout.recursive import run_recursive, DEFAULT_CONFIG
    from .scout.source_collect import build_packet, load_facts
    from .data.slate import load_slate_entries
    from .team_context.store import load_dataset

    entries = load_slate_entries(args.slate)
    ent = next((e for e in entries if e["match_id"] == args.match), None)
    if ent is None:
        print(f"match {args.match} not in slate {args.slate}; have "
              f"{[e['match_id'] for e in entries]}")
        return 2
    spec = yaml.safe_load(open(args.slate))
    facts = load_facts(spec["facts"])
    packet = build_packet(args.match, ent["key"], ent.get("kickoff_et", ""),
                          facts, dataset=load_dataset())
    cfg = dataclasses.replace(DEFAULT_CONFIG, replicates_per_model=args.replicates,
                              max_depth=args.max_depth, cost_budget_usd=args.cost_budget)
    run_dir = "artifacts/runs/rec_" + _time.strftime("%Y%m%dT%H%M%S")
    res = run_recursive(args.match, packet, config=cfg, run_dir=run_dir)
    status = res.get("status")
    print(f"recursive-run {args.match}: status={status} instances={res.get('instances')} "
          f"conditional={res.get('conditional')} "
          f"cost=${res.get('total_cost_usd', res.get('cost', 0)) or 0:.4f}")
    if status == "blocked":
        print("  coverage BLOCKED — missing:", (res.get('coverage') or {}).get('missing_high_impact'))
        return 1
    for a in (res.get("accepted_adjustments") or []):
        mk = " [market-known]" if a.get("market_known") else ""
        print(f"  adj {a.get('target')}={a.get('accepted_value'):+.3f} "
              f"(det_cap {a.get('deterministic_cap')}, conf {a.get('confidence')}){mk}")
    print(f"  artifacts: {run_dir}")
    return 0


def cmd_probe(args) -> int:
    try:
        res = probe_model(args.model, args.variant)
    except (FatalError, RetryableError) as e:
        print(json.dumps({"healthy": False, "error": str(e)}, indent=2)); return 1
    print(json.dumps(res, indent=2))
    return 0 if res["healthy"] else 1


def cmd_run(args) -> int:
    spec, packets = collect_slate(args.slate)
    by_id = {p["match_id"]: p for p in packets}
    selected = list(by_id) if args.match == "all" else [s.strip() for s in args.match.split(",")]
    for mid in selected:
        if mid not in by_id:
            print(f"unknown match_id {mid}; have {list(by_id)}"); return 2
    run_id = "run_" + time.strftime("%Y%m%dT%H%M%S")
    base = RUNS / run_id
    (base / "matches").mkdir(parents=True, exist_ok=True)
    with open(base / "source-ledger.jsonl", "w") as f:
        for mid in selected:
            for s in by_id[mid]["sources"]:
                f.write(json.dumps({"match_id": mid, **s}) + "\n")
    scout = OpenCodeRunner(model=args.scout_model, variant=args.variant, timeout=args.timeout)
    redteam = OpenCodeRunner(model=args.red_team_model, variant=args.red_team_variant, timeout=args.timeout)
    stages = [s.strip() for s in args.stages.split(",")]
    manifest = {"run_id": run_id, "slate": args.slate, "scout_model": args.scout_model,
                "red_team_model": args.red_team_model, "stages": stages, "selected": selected, "matches": {}}
    total_cost = 0.0
    for mid in selected:
        packet = by_id[mid]
        mdir = base / "matches" / mid
        mdir.mkdir(parents=True, exist_ok=True)
        (mdir / "input-packet.json").write_text(json.dumps(packet, indent=1))
        print(f"\n=== {mid}  ({packet['teams'][0]} vs {packet['teams'][1]}) ===")
        prior: dict = {}
        mres = {}
        for stage in stages:
            runner = redteam if stage == "red_team_review" else scout
            r = run_stage(runner, stage, packet, str(mdir / stage), prior=prior or None)
            total_cost += r["cost"]
            mres[stage] = {"ok": r["ok"], "model": r["model"], "cost": r["cost"], "error": r["error"]}
            print(f"  {stage:<22} {r['model']:<28} {'ok' if r['ok'] else 'FAIL'}  ${r['cost']:.4f}")
            if not r["ok"]:
                print(f"     ! {r['error']}")
            if r["ok"]:
                prior = {**prior, stage: r["validated"]}
        manifest["matches"][mid] = mres
    manifest["total_cost_usd"] = round(total_cost, 4)
    (base / "run-manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"\nrun_id={run_id}  total=${total_cost:.4f}  artifacts: {base}")
    return 0


def cmd_validate_run(args) -> int:
    base = Path(args.run_dir)
    n_ok = n_bad = 0
    for sr in base.glob("matches/*/*/structured-response.json"):
        try:
            validate_scout_payload(json.loads(sr.read_text())); n_ok += 1
        except Exception as e:
            n_bad += 1; print(f"INVALID {sr}: {str(e)[:120]}")
    print(f"validated {n_ok} ok, {n_bad} invalid")
    return 0 if n_bad == 0 else 1


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="wcbolao")
    sub = p.add_subparsers(dest="cmd", required=True)

    op = sub.add_parser("opponents", help="learn opponent priors from real pool picks")
    op.add_argument("--input", default=opp.DEFAULT_INPUT)
    op.add_argument("--user-handle", default=opp.DEFAULT_USER)

    fe = sub.add_parser("build-features", help="materialize the JSONL feature store")
    fe.add_argument("--runs-dir", default="artifacts/runs")

    fu = sub.add_parser("fuse", help="posterior fusion per upcoming match")
    fu.add_argument("--slate", default=DEFAULT_SLATE); fu.add_argument("--n", type=int, default=300)

    oz = sub.add_parser("optimize", help="recommended card under a contest objective")
    oz.add_argument("--slate", default=DEFAULT_SLATE)
    oz.add_argument("--mode", default="leader", choices=["ev", "catchup", "leader"])
    oz.add_argument("--n", type=int, default=160); oz.add_argument("--n-sims", type=int, default=4000)

    rp_ = sub.add_parser("report", help="full decision report")
    rp_.add_argument("--slate", default=DEFAULT_SLATE)
    rp_.add_argument("--runs-dir", default=None); rp_.add_argument("--n-sims", type=int, default=1500)

    rf = sub.add_parser("refresh", help="re-derive standings + report from the living results CSV")
    rf.add_argument("--slate", default=DEFAULT_SLATE)
    rf.add_argument("--runs-dir", default=None); rf.add_argument("--n-sims", type=int, default=1500)

    pd_ = sub.add_parser("predict", help="end-to-end prediction for one match (acquire+scout+fuse)")
    pd_.add_argument("--match", required=True, help="e.g. 2026-06-17-POR-DRC")
    pd_.add_argument("--no-scout", dest="do_scout", action="store_false")
    pd_.add_argument("--refresh", action="store_true", help="re-acquire data even if cached")
    pd_.add_argument("--n-fuse", type=int, default=300)
    pd_.add_argument("--simple-scout", dest="recursive", action="store_false",
                     help="single-pass scout instead of recursive multi-model scouting")
    pd_.add_argument("--replicates", type=int, default=1)
    pd_.add_argument("--cost-budget", type=float, default=2.0)
    pd_.set_defaults(do_scout=True, refresh=False, recursive=True)

    sub.add_parser("validate-team-context", help="validate the structured team-context dataset")

    rr = sub.add_parser("recursive-run", help="recursive multi-model scouting for one match")
    rr.add_argument("--match", required=True)
    rr.add_argument("--slate", default=DEFAULT_SLATE)
    rr.add_argument("--replicates", type=int, default=2)
    rr.add_argument("--max-depth", type=int, default=2)
    rr.add_argument("--cost-budget", type=float, default=5.0)

    pm = sub.add_parser("probe-model")
    pm.add_argument("--model", required=True); pm.add_argument("--variant", default="high")

    rp = sub.add_parser("run")
    rp.add_argument("--slate", default=DEFAULT_SLATE)
    rp.add_argument("--match", default="all", help="match_id, comma-list, or 'all'")
    rp.add_argument("--scout-model", default="opencode-go/kimi-k2.7-code")
    rp.add_argument("--variant", default="high")
    rp.add_argument("--red-team-model", default="opencode-go/glm-5.1")
    rp.add_argument("--red-team-variant", default="")
    rp.add_argument("--stages", default="creation_network,market_maker_synthesis,red_team_review")
    rp.add_argument("--timeout", type=int, default=600)

    vr = sub.add_parser("validate-run"); vr.add_argument("run_dir")

    args = p.parse_args(argv)
    return {
        "opponents": cmd_opponents, "build-features": cmd_features, "fuse": cmd_fuse,
        "optimize": cmd_optimize, "report": cmd_report, "refresh": cmd_refresh,
        "predict": cmd_predict, "validate-team-context": cmd_validate_team_context,
        "recursive-run": cmd_recursive_run, "probe-model": cmd_probe, "run": cmd_run,
        "validate-run": cmd_validate_run,
    }[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
