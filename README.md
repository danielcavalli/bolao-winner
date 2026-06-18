# bolao-winner

Reconstructable **market-maker score-prediction system** for a FIFA World Cup 2026
*bolão* (a winner-take-all score-prediction pool among friends). The deliverable is
**contest-optimal exact-score selection** under the pool's scoring table, your current
standing, and learned opponent behaviour — not generic match prediction. Design
rationale and acceptance criteria live in [`RFC.md`](RFC.md). The recursive
multi-model scout architecture is specified in
[`RFC_RECURSIVE_LM_SCOUTING.md`](RFC_RECURSIVE_LM_SCOUTING.md). The structured
team/roster/tactics data layer is specified in
[`RFC_TEAM_CONTEXT_DATASET.md`](RFC_TEAM_CONTEXT_DATASET.md).

Everything is **computed in code from cited data** — no inferred numbers.

> The import package is `wcbolao` (run it as `python -m wcbolao …`); the
> distribution is named `bolao-winner`.

## Data & configuration

This repo ships **code and strategy, not pool data**. Your private pool data lives
under `data/` and is **gitignored** — it holds your friends' picks/handles, acquired
odds/evidence, and live team datasets. None of it is committed.

- **Sample:** [`examples/sample_predictions.csv`](examples/sample_predictions.csv) is a
  fully synthetic 8-player pool (fictional players/teams) so the strategy code and test
  suite run with no private data. See [`examples/README.md`](examples/README.md).
- **Your handle:** set `BOLAO_USER_HANDLE` (env var or a gitignored `.env`) to your pool
  handle, e.g. `export BOLAO_USER_HANDLE=@me`. The published default is a neutral `@you`.
- **Populate `data/`:** `make prediction MATCH=…` acquires fixtures/odds/evidence live
  (no committed data needed); keep your own `data/predictions/…csv` updated by hand.

The integration tests that read `data/` skip automatically when it is absent, so
`make test` is green on a fresh clone.

## `make` interface

```bash
uv venv --python 3.12 && uv pip install --python .venv -e .   # or: make install
```

| Command | What it does |
|---|---|
| `make install` | editable install into `.venv` |
| `make test` | run the test suite (≈230 tests; network-free) |
| `make prediction MATCH=2026-06-17-POR-DRC` | **turnkey prediction for ANY match — runs every required step, cache-aware** (skips what's already done unless `--refresh`): web-acquire fixture + odds + ratings + scout-evidence **and the structured team-context dataset** (cited, persisted to `data/`) → **recursive multi-model scouting** → fuse (capped accepted-adjustments) → EV pick → `artifacts/predictions/<id>.md`. Add `--simple-scout` for the fast single-pass path. |
| `make recursive-run MATCH=2026-06-16-ARG-ALG` | **recursive multi-model scouting** — 3 model families × replicates over one immutable packet → claim graph (consensus by independent families) → follow-up/source-refresh → adjudicated synthesis with **deterministic caps** → `accepted-adjustments.json` |
| `make opponents` | ingest the real pool results CSV → `artifacts/standings.csv` + per-player `opponent_priors.csv` (with a scoring-rule re-derivation check) |
| `make refresh` | re-derive standings **and** the decision report from the living results CSV — run this after you record a finished result |
| `make report` | full decision report for the upcoming slate → `report.md` + `ablation.csv` + `sensitivity.csv` |
| `make scout MATCH=2026-06-16-ARG-ALG` | single-pass scout stage graph for a match (`MATCH=all` or a `match_id`) |
| `make validate-team-context` | validate the structured team-context dataset (cross-row id resolution) |
| `make build-features` | materialize the JSONL feature store under `artifacts/feature_store/` |
| `make probe` | confirm the scout model is reachable/billable |
| `make clean` / `make tree` | remove generated artifacts / print the source layout |

**Living results loop:** edit a result in `data/predictions/match_predictions_all_players.csv`,
then `make refresh`. Settled matches drop out of the optimization slate automatically.

Every `make` target is a thin wrapper over the `wcbolao` CLI
(`.venv/bin/python -m wcbolao <command>`). Beyond the targets above, the CLI also
exposes `predict`, `fuse`, `optimize --mode {ev,catchup,leader}`, `run`,
`validate-run`, and `probe-model` (see `python -m wcbolao -h`).

## Layout

```
src/wcbolao/
  scoring.py            bolao points() — single source of truth
  __main__.py           CLI dispatch
  predict.py            turnkey single-match orchestrator (acquire -> scout -> fuse -> optimize)
  data/
    matches.py          cited odds + Elo/FIFA/form per team (MATCHES, TEAM)
    predictions.py      loader for the living pool-results CSV
    codes.py            FIFA team-code map + parse_match_id
    loader.py           overlay web-acquired matches onto MATCHES/TEAM at runtime
    slate.py            upcoming-slate resolver + settled-match exclusion (bilingual)
  market/
    engine.py           Shin de-vig, Dixon-Coles + bivariate-Poisson, EV optimiser, slate report
    environment.py      draw-heavy tournament-regime calibration
    fusion.py           posterior scoreline matrices + credible intervals
  contest/
    opponents.py        learn opponent priors from real picks
    optimizer.py        ev / catchup / leader; opponents SAMPLED from learned priors
    feature_store.py    JSONL feature store
  acquire/              web agents (pure=False): market, ratings, evidence, team_context (cited, fail-closed)
  team_context/         contracts + store (cross-row id validation) + derived roster-continuity + coverage gates
  scout/
    runner.py           OpenCode runner — prompt via stdin, packet via --file, NDJSON/retries/artifacts
    contracts.py        typed scout output; fails closed on unsourced facts / over-cap adjustments
    source_collect.py   immutable input-packet builder (attaches structured team_context)
    source_quality.py   source tiers + fail-closed coverage report
    caps.py             deterministic adjustment caps (code computes the cap, not the model)
    stages.py           scout prompts — adjudicate structured team_context rows
    claim_graph.py      cluster claims; consensus by INDEPENDENT families (not replicate count)
    adjudication.py     decision-driven follow-up + source-refresh requests
    recursive.py        recursive multi-model orchestrator (RFC §4..§15)
  reports/
    decision_report.py  report.md + ablation + sensitivity (consumes accepted-adjustments)
    calibration.py      calibration metrics

data/                   version-controlled inputs (odds evidence, slates, pool CSV, team_context, acquired matches)
artifacts/              generated outputs (gitignored, reproducible) — incl. runs/<run_id>/
tests/                  contract/schema/determinism + recursive claim-graph/caps/coverage tests
```

## Provenance & rigour

- Every factual scout/acquisition claim must cite a source or it **fails schema
  validation** (`scout/contracts.py`, `acquire/contracts.py`, `team_context/contracts.py`).
- Scout adjustments are **bounded by source quality**: the **code** computes the
  deterministic cap from source tiers and target (`scout/caps.py`) — the model cannot
  widen its own cap, and `market_known` signals are zeroed.
- Coverage gates **fail closed** (`scout/source_quality.py`): missing market-odds or
  availability blocks the packet rather than guessing.
- Opponent priors are **learned** from the real pool CSV with a scoring-rule
  re-derivation check (`artifacts/scoring_mismatches.csv`).
- Recursive runs are fully **reconstructable** from `artifacts/runs/<run_id>/`
  (immutable packet hash, per-instance prompt/raw/parsed/validation/cost).
</content>
