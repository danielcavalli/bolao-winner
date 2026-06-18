# RFC: Recursive LM Scouting for Market-Maker Bolao Predictions

Status: Draft for implementation  
Audience: agents/engineers extending `wcbolao`  
Related: `RFC.md`, `RFC_TEAM_CONTEXT_DATASET.md`  
Core decision: use recursive multi-model scouting as an evidence adjudication system, not as free-form prediction prose

## Objective

Add a recursive LM scouting layer to `wcbolao` that improves qualitative market-maker evidence before posterior probability fusion and contest optimization.

The goal is not to ask several LLMs for score predictions. The goal is to run multiple model families over the same immutable evidence packet, extract structured claims, detect agreement and disagreement, recursively adjudicate only decision-relevant uncertainty, and produce bounded model adjustments that can be audited and replayed.

The proposed model families are:

- `opencode-go/deepseek-v4-flash`
- `opencode-go/kimi-k2.7-code`
- `openai/gpt-5.5`

All three were present in the local OpenCode model registry and successfully probed on 2026-06-16 with `wcbolao probe-model`.

## Background / Evidence

The project already has the correct base architecture:

- `src/wcbolao/scout/runner.py`: OpenCode headless runner with NDJSON parsing, retries, fatal error classification, cost/tokens, and artifacts.
- `src/wcbolao/scout/contracts.py`: typed scout output that rejects unsourced facts and over-cap model adjustments.
- `src/wcbolao/scout/source_collect.py`: deterministic packet builder. Scouts can only cite sources in the packet.
- `src/wcbolao/scout/stages.py`: stage prompts for `roster_ledger`, `creation_network`, `opponent_context`, `style_matchup`, `market_maker_synthesis`, and `red_team_review`.
- `data/evidence/scout_facts.jsonl`: the current local evidence ledger.
- `data/slates/2026-06-16.yaml`: slate spec pointing to the evidence ledger.

The largest data-quality gap is specified separately in `RFC_TEAM_CONTEXT_DATASET.md`:
the system needs durable rows for players, natural positions, deployed positions,
coach schema, usual play patterns, availability, historical lineups, and roster
continuity. Recursive LMs should adjudicate that structured context, not recreate
it from loose preview prose every run.

The existing scout prompt explicitly says: reason only from the packet, do not browse, and do not invent facts. That is correct for reproducibility, but it creates a hard implication:

> Recursive scouts are only as good as the local evidence packet. If the scouts cannot fetch new information, the deterministic evidence acquisition layer must be immaculate.

This RFC therefore has two inseparable parts:

1. recursive multi-model reasoning over immutable evidence packets;
2. a stronger source acquisition and source-quality gate before any model is allowed to reason.

## Scope In

- A recursive scouting orchestrator that runs multiple model families and replicates per stage.
- A claim graph that normalizes, clusters, and scores scout claims.
- Recursive follow-up runs only for high-impact disagreement or missing evidence.
- Deterministic source coverage gates before scout execution.
- Stronger provenance metadata for local evidence packets.
- Consensus, disagreement, and adjudication artifacts.
- A final accepted-adjustments artifact that posterior fusion can consume.

## Scope Out

- Letting LMs browse the internet during scout stages.
- Letting LMs directly choose final bolao picks.
- Majority-vote score prediction.
- Treating model agreement as truth when all models used the same weak evidence.
- Allowing unsourced facts, stale roster claims, or inferred odds to enter the model.
- Replacing deterministic market and contest code with recursive prose.

## Requirements

### 1. Internet Boundary

Scout agents must remain offline relative to the open web.

They may only consume:

- `input-packet.json`
- attached local source snapshots
- prior validated stage outputs
- recursive claim-graph artifacts

They must not:

- browse;
- search;
- follow links;
- cite facts not present in the packet;
- repair missing data by memory.

If information is missing, the correct scout output is an `unknown` claim or a request for source refresh.

### 2. Immaculate Evidence Acquisition

Because scouts do not browse, source collection becomes a first-class model input pipeline.

Before recursive scouting runs, the project must produce a `source_coverage_report.json` for each match. The report must decide whether the evidence packet is allowed to proceed.

Minimum required coverage per match:

- market odds:
  - 1X2 multi-book snapshot;
  - totals snapshot;
  - correct-score snapshot when available;
  - timestamp and book/source per quote;
  - excluded/off-market quote log.

- team availability:
  - official or high-quality squad source;
  - injuries/suspensions;
  - likely XI or confirmed XI if close enough to kickoff;
  - key-player status.

- team context dataset:
  - player profiles and natural positions;
  - expected deployed positions;
  - coach/trainer schema preferences;
  - recurring play patterns and core players;
  - roster-continuity features against recent results.

- roster-conditional form:
  - recent results;
  - actual lineups/minutes where available;
  - whether key creators started, came off bench, or were absent.

- style/opponent context:
  - at least one source describing tactical setup or observed style;
  - notes on opponent quality and roster strength for recent results.

- contest state:
  - settled matches;
  - current standings;
  - already locked picks if available;
  - opponent priors from `match_predictions_all_players.csv`.

Evidence packets should fail closed when high-impact source classes are missing. The exception is explicit `unknown` mode: the run may proceed only if the final report labels the resulting recommendation conditional.

### 3. Source Quality Tiers

Every source in the ledger should carry a deterministic quality tier:

- `tier_1_primary`: FIFA, federation, official team, official match center, official lineups.
- `tier_2_data`: Opta-like stats provider, ESPN match center, FBref-style stats, bookmaker odds snapshot.
- `tier_3_reporting`: reputable match report or injury/news report.
- `tier_4_preview`: analyst preview, predicted lineup, tactical blog, betting preview.
- `tier_5_weak`: unsourced aggregation, low-confidence scraped page, social snippet, stale article.

The tier controls:

- whether the source can support a `fact` claim;
- maximum adjustment cap;
- whether dual-source confirmation is required;
- whether the source can resolve contradictions.

Example policy:

- injury/availability changes for key players require tier 1-3 evidence;
- tactical style can use tier 3-4 but should not alone produce large xG shifts;
- tier 5 evidence may only support low-confidence `inference` or `unknown`.

### 4. Recursive LM Orchestrator

Add `src/wcbolao/scout/recursive.py`.

Core types:

- `ModelSpec`
  - `model`
  - `variant`
  - `family`
  - `role`
  - `replicates`
  - `timeout`
  - `max_retries`

- `RecursiveScoutConfig`
  - `models`
  - `stages`
  - `replicates_per_model`
  - `max_depth`
  - `max_followup_questions`
  - `disagreement_threshold`
  - `decision_impact_threshold`
  - `cost_budget_usd`

- `ScoutRunInstance`
  - `stage`
  - `model`
  - `replicate`
  - `depth`
  - `artifact_dir`
  - `validated_output`
  - `cost`
  - `status`

Recommended first config:

```json
{
  "models": [
    {"model": "opencode-go/deepseek-v4-flash", "variant": "high", "family": "deepseek", "role": "breadth", "replicates": 2},
    {"model": "opencode-go/kimi-k2.7-code", "variant": "high", "family": "kimi", "role": "structured_scout", "replicates": 2},
    {"model": "openai/gpt-5.5", "variant": "high", "family": "openai", "role": "synthesis_quality", "replicates": 2}
  ],
  "max_depth": 2,
  "max_followup_questions": 5
}
```

### 5. Fan-Out Stage Execution

For each selected match and scout stage:

1. Build one immutable `input-packet.json`.
2. Run each model family against the exact same packet and prompt version.
3. Run `N` independent replicates per model family.
4. Validate every output with `ScoutOutput`.
5. Persist both failures and successes.

The initial recursive run should fan out these stages:

- `roster_ledger`
- `creation_network`
- `opponent_context`
- `style_matchup`

`market_maker_synthesis` should not run until the claim graph has been built.

### 6. Claim Graph

Add a claim graph artifact per match:

```text
artifacts/runs/<run_id>/matches/<match_id>/recursive/claim-graph.json
```

Each node is a normalized claim cluster:

- `claim_id`
- `claim_class`
- `semantic_key`
- `canonical_statement`
- `source_ids`
- `supporting_instances`
- `contradicting_instances`
- `families_supporting`
- `families_contradicting`
- `source_tiers`
- `market_known`
- `decision_targets`
- `confidence_score`
- `disagreement_score`
- `needs_followup`

The graph should cluster claims by meaning, not exact string. Initial implementation can use deterministic fingerprints:

- normalized target;
- normalized team/player names;
- source ids;
- keywords from statement;
- adjustment target when present.

Later implementation may add embeddings, but deterministic fingerprinting is the first acceptable version.

### 7. Consensus Scoring

Consensus must reward independent family agreement, not raw replicate count.

A claim is stronger when:

- supported by multiple model families;
- supported by multiple source ids;
- supported by higher-tier sources;
- not contradicted by other families;
- not merely restating market-known information;
- stable across replicates;
- relevant to a decision-sensitive target.

Consensus must not be treated as truth when:

- all models cite the same weak source;
- all models infer beyond the packet;
- all models repeat a source's speculative preview;
- the source is stale relative to lineup/news timing.

### 8. Recursive Follow-Up

Recursion should be narrow and decision-driven.

Do recurse when:

- model families disagree on a high-impact claim;
- an adjustment would materially change the recommended pick;
- key-player availability is unclear;
- form quality depends on opponent roster/style and models disagree;
- source evidence conflicts;
- a claim cluster has high confidence but low source quality.

Do not recurse when:

- the claim is low-impact for the posterior;
- the claim is merely colorful tactical prose;
- the source packet lacks evidence and only browsing could fix it;
- the disagreement is between two low-confidence inferences.

Follow-up prompt shape:

```text
You are adjudicating one disputed claim cluster.
You may only use the provided source ledger and the listed prior claims.
Return JSON with:
- adjudication: accepted|rejected|uncertain|needs_source_refresh
- reason
- accepted_claim_ids
- rejected_claim_ids
- missing_source_request
- allowed_adjustment_targets
```

If the correct answer requires fresh internet information, the adjudicator must emit `needs_source_refresh`.

### 9. Source Refresh Loop

Recursive LM uncertainty must be able to stop the pipeline and ask deterministic collection to improve the packet.

Add an artifact:

```text
source-refresh-requests.json
```

Each request includes:

- `match_id`
- `team`
- `question`
- `required_source_type`
- `minimum_quality_tier`
- `deadline`
- `reason_decision_sensitive`

Example:

```json
{
  "match_id": "2026-06-16-ARG-ALG",
  "team": "Argentina",
  "question": "Is Messi confirmed to start, and are there credible minutes restrictions?",
  "required_source_type": "injury_report",
  "minimum_quality_tier": "tier_3_reporting",
  "reason_decision_sensitive": "Argentina 2-0 vs 1-1 recommendation is sensitive to Argentina attack xG and draw pressure"
}
```

The recursive pipeline should not hallucinate through this gap. It should stop, label the decision conditional, or rerun after `source_collect` is refreshed.

### 10. Adjudicated Synthesis

Only after claim graph and follow-up adjudication should `market_maker_synthesis` run.

Synthesis input:

- immutable packet;
- accepted claim clusters;
- rejected claim clusters;
- unresolved high-impact unknowns;
- red flags;
- source coverage report;
- contest sensitivity summary.

Synthesis output:

- bounded `model_adjustment` claims;
- `market_known` flag;
- confidence;
- supporting claim ids;
- supporting source ids;
- deterministic cap applied by code.

Important: the model may propose an adjustment, but code computes the effective cap and accepted value.

### 11. Recursive Red-Team

Run red-team review after synthesis with a different family from the synthesis model.

Red-team tasks:

- identify double-counting of market-known information;
- identify stale source reliance;
- identify unsupported causal jumps;
- check adjustment cap abuse;
- check whether all model families were anchored by the same weak source;
- check whether the accepted adjustment could change the pick.

If red-team flags a high-impact issue, either:

- recurse once more on the disputed issue; or
- downgrade the adjustment; or
- mark it conditional and report no confident edge.

### 12. Cost And Budget Control

Recursive scouting can become expensive and slow. It needs explicit budgets.

Required controls:

- max model calls per match;
- max recursion depth;
- max total cost per run;
- max wall-clock time per stage;
- stop when enough agreement exists;
- stop when missing data requires source refresh.

The default should be conservative:

- 3 families;
- 2 replicates each;
- max depth 2;
- only one synthesis and one red-team pass unless high-impact disagreement remains.

### 13. Runner Hardening Required First

Before recursive fan-out, fix `OpenCodeRunner` so prompts are passed via stdin rather than as a positional command argument.

Current risk:

- large evidence packets and recursive claim graphs can exceed practical argv limits;
- prompts are embedded awkwardly in command arrays;
- artifact redaction becomes harder.

Required runner contract:

```text
opencode run --model <model> --variant <variant> --format json --file <input-packet>
```

Prompt text goes through stdin.

Tests must assert:

- prompt is not present in argv;
- prompt is passed to subprocess input;
- attached files remain in argv;
- persisted artifacts include `prompt.txt`.

### 14. Deterministic Cap Enforcement

Before recursive LMs influence posterior fusion, adjustment caps must be computed by code.

Current contract rejects model-declared `value > cap`, but the model can still choose the cap. Recursive synthesis must not trust that.

Required behavior:

- infer maximum cap from source tiers and adjustment target;
- reject or clip model-declared caps above deterministic cap;
- store `declared_cap`, `deterministic_cap`, and `accepted_value`;
- use lower confidence when source tiers are weak or model families disagree.

### 15. Artifacts

Expected recursive run layout:

```text
artifacts/runs/<run_id>/
  run-manifest.json
  source-coverage-report.json
  source-refresh-requests.json
  matches/<match_id>/
    input-packet.json
    recursive/
      config.json
      roster_ledger/
        opencode-go_deepseek-v4-flash/rep-1/
        opencode-go_deepseek-v4-flash/rep-2/
        opencode-go_kimi-k2.7-code/rep-1/
        opencode-go_kimi-k2.7-code/rep-2/
        openai_gpt-5.5/rep-1/
        openai_gpt-5.5/rep-2/
      creation_network/
      opponent_context/
      style_matchup/
      claim-graph.json
      consensus.json
      disagreements.json
      followups/
      adjudication.json
      synthesis/
      red-team/
      accepted-adjustments.json
```

## Non-Goals

- Optimizing for model cleverness over source quality.
- Creating a debate transcript as the main artifact.
- Using recursion to compensate for missing data.
- Ranking models by vibes.
- Asking LMs to forecast scores directly.

## Constraints

- No fabricated facts.
- No scout-stage internet access.
- Every fact must cite a packet source.
- Every source must have freshness and quality metadata.
- Recursive calls must be reproducible from saved artifacts.
- Model-family agreement is evidence of stability, not evidence of truth by itself.
- Final picks remain determined by probability and contest code.

## Risks And Mitigations

- Risk: many LMs amplify the same bad local source.
  - Mitigation: source quality tiers, source coverage report, consensus scoring by independent sources and model families.

- Risk: recursive loops become expensive and slow.
  - Mitigation: max depth, max calls, cost budget, decision-impact threshold.

- Risk: models converge on persuasive but unsourced tactical narratives.
  - Mitigation: existing `ScoutOutput` validation plus stricter claim graph rejection of uncited fact clusters.

- Risk: scouts cannot browse, so recent lineup/injury changes are missed.
  - Mitigation: source refresh requests, freshness SLA, conditional recommendations when missing data is high impact.

- Risk: majority vote hides meaningful disagreement.
  - Mitigation: report disagreement clusters explicitly; recurse only on decision-sensitive disagreement.

- Risk: caps become model-controlled.
  - Mitigation: deterministic cap computation and accepted-adjustment artifacts.

- Risk: recursive evidence shifts probability but not the final contest decision.
  - Mitigation: run sensitivity before follow-up; do not recurse on claims that cannot affect pick choice.

## Open Questions

- What is the freshness SLA for each source class? Proposed default: odds within 12 hours, injuries/lineups within 6 hours, likely XI within 12 hours, official lineup when available.
- Should source acquisition be implemented as deterministic URL fetchers, manually curated files, or a separate web-enabled research agent outside the scout graph?
- What is the default per-slate cost budget?
- Should `openai/gpt-5.5` be used as a synthesis model, an adjudicator, or a full peer scout?
- Which model family should red-team GPT-family synthesis: DeepSeek or Kimi?
- Should claim clustering start deterministic-only or use embeddings later?

## Acceptance Criteria

- `wcbolao probe-model` succeeds for every configured model before recursive runs begin.
- Recursive runs create one immutable packet per match and every scout instance uses the same packet hash.
- Every scout instance writes prompt, raw stdout, parsed output, validation result, model id, cost, and token metadata.
- At least three model families can run the same stage with two replicates each.
- A claim graph is generated for each match.
- Consensus and disagreement artifacts are generated for each match.
- High-impact disagreement triggers follow-up adjudication or a source-refresh request.
- Missing high-impact data cannot be converted into a confident adjustment.
- Deterministic cap enforcement produces `accepted-adjustments.json`.
- Posterior fusion consumes only accepted adjustments, not raw scout outputs.
- The final report includes:
  - source coverage status;
  - model-family agreement summary;
  - unresolved disagreement;
  - accepted adjustments;
  - decision sensitivity;
  - whether the final pick changed because of recursive scouting.

## Validation Plan

Unit tests:

```bash
uv run pytest tests/test_runner_contract.py
uv run pytest tests/test_contracts_schema.py
uv run pytest tests/test_recursive_claim_graph.py
uv run pytest tests/test_source_coverage.py
uv run pytest tests/test_adjustment_caps.py
```

Integration probes:

```bash
uv run python -m wcbolao probe-model --model opencode-go/deepseek-v4-flash --variant high
uv run python -m wcbolao probe-model --model opencode-go/kimi-k2.7-code --variant high
uv run python -m wcbolao probe-model --model openai/gpt-5.5 --variant high
```

One-match dry run:

```bash
uv run python -m wcbolao recursive-run \
  --match 2026-06-16-ARG-ALG \
  --models opencode-go/deepseek-v4-flash,opencode-go/kimi-k2.7-code,openai/gpt-5.5 \
  --replicates 2 \
  --max-depth 2 \
  --cost-budget 5.00
```

Run validation:

```bash
uv run python -m wcbolao validate-run artifacts/runs/<run_id>
uv run python -m wcbolao build-features --runs-dir artifacts/runs
uv run python -m wcbolao report --runs-dir artifacts/runs/<run_id>
```

## Packetization Hints

1. Harden runner first.
   - Move prompt passing to stdin.
   - Preserve `--file` attachments.
   - Update `tests/test_runner_contract.py`.

2. Add source coverage gates.
   - Create `src/wcbolao/scout/source_quality.py`.
   - Add source tier enum.
   - Add `source_coverage_report.json`.
   - Fail closed when required source classes are missing.

3. Add deterministic cap enforcement.
   - Compute caps from source tiers and targets.
   - Reject model-declared caps above deterministic cap.
   - Add `accepted_value` fields.

4. Add recursive orchestrator.
   - `src/wcbolao/scout/recursive.py`.
   - Model specs, replicates, fan-out, artifact layout.

5. Add claim graph.
   - Normalization/fingerprints.
   - Consensus/disagreement scoring.
   - Follow-up selection.

6. Add recursive CLI.
   - `wcbolao recursive-run`.
   - model list, replicates, depth, budget.

7. Add source-refresh loop.
   - `source-refresh-requests.json`.
   - conditional report status when source gaps remain.

8. Wire posterior fusion to accepted adjustments only.
   - Never consume raw scout claims.
   - Report whether recursive scouting changed posterior or final pick.
