# RFC: Reconstructable Market-Maker Score-Prediction System for the World Cup 2026 Bolao

Status: Draft for implementation  
Audience: an agent or engineer picking up this repository  
Primary decision: build a coded, auditable market-maker agent pipeline instead of relying on unreconstructable scout notes

## Objective

Build a real-data probabilistic system that recommends exact-score predictions for FIFA World Cup 2026 matches in a Brazilian bolao with about eight friends, winner-take-all.

The deliverable is not generic football prediction. The deliverable is contest-optimal score selection under the user's scoring table, current pool seat, and opponent behavior.

The next improvement is to add a reconstructable market-maker layer: coded OpenCode headless scout agents produce structured, cited roster/style/matchup evidence, which is fused with a market-anchored probability model and a stateful contest optimizer.

## Scoring Rules

The bolao scoring table is mutually exclusive and only the highest applicable tier counts:

- Exact score: 25 points.
- Correct winner plus winner's goals: 18 points.
- Correct goal difference: 15 points.
- Correct loser's goals: 12 points.
- Correct winner: 10 points.
- Draw prediction: scores only if the actual game ended in a draw.

Draws are strategically disadvantaged because a draw pick has no access to the winner-goals, loser's-goals, or correct-winner tiers. A non-exact draw pick scores 15 only when the actual game also ended in a draw, because the goal difference is correct at zero. A draw pick against a non-draw result scores zero.

## Background / Evidence

The current repo already contains a useful first system:

- `wc_data.py`: hand-entered odds, Elo/rank/form notes, injuries, and comments for sources.
- `wc_advanced.py`: Shin de-vig, Dixon-Coles and bivariate-Poisson fit, correct-score market consistency check, expected-points optimizer.
- `wc_tournament.py`: opponent-field simulation and P(win pool) optimization.
- `wc_final.py`: draw-heavy tournament environment adjustment.
- `wc_leader.py`: leader-protection objective.
- `REPORT.txt`, `picks_summary.csv`, `final_picks.csv`, scoreline CSVs, heatmaps.
- `match_predictions_all_players.csv`: completed-match predictions for all eight players, including handles, predicted scores, actual scores, and awarded points.
- `wc_opponents.py`: deterministic ingestion of historical pool predictions into standings and opponent priors.
- `standings.csv`, `opponent_priors.csv`, `scoring_mismatches.csv`: generated opponent-model artifacts.

The existing approach has the right shape, but the RFC must be stricter about what is evidence and what is assumption:

- Correct-score odds are cross-market consistency evidence, not independent truth.
- Bootstrap CIs over books understate uncertainty because books are correlated.
- Draw/favorite-fade constants are an environment prior, not a proven calibration.
- Field behavior parameters are assumptions unless learned from observed pool picks.
- Qualitative scout work must be persisted as structured, cited artifacts, not remembered from chat.

The opponent model should no longer start from a generic hand-tuned field. The predictions CSV contains the pool's completed matches across all players (the leader, the runner-up, and the current lead are read from that file). This data should seed opponent-specific priors:

- player scoreline habits;
- draw aversion or draw willingness;
- favorite and underdog preference;
- typical total-goals level;
- BTTS tendency;
- exact-hit and result-hit history;
- correlation with the user's picks;
- player-specific risk profile while chasing or protecting rank.

The user specifically values market-maker knowledge, not just market-taking:

- Do not only ask "what did this team win, draw, or lose?"
- Ask which players were actually available, started, and created value in those games.
- Compare those historical rosters to the expected next-game roster.
- Compare the style of opponents faced to the style of the next opponent.
- Identify fragile creation nodes, such as a team whose chance creation depends heavily on one player. The user's Paraguay example depended on recognizing a Julio Enciso-style creation bottleneck and deciding Paraguay were out of shape before the USA match.

## Scope In

- A coded agent pipeline for qualitative scouting, run through OpenCode headless sessions.
- Versioned prompts, schemas, model ids, inputs, outputs, citations, and run logs.
- A market-maker feature store containing roster-conditional and style-conditional team evidence.
- A bottom-up probability layer that converts scout evidence into bounded adjustments to expected goals, draw mass, totals, BTTS, and exact-score shape.
- A posterior fusion layer that combines market-implied probabilities, model-form uncertainty, environment uncertainty, and scout evidence.
- A contest optimizer that uses the actual current pool state: user score, opponent scores, locked picks, remaining matches, tie policy, and opponent-specific pick tendencies from `match_predictions_all_players.csv`.
- A report that explains not just the pick, but the evidence chain and uncertainty behind the pick.

## Scope Out

- Uncited narrative previews.
- Manual scout summaries that cannot be replayed.
- Treating one model's prose opinion as a probability.
- Unbounded qualitative overrides.
- Claims that exact-score prediction can be made low-variance.
- Betting execution or bankroll management.

## Requirements

### 1. Reconstructable Agent Pipeline

The scouts must be real coded stages, not informal subthreads.

Use the blog `translation_v2` pattern:

- deterministic orchestration owns the stage graph;
- OpenCode is a provider behind a runner interface;
- each stage receives an attached input packet;
- each stage must return JSON conforming to a typed contract;
- prompts, model id, command, stdout, stderr, parsed output, errors, and retries are persisted;
- final output is accepted only after deterministic schema validation and a final review gate.

The local model registry confirms `opencode-go/kimi-k2.7-code` is available. A tiny probe with:

```bash
opencode run --model opencode-go/kimi-k2.7-code --variant high --format json
```

returned a valid JSON event-stream response. Treat this as the initial preferred scout model. The implementation must still include a provider probe command because local OpenCode availability and billing can drift.

### 2. Proposed Stage Graph

The coded market-maker pipeline should use these stages:

1. `source_collect`
   - Deterministic collector.
   - Pull or ingest odds, schedules, results, lineups, injuries, squad news, Elo/FIFA ranks, player minutes, xG if available, and cited match reports.
   - Output raw snapshots and source ledger.

2. `roster_ledger`
   - Agent stage.
   - For each team, reconstruct recent matches by actual roster: starters, substitutions, minutes, formation, absences, key player status, and whether the lineup resembles the expected next lineup.
   - Output structured roster-continuity features.

3. `creation_network`
   - Agent stage.
   - Identify how each team creates chances: central playmaker, wide progression, set pieces, transitions, pressing turnovers, target forward, individual dribbler, or distributed creation.
   - Flag single-point-of-failure creation nodes and whether those players are fit, in form, suspended, doubtful, or tactically constrained.

4. `opponent_context`
   - Agent stage.
   - Reclassify recent results by opponent quality, opponent style, and opponent roster state.
   - A win against a rotated or stylistically irrelevant opponent should not carry the same evidence weight as a win against a full-strength stylistic analogue of the next opponent.

5. `style_matchup`
   - Agent stage.
   - Analyze the next fixture: pressing mismatch, low-block resistance, transition exposure, aerial/set-piece edge, rest/travel/climate, opener conservatism, and group incentive.

6. `market_maker_synthesis`
   - Agent-assisted but deterministically validated.
   - Convert the above into bounded football signals: attack adjustment, defense adjustment, draw adjustment, total-goals adjustment, BTTS adjustment, and uncertainty class.
   - Every adjustment must cite evidence and declare confidence.

7. `red_team_review`
   - Agent stage.
   - Challenge the synthesis for narrative overreach, source gaps, duplicated market information, unsupported causality, and excessive adjustment size.

8. `probability_fusion`
   - Deterministic model stage.
   - Fuse market-implied probabilities with bottom-up evidence and tournament environment posterior.
   - Produce posterior scoreline matrices, not only point estimates.

9. `contest_decision`
   - Deterministic optimizer.
   - Select picks for expected points, catch-up equity, and leader-protection equity.
   - The final recommendation depends on the user's actual pool state.

### 3. Agent Contracts

Every agent output must include:

- `stage`
- `match_id`
- `team`
- `model`
- `prompt_version`
- `input_sha256`
- `claims`
- `sources`
- `features`
- `uncertainty`
- `red_flags`

Every claim must be one of:

- `fact`: directly sourced.
- `inference`: derived from facts by the scout.
- `model_adjustment`: a proposed numerical adjustment.
- `unknown`: explicitly not found.

Every source must include:

- URL or local path.
- publisher/source name.
- retrieval timestamp.
- quoted or paraphrased evidence note.
- source type, such as odds screen, match report, official lineup, injury report, stats page, or analyst preview.

Agent output that lacks sources for factual claims must fail validation.

### 4. Market-Maker Feature Store

Build a persistent dataset that can support team potential modeling beyond market odds.

Minimum row types:

- `match_result`
  - team, opponent, date, venue, score, xG if available, red cards, game state, competition, source.

- `lineup_snapshot`
  - team, match, player, minutes, starter/sub, position, role, availability status, source.

- `player_role`
  - player, team, role taxonomy, chance-creation involvement, set-piece role, ball progression role, defensive role, source.

- `style_profile`
  - team or opponent, pressing intensity, build-up style, transition profile, low-block resistance, aerial/set-piece profile, defensive line, source.

- `fixture_market`
  - match, book, market, odds, timestamp, de-vig method, raw source.

- `player_prediction`
  - player, match, predicted score, predicted result, actual score, awarded points, computed points, source file.

- `scout_adjustment`
  - match, team, adjustment target, value, cap, confidence, evidence ids, reviewer status.

The important modeling distinction: historical performance must be roster-conditional and opponent-style-conditional.

Example rule:

> A team result is weighted highest when the historical team roster resembles the expected next-match roster and the historical opponent resembles the next opponent's style.

### 5. Probability Model

Keep the market anchor, but stop treating one calibrated matrix as the truth.

Required layers:

- Market prior:
  - Shin or comparable de-vig over multi-book 1X2, totals, and correct-score markets.
  - Correct-score markets used as shape information or consistency checks, not independent validation.

- Football model:
  - Dixon-Coles and bivariate-Poisson ensemble remains acceptable.
  - Add model-family uncertainty and sensitivity to score-grid truncation.

- Environment posterior:
  - Tournament draw/favorite-fade behavior should be modeled as uncertainty over parameters, not fixed constants.
  - Use observed tournament results with shrinkage toward pre-tournament/base-rate priors.

- Market-maker adjustments:
  - Apply bounded deltas to expected goals, draw mass, and dependence/correlation terms.
  - Adjustment size must be capped by confidence and source quality.
  - Hard caps should be explicit. For example, ordinary qualitative evidence cannot move a team more than a small xG or probability amount unless backed by hard lineup/injury/news evidence.

- Posterior sampling:
  - Produce distributions over scoreline matrices.
  - Report credible intervals for picks, EV, P(keep lead), and P(finish first).

### 6. Contest Optimizer

The optimizer must support three decision modes:

- `ev`: maximize expected points under the bolao scoring rules.
- `catchup`: maximize P(finish first) when behind or in a large field.
- `leader`: maximize P(finish first or preserve lead) given current standings.

Leader mode must require:

- user current score;
- every known opponent score;
- already locked picks;
- remaining matches;
- tie policy;
- opponent-specific tendency estimates when available.

If exact standings are missing, the system may show a lead-sensitivity table, but it must label the final recommendation as conditional.

### 7. Opponent Field Model

The field model must be learned from `match_predictions_all_players.csv` before falling back to generic priors.

Required ingestion behavior:

- parse UTF-8 with BOM safely;
- normalize player handles and display names;
- reproduce the current standings from the `points` column;
- recompute points from predictions and actuals as a scoring-rule validation check;
- flag any mismatch between computed and recorded points;
- build per-player features over completed matches.

Minimum per-player features:

- draw pick rate;
- home/draw/away pick distribution;
- average predicted total goals;
- BTTS pick rate;
- favorite/blowout tendency once market favorite labels are available;
- exact-score hit rate;
- result hit rate;
- most common scorelines;
- score correlation with the user's picks.

The contest simulator should sample each opponent from their own posterior pick distribution, not from one undifferentiated "chalky friend" distribution. With only 16 matches, use shrinkage toward a pooled prior rather than overfitting each player.

Any match in `match_predictions_all_players.csv` with an actual score is settled state. It must update standings and opponent priors, but it must not remain in the future optimization slate. Future recommendations should optimize only unlocked/unplayed matches, while preserving any user or opponent picks that are already locked.

### 8. Scientific Rigor

The implementation must separate these evidence classes:

- market-implied probabilities;
- model-implied probabilities;
- tournament-regime posterior;
- scout-derived adjustments;
- contest-field assumptions;
- observed opponent-pick data.

Required validation:

- Backtest or rolling evaluation on completed tournament matches once outcomes exist.
- Ablation table:
  - market only;
  - market plus environment;
  - market plus scout;
  - full posterior;
  - full posterior plus contest optimizer.
- Sensitivity table over:
  - draw-regime strength;
  - favorite-fade strength;
  - opponent chalkiness;
  - opponent-model shrinkage strength;
  - current lead margin;
  - each major scout adjustment.
- Red-team report for each slate.
- Calibration metrics where possible: log loss, Brier score, ranked probability score, exact-score top-k hit rate, and bolao-score regret.

The system should be willing to say "no edge." If the market and market-maker layers agree and uncertainty is high, the correct output may be to hug the field.

## Non-Goals

- Replacing market odds with pure narrative scouting.
- Letting agents make final picks directly.
- Creating a general sports betting platform.
- Predicting every World Cup match without source coverage.
- Optimizing for preview plausibility or confidence theater.

## Constraints

- No fabricated data.
- Every factual input needs provenance.
- Agent outputs are advisory unless they pass schema and source validation.
- Model/provider ids must be provider-qualified and locally probed.
- The pipeline must be rerunnable from saved inputs.
- The final recommendation must expose the objective it optimizes.

## Risks And Mitigations

- Risk: agents hallucinate roster or tactical facts.
  - Mitigation: typed source ledger, claim classes, validation failure for unsourced facts, red-team review.

- Risk: qualitative analysis double-counts information already priced by markets.
  - Mitigation: synthesis must label whether a signal is likely market-known, stale, or genuinely underpriced.

- Risk: small-sample tournament draw regime is overfit.
  - Mitigation: posterior shrinkage and sensitivity reporting, not hard constants.

- Risk: model outputs become unreproducible.
  - Mitigation: save input packets, prompt version, model id, command, stdout/stderr, parsed JSON, and source snapshots.

- Risk: the system optimizes the wrong contest objective.
  - Mitigation: require pool state for final recommendations; otherwise emit conditional cards by lead margin.

- Risk: scout agents create persuasive but low-value prose.
  - Mitigation: output features and bounded adjustments, not essays.

## Open Questions

- Is the predictions CSV authoritative for the current standings? The deterministic ingestion reproduces each player's points from the scoring rules and reports the leader, runner-up, and lead.
- What is the contest tie-break or tie-split policy if players finish level after the slate?
- Which source providers are acceptable for lineups, xG, player minutes, and injury status?
- Should `opencode-go/kimi-k2.7-code` be the only scout model, or should red-team review use a different model family?
- What are the default hard caps for scout adjustments?
- Should the feature store be JSONL-first for simplicity or SQLite/DuckDB-first for querying?

## Acceptance Criteria

- A new run can be reconstructed from saved artifacts without relying on chat history.
- `opencode-go/kimi-k2.7-code` is probed before use, or the run fails with a clear provider error.
- `match_predictions_all_players.csv` is ingested and the standings are reproduced.
- Scoring-rule validation over `match_predictions_all_players.csv` passes or reports mismatches explicitly.
- Opponent-specific priors are generated for all eight players.
- Each scout stage writes prompts, input packet, raw output, parsed output, errors, and schema validation result.
- Factual claims without citations fail validation.
- Each match receives a market-maker evidence packet with roster, creation, opponent-context, style-matchup, adjustment, and red-team sections.
- Probability output includes market-only and full-posterior scoreline matrices.
- Final report states whether the pick is EV, catch-up, or leader-protection optimized.
- If pool state is missing, the report labels recommendations conditional and includes a lead-margin table.
- At least one deterministic test covers the OpenCode runner contract.
- At least one fixture test covers schema rejection for unsourced scout claims.

## Validation Plan

Initial commands once the package exists:

```bash
python3 wc_opponents.py
uv run pytest
uv run python -m wc_marketmaker probe-model --model opencode-go/kimi-k2.7-code --variant high
uv run python -m wc_marketmaker run --slate slates/2026-06-16.yaml --model opencode-go/kimi-k2.7-code --variant high
uv run python -m wc_marketmaker validate-run _cache/marketmaker-runs/<run_id>
uv run python -m wc_marketmaker report _cache/marketmaker-runs/<run_id>
```

Expected run artifacts:

```text
_cache/marketmaker-runs/<run_id>/
  run-manifest.json
  source-ledger.jsonl
  matches/<match_id>/input-packet.json
  matches/<match_id>/<stage>/prompt.txt
  matches/<match_id>/<stage>/runner-attempt-1.json
  matches/<match_id>/<stage>/runner-stdout.log
  matches/<match_id>/<stage>/structured-response.json
  matches/<match_id>/<stage>/schema-validation.json
  probabilities/market-only/<match_id>.csv
  probabilities/posterior/<match_id>.npz
  opponent-model/player-priors.json
  opponent-model/standings.csv
  contest/cards.csv
  report.md
```

## Packetization Hints

1. Add project packaging and reproducibility files:
   - `pyproject.toml`
   - lockfile
   - `README.md`
   - command entrypoint.

2. Port the OpenCode headless runner pattern:
   - command construction;
   - stdin prompt passing;
   - JSON/event-stream parsing;
   - retry classification;
   - run artifacts.

3. Define scout contracts:
   - dataclasses or Pydantic models;
   - JSON schemas;
   - validators for citations and claim classes.

4. Build source ledger and input packets:
   - odds snapshots;
   - match metadata;
   - current roster/news packet;
   - recent match packet.

5. Implement the stage graph:
   - `roster_ledger`;
   - `creation_network`;
   - `opponent_context`;
   - `style_matchup`;
   - `market_maker_synthesis`;
   - `red_team_review`.

6. Implement posterior fusion:
   - parameter sampling;
   - bounded adjustments;
   - matrix generation;
   - sensitivity/ablation outputs.

7. Replace `wc_leader.py` with stateful contest optimization:
   - current standings;
   - opponent pick model learned from `match_predictions_all_players.csv`;
   - locked picks;
   - lead sensitivity.

8. Generate final decision report:
   - probability tables;
   - market-maker evidence;
   - pick rationale;
   - risk and variance;
   - objective-specific recommendation.
