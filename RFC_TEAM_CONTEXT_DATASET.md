# RFC: Team Context Dataset for Roster-Conditional Market Making

Status: Draft for implementation  
Audience: agents/engineers extending `wcbolao`  
Related: `RFC.md`, `RFC_RECURSIVE_LM_SCOUTING.md`  
Core decision: create a structured team/player/tactics dataset before asking recursive LMs to reason about football context

## Objective

Add a structured dataset that captures each team's real tactical context:

- actual squad and likely/confirmed roster;
- player natural positions and current deployed positions;
- coach/trainer preferences;
- team formation/schema;
- usual attacking and defensive patterns;
- core players inside those patterns;
- roster-conditional recent results;
- matchup relevance of those results.

The goal is to stop asking scouts to reconstruct football context from loose prose every run. Scouts and recursive LMs should reason over a durable team context dataset, not over scattered preview notes.

## Background / Evidence

The current feature store in `src/wcbolao/contest/feature_store.py` materializes:

- `player_prediction.jsonl`
- `fixture_market.jsonl`
- `match_result.jsonl`
- `scout_adjustment.jsonl`

Those are useful, but they are not enough for market-maker football analysis. They do not represent:

- player identity and position;
- natural vs deployed position;
- coach formation preferences;
- recurring build-up/pressing/transition patterns;
- which players are core to those patterns;
- which historical matches used comparable rosters;
- which historical opponents are stylistically relevant to the upcoming opponent.

The user specifically wants value from questions like:

- Who actually played in the games that created this team's form narrative?
- Were the same creation nodes available then as now?
- Was a player used in his natural role or shifted into a different tactical job?
- Does the coach usually choose this schema, or is the predicted lineup unusual?
- Which usual plays depend on which players?
- Are recent wins relevant to this next opponent's style, or are they misleading?

This is the missing data layer between raw evidence and recursive LM scouting.

## Scope In

- JSONL-first structured dataset for teams, coaches, players, tactical roles, formations, plays, lineups, availability, and match-context evidence.
- Deterministic schema validation for every row type.
- Source-quality and freshness metadata per row.
- Integration into `source_collect` input packets.
- Recursive LM prompts updated to cite dataset row ids, not just prose source ids.
- Feature-store materialization under `artifacts/feature_store/`.
- Coverage gates that fail or warn when team context is too sparse.

## Scope Out

- Building a full football analytics database for all teams globally.
- Estimating player ability ratings from scratch.
- Scraping the web inside scout stages.
- Using unsupported tactical claims as facts.
- Replacing market odds with hand-built football ratings.

## Requirements

### 1. Dataset Principle

The team context dataset must separate five things that are often conflated:

1. **Identity**: who the player is.
2. **Natural role**: where and how the player normally performs.
3. **Deployed role**: where and how the player is expected to be used in this match.
4. **Coach/team schema**: how the coach tends to arrange the side.
5. **Play dependency**: which tactical patterns rely on which players.

The dataset should let the system ask:

> Does the next-match roster preserve the players and roles that made the historical form relevant?

### 2. Row Types

Add these JSONL row types under `data/team_context/` as source-controlled input and materialize validated rows under `artifacts/feature_store/`.

#### `team_identity.jsonl`

One row per national team.

Required fields:

- `team_id`
- `team_name`
- `fifa_code`
- `confederation`
- `source_ids`

#### `coach_profile.jsonl`

One row per current coach/trainer context.

Required fields:

- `team_id`
- `coach_name`
- `tenure_start`
- `preferred_formations`
- `pressing_preference`
- `build_up_preference`
- `defensive_block_preference`
- `rotation_tendency`
- `source_ids`
- `freshness`
- `confidence`

#### `player_profile.jsonl`

One row per player.

Required fields:

- `player_id`
- `player_name`
- `team_id`
- `club`
- `natural_positions`
- `secondary_positions`
- `footedness`
- `age`
- `role_tags`
- `source_ids`

Example `role_tags`:

- `primary_creator`
- `secondary_creator`
- `ball_progressor`
- `set_piece_taker`
- `target_forward`
- `box_crasher`
- `press_leader`
- `line_breaker`
- `aerial_defender`
- `rest_defense_anchor`
- `keeper_sweeper`

#### `availability_snapshot.jsonl`

One row per player per match/slate.

Required fields:

- `match_id`
- `player_id`
- `team_id`
- `status`: `available|doubtful|minutes_managed|suspended|injured|omitted|unknown`
- `expected_minutes_band`: `0|1-30|31-60|61-90|unknown`
- `evidence_timestamp`
- `source_ids`
- `confidence`

#### `lineup_snapshot.jsonl`

One row per team per match.

Required fields:

- `match_id`
- `team_id`
- `lineup_type`: `confirmed|probable|historical`
- `formation`
- `players`
- `source_ids`
- `timestamp`
- `confidence`

Each player entry:

- `player_id`
- `shirt_name`
- `natural_position`
- `deployed_position`
- `deployed_role`
- `side_zone`
- `is_key_node`
- `role_fit`: `natural|acceptable|makeshift|unknown`

This is the key row type for detecting role distortion: e.g. a natural CB deployed at LB, or a winger used as a wingback.

#### `team_schema.jsonl`

One row per team tactical schema.

Required fields:

- `team_id`
- `schema_id`
- `formation_family`
- `in_possession_shape`
- `out_of_possession_shape`
- `pressing_height`
- `tempo`
- `chance_creation_modes`
- `defensive_risk_modes`
- `set_piece_profile`
- `source_ids`
- `confidence`

Example `chance_creation_modes`:

- `central_playmaker`
- `wide_isolation`
- `overlap_crossing`
- `halfspace_combinations`
- `direct_target_forward`
- `transition_runs`
- `set_pieces`
- `pressing_turnovers`

#### `play_pattern.jsonl`

One row per recurring team play.

Required fields:

- `team_id`
- `play_id`
- `play_name`
- `phase`: `build_up|chance_creation|transition|press|set_piece|rest_defense`
- `description`
- `core_player_ids`
- `supporting_player_ids`
- `required_roles`
- `fragility`: `low|medium|high`
- `failure_mode`
- `source_ids`
- `confidence`

Examples:

- "right-side overload to cutback"
- "low-block counter through left winger"
- "set-piece near-post screen"
- "press trap on fullback"
- "central creator receives between lines"

#### `match_lineup_context.jsonl`

One row per completed match per team.

Required fields:

- `historical_match_id`
- `team_id`
- `opponent_team_id`
- `date`
- `competition`
- `actual_result`
- `xg_for`
- `xg_against`
- `formation`
- `starter_player_ids`
- `sub_player_ids`
- `key_node_status`
- `source_ids`

`key_node_status` should encode whether the team's core play-pattern players started, were absent, or were minutes-managed.

#### `opponent_style_context.jsonl`

One row per historical opponent.

Required fields:

- `team_id`
- `opponent_team_id`
- `match_id`
- `opponent_style_tags`
- `opponent_strength_band`
- `opponent_roster_strength`: `full|rotated|weakened|unknown`
- `style_similarity_to_next_opponent`
- `source_ids`
- `confidence`

This row enables the model to discount misleading wins against irrelevant styles.

#### `roster_continuity.jsonl`

Derived row, computed by deterministic code.

Required fields:

- `match_id`
- `team_id`
- `historical_match_id`
- `starter_overlap`
- `key_node_overlap`
- `role_fit_delta`
- `formation_similarity`
- `play_pattern_preservation`
- `continuity_score`
- `notes`

This is the core bridge from data quality to probability adjustment.

### 3. Entity Normalization

The system must maintain stable IDs:

- `team_id`: canonical national team id.
- `player_id`: stable slug or external id.
- `coach_id`: optional but preferred.
- `match_id`: existing slate/historical id.
- `source_id`: points into a source ledger.

Names are not sufficient because accents, abbreviations, shirt names, and transliterations vary.

Acceptance requirement: no player row may be referenced by `lineup_snapshot`, `play_pattern`, or `availability_snapshot` unless the `player_id` exists in `player_profile`.

### 4. Source And Freshness Requirements

Each row must include:

- `source_ids`
- `retrieved_at`
- `freshness`
- `confidence`
- `row_status`: `confirmed|probable|inferred|stale|unknown`

Freshness defaults:

- confirmed lineup: same day or official match feed.
- probable lineup: within 24 hours.
- injuries/suspensions: within 24 hours for upcoming match.
- coach/schema profile: within 90 days unless coach changed.
- player natural position: season-stable, but source should be listed.
- play pattern: within current coach tenure.

Rows that are stale can remain in the dataset, but source coverage must mark them as stale.

### 5. Integration With Recursive LM Scouting

Recursive scout packets should include a `team_context` section:

```json
{
  "team_context": {
    "home": {
      "coach_profile": {},
      "team_schema": {},
      "probable_lineup": {},
      "availability": [],
      "play_patterns": [],
      "roster_continuity": []
    },
    "away": {}
  }
}
```

Scout prompts should be updated:

- `roster_ledger`: reason primarily from `lineup_snapshot`, `availability_snapshot`, and `roster_continuity`.
- `creation_network`: reason primarily from `play_pattern` and `player_profile`.
- `opponent_context`: reason primarily from `match_lineup_context` and `opponent_style_context`.
- `style_matchup`: reason from `team_schema`, `play_pattern`, and current deployed roles.

This changes the scout job from "discover context" to "adjudicate and synthesize structured context."

### 6. Deterministic Derived Features

Before LMs run, deterministic code should compute:

- `starter_overlap`
- `key_node_overlap`
- `natural_position_fit`
- `deployed_role_fit`
- `formation_similarity`
- `play_pattern_preservation`
- `creator_availability_score`
- `defensive_spine_availability_score`
- `set_piece_threat_preservation`
- `transition_threat_preservation`
- `low_block_breaking_capacity`
- `press_resistance_capacity`

These features should be visible to scouts and posterior fusion. LMs may explain or challenge them, but deterministic code should compute the first pass.

### 7. Probability-Relevant Signals

The dataset should feed bounded adjustments through explicit signal families:

- `attack_xg_delta`
  - creator missing;
  - striker minutes-managed;
  - play pattern broken;
  - role mismatch in attacking zones.

- `defense_xg_delta`
  - center-back pair disrupted;
  - fullback makeshift;
  - defensive midfielder absent;
  - keeper downgrade.

- `draw_mass_delta`
  - both teams' attacking patterns degraded;
  - opener conservatism plus low-block matchup;
  - key creative nodes missing.

- `total_goals_delta`
  - transition-heavy matchup;
  - set-piece mismatch;
  - weakened defensive spine;
  - low-block stalemate.

- `score_shape_delta`
  - blowout tail;
  - narrow favorite win;
  - upset tail;
  - BTTS.

Each signal must cite the row ids that support it.

### 8. Coverage Gates

For each upcoming match, the source coverage report must include team-context coverage:

- both teams have `player_profile` rows for likely starters;
- both teams have a coach profile;
- both teams have at least one current schema row;
- both teams have current availability rows for key nodes;
- both teams have a probable or confirmed lineup;
- both teams have at least two play patterns;
- recent form includes lineup context or is marked weak;
- historical opponent-style relevance is known or marked unknown.

If a team lacks probable lineup, availability for key nodes, or play patterns, recursive scouting should label the match as data-poor and avoid confident qualitative adjustments.

### 9. Storage Format

Start JSONL-first for transparency:

```text
data/team_context/
  team_identity.jsonl
  coach_profile.jsonl
  player_profile.jsonl
  availability_snapshot.jsonl
  lineup_snapshot.jsonl
  team_schema.jsonl
  play_pattern.jsonl
  match_lineup_context.jsonl
  opponent_style_context.jsonl

artifacts/feature_store/
  roster_continuity.jsonl
  team_context_coverage.jsonl
```

Do not move to SQLite/DuckDB until JSONL schemas and validation are stable.

### 10. Validation

Add schema validation tests:

- all required fields exist;
- all referenced ids resolve;
- every row has at least one source id unless `row_status=unknown`;
- freshness is computed;
- no upcoming-match availability row is stale without warning;
- every likely starter has a `player_profile`;
- every key play pattern has at least one core player;
- every core player has an availability status.

Add semantic tests:

- `role_fit` must be one of the allowed enum values.
- `status` must be one of the allowed availability values.
- `continuity_score` must be in `[0,1]`.
- `key_node_overlap <= starter_overlap` is not always true, so do not enforce it.
- `play_pattern_preservation` must be in `[0,1]`.

## Non-Goals

- Perfect tactical truth.
- Fully automated lineup certainty.
- Player ratings independent of market.
- A universal football ontology.
- Reconstructing every friendly in full detail if it is not decision-relevant.

## Constraints

- No fabricated players, positions, roles, or tactical patterns.
- Every non-derived row must cite sources.
- Derived rows must cite upstream row ids.
- Stale rows must be labelled, not silently removed.
- LMs may propose corrections but deterministic validation owns the dataset.
- Probability fusion consumes only validated/derived features, not raw tactical prose.

## Risks And Mitigations

- Risk: role labels become subjective.
  - Mitigation: use controlled vocabularies and allow `unknown`.

- Risk: predicted lineups are wrong.
  - Mitigation: label probable vs confirmed, include confidence, rerun close to kickoff.

- Risk: tactical patterns are inferred from weak previews.
  - Mitigation: source tiers, confidence, and small caps for tier-4 preview-only signals.

- Risk: dataset becomes too expensive to maintain.
  - Mitigation: only require high detail for upcoming slate teams and decision-sensitive historical matches.

- Risk: recursive LMs overfit structured but wrong data.
  - Mitigation: source coverage report and red-team review must challenge stale or weak row foundations.

## Open Questions

- Which source providers should be authoritative for player positions and lineups?
- Should `player_id` be manually curated slug, FIFA id, transfermarkt-like id, or source-specific crosswalk?
- How many historical matches per team are required by default? Proposed: last 5, plus any match used as a form argument.
- Do we store club-role information, national-team-role information, or both?
- Should play patterns be hand-curated initially or produced by recursive scouts then validated?

## Acceptance Criteria

- `data/team_context/*.jsonl` exists with schemas for all row types listed above.
- A validator rejects unresolved player/team/source references.
- Source coverage report includes team-context coverage.
- `source_collect` includes `team_context` in each match packet.
- `roster_ledger`, `creation_network`, `opponent_context`, and `style_matchup` prompts use structured team-context rows.
- `artifacts/feature_store/roster_continuity.jsonl` is generated deterministically.
- Recursive scouts cannot make confident adjustment claims when key team-context coverage is missing.
- Final report includes a data-quality section listing missing or stale team-context rows.

## Validation Plan

Commands after implementation:

```bash
uv run pytest tests/test_team_context_schema.py
uv run pytest tests/test_team_context_coverage.py
uv run pytest tests/test_source_collect.py
uv run python -m wcbolao validate-team-context
uv run python -m wcbolao build-features
uv run python -m wcbolao recursive-run --match 2026-06-16-ARG-ALG --max-depth 1
```

Expected artifacts:

```text
artifacts/feature_store/team_context_coverage.jsonl
artifacts/feature_store/roster_continuity.jsonl
artifacts/runs/<run_id>/matches/<match_id>/input-packet.json
artifacts/runs/<run_id>/matches/<match_id>/recursive/claim-graph.json
```

## Packetization Hints

1. Define schemas and enums.
   - `src/wcbolao/team_context/contracts.py`
   - row models for each JSONL file.

2. Add validation CLI.
   - `wcbolao validate-team-context`
   - unresolved id checks.

3. Add minimal curated dataset for current slate.
   - start with Argentina/Algeria, France/Senegal, Iraq/Norway, Austria/Jordan.
   - add Iran/New Zealand only as settled/context if needed.

4. Add derived feature computation.
   - roster continuity;
   - role fit;
   - play pattern preservation.

5. Extend `source_collect`.
   - include `team_context` in input packets.
   - include coverage report.

6. Update scout prompts.
   - move from prose evidence discovery to structured context adjudication.

7. Wire posterior fusion.
   - consume accepted team-context-derived adjustments only.

8. Update final report.
   - data-quality coverage;
   - key missing rows;
   - conditional recommendation warning when coverage is weak.
