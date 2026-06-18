# Football Data Sources — Team Context Dataset (free-only)

Maps every `RFC_TEAM_CONTEXT_DATASET.md` row type/field to **real, citable, FREE** sources.
No paid APIs — everything below is free to access (official, open-data, or read-a-page-and-cite
via the project's web agents). Honours the project rule: **no fabricated data** — every row cites
a source, and fields with no clean feed are marked *editorial-cited* or *inferred / low-confidence*,
never presented as fact.

Verified 2026-06-17 via live web checks. URLs are primary where possible; unverified items flagged.

> **Why no paid APIs:** Sportmonks / API-Football only repackage what FIFA, ESPN's hidden API,
> StatsBomb open data, Transfermarkt, Wikidata and the editorial/EFI sources already publish for
> free. The pipeline consumes data by **web-agent page reads + citation** (like a human reading the
> page, low volume), not a bulk redistributor — so the free web is the right surface.

---

## ⚠️ Critical 2026 change — FBref/Understat are no longer an xG source

On **~Jan 20–23, 2026**, Sports Reference **removed all Opta-sourced advanced stats from FBref**
(xG, xGA, progressive passes, shot-creating actions, pressures) after **Stats Perform (Opta)
terminated the data agreement** — days after Opta became FIFA's **exclusive worldwide WC2026
data distributor**. FBref now serves only basic counting stats + player bio.

- https://www.sports-reference.com/blog/2026/01/fbref-stathead-data-update/
- https://awfulannouncing.com/soccer/sports-reference-pulls-advanced-data-agreement-violation-dispute.html

**Implication:** the old "FBref/Understat = free national-team xG" plan is dead. Use **StatsBomb
open data** (historical NT tournaments) + **ESPN hidden API** (`expectedGoals`, live WC2026). See
the `xg` row below.

---

## Free source catalog

### Tier 1 — Free, official / open, low-risk (cite freely)

| Source | What it gives | WC2026 / NT | Caveat |
|---|---|---|---|
| **FIFA official** ([match centre](https://www.fifa.com/en/tournaments/mens/worldcup/canadamexicousa2026/scores-fixtures), [squad PDF](https://fdp.fifa.org/assetspublic/ce281/pdf/SquadLists-English.pdf), [regs PDF](https://digitalhub.fifa.com/m/636f5c9c6f29771f/original/FWC2026_regulations_EN.pdf)) | **authoritative** squads, shirt #, **FIFA codes, confederation**, fixtures, results, confirmed XI + formation; suspensions deterministic from card rules (Art. 10); start list ≥90 min pre-KO (Art. 32.2) | WC2026 primary truth | JS-rendered pages; no real-time API |
| **FIFA Training Centre / TSG "Enhanced Football Intelligence"** ([2026 hub](https://www.fifatrainingcentre.com/en/fifa-world-cup-2026/tournament-page--fifa-world-cup-2026.php), [TSG release](https://inside.fifa.com/talent-development/technical-study-group/media-releases/technical-study-group-fifa-world-cup-2026)) | **best FREE official tactical layer** — line breaks, pressure on carrier, forced turnovers, time-to-recovery, receptions behind lines, phases of play in/out of possession; all 104 matches (Wenger/Zuberbühler TSG) | WC2026 | PDF/graphics → must be parsed; 2026 exact metric list "continuous from 2022, not line-item-confirmed" |
| **ESPN hidden API** (`site.api.espn.com/apis/site/v2/sports/soccer/fifa.world/scoreboard`, `.../summary?event=ID`, `.../teams/{id}/injuries`) | live-verified: fixtures, results, scorers, **rosters w/ starter flag + position**, **player `expectedGoals` (free live xG!)**, odds (DK/Bet365), injuries | WC2026 — **live-verified** (real June-2026 JSON) | undocumented (can break); **no formation string**; ESPN site terms discourage automated crawl → keep volume low |
| **StatsBomb Open Data** ([github](https://github.com/statsbomb/open-data), [competitions.json](https://raw.githubusercontent.com/statsbomb/open-data/master/data/competitions.json)) | event data + **per-shot xG** + lineups + **360 freeze-frames** (player positions at event moments) | **Historical NT only:** men's WC 2022(+360)/2018, Euro 2024/2020(+360), Copa 2024, AFCON 2023(+360), Women's WC 2023. **No WC2026.** | attribution required; use as **priors** + compute team xG-for/against from shots |
| **Wikipedia / Wikidata** ([WC2026 squads](https://en.wikipedia.org/wiki/2026_FIFA_World_Cup_squads), [SPARQL](https://query.wikidata.org/)) | squad lists, match reports (lineups + formation diagrams), team identity/confederation; **crosswalk hub** federating Transfermarkt (P2446), FBref (P5750), Sofascore (P12302), Opta (P8736) per QID | WC2026 squads complete | CC0 / CC BY-SA. **Footedness (P8006) ~0.45% coverage — do not use for foot** |
| **Transfermarkt** ([WC2026 hub](https://www.transfermarkt.us/world-cup/teilnehmer/pokalwettbewerb/FIWC)) | player **identity + stable numeric ID**, main+secondary **position**, explicit **`foot`**, DOB/age, club, market value, **suspensions** (incl. yellow-accumulation) | WC2026 squads + NT suspension pages | no API; robots.txt blocks ClaudeBot/GPTBot → read via agent + cite, or use `dcaribou/transfermarkt-datasets` (CC) mirror |
| **EA Sports FC / SoFIFA** ([EA ratings](https://www.ea.com/en/games/ea-sports-fc/ratings), [sofifa.com](https://sofifa.com/)) | **preferred foot** (near-universal), position, age, club, stable EA/SoFIFA ID | most WC2026 players | skill numbers are **game values, not measurements**; ~7 unlicensed teams → fake names (exclude) |
| **eloratings.net** + FIFA world ranking | team strength bands | all NTs | for `opponent_strength_band` |
| **Football-Data.co.uk** ([data](https://www.football-data.co.uk/data.php)) | free CSV — results + **1X2 odds across ~20 books** + closing odds; separate WC2026 XLSX | standalone WC2026 XLSX exists | no lineups/xG; WC XLSX schema unverified |

### Editorial — free, cite as tactical evidence (not feeds)

Cleared for NT tactics: **Opta Analyst** ([theanalyst.com](https://theanalyst.com/competition/fifa-world-cup), free articles; the data is paid but the writeups aren't) · **Between the Posts** (per-match WC2026) · **Spielverlagerung** · **The Athletic** (paywalled) · cross-check: Total Football Analysis, The Coaches' Voice, Tifo.

### Tier 2 — Free web, **richest data but ToS forbids bulk scraping**

> These have the best free predicted-XI / heatmap / xG data. ToS forbids *automated bulk
> scraping/redistribution*. The project reads a page on demand and cites it (low volume, like a
> human) — acceptable for that use; do **not** build a bulk scraper or redistribute their feeds.
> Where Tier-1 already covers a field, prefer Tier-1.

| Source | Unique free value |
|---|---|
| **FotMob** ([wc2026](https://www.fotmob.com/leagues/77/overview/world-cup)) | predicted XI, formation, **per-player heatmaps**, Opta **xG**, **`usualPosition`** (natural-position label) + deployed-via-heatmap in one payload, injuries/suspensions ("team news"), player traits |
| **SofaScore** ([wc2026](https://www.sofascore.com/football/tournament/world/world-championship/16)) | per-player **averageX/averageY** (deployed positions) + heatmaps, formation, Opta xG, expected lineups + **missing players**, attack momentum |
| **WhoScored** ([site](https://www.whoscored.com/)) | team **"Characteristics" auto style/strength/weakness tags**, **formation-usage summary** (coach-tendency proxy), predicted XI, avg positions (Incapsula JS challenge) |
| **Lineups.com / Rotowire (WC free) / FlashScore / LiveScore** | projected/confirmed XIs, injury tags |

---

## Row-type → free-source mapping

Sourcing class: **A** = free official/open feed · **B** = derivable from free feeds + identity · **C** = free editorial, cited · **D** = LLM-inferred, must flag low-confidence.

| Row / field | Class | Free source |
|---|---|---|
| `team_identity` (name, fifa_code, confederation) | **A** | FIFA official + Wikidata; team_id = your slug, crosswalk via QID |
| `coach_profile` name, tenure_start | **A** | Transfermarkt, Wikipedia |
| `coach_profile` preferred_formations | **B** | aggregate per-match formation strings yourself (ESPN/Wikipedia/FotMob/SofaScore); WhoScored formation-usage as a free aggregate |
| `coach_profile` pressing/build_up/block preference | **C/D** | Opta Analyst, **FIFA EFI** PDFs, Between the Posts; or LLM-infer — flag confidence |
| `coach_profile` rotation_tendency | **D** | inference (qualification status + squad depth + precedent) |
| `player_profile` identity, club, age | **A** | Transfermarkt, FIFA squads, Wikidata |
| `player_profile` natural/secondary positions | **A** | Transfermarkt main+secondary; FotMob `usualPosition` |
| `player_profile` footedness | **A** | Transfermarkt `foot` **or** EA/SoFIFA preferred foot (cross-check). NOT Wikidata/FIFA/ESPN |
| `player_profile` role_tags | **C/D** | editorial / LLM, flag confidence |
| `availability_snapshot` status (injured/suspended/omitted) | **A** | Transfermarkt suspensions (free) + federation channels + FotMob/SofaScore team news; suspensions also deterministic from FIFA card rules; `omitted` = diff vs FIFA squad list |
| `availability_snapshot` expected_minutes_band / minutes_managed | **D** | inference; bookmaker "to start" odds as the only quantified proxy |
| `lineup_snapshot` confirmed + formation | **A** | FIFA start list (90 min pre-KO) + ESPN rosters (no formation string) + Wikipedia match report + FotMob/SofaScore formation |
| `lineup_snapshot` probable XI | **C** (+Tier-2) | ESPN/Goal editorial predicted XIs; FotMob/SofaScore/WhoScored predicted XI (Tier-2 read) |
| `lineup_snapshot` deployed_position, side_zone | **B** | SofaScore averageX/Y, FotMob heatmaps |
| **`lineup_snapshot` role_fit (role distortion)** | **B** | **overlay deployed avg-position vs natural-position label — FotMob gives both. Catches CB→LB, winger→wing-back, striker→10** |
| `lineup_snapshot` deployed_role, is_key_node | **C/D** | derived/editorial/LLM |
| `team_schema` formation_family | **B** | aggregate formations |
| `team_schema` in/out shape, pressing_height, tempo | **A/B/C** | **FIFA EFI free PDFs** (best free structured-ish); possession/momentum from SofaScore/FotMob; editorial |
| `team_schema` chance_creation / defensive_risk modes | **C/D** | editorial / LLM |
| `team_schema` set_piece_profile | **C** | The Athletic / editorial (StatsBomb set-piece model is enterprise; free only for historical) |
| **`play_pattern`** (overloads, cutbacks, counter routes, set-piece screens) | **D** (or C) | **no structured product at any price** — LLM-infer from editorial (Opta Analyst, Between the Posts, FIFA EFI) + historical 360/events, **flag low-confidence + cite the passage** |
| `match_lineup_context` result, formation, starters/subs | **A** | ESPN / FIFA / Wikipedia / FotMob |
| **`match_lineup_context` xg_for / xg_against** | **A** | **historical NT** → StatsBomb open data (per-shot xG → team xG); **live WC2026** → ESPN `expectedGoals` (free) or FotMob/SofaScore Opta xG (Tier-2 read). ❗ never record Wikipedia `xg=0.0` as if real |
| `match_lineup_context` key_node_status | **B** | derived |
| `opponent_style_context` style_tags | **C/B** | WhoScored Characteristics tags, editorial, derived style metrics |
| `opponent_style_context` strength_band | **A/B** | FIFA ranking, eloratings.net, market odds |
| `opponent_style_context` roster_strength, similarity | **B** | lineup-vs-full-squad diff; computed |
| `roster_continuity` (all) | **derived** | deterministic code over the rows above — no external source |

---

## Recommended free stack

**Core (official/open, cite freely):** FIFA official (squads, codes, results, confirmed XI,
suspension rules) · ESPN hidden API (live fixtures/results/rosters/**xG**/injuries) · StatsBomb
open data (historical NT xG + 360 priors) · Transfermarkt (player id, position, **foot**,
suspensions) · Wikidata (squads + crosswalk QID) · EA/SoFIFA (foot) · eloratings.net (strength) ·
FIFA EFI + Opta Analyst + Between the Posts (tactical, cited).

**Supplement when a field needs it (Tier-2, page-read + cite, low volume):** FotMob (predicted XI,
heatmaps, `usualPosition`, xG, team news) · SofaScore (averageX/Y deployed positions, missing
players) · WhoScored (style tags, formation usage).

## Honest limits (these are data-existence, not paywall)

- **Cleanly free-feedable:** identity, fixtures, results, confirmed lineups+formation,
  injuries/suspensions, footedness, positions, odds, historical xG, live xG (ESPN).
- **Derivable free (B):** preferred formations, **deployed-vs-natural role / role distortion**,
  roster strength, continuity, formation family.
- **Editorial-cited only (C) / LLM-inferred-low-confidence (D):** coach pressing/build-up style,
  chance-creation modes, **play patterns**, fine-grained role tags. No structured feed exists at
  *any* price — these must carry a cited passage or a low-confidence flag. They are inferences,
  not measured facts.
- **No free WC2026 feed exists for:** PPDA / build-up / directness style metrics and continuous
  tracking — compute proxies yourself from events, or use StatsBomb's free historical NT
  tournaments as priors.
