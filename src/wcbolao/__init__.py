"""wcbolao — reconstructable market-maker score-prediction system for a
World Cup 2026 bolao (see RFC.md).

Subpackages:
  data     - hand-curated odds/teams (matches.py) + pool predictions
  market   - de-vig, Dixon-Coles / bivariate-Poisson goal models, env calibration
  contest  - opponent model (learned from real picks), field sim, optimizers
  scout    - reconstructable OpenCode agent pipeline (runner, contracts, stages)
  reports  - human-facing slate report / analyses
  scoring  - the bolao points() rule, single source of truth
"""
__version__ = "0.2.0"
