# Make the src-layout package importable under pytest without an install step.
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

# A handful of INTEGRATION tests read the local pool data under data/, which is
# gitignored (it holds personal/competitive info — see README "Data"). When that
# directory is absent (a fresh public clone), skip collecting those files so the
# rest of the suite stays green. They run normally once you have local data; see
# examples/ for the schema and `make refresh`/`make prediction` to populate it.
if not os.path.isdir(os.path.join(os.path.dirname(__file__), "data")):
    collect_ignore = [
        "tests/test_calibration.py",
        "tests/test_decision_report.py",
        "tests/test_feature_store.py",
        "tests/test_slate.py",
        "tests/test_source_collect.py",
        "tests/test_team_context_integration.py",
    ]
