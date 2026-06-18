"""Smoke test for the RFC section-8 decision report.

Runs generate_report with tiny sample counts (fast) and asserts that it writes
a non-empty report.md and an ablation.csv with >= 3 rows.
"""
from __future__ import annotations

import csv

import pytest

from wcbolao.reports import decision_report as dr


def test_generate_report_smoke(tmp_path):
    outdir = tmp_path / "artifacts"
    paths = dr.generate_report(
        slate_path="data/slates/2026-06-16.yaml",
        runs_dir=None,
        outdir=str(outdir),
        fuse_n=8,
        n_sims=120,
        layer_n=8,
        seed=0,
    )

    # report.md exists and is non-empty
    report = outdir / "report.md"
    assert report.exists()
    text = report.read_text()
    assert len(text.strip()) > 0
    assert "Decision Report" in text
    assert "leader" in text.lower()

    # ablation.csv has a header + >= 3 data rows
    ablation = outdir / "ablation.csv"
    assert ablation.exists()
    with ablation.open(newline="") as fh:
        rows = list(csv.reader(fh))
    assert len(rows) >= 1 + 3  # header + at least 3 layers
    header = rows[0]
    assert "layer" in header and "p_keep_lead" in header

    # sensitivity.csv also written and non-trivial
    sens = outdir / "sensitivity.csv"
    assert sens.exists()
    with sens.open(newline="") as fh:
        srows = list(csv.reader(fh))
    assert len(srows) >= 2

    # returned paths are the ones we just checked
    assert paths["report"].endswith("report.md")


def test_scout_deltas_none_without_runs_dir():
    assert dr._scout_deltas_for("2026-06-16-ARG-ALG", None) is None
