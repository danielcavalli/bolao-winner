"""Smoke tests for wcbolao.ui — the terminal reporter. No TTY needed.

The library default is a silent NullReporter; the CLI installs a real Reporter.
These tests exercise the live multi-agent status primitive used by the acquisition
fan-out (odds/ratings/evidence + per-team team-context) without a real terminal.
"""
import io

from rich.console import Console

from wcbolao import ui


def test_null_reporter_is_silent_and_total_noop():
    r = ui.NullReporter()
    with r.agents(["x", "y"], title="t") as done:
        done("x", "detail")
        done("y", "boom", "fail")          # accepts (name, detail, status)
    with r.step("s") as d:
        d("ok")
    with r.fanout(3, "f") as adv:
        adv()
    r.rule("t"); r.line("ok", "l"); r.note("n"); r.summary("s", ["a"])


def test_reporter_agents_renders_each_named_agent():
    buf = io.StringIO()
    rep = ui.Reporter(console=Console(file=buf, width=100, force_terminal=True))
    with rep.agents(["odds", "ratings", "evidence"], title="acquire") as done:
        done("odds", "3 books")
        done("ratings", "2 sources")
        done("evidence", "boom", "fail")
    out = buf.getvalue()
    assert "acquire" in out                 # the title line
    for name in ("odds", "ratings", "evidence"):
        assert name in out                  # one row per agent


def test_set_reporter_roundtrip_restores_null_default():
    rep = ui.Reporter(console=Console(file=io.StringIO()))
    ui.set_reporter(rep)
    assert ui.reporter() is rep
    ui.set_reporter(None)                    # None -> back to the silent default
    assert isinstance(ui.reporter(), ui.NullReporter)
