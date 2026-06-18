"""RFC Acceptance: deterministic test of the OpenCode runner contract."""
import types
from pathlib import Path

from wcbolao.scout import runner as runner_mod
from wcbolao.scout.runner import parse_event_stream, extract_json, OpenCodeRunner

FIXTURE = Path(__file__).parent / "fixtures" / "oc_event_stream.ndjson"


def test_parse_event_stream_extracts_text_cost_reason():
    text, events, cost, tokens, reason = parse_event_stream(FIXTURE.read_text())
    assert text == '{"ok": true, "answer": 42}'
    assert reason == "stop"
    assert cost > 0
    assert tokens.get("output") == 41
    assert any(e["type"] == "step_start" for e in events)
    assert any(e["type"] == "step_finish" for e in events)


def test_extract_json_roundtrips_model_text():
    text, *_ = parse_event_stream(FIXTURE.read_text())
    assert extract_json(text) == {"ok": True, "answer": 42}


def test_extract_json_handles_fenced_and_prose():
    assert extract_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert extract_json('here is the result: {"a": 2} done') == {"a": 2}
    assert extract_json("not json at all") is None


def test_build_command_shape():
    cmd = OpenCodeRunner(model="opencode-go/kimi-k2.7-code", variant="high").build_command(
        "hello", attach_files=["/tmp/x.json"])
    assert cmd[:2] == ["opencode", "run"]
    assert "--model" in cmd and "opencode-go/kimi-k2.7-code" in cmd
    assert "--format" in cmd and "json" in cmd
    assert "--variant" in cmd and "high" in cmd
    assert "--dangerously-skip-permissions" in cmd
    assert cmd[cmd.index("--file") + 1] == "/tmp/x.json"


def test_build_command_omits_prompt_from_argv():
    """RFC §13: the prompt must NOT be a positional argv element (argv limits)."""
    prompt = "PROMPT-SENTINEL-DO-NOT-PLACE-IN-ARGV"
    cmd = OpenCodeRunner(model="m", variant="high").build_command(
        prompt, attach_files=["/tmp/packet.json"])
    assert prompt not in cmd
    # works with no prompt at all (helper usable for tests)
    cmd2 = OpenCodeRunner(model="m").build_command()
    assert cmd2[:2] == ["opencode", "run"]


def _make_fake_run(captured):
    def fake_run(cmd, **kwargs):
        captured["cmd"] = cmd
        captured["kwargs"] = kwargs
        return types.SimpleNamespace(
            returncode=0, stdout=FIXTURE.read_text(), stderr="")
    return fake_run


def test_run_passes_prompt_via_stdin_not_argv(monkeypatch):
    """RFC §13: prompt is delivered to subprocess input=, never as argv."""
    captured: dict = {}
    monkeypatch.setattr(runner_mod.subprocess, "run", _make_fake_run(captured))
    prompt = "this-prompt-goes-to-stdin-only"
    r = OpenCodeRunner(model="m", variant="high", max_retries=0)
    res = r.run(prompt, attach_files=["/tmp/packet.json"])
    assert res.ok
    # prompt is NOT in argv
    assert prompt not in captured["cmd"]
    # prompt IS passed to subprocess input
    assert captured["kwargs"].get("input") == prompt
    assert captured["kwargs"].get("text") is True
    # attached files remain in argv as --file
    assert captured["cmd"][captured["cmd"].index("--file") + 1] == "/tmp/packet.json"


def test_run_persists_prompt_txt(monkeypatch, tmp_path):
    """RFC §13: persisted artifacts include prompt.txt written from the prompt arg."""
    captured: dict = {}
    monkeypatch.setattr(runner_mod.subprocess, "run", _make_fake_run(captured))
    prompt = "persist-me-please"
    art = tmp_path / "artifacts"
    r = OpenCodeRunner(model="m", max_retries=0)
    r.run(prompt, artifact_dir=str(art))
    written = (art / "prompt.txt").read_text()
    assert written == prompt


def test_fatal_classification():
    assert OpenCodeRunner._is_fatal("Error: unknown model foo/bar")
    assert OpenCodeRunner._is_fatal("401 Unauthorized")
    assert not OpenCodeRunner._is_fatal("transient network blip, please retry")
