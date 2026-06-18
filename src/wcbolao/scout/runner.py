"""OpenCode headless runner (RFC Requirement 1 / Packetization hint 2).

Wraps `opencode run ... --format json`, whose stdout is an NDJSON event stream:
  {"type":"step_start", ...}
  {"type":"text",  "part":{"type":"text","text":"<chunk>", ...}}   (>=1)
  {"type":"step_finish","part":{"reason":"stop","tokens":{...},"cost":<float>}}

The runner is deterministic, persists every attempt's artifacts, classifies
retryable vs fatal failures, and never lets a malformed response pass silently.
"""
from __future__ import annotations
import json
import re
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional


class RunnerError(Exception):
    pass

class RetryableError(RunnerError):
    pass

class FatalError(RunnerError):
    """Auth/model/billing problems — retrying won't help; fail loudly."""


# stderr substrings that mean "do not retry"
_FATAL_MARKERS = ("unknown model", "no such model", "model not found", "unauthorized",
                  "forbidden", "invalid api key", "insufficient", "quota", "billing",
                  "not authenticated", "permission denied")


@dataclass
class RunnerResult:
    ok: bool
    text: str
    events: list[dict]
    cost: float
    tokens: dict
    finish_reason: Optional[str]
    attempts: int
    returncode: int
    stderr: str
    command: list[str]
    raw_stdout: str


def parse_event_stream(stdout: str) -> tuple[str, list[dict], float, dict, Optional[str]]:
    """Parse opencode NDJSON stdout -> (concatenated_text, events, cost, tokens, reason)."""
    events: list[dict] = []
    for line in stdout.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            events.append(json.loads(line))
        except json.JSONDecodeError:
            continue  # tolerate stray non-JSON log lines
    text_parts: list[str] = []
    cost = 0.0
    tokens: dict = {}
    reason: Optional[str] = None
    for ev in events:
        etype = ev.get("type")
        part = ev.get("part", {}) or {}
        if etype == "text" and part.get("type") == "text":
            text_parts.append(part.get("text", ""))
        elif etype == "step_finish":
            reason = part.get("reason", reason)
            if part.get("tokens"):
                tokens = part["tokens"]
            cost += float(part.get("cost", 0.0) or 0.0)
    return "".join(text_parts), events, cost, tokens, reason


def extract_json(text: str) -> Optional[Any]:
    """Best-effort extraction of a JSON value from model text (handles fences/prose)."""
    s = (text or "").strip()
    if "```" in s:
        m = re.search(r"```(?:json)?\s*(.*?)```", s, re.S)
        if m:
            s = m.group(1).strip()
    try:
        return json.loads(s)
    except Exception:
        pass
    i, j = s.find("{"), s.rfind("}")
    if i != -1 and j != -1 and j > i:
        try:
            return json.loads(s[i:j + 1])
        except Exception:
            return None
    return None


@dataclass
class OpenCodeRunner:
    model: str
    variant: str = "high"
    timeout: int = 600
    pure: bool = True
    skip_permissions: bool = True
    max_retries: int = 2          # total attempts = max_retries + 1
    backoff_s: float = 2.0

    def build_command(self, prompt: Optional[str] = None,
                      attach_files: Optional[list[str]] = None) -> list[str]:
        """Build the opencode argv WITHOUT the prompt (RFC §13).

        The prompt is delivered to opencode via stdin (subprocess input=),
        so it must NOT appear as a positional argv element — large evidence
        packets and recursive claim graphs would otherwise exceed argv limits.
        The ``prompt`` parameter is accepted for backward-compatible call
        sites but is intentionally ignored when constructing argv.
        """
        cmd = ["opencode", "run", "--model", self.model, "--format", "json"]
        if self.variant:
            cmd += ["--variant", self.variant]
        if self.pure:
            cmd.append("--pure")
        if self.skip_permissions:
            cmd.append("--dangerously-skip-permissions")
        for f in (attach_files or []):
            cmd += ["--file", str(f)]
        return cmd

    @staticmethod
    def _is_fatal(stderr: str) -> bool:
        low = (stderr or "").lower()
        return any(m in low for m in _FATAL_MARKERS)

    def _persist(self, artifact_dir, attempt, cmd, stdout, stderr, parsed, prompt=""):
        if not artifact_dir:
            return
        d = Path(artifact_dir)
        d.mkdir(parents=True, exist_ok=True)
        (d / "prompt.txt").write_text(prompt or "")
        (d / f"runner-attempt-{attempt}.json").write_text(json.dumps({
            "command": cmd, "parsed": parsed,
        }, indent=2))
        (d / f"runner-stdout-{attempt}.log").write_text(stdout or "")
        if stderr:
            (d / f"runner-stderr-{attempt}.log").write_text(stderr)

    def run(self, prompt: str, artifact_dir: Optional[str] = None,
            attach_files: Optional[list[str]] = None) -> RunnerResult:
        cmd = self.build_command(prompt, attach_files)
        last_err = ""
        for attempt in range(1, self.max_retries + 2):
            try:
                proc = subprocess.run(cmd, input=prompt, capture_output=True,
                                      text=True, timeout=self.timeout)
            except subprocess.TimeoutExpired:
                last_err = f"timeout after {self.timeout}s"
                self._persist(artifact_dir, attempt, cmd, "", last_err, None, prompt)
                time.sleep(self.backoff_s)
                continue
            text, events, cost, tokens, reason = parse_event_stream(proc.stdout)
            self._persist(artifact_dir, attempt, cmd, proc.stdout, proc.stderr,
                          {"text": text, "cost": cost, "tokens": tokens, "reason": reason,
                           "returncode": proc.returncode}, prompt)
            if proc.returncode != 0:
                last_err = (proc.stderr or "")[:500] or f"exit {proc.returncode}"
                if self._is_fatal(proc.stderr):
                    raise FatalError(f"{self.model}: {last_err}")
                time.sleep(self.backoff_s)
                continue
            if not text.strip():
                last_err = "empty model output"
                time.sleep(self.backoff_s)
                continue
            return RunnerResult(True, text, events, cost, tokens, reason, attempt,
                                proc.returncode, proc.stderr, cmd, proc.stdout)
        raise RetryableError(f"{self.model}: exhausted {self.max_retries + 1} attempts: {last_err}")


def probe_model(model: str, variant: str = "high", timeout: int = 120) -> dict:
    """RFC Acceptance: probe the provider/model before use, or fail with a clear error."""
    runner = OpenCodeRunner(model=model, variant=variant, timeout=timeout, max_retries=1)
    res = runner.run('Reply with ONLY this JSON on one line and nothing else: {"probe":"ok"}')
    obj = extract_json(res.text)
    healthy = isinstance(obj, dict) and obj.get("probe") == "ok"
    return {
        "model": model, "variant": variant, "healthy": healthy,
        "finish_reason": res.finish_reason, "cost_usd": round(res.cost, 6),
        "tokens": res.tokens, "raw_text": res.text.strip()[:200],
    }
