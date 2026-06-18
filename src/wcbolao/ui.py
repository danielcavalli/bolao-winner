"""Terminal feedback for long-running pipelines (Rich).

The library stays quiet by default (a ``NullReporter``); the CLI installs a real
``Reporter`` via :func:`set_reporter`, so tests and programmatic callers see no
output while ``make prediction`` / ``recursive-run`` show live progress.

Usage::

    from wcbolao import ui
    r = ui.reporter()
    r.rule("prediction · 2026-06-16-ARG-ALG")
    with r.step("acquire odds") as done:
        ...                       # done("6 books") on success, done("cached", "skip") to skip
    with r.fanout(12, "scouting") as advance:
        ...                       # advance() per completed unit
    r.summary("done", ["pick: 2-0", "cost: $0.22"])
"""
from __future__ import annotations

import contextlib
import threading
import time
from typing import Optional


class NullReporter:
    """No-op reporter: the default, so the library is silent unless a CLI opts in."""

    def rule(self, *_a, **_k) -> None: ...
    def line(self, *_a, **_k) -> None: ...
    def note(self, *_a, **_k) -> None: ...
    def summary(self, *_a, **_k) -> None: ...

    @contextlib.contextmanager
    def step(self, _label: str):
        yield lambda *a, **k: None

    @contextlib.contextmanager
    def fanout(self, _total: int, _label: str = ""):
        yield lambda *a, **k: None

    @contextlib.contextmanager
    def agents(self, names, title: str = ""):
        yield lambda *a, **k: None


class Reporter:
    """Rich-backed progress reporter."""

    def __init__(self, console=None):
        from rich.console import Console
        self.console = console or Console()

    # -- one-off lines ----------------------------------------------------- #
    def rule(self, title: str) -> None:
        self.console.rule(f"[bold cyan]{title}[/bold cyan]")

    def note(self, msg: str) -> None:
        self.console.print(f"  [dim]{msg}[/dim]")

    _ICON = {"ok": "[green]✓[/green]", "skip": "[yellow]○[/yellow]",
             "fail": "[red]✗[/red]", "info": "[cyan]•[/cyan]"}

    def line(self, status: str, label: str, detail: str = "") -> None:
        icon = self._ICON.get(status, "[cyan]•[/cyan]")
        tail = f"  [dim]{detail}[/dim]" if detail else ""
        self.console.print(f"  {icon} {label}{tail}")

    # -- timed step (no live region -> safe to nest a fanout bar inside) ---- #
    @contextlib.contextmanager
    def step(self, label: str):
        self.console.print(f"  [cyan]→[/cyan] {label}…")
        t0 = time.monotonic()
        state = {"detail": "", "status": "ok"}

        def done(detail: str = "", status: str = "ok") -> None:
            state["detail"] = detail
            state["status"] = status

        try:
            yield done
        except Exception as exc:  # surface the failure, then re-raise
            self.line("fail", label, f"{type(exc).__name__}: {str(exc)[:60]}")
            raise
        el = f"{time.monotonic() - t0:.1f}s"
        detail = f"{state['detail']} ({el})".strip() if state["status"] != "skip" else state["detail"]
        self.line(state["status"], label, detail)

    # -- live progress bar for a parallel fan-out -------------------------- #
    @contextlib.contextmanager
    def fanout(self, total: int, label: str = "scouting"):
        from rich.progress import (Progress, SpinnerColumn, BarColumn,
                                    TextColumn, MofNCompleteColumn, TimeElapsedColumn)
        with Progress(
            SpinnerColumn(),
            TextColumn(f"     [cyan]{label}[/cyan]"),
            BarColumn(bar_width=28),
            MofNCompleteColumn(),
            TimeElapsedColumn(),
            console=self.console,
            transient=True,
        ) as prog:
            task = prog.add_task(label, total=max(total, 1))
            yield lambda n=1: prog.advance(task, n)

    # -- live multi-row status for N concurrent long-running agents ---------- #
    @contextlib.contextmanager
    def agents(self, names, title: str = ""):
        """Live status for several concurrent web agents.

        Each name gets its own row with a live spinner + elapsed timer; call the
        yielded ``done(name, detail, status)`` as each agent finishes to freeze its
        row with a ✓/✗ and a one-line detail. Thread-safe: worker threads can call
        ``done`` directly. Designed for the acquisition fan-out where 2-3 OpenCode
        web agents run for minutes and the user otherwise sees one silent line.
        """
        from rich.progress import (Progress, SpinnerColumn, TextColumn,
                                    TimeElapsedColumn)
        if title:
            self.console.print(f"  [cyan]→[/cyan] {title}")
        prog = Progress(
            SpinnerColumn(finished_text=" "),
            TextColumn("{task.description}"),
            TimeElapsedColumn(),
            console=self.console,
            transient=False,
        )
        lock = threading.Lock()
        with prog:
            tasks = {n: prog.add_task(f"[cyan]{n}[/cyan] [dim]running…[/dim]", total=1)
                     for n in names}

            def done(name: str, detail: str = "", status: str = "ok") -> None:
                tid = tasks.get(name)
                if tid is None:
                    return
                icon = self._ICON.get(status, self._ICON["ok"])
                desc = f"{icon} {name}" + (f"  [dim]{detail}[/dim]" if detail else "")
                with lock:
                    prog.update(tid, completed=1, description=desc)
                    prog.stop_task(tid)

            yield done

    def summary(self, title: str, lines: list[str], style: str = "green") -> None:
        from rich.panel import Panel
        self.console.print(Panel("\n".join(lines), title=f"[bold]{title}[/bold]",
                                 border_style=style, expand=False))


# --------------------------------------------------------------------------- #
# module-level active reporter (CLI opts in; library default is silent)
# --------------------------------------------------------------------------- #
_active: object = NullReporter()


def set_reporter(rep: Optional[object]) -> None:
    global _active
    _active = rep if rep is not None else NullReporter()


def reporter():
    return _active
