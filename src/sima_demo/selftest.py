"""What `selftest` measures once `up` has the demo running: the demo's own checks over a window of
time, and the library's check that every part stayed up through it.

A demo's check is `fn(ctx, window) -> list[Result]`; `Window` has the window's length, its start
on the host and on each role's board, and a way to wait for its end. `PartCheck` is the library's
check of one part: it looks at the part just before the window opens and again at its end.
`Report` is `.demo/selftest.json`.
"""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import datetime
from math import inf
from pathlib import Path

from sima_demo.context import Context
from sima_demo.errors import Failed
from sima_demo.lifecycle import Placed, crash_loop_reason, liveness
from sima_demo.parts import LogLines, rendered_ready
from sima_demo.readiness import log_state
from sima_demo.remote import BoardUnreachable, CommandFailed
from sima_demo.state import StateError, save_own
from sima_demo.steps import StepFailed

__all__ = [
    "CHECK_GRACE_S",
    "DEFAULT_DURATION_S",
    "Check",
    "PartCheck",
    "Report",
    "Result",
    "Window",
    "board_clock",
    "one_line",
    "open_window",
    "run_checks",
    "selftest_check",
    "table",
]

DEFAULT_DURATION_S = 60
# How long, in real seconds, selftest waits after the window's end for a check that has not
# returned; then it is a failed result and left behind (its thread ends with the program).
CHECK_GRACE_S = 5
BOARD_CLOCK = "date +%s.%N"
SHOWN_RETURN = 100  # how much of what a check returned instead of results its error shows
# What looking at a part can fail with, besides its board not answering: the error's text says it.
LOOK_ERRORS = (Failed, StepFailed, StateError, CommandFailed)


@dataclass(frozen=True)
class Result:
    """One measurement of a selftest: what was measured (`name`), what it came to (`value`),
    what it must be (`limit`), whether it is (`ok`) and anything more (`detail`)."""

    name: str
    value: str
    limit: str
    ok: bool
    detail: str = ""

    def __post_init__(self) -> None:
        for field in ("name", "value", "limit", "detail"):
            if not isinstance(getattr(self, field), str):
                raise ValueError(f"a Result's {field} is text, not {getattr(self, field)!r}")
        if not isinstance(self.ok, bool):
            raise ValueError(f"a Result's ok is True or False, not {self.ok!r}")


class Window:
    """The time a selftest measures over: `duration_s` long, from `host_start` (the host's clock,
    epoch seconds) and `board_start` (each role's board clock then, None when it could not be
    read). `wait_end` sleeps until the window's end and returns at once after it; `clock` and
    `sleep` are the host's (`Host.clock`, `Host.sleep`), and `begun` is `clock`'s time at
    `host_start` (default: now)."""

    def __init__(
        self,
        duration_s: float,
        host_start: float,
        board_start: Mapping[str, float | None],
        *,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
        begun: float | None = None,
    ):
        self.duration_s = duration_s
        self.host_start = host_start
        self.board_start = dict(board_start)
        self._clock = clock
        self._sleep = sleep
        self._end = (clock() if begun is None else begun) + duration_s

    def wait_end(self) -> None:
        while (left := self._end - self._clock()) > 0:
            self._sleep(left)


Check = Callable[[Context, Window], list[Result]]


def selftest_check(grace_s: float = CHECK_GRACE_S) -> Callable[[Check], Check]:
    """Decorator for a demo's check that may run `grace_s` real seconds past the window's end
    (default 5) before it counts as not returned: one that starts something slow (a probe that
    waits for its first messages) before it measures."""
    if isinstance(grace_s, bool) or not isinstance(grace_s, int | float) or not 0 <= grace_s < inf:
        raise ValueError(f"grace_s is a number of seconds, 0 or more, not {grace_s!r}")

    def register(check: Check) -> Check:
        check.grace_s = grace_s  # type: ignore[attr-defined]
        return check

    return register


def _grace(check: Check) -> float:
    """How long past the window's end `check` may run: its own, else `CHECK_GRACE_S`."""
    return getattr(check, "grace_s", CHECK_GRACE_S)


def board_clock(ctx: Context) -> float | None:
    """The clock of `ctx`'s board in epoch seconds, None when it cannot be read."""
    try:
        result = ctx.remote.run(BOARD_CLOCK, check=False)
    except (BoardUnreachable, CommandFailed):
        return None
    try:
        return float(result.stdout.strip()) if result.returncode == 0 else None
    except ValueError:  # a `date` without %N
        return None


def open_window(ctx: Context, duration_s: float) -> Window:
    """The window from now on: the host's time and every role's board clock."""
    host = ctx.host
    host_start, begun = time.time(), host.clock()  # the same instant on both clocks
    board_start = {role: board_clock(ctx.for_role(role)) for role in ctx.boards}
    return Window(
        duration_s, host_start, board_start, clock=host.clock, sleep=host.sleep, begun=begun
    )


def run_checks(checks: Sequence[Check], ctx: Context, window: Window) -> list[Result]:
    """Every check at once over `window`, each in a thread of its own; returns at the window's
    end once they returned, their results in the order the checks are declared. A check that
    raises, or returns something else than a list of Result, is one failed Result named after
    the function; so is one that has not returned its grace (`selftest_check`, else
    `CHECK_GRACE_S`; real time) after the end, which is left running. The threads are daemons:
    Ctrl-C and the program's end do not wait for them."""
    done: list[list[Result] | None] = [None] * len(checks)

    def run(index: int, check: Check) -> None:
        done[index] = _run_check(check, ctx, window)

    threads = [
        threading.Thread(target=run, args=(index, check), name=_name(check), daemon=True)
        for index, check in enumerate(checks)
    ]
    for thread in threads:
        thread.start()
    window.wait_end()
    ended = time.monotonic()
    for check, thread in zip(checks, threads, strict=True):
        thread.join(max(0.0, ended + _grace(check) - time.monotonic()))
    results = []
    for check, returned in zip(checks, done, strict=True):
        if returned is None:
            late = f"did not return within {_grace(check):g} s of the window's end"
            returned = [Result(_name(check), "error", "", False, late)]
        results += returned
    return results


def _name(check: Check) -> str:
    return getattr(check, "__name__", repr(check))


def one_line(error: BaseException, *, kind: bool = True) -> str:
    """`error` in one line: the first line of its message, after its kind with `kind` (for a
    demo's error, whose message alone may not say what failed); its kind alone when it has no
    message."""
    lines = str(error).strip().splitlines()
    if not lines:
        return type(error).__name__
    return f"{type(error).__name__}: {lines[0]}" if kind else lines[0]


def _run_check(check: Check, ctx: Context, window: Window) -> list[Result]:
    name = _name(check)
    try:
        results = check(ctx, window)
    except KeyboardInterrupt:
        raise
    except BaseException as error:  # SystemExit too: a check's sys.exit() is its failure
        return [Result(name, "error", "", False, one_line(error))]
    if not (isinstance(results, list) and all(isinstance(r, Result) for r in results)):
        shown = repr(results)[:SHOWN_RETURN]
        return [Result(name, "error", "", False, f"returned {shown}, not a list of Result")]
    return results


@dataclass(frozen=True)
class _Look:
    """What one look at a part found: whether it runs, its restarts so far (its `LogLines`
    nodes', or Docker's count of its container), what must stay the same (Liveness' `same`), a
    crash loop and the nodes that are not ready."""

    alive: bool
    restarts: int = 0
    same: str | tuple[int, ...] | None = None
    crash: str | None = None
    waiting: tuple[str, ...] = ()


class PartCheck:
    """The library's check of one part: it stayed up through the window, restarting no more
    than its `max_restarts`, and its `LogLines` nodes are all ready at the end. A part that
    watches `LogLines` counts its nodes' restarts and fails on a crash loop; a container must be
    the same running one; any other part must have the same processes. `silent` is set when its
    board did not answer."""

    def __init__(self, placed: Placed):
        self.placed = placed
        self.silent = False
        self._start = self._look()

    def result(self) -> Result:
        """The check at the window's end."""
        part = self.placed.part
        name, limit = f"{part.name} stayed up", f"<= {part.max_restarts}"
        end = self._look()
        for look in (self._start, end):
            if isinstance(look, str):
                return Result(name, "unknown", limit, False, look)
        restarts = max(0, end.restarts - self._start.restarts)
        value = f"{restarts} restart{'' if restarts == 1 else 's'}"
        problems = []
        if not end.alive:
            problems.append("its container is not running" if self.placed.is_container else "down")
        elif self._start.same is not None and end.same != self._start.same:
            if self.placed.is_container:
                problems.append("its container was replaced")
            else:
                value = "restarted"
                problems.append("its processes changed")
        elif end.waiting:
            problems.append(f"not ready at the end: {', '.join(end.waiting)}")
        if end.crash is not None:
            problems.append(end.crash)
        ok = not problems and restarts <= part.max_restarts
        return Result(name, value, limit, ok, "; ".join(problems))

    def _look(self) -> _Look | str:
        """A look at the part, or why there is none."""
        try:
            return self._read()
        except BoardUnreachable:
            self.silent = True
            return f"the board does not answer at {self.placed.where}"
        except LOOK_ERRORS as error:
            return str(error)

    def _read(self) -> _Look:
        part = self.placed.part
        live = liveness(self.placed)
        restarts, crash, waiting = live.restarts, None, []
        for index, spec in enumerate(rendered_ready(self.placed.ctx, part)):
            if not isinstance(spec, LogLines):
                continue
            lines, processes, now = live.reads[index]  # now: the part's machine's clock (R13)
            state = log_state(lines, spec, processes, now)
            restarts += state.restarts
            if state.crash_loop and crash is None:
                crash = crash_loop_reason(state, spec)
            waiting += [node.name for node in state.nodes if not node.ready]
        return _Look(live.alive, restarts, live.same, crash, tuple(dict.fromkeys(waiting)))


def table(results: Sequence[Result]) -> list[str]:
    """The results as selftest prints them: `ok` or `FAIL`, the name, value, limit and detail,
    in columns."""
    rows = [
        ("ok" if result.ok else "FAIL", result.name, result.value, result.limit, result.detail)
        for result in results
    ]
    widths = [max(len(row[column]) for row in rows) for column in range(5)]
    widths[0] = len("FAIL")
    return ["  ".join(cell.ljust(widths[i]) for i, cell in enumerate(row)).rstrip() for row in rows]


class Report:
    """`.demo/selftest.json` of one selftest: when it started, the window's length, the setup,
    the verdict (`pass`), every result and, when selftest failed before its results (up failed,
    Ctrl-C), why (`error`, one line). Written atomically: a reader never sees half of it."""

    def __init__(self, path: Path, duration_s: float, *, started: float):
        self.path = path
        self.duration_s = float(duration_s)
        self.started = started  # epoch seconds
        self.setup: str | None = None  # the setup's name, once it is known

    def results(self, window: Window, results: Sequence[Result]) -> None:
        self.started = window.host_start
        self._write(all(result.ok for result in results), results, None)

    def failed(self, error: str) -> None:
        """Selftest failed before it had results, as `error` says: no result, no pass."""
        self._write(False, (), error)

    def _write(self, passed: bool, results: Sequence[Result], error: str | None) -> None:
        data = {
            "started": datetime.fromtimestamp(self.started).astimezone().isoformat("T", "seconds"),
            "duration_s": self.duration_s,
            "setup": self.setup,
            "pass": passed,
            "results": [asdict(result) for result in results],
            "error": error,
        }
        save_own(self.path, json.dumps(data, indent=2) + "\n")
