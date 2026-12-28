"""A part's life as `up`, `down`, `status` and `logs` see it: whether it runs, starting it, waiting
until it is ready, stopping it, its state and its log.

`Placed` is one part of one up (the mark `up` gave it) where a verb finds it: in its role's
context on that role's board, or on this host in the demo's first role's context. `Watch` looks
at its readiness (its `ready` checks, or its `started` ones); `wait_ready` looks until they are
met, it or another part ends, or it runs out of time.
"""

from __future__ import annotations

import os
import shlex
import stat
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from sima_demo.boards import describe, url_host
from sima_demo.context import Context, demo_code
from sima_demo.errors import Failed, NotUp, Unreachable, os_reason
from sima_demo.host_parts import (
    ContainerState,
    container_logs,
    container_name,
    container_state,
    docker_available,
    start_container,
    stop_container,
)
from sima_demo.parts import (
    HOST,
    LOCALHOST,
    Container,
    Http,
    LogLines,
    PageHealth,
    Part,
    Ready,
    ReadyCheck,
    Shell,
    part_log,
    part_pids,
    part_timeout,
    part_variables,
    rendered_ready,
    rendered_started,
    start_command,
    stop_part,
)
from sima_demo.readiness import (
    FollowedLog,
    LogRead,
    LogState,
    ReadyHold,
    log_state,
    read_log_and_processes,
)
from sima_demo.remote import BoardUnreachable
from sima_demo.state import APP_PART, Failing, PageCertificateMismatch, Starting
from sima_demo.steps import StepFailed

__all__ = [
    "DOWN_UNREACHABLE",
    "Liveness",
    "Look",
    "Placed",
    "Watch",
    "called",
    "crash_loop_reason",
    "liveness",
    "not_stopped",
    "runs_for",
    "tail",
    "wait_ready",
]

PROGRESS_EVERY_S = 15  # how often up says what it still waits for
LOG_TAIL = 20  # lines of a part's log shown when it ends while starting
POLL_S = 1  # how often up looks whether a part is ready
DOWN_UNREACHABLE = "DOWN (the board does not answer)"


def called(name: str) -> str:
    """How messages name the part `name`: the app of `Demo(name, app)` is the app."""
    return "the app" if name == APP_PART else f"the part {name}"


def not_stopped(placed: Placed, pids: list[int]) -> str:
    """What to say of a part whose processes `pids` are left after its stop."""
    return (
        f"could not make sure {called(placed.name)} stopped (processes "
        f"{' '.join(map(str, pids))} on {placed.where}): run ./demo.py down again"
    )


def runs_for(state: ContainerState | None, instance: str) -> bool:
    """Whether the container `state` is the running one of the up that marked it `instance`."""
    return state is not None and state.running and state.instance == instance


@dataclass(frozen=True)
class Placed:
    """The part `part` that `up` marked with `instance`, in `ctx`: its role's context, or the
    demo's first role's for a part on this host."""

    part: Part
    ctx: Context
    instance: str

    @property
    def name(self) -> str:
        return self.part.name

    @property
    def is_container(self) -> bool:
        return isinstance(self.part.run, Container)

    @property
    def on_host(self) -> bool:
        return self.part.where == HOST

    @property
    def shell(self) -> Shell:
        return self.ctx.host_shell if self.on_host else self.ctx.remote

    @property
    def where(self) -> str:
        """Where it runs, as messages say it: this host, or its board's host."""
        return "this host" if self.on_host else self.ctx.board.host

    @property
    def stop_wait_s(self) -> float:
        """How long its stop waits in all before KILL (a container's `docker stop -t`)."""
        return sum(wait for _, wait in self.part.stop.signals)

    def running(self) -> bool:
        """Whether it runs: processes with its mark, or its container of this up, running.
        Raises BoardUnreachable when its board does not answer."""
        if self.is_container:
            return runs_for(container_state(self.ctx, self.name), self.instance)
        return bool(part_pids(self.shell, self.instance, self.name))

    def start(self, env: dict[str, str], fingerprint: str, *, started: str) -> None:
        """Start it with `env` (the demo's, its own and the library's). A container of its name
        that is left (crashed, or of an earlier up of this demo) is removed first; one that runs
        for another up (another checkout of the demo) is named as it is replaced."""
        if self.is_container:
            state = container_state(self.ctx, self.name)
            ours = state is not None and state.demo == self.ctx.demo.name
            if ours and state.running and state.instance != self.instance:
                name = container_name(self.ctx.demo.name, self.name)
                self.ctx.host.say(f"replacing the container {name} started from another checkout")
            stop_container(self.ctx, self.name, self.stop_wait_s)
            variables = part_variables(self.ctx, self.part, self.instance, env)
            start_container(self.ctx, self.part, self.instance, fingerprint, variables)
        else:
            command = start_command(self.ctx, self.part, self.instance, env, started=started)
            self.shell.run(command)

    def stop(self) -> list[int]:
        """Stop it as its `stop` says; returns its processes that are left (none when it
        stopped). Says when it escalates to the next signal."""
        if self.is_container:
            stop_container(self.ctx, self.name, self.stop_wait_s)
            return []
        host = self.ctx.host

        def escalating(signal: str, waited: float) -> None:
            then = "killing it" if signal == "KILL" else f"sending {signal}"
            host.say(f"{called(self.name)} did not stop in {waited:g} s: {then}")

        return stop_part(
            self.shell,
            self.part,
            self.instance,
            clock=host.clock,
            sleep=host.sleep,
            escalating=escalating,
        )

    def log(self, lines: int) -> str:
        """Its last `lines` log lines: its container's output, its log file on this host (a host
        part, or a board part whose board sees the checkout) or on its board. A container's
        with Docker not usable raises DockerUnavailable (exit 6), as `up` and `down` do."""
        if self.is_container:
            docker_available(self.ctx)
            try:
                return container_logs(self.ctx, self.name, lines)
            except StepFailed as error:
                raise Failed(str(error)) from error
        path = part_log(self.ctx, self.part)
        if self.on_host or self.ctx.mode == "nfs":
            return tail(Path(path), lines, self.name)
        try:
            result = self.ctx.remote.run(f"tail -n {lines} -- {shlex.quote(path)}", check=False)
        except BoardUnreachable:
            raise Unreachable(
                f"the board does not answer at {self.ctx.board.host}: {called(self.name)}'s log "
                f"is there, in {path}"
            ) from None
        if result.returncode != 0:
            raise Failed(f"no {self.name} log yet on {self.ctx.board.ssh_target} ({path})")
        return result.stdout

    def http_url(self, check: Http) -> str:
        """Where `check` (as `rendered_ready` gives it) asks: its host, where `localhost` is the
        part's own machine, the board's address for a board part."""
        address = check.host
        if address == LOCALHOST and not self.on_host:
            address = self.ctx.board.address
        return f"http://{url_host(address)}:{check.port}{check.path}"


# --- readiness ------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Liveness:
    """Whether a part runs, at one look: for a part with `LogLines` among the checks looked at,
    its processes and its log (`reads`, one for each LogLines by its index in those checks: lines,
    processes and its machine's clock); else its container of this up (`restarts` is Docker's
    count) or its processes. `same` is what stays the same while it runs on: its container's id
    or its processes (None for a LogLines part, whose nodes may restart)."""

    alive: bool
    restarts: int = 0
    same: str | tuple[int, ...] | None = None
    reads: dict[int, LogRead] = field(default_factory=dict)


def liveness(
    placed: Placed,
    logs: Mapping[int, FollowedLog] | None = None,
    checks: tuple[Ready, ...] | None = None,
) -> Liveness:
    """One look at whether `placed` runs, through the `LogLines` among `checks` (None: its
    `ready`). A `LogLines` check's log is read on from where the look before ended when `logs`
    has it (by its index in `checks`), else whole. Raises BoardUnreachable when its board does
    not answer."""
    part = placed.part
    checks = part.ready if checks is None else checks

    def read(index: int) -> LogRead:
        if logs is not None:
            return logs[index].read(placed.shell, placed.instance, part.name)
        log = part_log(placed.ctx, part)
        return read_log_and_processes(placed.shell, log, placed.instance, part.name)

    reads = {
        index: read(index) for index, check in enumerate(checks) if isinstance(check, LogLines)
    }
    if reads:
        return Liveness(all(processes for _, processes, _ in reads.values()), reads=reads)
    if placed.is_container:
        state = container_state(placed.ctx, part.name)
        if state is None:
            return Liveness(False)
        return Liveness(runs_for(state, placed.instance), state.restarts, state.id)
    pids = tuple(part_pids(placed.shell, placed.instance, part.name))
    return Liveness(bool(pids), same=pids)


@dataclass
class Look:
    """What one look at a part found: whether it runs, what of it is not ready (`pending`), why
    it fails while it keeps trying (`failing`), what the app says it waits for (`waiting`),
    whether another app answers on the page's port (`other`), a crash loop's last log lines
    (`crashed`), its restarts and its `LogLines` nodes (name, OK, STARTING or DOWN, restarts)."""

    alive: bool
    pending: list[str] = field(default_factory=list)
    failing: str | None = None
    waiting: str | None = None
    other: bool = False
    crashed: tuple[str, ...] | None = None
    restarts: int = 0
    nodes: list[tuple[str, str, int]] = field(default_factory=list)

    @property
    def ready(self) -> bool:
        return self.alive and not (self.pending or self.failing or self.other)

    @property
    def state(self) -> str:
        """The part's state as `status` prints it."""
        if not self.alive:
            return "DOWN"
        if self.crashed is not None:
            text = f"FAILING ({self.failing})"
        elif self.other:
            text = "STARTING (another app answers on the page's port)"
        elif self.failing is not None:
            text = f"FAILING ({self.failing}; trying again)"
        elif self.waiting is not None:
            text = f"STARTING ({self.waiting})"
        else:
            text = "STARTING" if self.pending else "OK"
        return text + with_restarts(self.restarts)


def with_restarts(restarts: int) -> str:
    if restarts <= 0:
        return ""
    return f", {restarts} restart{'s' if restarts > 1 else ''}"


CHECKS = {"ready": rendered_ready, "started": rendered_started}  # the sets a Watch looks at
Checks = Literal["ready", "started"]  # their names


class Watch:
    """Looks at a part's `checks` (its `ready` ones, or its `started` ones), again and again
    while up waits: a `LogLines` check is met only once its nodes stayed ready for its hold time,
    which carries over from look to look, as does where its read of the part's log ended
    (`FollowedLog`: the first look reads the whole log, each later one only what it got since).
    The checks are rendered in the part's context (`rendered_ready`, `rendered_started`): a
    mistake in a function of the demo's raises StepFailed here."""

    def __init__(self, placed: Placed, checks: Checks = "ready"):
        self.placed = placed
        self.checks = CHECKS[checks](placed.ctx, placed.part)
        self._holds = {
            index: ReadyHold(check)
            for index, check in enumerate(self.checks)
            if isinstance(check, LogLines)
        }
        log = part_log(placed.ctx, placed.part)
        self._logs = {index: FollowedLog(log) for index in self._holds}

    def alive(self) -> bool:
        """Whether the part runs, at one look (`liveness`, its log read on). Raises
        BoardUnreachable when its board does not answer."""
        return liveness(self.placed, self._logs, self.checks).alive

    def look(self, *, hold: bool) -> Look:
        """One look at every one of the part's checks; `hold` asks LogLines' nodes to have stayed
        ready (up's wait), without it ready nodes are ready (status). Raises BoardUnreachable
        when its board does not answer."""
        placed, part = self.placed, self.placed.part
        live = liveness(placed, self._logs, self.checks)
        look = Look(live.alive, restarts=live.restarts)
        if not live.alive:
            return look
        for index, check in enumerate(self.checks):
            if isinstance(check, PageHealth):
                self._page(look)
            elif isinstance(check, Http):
                url = placed.http_url(check)
                status = placed.ctx.host.http_status(url)
                if status not in check.ok:
                    answer = "no answer" if status is None else f"answers {status}"
                    look.pending.append(f"{url} ({answer})")
            elif isinstance(check, LogLines):
                self._nodes(look, index, check, live.reads[index], hold=hold)
            elif isinstance(check, ReadyCheck):
                with demo_code(f"part {part.name}'s ready check"):
                    missing = check.fn(placed.ctx)
                if missing is not None:
                    look.pending.append(str(missing))
        return look

    def _page(self, look: Look) -> None:
        state = self.placed.ctx.page_health(self.placed.instance)
        if state == "other":
            look.other = True
        elif state != "ready":
            if isinstance(state, Starting):
                look.waiting = state.detail
                look.pending.append(f"the first results ({state.detail})")
            else:
                look.pending.append("the first results")
            if isinstance(state, Failing):
                look.failing = state.reason

    def _nodes(self, look: Look, index: int, check: LogLines, read, *, hold: bool) -> None:
        lines, processes, now = read
        state = log_state(lines, check, processes, now)  # the board's clock, as the log's
        look.restarts += state.restarts
        for node in state.nodes:
            text = "OK" if node.ready else "STARTING" if node.pids else "DOWN"
            look.nodes.append((node.name, text, node.restarts))
        if state.crash_loop:
            look.crashed = state.last_lines
            look.failing = crash_loop_reason(state, check)
            return
        waiting = [node.name for node in state.nodes if not node.ready]
        held = self._holds[index].update(state, now)
        if waiting:
            look.pending.append(f"the nodes {', '.join(waiting)}")
        elif hold and not held:
            look.pending.append(f"the nodes to stay ready for {check.hold_s:g} s")


def crash_loop_reason(state: LogState, check: LogLines) -> str:
    """What a crash loop that `log_state` found for `check` is, as messages say it."""
    return f"crash loop: {state.deaths_in_window} process deaths in {check.window_s:g} s"


def wait_ready(
    placed: Placed,
    *,
    checks: Checks = "ready",
    since: float | None = None,
    others: Sequence[Placed] = (),
) -> None:
    """Wait until every one of `placed`'s `checks` (its `ready` ones, or its `started` ones) is
    met, saying every 15 s what it still waits for. Its end, the end of one of `others` (parts
    started before it), a crash loop or another app on the page's port ends the wait at once,
    and so does its `timeout_s` (`part_timeout`) counted from `since` (the host's clock when it
    started; None: now): NotUp. A look its board does not answer tells nothing: the wait goes
    on, and a board still silent at the timeout is Unreachable; one of `others` whose board does
    not answer is taken to run on."""
    host, part = placed.ctx.host, placed.part
    single = len(placed.ctx.demo.parts) == 1  # a demo of one part: the part is the demo
    whose = "" if single else f"{part.name}: "
    watch = Watch(placed, checks)
    watching = [Watch(other) for other in others]
    timeout = part_timeout(placed.ctx, part)
    since = host.clock() if since is None else since
    shown = 0
    while True:
        for other in watching:
            try:
                if not other.alive():
                    _ended(other.placed)
            except BoardUnreachable:
                pass  # a look its board does not answer tells nothing of it
        silent = False
        try:
            look = watch.look(hold=True)
        except BoardUnreachable:
            silent = True
            look = Look(alive=True, pending=[f"the board {placed.where} to answer"])
        except PageCertificateMismatch as error:
            raise NotUp(f"{error}: stop what answers there, then ./demo.py up") from error
        if not look.alive:
            _ended(placed)
        if look.crashed is not None:
            host.warn(f"{called(part.name)} is in a {look.failing}; its last lines:")
            host.err.write("".join(f"{line}\n" for line in look.crashed[-LOG_TAIL:]))
            raise NotUp(f"up failed (./demo.py logs {part.name})")
        if look.other:
            raise NotUp(
                f"another app answers on {placed.ctx.page_url}, not the one up started: stop it, "
                "then ./demo.py up"
            )
        if look.ready:
            return
        waited = int(host.clock() - since)
        if waited >= timeout and silent:
            raise Unreachable(
                f"the board does not answer at {describe(placed.ctx.board)} while waiting for "
                f"{called(part.name)} ({timeout:g} s)"
            )
        if waited >= timeout:
            what = "the demo" if single else called(part.name)
            raise NotUp(
                f"{what} gave no result in {timeout:g} s (waiting for "
                f"{'; '.join(look.pending)}): ./demo.py logs {part.name}"
            )
        mark = waited // PROGRESS_EVERY_S * PROGRESS_EVERY_S
        if mark > shown:
            shown = mark
            says = f"; {called(part.name)} says: {look.failing}" if look.failing else ""
            host.say(f"  waiting for {whose}{'; '.join(look.pending)} ({mark} s){says}")
        host.sleep(POLL_S)


def _ended(placed: Placed) -> None:
    """`placed` ended while up waited for it: say so with its last log lines, raise NotUp."""
    host = placed.ctx.host
    host.warn(f"{called(placed.name)} ended while starting; its last lines:")
    try:
        host.err.write(placed.log(LOG_TAIL))
    except Failed as error:
        host.warn(f"  ({error})")
    raise NotUp(f"up failed (./demo.py logs {placed.name})")


# --- logs on this host ----------------------------------------------------------------------------


def tail(path: Path, lines: int, part: str) -> str:
    """The last `lines` lines of the log `path`, a plain file read without following a symlink
    at it or its folder and without waiting on a pipe: the app's folder may belong to the board
    user.

    The log is first opened as a path only (`O_PATH`), which follows no symlink, opens no pipe and
    reads nothing, and it is read only once that says it is a plain file, through that very file
    (`/proc/self/fd`). The read open does not use `O_NONBLOCK`: in nfs mode the board writes the
    log over NFS, and the host's NFS server may hold a delegation on it, a lease, which makes a
    non-blocking open fail with EAGAIN instead of waiting the moment it takes to recall it."""
    try:
        folder = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            handle = os.open(path.name, os.O_PATH | os.O_NOFOLLOW, dir_fd=folder)
        finally:
            os.close(folder)
    except FileNotFoundError:
        raise Failed(f"no {part} log yet") from None
    except OSError as error:
        raise Failed(
            f"cannot read the {part} log {path}: {os_reason(error)} (a symlink is not followed)"
        ) from None
    try:
        if not stat.S_ISREG(os.fstat(handle).st_mode):
            raise Failed(f"cannot read the {part} log {path}: it is no plain file")
        try:
            log = os.open(f"/proc/self/fd/{handle}", os.O_RDONLY | os.O_NOCTTY)
        except OSError as error:
            raise Failed(f"cannot read the {part} log {path}: {os_reason(error)}") from None
    finally:
        os.close(handle)
    with open(log, errors="replace") as file:
        return "".join(deque(file, maxlen=lines))
