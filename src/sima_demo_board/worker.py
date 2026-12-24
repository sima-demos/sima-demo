"""Workers: processes the app starts beside its page server and keeps running (a GenAI model
server, say, which pyneat cannot hold in one process with the app's own models). The app watches
each with a `Supervisor`; the worker speaks the protocol below.

The supervisor starts the worker with `DEMO_STATUS_FD` in its environment, a file descriptor the
worker writes JSON lines to (`status_pipe()` and `emit`):

    {"event": "waiting", "message": "loading m (1 of 2 models)"}   while it starts, any number
    {"event": "ready"}                                             it serves
    {"event": "error", "message": "..."}                           why it is about to exit

Lines of any other kind are ignored. The worker's stdout and stderr are the app's (its log). Its
stdin is a pipe the supervisor holds: a worker stops when it ends, as on SIGTERM, SIGINT or
SIGHUP (`stop_event()`), so it never outlives the app.

A worker's states: `starting` (its first start), `ready`, `restarting` (it exited, or was started
again and is not ready yet), `failed` (it reported an error, or could not be started, and waits
to be started again), `stopped`. One that keeps failing is started again after each of
`delays_s` in turn, the last repeating; one that stayed ready `stable_after_s` starts the delays
over.
"""

import json
import os
import signal
import subprocess
import threading
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from typing import Literal, TextIO

STATUS_FD = "DEMO_STATUS_FD"
RESTART_DELAYS_S = (2, 5, 10, 30)
STABLE_AFTER_S = 60
STOP_TIMEOUT_S = 15  # SIGTERM, then SIGKILL after this

WorkerState = Literal["starting", "ready", "restarting", "failed", "stopped"]


# --- the worker's side ----------------------------------------------------------------------------


def status_pipe() -> TextIO:
    """The status pipe the supervisor gave this worker, line-buffered."""
    return os.fdopen(int(os.environ[STATUS_FD]), "w", buffering=1)


def emit(status: TextIO, event: str, **fields) -> None:
    """Writes the status line `{"event": event, **fields}`."""
    status.write(json.dumps({"event": event, **fields}) + "\n")
    status.flush()


def stop_event() -> threading.Event:
    """An event set on SIGTERM, SIGINT or SIGHUP, or once stdin ends (the app closed the pipe or
    is gone). Call it from the worker's main thread: it installs the signal handlers."""
    stop = threading.Event()
    for signum in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(signum, lambda *_: stop.set())

    def watch_stdin():
        # File descriptor 0, not sys.stdin: a thread blocked in sys.stdin's buffered read holds
        # its lock, and the interpreter aborts at exit when it cannot take it. A stdin that
        # cannot be read (closed) stops the worker as one that ended does.
        try:
            while os.read(0, 65536):
                pass
        except OSError:
            pass
        stop.set()

    threading.Thread(target=watch_stdin, name="stdin", daemon=True).start()
    return stop


# --- the app's side -------------------------------------------------------------------------------


@dataclass(frozen=True)
class WorkerSnapshot:
    """How a worker is doing."""

    state: WorkerState
    detail: str | None = None  # why it is not ready: its error, or how it exited
    waiting: str | None = None  # its last `waiting` line while it starts
    restarts: int = 0

    def view(self) -> dict:
        """The snapshot as JSON-able data, for the app's health and events; `./demo.py status`
        reads it there (`sima_demo.workers.worker_status`)."""
        return asdict(self)


class Supervisor:
    """Keeps the worker `argv` (run with the environment `env`, `DEMO_STATUS_FD` added) running
    once started; `on_change(snapshot)` is called at each change, from the supervisor's thread
    (the last, `stopped`, from the thread that stops it: `stop_all` stops each in a thread of its
    own, so the `on_change` of different supervisors may then run at once). `name` names it in
    its details (`model worker exited with code 1`).

    An app that stops tells every supervisor at once (`stop_all`): `./demo.py down` signals the
    app and its workers together, and a supervisor not told yet would take its worker's exit for
    a crash and start it again."""

    def __init__(
        self,
        name: str,
        argv: Sequence[str],
        env: Mapping[str, str],
        on_change: Callable[[WorkerSnapshot], None],
        *,
        delays_s: Sequence[float] = RESTART_DELAYS_S,
        stable_after_s: float = STABLE_AFTER_S,
        stop_timeout_s: float = STOP_TIMEOUT_S,
    ):
        self.name = name
        self.argv = list(argv)
        self.env = dict(env)
        self.on_change = on_change
        self.delays_s = tuple(delays_s)
        self.stable_after_s = stable_after_s
        self.stop_timeout_s = stop_timeout_s
        self._snapshot = WorkerSnapshot("starting")
        self._lock = threading.Lock()
        self._stopping = threading.Event()
        self._process: subprocess.Popen | None = None
        self._thread: threading.Thread | None = None

    def snapshot(self) -> WorkerSnapshot:
        with self._lock:
            return self._snapshot

    def process_exit_code(self) -> int | None:
        """The last process's exit code (negative: the signal that ended it); None while it runs,
        before one started, and after one could not be started."""
        with self._lock:
            process = self._process
        return process.poll() if process else None

    def start(self) -> "Supervisor":
        if self._thread is not None:
            raise RuntimeError(f"the {self.name} is already started")
        self._thread = threading.Thread(target=self._run, name=self.name, daemon=True)
        self._thread.start()
        return self

    def request_stop(self) -> None:
        """Says that the app stops, without waiting: from now on the worker is not started
        again, and its exit is no crash. `stop` then ends it."""
        self._stopping.set()

    def stop(self) -> None:
        """Stops the worker for good (`request_stop`) and waits for it: closes its stdin and
        sends SIGTERM, SIGKILL after `stop_timeout_s`. The snapshot is then `stopped`, without
        a detail."""
        self.request_stop()
        with self._lock:
            process = self._process
        if process and process.poll() is None:
            try:
                process.stdin.close()
            except OSError:
                pass
            process.terminate()
            try:
                process.wait(self.stop_timeout_s)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        if self._thread:
            self._thread.join()
        self._set(state="stopped", detail=None, waiting=None)

    def _set(self, **changes) -> None:
        with self._lock:
            new = replace(self._snapshot, **changes)
            changed = new != self._snapshot
            self._snapshot = new
        if changed:
            self.on_change(new)

    def _run(self) -> None:
        failures = 0  # exits since the worker last stayed ready long enough
        while not self._stopping.is_set():
            started = self._run_once()
            if started is None:  # stopping
                return
            error, ready_at, code = started
            if self._stopping.is_set():
                return
            if ready_at is not None and time.monotonic() - ready_at >= self.stable_after_s:
                failures = 0
            delay = self.delays_s[min(failures, len(self.delays_s) - 1)]
            failures += 1
            restarts = self.snapshot().restarts + 1
            if error is not None:
                self._set(state="failed", detail=error, waiting=None, restarts=restarts)
            else:
                self._set(
                    state="restarting",
                    detail=f"{self.name} exited with code {code}",
                    waiting=None,
                    restarts=restarts,
                )
            if self._stopping.wait(delay):
                return
            if self.snapshot().state == "failed":
                self._set(state="restarting")

    def _run_once(self) -> tuple[str | None, float | None, int | None] | None:
        """Runs the worker once to its end: its error (None when it reported none), when it got
        ready (None when it did not) and its exit code (None when it could not start). None
        when the supervisor stops before it starts."""
        read_fd, write_fd = os.pipe()
        with self._lock:
            if self._stopping.is_set():
                os.close(read_fd)
                os.close(write_fd)
                return None
            try:
                self._process = subprocess.Popen(
                    self.argv,
                    env=self.env | {STATUS_FD: str(write_fd)},
                    pass_fds=(write_fd,),
                    stdin=subprocess.PIPE,
                )
            except OSError as error:
                self._process = None  # not the one before: its exit code is not this run's
                os.close(read_fd)
                os.close(write_fd)
                return f"the {self.name} could not start: {error}", None, None
            process = self._process
        os.close(write_fd)  # the worker holds the only writer: EOF means it is gone
        error, ready_at = self._follow(read_fd)
        return error, ready_at, process.wait()

    def _follow(self, read_fd: int) -> tuple[str | None, float | None]:
        """Reads the worker's status lines until it closes them: its error and when it got
        ready, each None when it did not."""
        error = ready_at = None
        with os.fdopen(read_fd) as lines:
            for line in lines:
                try:
                    event = json.loads(line)
                except ValueError:
                    continue
                if not isinstance(event, dict):
                    continue
                kind = event.get("event")
                if kind == "waiting":
                    self._set(waiting=" ".join(str(event.get("message", "")).split()) or None)
                elif kind == "ready":
                    ready_at = time.monotonic()
                    self._set(state="ready", detail=None, waiting=None)
                elif kind == "error":
                    error = str(event.get("message") or "unknown error")
        return error, ready_at


def stop_all(supervisors: Iterable[Supervisor]) -> None:
    """Stops every supervisor's worker: tells them all first (`request_stop`), so that none
    takes its worker's exit for a crash while another is still stopping, then stops them in
    parallel and returns once all are `stopped`. An app calls it as soon as it is told to stop,
    before the rest of its teardown (or, when its main thread is busy, once that ends: its signal
    handler calls each supervisor's `request_stop` then). Each `on_change` of `stopped` comes from
    a thread of its own (`stop <name>`), so those of different supervisors may run at once. When a
    stop raises (an `on_change` that fails, say), the others still finish, and the first error is
    raised once all have."""
    supervisors = list(supervisors)
    for supervisor in supervisors:
        supervisor.request_stop()
    errors: list[BaseException] = []

    def stop(supervisor: Supervisor) -> None:
        try:
            supervisor.stop()
        except BaseException as error:  # raised below, once every stop has ended
            errors.append(error)

    threads = [
        threading.Thread(target=stop, args=(supervisor,), name=f"stop {supervisor.name}")
        for supervisor in supervisors
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    if errors:
        raise errors[0]
