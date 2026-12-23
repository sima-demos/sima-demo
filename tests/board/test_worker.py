"""The supervisor and the worker's side of the protocol (`sima_demo_board.worker`), with workers
that are short Python scripts run as real processes."""

import io
import json
import os
import signal
import subprocess
import sys
import time

import pytest

from sima_demo_board.worker import Supervisor, WorkerSnapshot, emit

# A worker that plays the parts the tests need, one per start: the modes are a comma-separated
# list in FAKE_MODES, the n-th start taking the n-th (the last repeats).
FAKE_WORKER = r"""
import json, os, signal, sys, time
count_file = os.environ["FAKE_COUNT"]
n = int(open(count_file).read()) if os.path.exists(count_file) else 0
open(count_file, "w").write(str(n + 1))
modes = os.environ["FAKE_MODES"].split(",")
mode = modes[min(n, len(modes) - 1)]
status = os.fdopen(int(os.environ["DEMO_STATUS_FD"]), "w", buffering=1)
def say(**e): status.write(json.dumps(e) + "\n")
status.write("not a status line\n")
say(event="waiting", message="loading m (1 of 1 models)")
if mode == "error":
    say(event="error", message="m: out of memory"); sys.exit(1)
if mode == "slow":
    time.sleep(30)
say(event="ready")
if mode == "exit":
    time.sleep(0.1); sys.exit(3)
if mode == "stubborn":
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    while True: time.sleep(1)
sys.stdin.read()
"""


@pytest.fixture
def worker(tmp_path):
    script = tmp_path / "worker.py"
    script.write_text(FAKE_WORKER)
    made = []

    def make(modes, argv=None, **options):
        env = dict(os.environ, FAKE_MODES=modes, FAKE_COUNT=str(tmp_path / "count"))
        changes = []
        supervisor = Supervisor(
            "model worker",
            argv or [sys.executable, str(script)],
            env,
            changes.append,
            **({"delays_s": (0.05,), "stop_timeout_s": 1} | options),
        )
        supervisor.changes = changes
        made.append(supervisor)
        return supervisor

    yield make
    for supervisor in made:
        supervisor.stop()


def wait_for(condition, timeout=5.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if condition():
            return
        time.sleep(0.02)
    raise AssertionError("condition not met in time")


def test_ready_after_status_lines(worker):
    supervisor = worker("ready")
    assert supervisor.snapshot() == WorkerSnapshot("starting")
    supervisor.start()
    wait_for(lambda: supervisor.snapshot().state == "ready")
    assert supervisor.snapshot() == WorkerSnapshot("ready")
    assert supervisor.changes[-1] == supervisor.snapshot()


def test_what_it_waits_for_is_its_last_waiting_line_until_it_is_ready(worker):
    supervisor = worker("slow")
    supervisor.start()
    wait_for(lambda: supervisor.snapshot().waiting is not None)
    assert supervisor.snapshot() == WorkerSnapshot("starting", waiting="loading m (1 of 1 models)")


def test_restarts_after_exit(worker):
    supervisor = worker("exit,ready")
    supervisor.start()
    wait_for(lambda: supervisor.snapshot().restarts == 1 and supervisor.snapshot().state == "ready")
    restarting = next(s for s in supervisor.changes if s.state == "restarting")
    assert restarting.detail == "model worker exited with code 3"
    assert restarting.waiting is None  # what it waited for is gone with the process


def test_error_line_gives_failed_with_detail(worker):
    supervisor = worker("error,ready")
    supervisor.start()
    wait_for(lambda: supervisor.snapshot().state == "ready")
    failed = [s for s in supervisor.changes if s.state == "failed"]
    assert failed and failed[0].detail == "m: out of memory"
    assert supervisor.snapshot().detail is None  # ready again: the old error is gone


def test_a_worker_that_cannot_start_fails_and_is_tried_again(worker, tmp_path):
    supervisor = worker("ready", argv=[str(tmp_path / "no-such-program")])
    supervisor.start()
    wait_for(lambda: supervisor.snapshot().restarts >= 2)
    failed = next(s for s in supervisor.changes if s.state == "failed")
    assert failed.detail.startswith("the model worker could not start: ")
    assert "no-such-program" in failed.detail


def test_backoff_grows_and_resets_after_stable(worker):
    supervisor = worker("error", delays_s=(0.05, 0.3, 0.6), stable_after_s=0.3)
    started = time.monotonic()
    supervisor.start()
    wait_for(lambda: supervisor.snapshot().restarts >= 4)
    # The fourth exit comes after three waits, 0.05, 0.3 and 0.6 s: each exit counts while the
    # worker never stays ready.
    assert time.monotonic() - started >= 0.95


def test_backoff_resets_after_a_stable_run(worker):
    supervisor = worker("exit", delays_s=(0.05, 5.0), stable_after_s=0.0)
    supervisor.start()
    # Each run was ready long enough (stable after 0 s), so every wait is the first delay.
    wait_for(lambda: supervisor.snapshot().restarts >= 3, timeout=3)


def test_stop_terminates_and_does_not_restart(worker, tmp_path):
    supervisor = worker("ready")
    supervisor.start()
    wait_for(lambda: supervisor.snapshot().state == "ready")
    supervisor.stop()
    time.sleep(0.2)
    assert (tmp_path / "count").read_text() == "1"
    assert supervisor.snapshot().state == "stopped"


def test_stop_kills_a_worker_that_ignores_sigterm(worker):
    supervisor = worker("stubborn", stop_timeout_s=0.5)
    supervisor.start()
    wait_for(lambda: supervisor.snapshot().state == "ready")
    started = time.monotonic()
    supervisor.stop()
    assert time.monotonic() - started < 3
    assert supervisor.process_exit_code() == -9


def test_a_supervisor_starts_once(worker):
    supervisor = worker("ready").start()
    with pytest.raises(RuntimeError, match="the model worker is already started"):
        supervisor.start()


def test_the_view_is_what_the_page_and_status_read():
    snapshot = WorkerSnapshot("failed", detail="m: out of memory", restarts=2)
    assert snapshot.view() == {
        "state": "failed",
        "detail": "m: out of memory",
        "waiting": None,
        "restarts": 2,
    }


def test_emit_writes_one_json_line():
    status = io.StringIO()
    emit(status, "waiting", message="loading m")
    emit(status, "ready")
    assert status.getvalue() == (
        '{"event": "waiting", "message": "loading m"}\n{"event": "ready"}\n'
    )


# The worker's side, in a process of its own: it writes on the supervisor's pipe and stops on a
# signal or when its stdin ends.
WORKER_SIDE = r"""
from sima_demo_board.worker import emit, status_pipe, stop_event
stop = stop_event()
status = status_pipe()
emit(status, "ready")
stop.wait()
emit(status, "error", message="stopped")
"""


def start_worker_side():
    read, write = os.pipe()
    process = subprocess.Popen(
        [sys.executable, "-c", WORKER_SIDE],
        env=dict(os.environ, DEMO_STATUS_FD=str(write)),
        pass_fds=(write,),
        stdin=subprocess.PIPE,
    )
    os.close(write)
    lines = os.fdopen(read)
    assert json.loads(lines.readline()) == {"event": "ready"}
    return process, lines


def test_a_worker_stops_when_its_stdin_ends():
    process, lines = start_worker_side()
    with lines:
        process.stdin.close()
        assert process.wait(timeout=5) == 0
        assert json.loads(lines.readline()) == {"event": "error", "message": "stopped"}


@pytest.mark.parametrize("signal_name", ["SIGTERM", "SIGINT", "SIGHUP"])
def test_a_worker_stops_on_a_signal(signal_name):
    process, lines = start_worker_side()
    with lines:
        process.send_signal(getattr(signal, signal_name))
        assert process.wait(timeout=5) == 0
        assert json.loads(lines.readline()) == {"event": "error", "message": "stopped"}
        process.stdin.close()
