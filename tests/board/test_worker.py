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
from helpers import launch_worker, wait_for

from sima_demo_board.worker import Supervisor, WorkerSnapshot, emit, stop_all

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


def start_worker_side(script: str = WORKER_SIDE):
    process, lines = launch_worker([sys.executable, "-c", script], os.environ)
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


def test_a_worker_whose_stdin_cannot_be_read_stops():
    process, lines = start_worker_side("import os; os.close(0)\n" + WORKER_SIDE)
    with lines:
        assert process.wait(timeout=5) == 0
        assert json.loads(lines.readline()) == {"event": "error", "message": "stopped"}
        process.stdin.close()


# Exits 3 at its first start and makes itself unexecutable, so the next start fails.
SELF_DISABLING = f"""#!{sys.executable}
import os, sys
os.chmod(__file__, 0o644)
sys.exit(3)
"""


def test_no_exit_code_once_a_worker_could_not_be_started(worker, tmp_path):
    script = tmp_path / "once"
    script.write_text(SELF_DISABLING)
    script.chmod(0o755)
    supervisor = worker("ready", argv=[str(script)])
    supervisor.start()
    wait_for(lambda: supervisor.snapshot().state == "failed")
    assert supervisor.snapshot().detail.startswith("the model worker could not start: ")
    assert supervisor.process_exit_code() is None  # not the first run's 3


def test_a_stop_leaves_no_detail_of_an_earlier_exit(worker):
    supervisor = worker("exit", delays_s=(30,))
    supervisor.start()
    wait_for(lambda: supervisor.snapshot().state == "restarting")
    supervisor.stop()
    assert supervisor.snapshot() == WorkerSnapshot("stopped", restarts=1)


def test_a_requested_stop_starts_no_worker_again_and_does_not_wait(worker, tmp_path):
    supervisor = worker("exit")  # exits 0.1 s after it is ready; restarted after 0.05 s
    supervisor.start()
    wait_for(lambda: supervisor.snapshot().state == "ready")
    started = time.monotonic()
    supervisor.request_stop()
    assert time.monotonic() - started < 0.05
    time.sleep(0.5)  # the worker has exited by now, and would have been started again
    assert (tmp_path / "count").read_text() == "1"
    supervisor.stop()
    assert supervisor.snapshot() == WorkerSnapshot("stopped")


def test_stop_all_stops_never_started_and_already_stopped_supervisors(worker, tmp_path):
    never = worker("ready")
    stopped = worker("ready").start()
    wait_for(lambda: stopped.snapshot().state == "ready")
    stopped.stop()
    changes = len(stopped.changes)
    stop_all([never, stopped])
    assert never.snapshot() == stopped.snapshot() == WorkerSnapshot("stopped")
    assert len(stopped.changes) == changes  # no second `stopped`
    assert (tmp_path / "count").read_text() == "1"  # only the one that was started ran


def test_stop_all_raises_the_first_error_once_every_stop_has_ended(worker):
    failing, other = worker("ready").start(), worker("ready").start()
    wait_for(lambda: failing.snapshot().state == other.snapshot().state == "ready")

    def on_change(snapshot):
        if snapshot.state == "stopped":
            raise RuntimeError("the page is gone")

    failing.on_change = on_change
    with pytest.raises(RuntimeError, match="the page is gone"):
        stop_all([failing, other])
    assert other.snapshot().state == "stopped"
    assert other.process_exit_code() is not None  # its worker ended too


# An app as a demo's is, with two supervised workers: it stops them with stop_all when it gets
# SIGTERM. Its workers stop on the same SIGTERM, the first one slowly (a model server that takes
# a while to stop); each snapshot it goes through is logged as a JSON line.
APP = r"""
import json, os, signal, sys, threading
from sima_demo_board.worker import Supervisor, stop_all
stop = threading.Event()
signal.signal(signal.SIGTERM, lambda *_: stop.set())
log = open(sys.argv[2], "a", buffering=1)
log_lock = threading.Lock()  # stop_all's threads log at once
def logged(name):
    def write(snapshot):
        with log_lock:
            log.write(json.dumps({"worker": name, **snapshot.view()}) + "\n")
    return write
supervisors = [
    Supervisor(name, [sys.executable, sys.argv[1]], dict(os.environ, STOP_S=stop_s),
               logged(name), delays_s=(0.05,))
    for name, stop_s in (("slow", "0.5"), ("quick", "0"))
]
for supervisor in supervisors:
    supervisor.start()
stop.wait()
stop_all(supervisors)
"""
APP_WORKER = r"""
import os, time
from sima_demo_board.worker import emit, status_pipe, stop_event
stop = stop_event()
status = status_pipe()
emit(status, "ready")
stop.wait()
time.sleep(float(os.environ["STOP_S"]))
"""


def test_down_signalling_the_app_and_its_workers_together_restarts_none(tmp_path):
    """`./demo.py down` sends SIGTERM to the app's whole process group at once."""
    (tmp_path / "app.py").write_text(APP)
    (tmp_path / "worker.py").write_text(APP_WORKER)
    log = tmp_path / "log"
    log.touch()
    app = subprocess.Popen(
        [sys.executable, str(tmp_path / "app.py"), str(tmp_path / "worker.py"), str(log)],
        start_new_session=True,
    )

    def snapshots():
        return [json.loads(line) for line in log.read_text().splitlines()]

    try:
        wait_for(lambda: sum(s["state"] == "ready" for s in snapshots()) == 2)
        os.killpg(app.pid, signal.SIGTERM)
        assert app.wait(timeout=10) == 0
    finally:
        if app.poll() is None:
            os.killpg(app.pid, signal.SIGKILL)
    after_ready = [s for s in snapshots() if s["state"] != "ready"]
    assert sorted(after_ready, key=lambda s: s["worker"]) == [
        {"worker": name, "state": "stopped", "detail": None, "waiting": None, "restarts": 0}
        for name in ("quick", "slow")
    ]
    assert sum(s["state"] == "ready" for s in snapshots()) == 2  # no worker started again
