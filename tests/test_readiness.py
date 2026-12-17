"""Readiness from a supervisor's log: pure states from lines and processes, and the board read."""

from __future__ import annotations

import re

import pytest

from sima_demo import LogLines, Node
from sima_demo.boards import Board
from sima_demo.readiness import FollowedLog, ReadyHold, log_state, read_log_and_processes
from sima_demo.remote import Completed, Remote
from sima_demo.state import StateError
from sima_demo.testing import BOARD_ADDRESS, FakeBoard

NOW = 1000
SPEC = LogLines(
    (Node("talker", "talker", r"talker is ready"), Node("listener", "listener", r"listener up"))
)
PROCESSES = {10: "/opt/bin/talker --ros-args", 20: "/opt/bin/listener"}


def line(epoch: int, text: str) -> str:
    return f"{epoch} {text}"


def start(epoch: int, node: str, pid: int) -> str:
    return line(epoch, f"[INFO] [{node}-1]: process started with pid [{pid}]")


def ready(state, name):
    return next(node for node in state.nodes if node.name == name)


def test_node_ready_after_its_last_start():
    lines = [start(900, "talker", 10), line(901, "talker is ready"), start(902, "listener", 20)]
    state = log_state(lines, SPEC, PROCESSES, NOW)
    assert ready(state, "talker").ready
    assert not ready(state, "listener").ready
    assert ready(state, "talker").pids == (10,)


def test_ready_line_before_a_restart_does_not_count():
    processes = {11: "/opt/bin/talker", 20: "/opt/bin/listener"}
    lines = [
        start(900, "talker", 10),
        line(901, "talker is ready"),
        line(950, "[ERROR] [talker-1]: process has died [pid 10, exit code -11, cmd 'talker']"),
        start(951, "talker", 11),
    ]
    state = log_state(lines, SPEC, processes, NOW)
    assert not ready(state, "talker").ready
    assert ready(state, "talker").restarts == 1
    assert log_state([*lines, line(952, "talker is ready")], SPEC, processes, NOW).nodes[0].ready


def test_ready_line_with_a_carriage_return():
    lines = [start(900, "talker", 10) + "\r\n", line(901, "talker is ready\r\n")]
    state = log_state(lines, SPEC, PROCESSES, NOW)
    assert ready(state, "talker").ready
    assert state.last_lines[-1] == "901 talker is ready"


def test_crash_loop_after_three_deaths_in_60_s():
    lines = [line(NOW - 50 + i, "[x] process has died") for i in range(3)]
    state = log_state(lines, SPEC, PROCESSES, NOW)
    assert (state.deaths_in_window, state.crash_loop) == (3, True)


def test_two_deaths_are_no_crash_loop():
    lines = [line(NOW - 50 + i, "[x] process has died") for i in range(2)]
    assert not log_state(lines, SPEC, PROCESSES, NOW).crash_loop


def test_deaths_older_than_the_window_do_not_count():
    lines = [line(NOW - 61 - i, "[x] process has died") for i in range(5)]
    lines.append(line(NOW - 60, "[x] process has died"))
    state = log_state(lines, SPEC, PROCESSES, NOW)
    assert (state.deaths_in_window, state.crash_loop) == (1, False)


def test_hold_resets_when_a_pid_changes():
    hold = ReadyHold(SPEC)
    lines = [
        start(1, "talker", 10),
        line(2, "talker is ready"),
        start(1, "listener", 20),
        line(2, "listener up"),
    ]
    first = log_state(lines, SPEC, PROCESSES, NOW)
    assert not hold.update(first, 100)
    assert not hold.update(first, 102)
    assert hold.update(first, 103)
    moved = log_state(
        [*lines[:2], start(3, "talker", 12), line(4, "talker is ready"), *lines[2:]],
        SPEC,
        {12: "/opt/bin/talker", 20: "/opt/bin/listener"},
        NOW,
    )
    assert not hold.update(moved, 104)
    assert not hold.update(moved, 106)
    assert hold.update(moved, 107)
    assert not hold.update(log_state([], SPEC, PROCESSES, NOW), 108)
    assert not hold.update(moved, 109)


PY_SPEC = LogLines(
    (
        Node("one", r"lib/pkg/one( |$)", "one ready"),
        Node("two", r"lib/pkg/two( |$)", "two ready"),
    )
)


def test_a_death_aging_out_of_the_window_does_not_reset_the_hold():
    hold = ReadyHold(SPEC)
    lines = [
        line(NOW - 30, "[x] process has died"),
        start(1, "talker", 10),
        line(2, "talker is ready"),
        start(1, "listener", 20),
        line(2, "listener up"),
    ]
    assert not hold.update(log_state(lines, SPEC, PROCESSES, NOW), 100)
    aged = log_state(lines, SPEC, PROCESSES, NOW + 40)
    assert aged.deaths_in_window == 0 and aged.deaths_total == 1
    assert hold.update(aged, 103)


def test_restarts_counted_per_node():
    processes = {30: "/ws/lib/pkg/one --ros-args", 40: "/ws/lib/pkg/two"}
    lines = [
        line(1, "[INFO] [python3-1]: process started with pid [5]"),
        line(2, "[ERROR] [python3-1]: process has died [pid 5, exit code -11, cmd 'x']"),
        line(3, "[INFO] [python3-1]: process started with pid [6]"),
        line(4, "[INFO] [python3-1]: process started with pid [30]"),
        line(5, "[INFO] [python3-2]: process started with pid [40]"),
    ]
    state = log_state(lines, PY_SPEC, processes, NOW)
    assert (ready(state, "one").restarts, ready(state, "two").restarts) == (2, 0)


def test_labels_that_differ_only_in_the_index_belong_to_different_nodes():
    processes = {30: "/ws/lib/pkg/one", 40: "/ws/lib/pkg/two"}
    lines = [
        line(1, "[INFO] [py-1]: process started with pid [30]"),
        line(2, "[INFO] [py-2]: process started with pid [7]"),
        line(3, "[INFO] [py-2]: process started with pid [40]"),
        line(4, "two ready"),
    ]
    state = log_state(lines, PY_SPEC, processes, NOW)
    assert (ready(state, "one").restarts, ready(state, "two").restarts) == (0, 1)
    assert ready(state, "two").ready and not ready(state, "one").ready


def test_an_unclaimed_signature_is_counted_for_nobody():
    processes = {30: "/ws/lib/pkg/one"}
    lines = [
        line(1, "[INFO] [other-9]: process started with pid [8]"),
        line(2, "[INFO] [other-9]: process started with pid [9]"),
        line(3, "[INFO] [py-1]: process started with pid [30]"),
    ]
    state = log_state(lines, PY_SPEC, processes, NOW)
    assert [node.restarts for node in state.nodes] == [0, 0]


def test_a_death_resets_the_hold():
    hold = ReadyHold(SPEC)
    lines = [
        start(1, "talker", 10),
        line(2, "talker is ready"),
        start(1, "listener", 20),
        line(2, "listener up"),
    ]
    assert not hold.update(log_state(lines, SPEC, PROCESSES, NOW), 100)
    died = log_state([*lines, line(NOW - 1, "[x] process has died")], SPEC, PROCESSES, NOW)
    assert not hold.update(died, 102)
    assert not hold.update(died, 104)
    assert hold.update(died, 105)


def test_lines_without_an_epoch_prefix_are_ignored_not_fatal():
    lines = ["", "garbage", "--- ./demo.py up", "x 5 process has died", start(900, "talker", 10)]
    state = log_state(lines, SPEC, PROCESSES, NOW)
    assert state.deaths_in_window == 0
    assert len(state.last_lines) == 5


def test_last_lines_are_the_last_25():
    lines = [line(i, f"n{i}") for i in range(40)]
    assert log_state(lines, SPEC, {}, NOW).last_lines == tuple(lines[-25:])


def test_two_nodes_one_process_both_ready():
    """Two nodes in one process (components in one container): its start counts for both, each
    is ready by its own ready line after it, and a restart of the process is one restart of the
    part."""
    spec = LogLines(
        (
            Node("filter", r"component_container", r"filter\]: subscribed"),
            Node("tracker", r"component_container", r"tracker\]: subscribed"),
        )
    )
    lines = [start(900, "component_container", 10), line(901, "[filter]: subscribed")]
    state = log_state(lines, spec, {10: "/opt/lib/component_container --x"}, NOW)
    assert ready(state, "filter").ready and not ready(state, "tracker").ready
    assert ready(state, "tracker").pids == (10,)
    lines.append(line(902, "[tracker]: subscribed"))
    assert all(
        node.ready for node in log_state(lines, spec, {10: "c component_container"}, NOW).nodes
    )
    lines += [
        line(950, "[ERROR] [component_container-1]: process has died [pid 10, exit code -11]"),
        start(951, "component_container", 11),
        line(952, "[tracker]: subscribed"),
    ]
    restarted = log_state(lines, spec, {11: "/opt/lib/component_container --x"}, NOW)
    assert ready(restarted, "tracker").ready and not ready(restarted, "filter").ready
    assert [node.restarts for node in restarted.nodes] == [1, 1]
    assert restarted.restarts == 1


def test_same_executable_distinct_patterns():
    """Two nodes of one executable, started under their own node names: patterns that tell the
    names apart give each node its own process, start and ready line. Patterns that match both
    processes tell them apart no more: each node takes the starts of both."""
    exe = r"lib/filters/resize_node( |$)"
    distinct = LogLines(
        (
            Node("front", rf"{exe}.*__node:=front( |$)", r"\[front\]: ready"),
            Node("rear", rf"{exe}.*__node:=rear( |$)", r"\[rear\]: ready"),
        )
    )
    processes = {
        10: "/ws/lib/filters/resize_node --ros-args -r __node:=front",
        11: "/ws/lib/filters/resize_node --ros-args -r __node:=rear",
    }
    lines = [
        line(900, "[INFO] [resize_node-1]: process started with pid [10]"),
        line(900, "[INFO] [resize_node-2]: process started with pid [11]"),
        line(901, "[rear]: ready"),
    ]
    state = log_state(lines, distinct, processes, NOW)
    assert (ready(state, "front").pids, ready(state, "rear").pids) == ((10,), (11,))
    assert ready(state, "rear").ready and not ready(state, "front").ready
    state = log_state([*lines, line(902, "[front]: ready")], distinct, processes, NOW)
    assert all(node.ready for node in state.nodes)
    assert [node.restarts for node in state.nodes] == [0, 0]
    alike = LogLines(
        (
            Node("front", exe, r"\[front\]: ready"),
            Node("rear", exe, r"\[rear\]: ready"),
        )
    )
    state = log_state(lines, alike, processes, NOW)
    assert [node.pids for node in state.nodes] == [(10, 11), (10, 11)]
    assert [node.restarts for node in state.nodes] == [1, 1]  # the other's start, as theirs


def test_started_needs_exactly_one_group():
    for pattern in (r"started with pid \d+", r"(\w+) started with pid (\d+)"):
        with pytest.raises(ValueError, match="exactly one"):
            LogLines((Node("a", "a", "r"),), started=pattern)


# --- the board read ---------------------------------------------------------------------------


def board_output(log: str, found: str, cmdlines: str, clock: int = 1234, size: int = -1) -> str:
    """What the board prints for a read: the log's `size` (by default that of `log`, the bytes
    read), `log`, the marked processes `found`, their command lines and the clock."""
    sep = "@@sima-demo-section@@"
    size = len(log.encode()) if size < 0 else size
    return f"{size}\n{sep}\n{log}\n{sep}\n{found}\n\n{sep}\n{cmdlines}\n{sep}\n{clock}\n"


def test_read_log_and_processes_splits_the_one_call():
    fake = FakeBoard()
    found = (
        "/proc/10/environ:DEMO_INSTANCE=1700000000-42-7\n/proc/10/environ:DEMO_PART=ros\n"
        "/proc/11/environ:DEMO_INSTANCE=1700000000-42-7\n/proc/11/environ:DEMO_PART=other\n"
    )
    fake.on(
        "tail -c",
        stdout=board_output("1 a\n2 b\n", found, "10 /opt/talker --x \n11 /opt/other \n"),
    )
    lines, processes, clock = read_log_and_processes(
        Remote(Board(host=BOARD_ADDRESS), fake), "/s/logs/ros.log", "1700000000-42-7", "ros", 7
    )
    assert (lines, processes, clock) == (["1 a", "2 b"], {10: "/opt/talker --x"}, 1234.0)
    assert len(fake.remote_commands) == 1


def test_read_log_and_processes_quotes_what_it_interpolates():
    fake = FakeBoard()
    fake.on("tail -c", stdout=board_output("", "", ""))
    shell = Remote(Board(host=BOARD_ADDRESS), fake)
    assert read_log_and_processes(shell, "/s/my logs/$x.log", "1700000000-42-7", "ros") == (
        [],
        {},
        1234.0,
    )
    command = fake.remote_commands[-1]
    assert "tail -c +1 -- '/s/my logs/$x.log'" in command
    with pytest.raises(ValueError):
        read_log_and_processes(shell, "/l", "1700000000-42-7", "bad part; rm")
    with pytest.raises(StateError):
        read_log_and_processes(shell, "/l", "1700000000-42-7; rm", "ros")


def test_read_log_and_processes_refuses_a_garbled_answer():
    class Garbled:
        def run(self, cmd, *, check=True, input=None):
            return Completed(0, "nothing here", "")

    with pytest.raises(StateError):
        read_log_and_processes(Garbled(), "/l", "1700000000-42-7", "ros")


@pytest.mark.parametrize("clock", ["", "soon", "12.5x", "nan", "inf", "-5", "1e9"])
def test_read_log_and_processes_refuses_a_clock_that_is_no_epoch_second(clock: str):
    fake = FakeBoard()
    fake.on("tail -c", stdout=board_output("1 a\n", "", "", clock=clock))
    with pytest.raises(StateError, match="clock"):
        read_log_and_processes(
            Remote(Board(host=BOARD_ADDRESS), fake), "/l", "1700000000-42-7", "ros"
        )


class GrowingLog:
    """A board whose part log is `text` (bytes, which the test changes between reads): each read
    answers from the byte it asks for up to the log's size, and is noted."""

    def __init__(self) -> None:
        self.text = b""
        self.asked: list[int] = []

    def run(self, cmd, *, check=True, input=None):
        since = int(re.search(r'if \[ "\$size" -gt (\d+) \]', cmd)[1])
        self.asked.append(since)
        found = "/proc/10/environ:DEMO_INSTANCE=1700000000-42-7\n/proc/10/environ:DEMO_PART=ros\n"
        new = self.text[since:].decode()
        return Completed(0, board_output(new, found, "10 /opt/talker\n", size=len(self.text)), "")


def test_incremental_read_carries_offset():
    """Each read asks only for the bytes after the last one's (a byte offset, so a character of
    two bytes counts two), gives every line so far and ends a line the log ended since; a log
    shorter than the offset was started anew and is read from its start."""
    board = GrowingLog()
    log = FollowedLog("/s/logs/ros.log")
    read = lambda: log.read(board, "1700000000-42-7", "ros")  # noqa: E731
    board.text = "1 caf\u00e9\n2 half".encode()
    assert read() == (["1 caf\u00e9", "2 half"], {10: "/opt/talker"}, 1234.0)
    board.text += b" a line\n3 more\n"
    assert read()[0] == ["1 caf\u00e9", "2 half a line", "3 more"]
    assert read()[0] == ["1 caf\u00e9", "2 half a line", "3 more"]  # nothing new
    board.text = b"4 the next start\n"
    assert read()[0] == ["4 the next start"]
    assert board.asked == [0, 14, 29, 29, 0]
    assert log.offset == len(board.text)


def test_read_log_and_processes_reads_from_its_offset_up_to_the_size():
    board = GrowingLog()
    board.text = b"1 a\n2 b\n"
    lines, _, _ = read_log_and_processes(board, "/s/logs/ros.log", "1700000000-42-7", "ros", 4)
    assert (lines, board.asked) == (["2 b"], [4])
