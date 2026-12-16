"""Readiness from a supervisor's log (ROS 2 launch style): a node is ready after its last start.

`log_state` reads the part's log lines (each prefixed with the epoch second it was written at, as
`start_command` writes them) and the part's live processes and says, per node, whether its ready
line came after its last start, how often it was restarted, and whether the part is in a crash
loop. `ReadyHold` asks for that to stay so for a while. Both are pure; `read_log_and_processes`
fetches their input from a board or the host in one call.
"""

from __future__ import annotations

import re
import shlex
from collections import deque
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

from sima_demo.parts import LogLines, Shell, marked_search_command, parse_part_pids
from sima_demo.state import StateError

__all__ = ["LogState", "NodeState", "ReadyHold", "log_state", "read_log_and_processes"]

LAST_LINES = 25
SECTION = "@@sima-demo-section@@"  # separates what read_log_and_processes's one call prints
_STAMPED = re.compile(r"(\d+) (.*)", re.DOTALL)


@dataclass(frozen=True)
class NodeState:
    name: str
    pids: tuple[int, ...]
    ready: bool
    restarts: int


@dataclass(frozen=True)
class LogState:
    nodes: tuple[NodeState, ...]
    deaths_in_window: int
    deaths_total: int
    crash_loop: bool
    last_lines: tuple[str, ...]


def _signature(text: str, started: re.Match[str]) -> str:
    return f"{text[: started.start(1)]}\0{text[started.end(1) :]}"


def log_state(
    lines: Iterable[str], spec: LogLines, processes: Mapping[int, str], now: float
) -> LogState:
    """The state of the part `spec` describes, from its whole log `lines` (readiness needs all of
    it: read it with `since_bytes=0`), its live `processes` (pid to command line) and the time
    `now` in epoch seconds (for a board part, the board's own clock, which
    `read_log_and_processes` returns).

    A node's pids are the processes whose command line matches its `process`. A start line's
    signature is its text after the epoch with the pid replaced by a placeholder; a supervisor like
    ROS 2 launch keeps a process's label (`[INFO] [python-1]: process started with pid [N]`)
    across respawns. A node takes the signature of the start line that names one of its live pids;
    a start line for a pid that is gone belongs to the node with the same signature, to no node
    when none has it. A node is ready when its last start line names a live pid and a line whose
    text after the epoch matches its `ready` follows it. Lines without an epoch prefix count for
    nothing but `last_lines`."""
    pids = {
        node.name: tuple(sorted(p for p, cmd in processes.items() if node.process_re.search(cmd)))
        for node in spec.nodes
    }
    stamped_lines: list[tuple[int, str]] = []
    tail: deque[str] = deque(maxlen=LAST_LINES)
    for raw in lines:
        line = raw.rstrip("\r\n")
        tail.append(line)
        if stamped := _STAMPED.fullmatch(line):
            stamped_lines.append((int(stamped[1]), stamped[2]))
    signatures: dict[str, str] = {}  # signature of a start line -> the node it belongs to
    for _, text in stamped_lines:
        if (started := spec.started_re.search(text)) and int(started[1]) in processes:
            for node in spec.nodes:
                if int(started[1]) in pids[node.name]:
                    signatures[_signature(text, started)] = node.name
    starts = dict.fromkeys(pids, 0)
    last_start: dict[str, int | None] = dict.fromkeys(pids)  # the pid of the last start line
    ready = dict.fromkeys(pids, False)
    deaths = 0
    deaths_total = 0
    for epoch, text in stamped_lines:
        if spec.died_re.search(text):
            deaths_total += 1
            if epoch >= now - spec.window_s:
                deaths += 1
        if started := spec.started_re.search(text):
            owner = signatures.get(_signature(text, started))
            if owner is not None:
                starts[owner] += 1
                last_start[owner] = int(started[1])
                ready[owner] = False
        for node in spec.nodes:
            if last_start[node.name] is not None and node.ready_re.search(text):
                ready[node.name] = True
    return LogState(
        nodes=tuple(
            NodeState(
                name=node.name,
                pids=pids[node.name],
                ready=ready[node.name] and last_start[node.name] in pids[node.name],
                restarts=max(0, starts[node.name] - 1),
            )
            for node in spec.nodes
        ),
        deaths_in_window=deaths,
        deaths_total=deaths_total,
        crash_loop=deaths > spec.deaths,
        last_lines=tuple(tail),
    )


class ReadyHold:
    """True once every node has been ready, with the same pids and no further death, for
    `spec.hold_s` seconds."""

    def __init__(self, spec: LogLines) -> None:
        self.hold_s = spec.hold_s
        self._seen: tuple[int, tuple[tuple[str, tuple[int, ...]], ...]] | None = None
        self._since = 0.0

    def update(self, state: LogState, now: float) -> bool:
        seen = (state.deaths_total, tuple((node.name, node.pids) for node in state.nodes))
        if not all(node.ready for node in state.nodes):
            self._seen = None
            return False
        if seen != self._seen:
            self._seen, self._since = seen, now
        return now - self._since >= self.hold_s


def read_log_and_processes(
    shell: Shell, log: str, instance: str, part: str, since_bytes: int = 0
) -> tuple[list[str], dict[int, str], float]:
    """One call on `shell`: the lines of `log` from byte `since_bytes` on, and the command line
    of each of `part`'s processes (found as `part_pids` finds them), and the clock of `shell`'s
    machine in epoch seconds. The log's epochs come from that clock, so a board part's `now` for
    `log_state` is this value, not the host's. `log_state` needs the whole log (`since_bytes=0`);
    an offset only serves showing the new lines. A log not written yet gives
    no lines. Raises BoardUnreachable when the board does not answer, StateError when its answer
    is garbled (its clock no epoch second too)."""
    if isinstance(since_bytes, bool) or not isinstance(since_bytes, int) or since_bytes < 0:
        raise ValueError(f"since_bytes is a byte count, not {since_bytes!r}")
    q = shlex.quote
    section = f"printf '\\n%s\\n' {q(SECTION)}"
    out = shell.run(
        f"tail -c +{since_bytes + 1} -- {q(log)} 2>/dev/null; {section}; "
        f"found=$({marked_search_command(instance)}); printf '%s\\n' \"$found\"; {section}; "
        "for pid in $(printf '%s\\n' \"$found\" | sed -n 's#^/proc/\\([0-9]*\\)/environ:.*#\\1#p' "
        "| sort -un); do "
        "printf '%s %s\\n' \"$pid\" \"$(tr '\\0' ' ' < /proc/$pid/cmdline 2>/dev/null)\"; done; "
        f"{section}; date +%s"
    ).stdout
    sections = out.rsplit(f"\n{SECTION}\n", 3)
    if len(sections) != 4:
        raise StateError(f"the read of {log} answered with something else: {out.strip()[:200]!r}")
    log_text, found, cmdlines, clock = sections
    wanted = set(parse_part_pids(found.strip(), part))
    processes: dict[int, str] = {}
    for line in cmdlines.splitlines():
        pid, _, cmd = line.partition(" ")
        if pid.isdigit() and int(pid) in wanted:
            processes[int(pid)] = cmd.strip()
    clock = clock.strip()
    if not (clock.isascii() and clock.isdigit()):
        raise StateError(f"the board's clock read with {log} is no epoch second: {clock[:40]!r}")
    lines = log_text.split("\n")
    return (lines[:-1] if lines[-1] == "" else lines), processes, float(clock)
