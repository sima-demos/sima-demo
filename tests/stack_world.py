"""The world of the tests of a demo of parts: a container on the host, a command on a board.

The board is a FakeBoard with state (the stack's processes and its log, the board's clock), the
host's Docker a FakeDocker; waits take no real time and nothing runs.
"""

from __future__ import annotations

import io
import re
from dataclasses import dataclass, field, replace
from pathlib import Path

from fakes import UNREACHABLE, Call, FakeBoard

from sima_demo import (
    HOST,
    Command,
    Container,
    Demo,
    Host,
    Http,
    LogLines,
    Node,
    Page,
    Part,
    Stop,
)
from sima_demo.boards import Board
from sima_demo.context import Context
from sima_demo.lifecycle import Placed
from sima_demo.readiness import SECTION
from sima_demo.remote import Completed
from sima_demo.state import load_up
from sima_demo.testing import Clock, FakeDocker, HostTools

BOARD_IP = "192.0.2.68"  # documentation addresses (RFC 5737)
HOST_IP = "192.0.2.1"
TARGET = f"sima@{BOARD_IP}"
PAGE = "http://localhost:8090"
IMAGE = "stack/laptop:1"
IMAGE_ID = "sha256:" + "a" * 64
CONTAINER = "stack-demo-laptop"
EPOCH = 1_700_000_000  # the board's clock when the host's test clock starts
INSTANCE = "test-instance"  # the mark of the parts `World.start_parts` starts
GROUP = 5000  # the stack's process group on the board
PLANNER, CONTROL = 5001, 5002

PAIRING = f"""export DEVKIT_SYNC_DEVKIT_IP={BOARD_IP}
export CONTAINER_HOST_IP={HOST_IP}
export DEVKIT_SYNC_DEVKIT_USER=sima
export DEVKIT_SYNC_DEVKIT_PORT=22
"""

NODES = (
    Node("planner", r"planner_node", r"planner ready"),
    Node("control", r"control_node", r"control ready"),
)


LAPTOP = Part(
    "laptop",
    HOST,
    Container(IMAGE, ["gateway", "--port", "8090"]),
    ready=(Http(8090, ok=(200, 503)),),
)
STACK = Part(
    "stack",
    "board",
    Command("source setup.bash && ros2 launch stack.launch"),
    ready=(LogLines(NODES),),
    timeout_s=300,
    stop=Stop((("INT", 10), ("TERM", 5))),
)


def stack_demo(**options) -> Demo:
    """A gateway container on the host serving the page, then a supervised stack on the board."""
    return parts_demo([LAPTOP, STACK], **options)


def staged_demo(**options) -> Demo:
    """The stack on the board first, started once its first node is ready, then the gateway
    container on the host, after the stack."""
    stack = replace(STACK, started=(LogLines(NODES[:1]),))
    return parts_demo([stack, replace(LAPTOP, after=("stack",))], **options)


def parts_demo(parts: list[Part], **options) -> Demo:
    """The stack demo with `parts`, its page served by the laptop part."""
    return Demo(
        "stack-demo",
        parts=parts,
        page=Page("laptop", 8090),
        settings={"rate": "10"},
        steps=[],
        **options,
    )


@dataclass
class Run:
    """What one `./demo.py` run of a test gave: its exit code and its output."""

    code: int
    out: str
    err: str

    @property
    def lines(self) -> list[str]:
        return self.out.splitlines()


class Docker(FakeDocker):
    """The FakeDocker, noting each run and stop in the world's events."""

    def __init__(self, events: list[str]):
        super().__init__(images={IMAGE: IMAGE_ID})
        self.events = events

    def __call__(self, argv, **options) -> Completed:
        if argv[1] in ("run", "stop"):
            self.events.append(f"docker {argv[1]}")
        return super().__call__(argv, **options)


@dataclass
class World:
    """The checkout, the host with its Docker, and a board whose stack starts, logs and stops."""

    root: Path
    fake: FakeBoard = field(default_factory=FakeBoard)
    clock: Clock = field(default_factory=Clock)
    events: list[str] = field(default_factory=list)  # starts and stops, on the board and host
    instance: str | None = None  # the mark of the stack that runs on the board
    processes: dict[int, str] = field(default_factory=dict)
    log: list[str] = field(default_factory=list)  # since the stack's last start
    rotated: list[str] = field(default_factory=list)  # the log before it, `<log>.1`
    reads_from: list[int] = field(default_factory=list)  # the byte each read of the log asked from
    crashes: bool = False  # the stack's nodes die over and over
    drops_at_start: bool = False  # the board stops answering when the stack starts
    silent_after_start: bool = False  # the board starts the stack, then stops answering
    never_ready: tuple[str, ...] = ()  # the stack's nodes that never say they are ready
    started: list[str] = field(default_factory=list)  # the board's start commands

    def __post_init__(self):
        self.docker = Docker(self.events)
        self.checkout = self.root / "stack-demo"
        self.checkout.mkdir()
        (self.checkout / "demo.py").write_text("# the demo\n")  # how the board sees the checkout
        home = self.root / "home"
        home.mkdir()
        (home / ".devkit-sync.rc").write_text(PAIRING)
        self.environ = {"HOME": str(home), "PATH": "/usr/bin:/bin"}
        self.fake.on("setsid -f nohup", respond=self._start)
        self.fake.on("grep -Hzx -e DEMO_INSTANCE=", respond=self._search)
        self.fake.on(SECTION, respond=self._read)  # read_log_and_processes: wins over the search
        self.fake.on("cat /proc/$pid/stat", respond=self._stats)
        self.fake.on("kill -", respond=self._kill)
        self.fake.on("date +%s.%N", respond=self._date)  # selftest's start on the board

    # --- the board ---

    @property
    def now(self) -> int:
        return EPOCH + int(self.clock.now)

    def say(self, text: str) -> None:
        self.log.append(f"{self.now} {text}")

    def _start(self, call: Call) -> Completed:
        self.started.append(call.remote)
        self.events.append("start stack")
        if ".log.1" in call.remote:  # the start moves the log to `<log>.1`
            self.rotated, self.log = self.log, []
        self.instance = call.remote.split("DEMO_INSTANCE=", 1)[1].split()[0]
        self.processes = {PLANNER: "python3 planner_node", CONTROL: "python3 control_node"}
        self.say("[INFO] [planner-1]: process started with pid [5001]")
        self.say("[INFO] [control-2]: process started with pid [5002]")
        if self.crashes:
            for _ in range(3):
                self.say("[ERROR] [planner-1]: process has died [pid 5001, exit code -11]")
        else:
            for label, node in (("planner-1", "planner"), ("control-2", "control")):
                if node not in self.never_ready:
                    self.say(f"[{label}] {node} ready")
        if self.drops_at_start or self.silent_after_start:
            self.fake.unreachable = True
        return UNREACHABLE if self.drops_at_start else Completed(0, "", "")

    def respawn_planner(self) -> None:
        self.say("[ERROR] [planner-1]: process has died [pid 5001, exit code -11]")
        del self.processes[PLANNER]
        self.processes[5003] = "python3 planner_node"
        self.say("[INFO] [planner-1]: process started with pid [5003]")
        self.say("[planner-1] planner ready")

    def _found(self, call: Call) -> str:
        asked = call.remote.split("DEMO_INSTANCE=", 1)[1].split()[0]
        if asked != self.instance:
            return ""
        return "".join(
            f"/proc/{pid}/environ:DEMO_INSTANCE={asked}\n/proc/{pid}/environ:DEMO_PART=stack\n"
            for pid in self.processes
        )

    def _search(self, call: Call) -> Completed:
        return Completed(0, self._found(call), "")

    def _read(self, call: Call) -> Completed:
        """The log's size, its bytes from where the read asks (`tail -c +N`), the processes and
        the clock, as `readiness._read`'s one call prints them."""
        found = self._found(call)
        commands = "".join(f"{pid} {self.processes[pid]}\n" for pid in self.processes if found)
        log = "".join(f"{line}\n" for line in self.log).encode()
        since = int(re.search(r'if \[ "\$size" -gt (\d+) \]', call.remote)[1])
        self.reads_from.append(since)
        text = log[since:].decode()
        out = (
            f"{len(log)}\n{SECTION}\n{text}\n{SECTION}\n{found}\n\n{SECTION}\n{commands}\n"
            f"{SECTION}\n{self.now}\n"
        )
        return Completed(0, out, "")

    def _date(self, call: Call) -> Completed:
        return Completed(0, f"{self.now}.250000000\n", "")

    def _stats(self, call: Call) -> Completed:
        return Completed(0, "".join(f"{pid} S 1 {GROUP}\n" for pid in self.processes), "")

    def _kill(self, call: Call) -> Completed:
        self.events.append(f"stop stack ({call.remote.split()[1]})")
        if call.remote.startswith(("kill -INT", "kill -KILL")):
            self.processes, self.instance = {}, None
        return Completed(0, "", "")

    # --- the host ---

    def http_status(self, url: str) -> int | None:
        """The gateway answers 503 until it has the stack's data."""
        container = self.docker.containers.get(CONTAINER)
        if url != f"{PAGE}/" or container is None or not container.running:
            return None
        return 200 if self.processes else 503

    def host(self) -> Host:
        return Host(
            environ=self.environ,
            runner=HostTools(self.fake, self.environ, docker=self.docker),
            fetch=no_page_health,
            http_status=self.http_status,
            clock=self.clock,
            sleep=self.clock.sleep,
            checkout=self.checkout,
            stdout=io.StringIO(),
            stderr=io.StringIO(),
        )

    def start_parts(self, demo: Demo, host: Host) -> dict[str, Placed]:
        """`demo`'s parts started in their order as `up` starts them, but without waiting for
        any, marked `INSTANCE`: for a test of a wait on its own."""
        ctx = Context(demo, host, {"board": Board(BOARD_IP, user="sima")}, demo.settings)
        placed = {}
        for part in demo.parts:
            where = ctx if part.where == HOST else ctx.for_role(part.where)
            placed[part.name] = Placed(part, where, INSTANCE)
            placed[part.name].start({}, "fingerprint", started="the test's start")
        return placed

    def run(self, demo: Demo, *args: str, host: Host | None = None) -> Run:
        host = host or self.host()
        code = demo.run(list(args), host=host)
        return Run(code, host.stdout.getvalue(), host.stderr.getvalue())

    @property
    def up_file(self) -> Path:
        return self.checkout / ".demo" / "up.json"

    def recorded(self) -> list[tuple[str, str, str | None]]:
        return [(part.name, part.where, part.container) for part in load_up(self.up_file).parts]


def no_page_health(url: str, **options: str) -> str:
    raise OSError(f"no page health at {url}: the stack demo's page has none")
