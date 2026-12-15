"""up, down, status and logs of a demo of parts: a container on the host, a command on a board.

The board is a FakeBoard with state (the stack's processes and its log, the board's clock), the
host's Docker a FakeDocker; waits take no real time and nothing runs.
"""

from __future__ import annotations

import io
from dataclasses import dataclass, field
from pathlib import Path

import pytest
from fakes import UNREACHABLE, Call, FakeBoard, HostTools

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
from sima_demo.readiness import SECTION
from sima_demo.remote import Completed
from sima_demo.state import load_up
from sima_demo.testing import Clock, FakeContainer, FakeDocker, make_context

BOARD_IP = "192.0.2.68"  # documentation addresses (RFC 5737)
HOST_IP = "192.0.2.1"
TARGET = f"sima@{BOARD_IP}"
PAGE = "http://localhost:8090"
IMAGE = "stack/laptop:1"
IMAGE_ID = "sha256:" + "a" * 64
CONTAINER = "stack-demo-laptop"
EPOCH = 1_700_000_000  # the board's clock when the host's test clock starts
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


def stack_demo(**options) -> Demo:
    """A gateway container on the host serving the page, then a supervised stack on the board."""
    return Demo(
        "stack-demo",
        parts=[
            Part(
                "laptop",
                HOST,
                Container(IMAGE, ["gateway", "--port", "8090"]),
                ready=(Http(8090, ok=(200, 503)),),
            ),
            Part(
                "stack",
                "board",
                Command("source setup.bash && ros2 launch stack.launch"),
                ready=(LogLines(NODES),),
                timeout_s=300,
                stop=Stop((("INT", 10), ("TERM", 5))),
            ),
        ],
        page=Page("laptop", 8090),
        settings={"rate": "10"},
        steps=[],
        **options,
    )


@dataclass
class Result:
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
    log: list[str] = field(default_factory=list)
    crashes: bool = False  # the stack's nodes die over and over
    drops_at_start: bool = False  # the board stops answering when the stack starts
    silent_after_start: bool = False  # the board starts the stack, then stops answering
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

    # --- the board ---

    @property
    def now(self) -> int:
        return EPOCH + int(self.clock.now)

    def say(self, text: str) -> None:
        self.log.append(f"{self.now} {text}")

    def _start(self, call: Call) -> Completed:
        self.started.append(call.remote)
        self.events.append("start stack")
        self.instance = call.remote.split("DEMO_INSTANCE=", 1)[1].split()[0]
        self.processes = {PLANNER: "python3 planner_node", CONTROL: "python3 control_node"}
        self.say("[INFO] [planner-1]: process started with pid [5001]")
        self.say("[INFO] [control-2]: process started with pid [5002]")
        if self.crashes:
            for _ in range(3):
                self.say("[ERROR] [planner-1]: process has died [pid 5001, exit code -11]")
        else:
            self.say("[planner-1] planner ready")
            self.say("[control-2] control ready")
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
        found = self._found(call)
        commands = "".join(f"{pid} {self.processes[pid]}\n" for pid in self.processes if found)
        log = "".join(f"{line}\n" for line in self.log)
        out = f"{log}\n{SECTION}\n{found}\n\n{SECTION}\n{commands}\n{SECTION}\n{self.now}\n"
        return Completed(0, out, "")

    def _stats(self, call: Call) -> Completed:
        return Completed(0, "".join(f"{pid} S 1 {GROUP}\n" for pid in self.processes), "")

    def _kill(self, call: Call) -> Completed:
        self.events.append(f"stop stack ({call.remote.split()[1]})")
        if call.remote.startswith(("kill -INT", "kill -KILL")):
            self.processes, self.instance = {}, None
        return Completed(0, "", "")

    # --- the host ---

    def http_status(self, url: str) -> int | None:
        """The gateway answers 503 until it has the stack's data, as Autoware's does."""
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

    def run(self, demo: Demo, *args: str, host: Host | None = None) -> Result:
        host = host or self.host()
        code = demo.run(list(args), host=host)
        return Result(code, host.stdout.getvalue(), host.stderr.getvalue())

    @property
    def up_file(self) -> Path:
        return self.checkout / ".demo" / "up.json"

    def recorded(self) -> list[tuple[str, str, str | None]]:
        return [(part.name, part.where, part.container) for part in load_up(self.up_file).parts]


def no_page_health(url: str, **options: str) -> str:
    raise OSError(f"no page health at {url}: the stack demo's page has none")


@pytest.fixture
def world(tmp_path: Path) -> World:
    return World(tmp_path)


BOTH = [("laptop", HOST, CONTAINER), ("stack", "board", None)]


# --- up -------------------------------------------------------------------------------------------


def test_up_starts_host_then_board_and_records_both(world: World):
    result = world.run(stack_demo(), "up")
    assert result.code == 0, result.out + result.err
    assert result.lines == [
        "started the part laptop on this host",
        "started the part stack on 192.0.2.68",
        f"the demo is up: {PAGE}",
    ]
    assert world.events == ["docker run", "start stack"]
    assert world.recorded() == BOTH
    record = load_up(world.up_file)
    assert all(part.fingerprint for part in record.parts)
    [start] = world.started
    for variable in (
        f"DEMO_INSTANCE={record.instance} ",
        "DEMO_PART=stack ",
        "DEMO_SETUP='' ",
        f"DEMO_HOST_ADDRESS={HOST_IP} ",
        f"DEMO_BOARD_BOARD_ADDRESS={BOARD_IP} ",
        f"DEMO_STATE_DIR={world.checkout}/.demo/app ",
    ):
        assert variable in start, variable
    assert "DEMO_PORT=" not in start  # the page is the laptop's
    container = world.docker.containers[CONTAINER]
    assert container.labels["sima-demo.instance"] == record.instance
    assert container.env["DEMO_PORT"] == "8090"
    assert container.env["DEMO_BOARD_BOARD_ADDRESS"] == BOARD_IP
    assert world.clock.slept >= 3  # the nodes stayed ready for LogLines' hold


def test_up_again_keeps_both_when_nothing_changed(world: World):
    demo = stack_demo()
    assert world.run(demo, "up").code == 0
    instance = load_up(world.up_file).instance
    world.events.clear()
    again = world.run(demo, "up")
    assert again.code == 0, again.out + again.err
    assert again.lines == [f"the demo is up: {PAGE}"]
    assert world.events == []
    assert load_up(world.up_file).instance == instance and world.recorded() == BOTH


def test_changed_setting_restarts_every_part_in_order(world: World):
    demo = stack_demo()
    assert world.run(demo, "up").code == 0
    world.events.clear()
    result = world.run(demo, "up", "--set", "rate=20")
    assert result.code == 0, result.out + result.err
    assert "the settings changed since up started the demo: stopping it" in result.lines
    assert world.events == ["stop stack (-INT)", "docker stop", "docker run", "start stack"]
    assert load_up(world.up_file).settings == {"rate": "20"}


def shell_demo(shell: dict[str, str]) -> Demo:
    """The stack demo whose stack runs `shell["text"]`, as it is at each up."""
    stack = Part(
        "stack",
        "board",
        Command(lambda ctx: shell["text"]),
        ready=(LogLines(NODES),),
        stop=Stop((("INT", 10),)),
    )
    laptop = stack_demo().parts[0]
    return Demo("stack-demo", parts=[laptop, stack], page=Page("laptop", 8090), steps=[])


def test_a_changed_board_part_restarts_it_and_keeps_the_host_part(world: World):
    shell = {"text": "ros2 launch stack.launch"}
    demo = shell_demo(shell)
    assert world.run(demo, "up").code == 0
    instance = load_up(world.up_file).instance
    shell["text"] = "ros2 launch stack.launch rviz:=false"
    world.events.clear()
    result = world.run(demo, "up")
    assert result.code == 0, result.out + result.err
    assert "the part stack changed since up started it: stopping the parts from stack on" in (
        result.lines
    )
    assert world.events == ["stop stack (-INT)", "start stack"]
    assert load_up(world.up_file).instance == instance  # the laptop keeps its mark
    assert "rviz:=false" in world.started[-1] and f"DEMO_INSTANCE={instance} " in world.started[-1]


def test_a_failed_restart_keeps_the_parts_that_ran_on_with_their_mark(world: World):
    shell = {"text": "ros2 launch stack.launch"}
    demo = shell_demo(shell)
    assert world.run(demo, "up").code == 0
    instance = load_up(world.up_file).instance
    shell["text"] = "ros2 launch stack.launch rviz:=false"
    world.crashes = True
    result = world.run(demo, "up")
    assert result.code == 5 and "the part stack is in a crash loop" in result.err
    assert world.recorded() == [("laptop", HOST, CONTAINER)]
    assert load_up(world.up_file).instance == instance
    laptop = world.docker.containers[CONTAINER]
    assert laptop.running and laptop.labels["sima-demo.instance"] == instance
    assert world.processes == {}  # the stack it started is stopped again


def test_board_part_crash_loop_stops_the_container_again_exit_5(world: World):
    world.crashes = True
    result = world.run(stack_demo(), "up")
    assert result.code == 5
    assert "the part stack is in a crash loop: 3 process deaths in 60 s; its last lines:" in (
        result.err
    )
    assert "process has died [pid 5001, exit code -11]" in result.err
    assert result.err.endswith("demo.py: up failed (./demo.py logs stack)\n")
    assert world.events == [
        "docker run",
        "start stack",
        "stop stack (-INT)",
        "docker stop",
    ]
    assert world.docker.containers == {} and not world.up_file.exists()


def test_board_unreachable_after_the_container_started_rolls_back_exit_4(world: World):
    """Review Focus 2: the host part is stopped again, the record keeps the board part so that
    down can retry, exit 4."""
    demo = stack_demo()
    world.drops_at_start = True
    result = world.run(demo, "up")
    assert result.code == 4
    assert "could not start the part stack on 192.0.2.68" in result.err
    assert "(stack may still run: ./demo.py down)" in result.err
    assert world.docker.containers == {}
    assert world.recorded() == [("stack", "board", None)]
    world.fake.unreachable = False  # it answers again
    down = world.run(demo, "down")
    assert down.code == 0 and down.lines == ["down"]
    assert world.processes == {} and not world.up_file.exists()


def test_board_silent_while_up_waits_for_the_stack_rolls_back_the_laptop_exit_4(world: World):
    """Review Focus 2 on the wait: a silent look is no failure, but a board still silent at the
    stack's timeout ends up: the laptop is stopped again, the stack stays recorded, exit 4."""
    demo = stack_demo()
    world.silent_after_start = True
    result = world.run(demo, "up")
    assert result.code == 4
    assert result.err.endswith(
        f"demo.py: the board does not answer at {TARGET}:22 while waiting for the part stack "
        "(300 s) (stack may still run: ./demo.py down)\n"
    )
    assert f"  waiting for stack: the board {BOARD_IP} to answer (15 s)" in result.lines
    assert world.clock.slept >= 300
    assert world.docker.containers == {}
    assert world.recorded() == [("stack", "board", None)]
    world.fake.unreachable = False
    assert world.run(demo, "down").code == 0 and world.processes == {}


def test_a_board_silent_at_the_timeout_is_exit_4_even_when_it_answers_the_rollback(world: World):
    world.fake.on(SECTION, respond=lambda call: UNREACHABLE)  # every look at the stack's log
    result = world.run(stack_demo(), "up")
    assert result.code == 4
    assert f"the board does not answer at {TARGET}:22 while waiting for the part stack" in (
        result.err
    )
    assert world.processes == {} and world.docker.containers == {}  # the rollback's stops
    assert not world.up_file.exists()


def test_up_refuses_another_programs_container_under_a_parts_name_before_anything(world: World):
    world.docker.containers[CONTAINER] = FakeContainer(CONTAINER, "f" * 64, {}, ["run"])
    result = world.run(stack_demo(), "up")
    assert result.code == 1
    assert result.err == (
        f"demo.py: a container named {CONTAINER} exists that this demo did not start: remove or "
        "rename it\n"
    )
    assert "replacing" not in result.out
    assert world.events == [] and not world.up_file.exists()
    assert world.docker.containers[CONTAINER].running  # left alone


def test_up_names_a_container_it_replaces_that_another_checkout_started(world: World):
    demo = stack_demo()
    assert world.run(demo, "up").code == 0
    world.up_file.unlink()  # as if another checkout of the demo had started it
    result = world.run(demo, "up")
    assert result.code == 0, result.out + result.err
    assert f"replacing the container {CONTAINER} started from another checkout" in result.lines
    container = world.docker.containers[CONTAINER]
    assert container.labels["sima-demo.instance"] == load_up(world.up_file).instance


def test_ctrl_c_while_waiting_keeps_the_record_and_down_stops_all(world: World):
    """Review Focus 4: the parts started so far stay recorded; down stops them all."""
    demo = stack_demo()
    host = world.host()

    def interrupt(seconds: float) -> None:
        raise KeyboardInterrupt

    host.sleep = interrupt  # the first wait is the stack's hold
    result = world.run(demo, "up", host=host)
    assert result.code == 130
    assert (
        "up stopped waiting; the demo keeps starting (laptop, stack): ./demo.py status, or "
        "./demo.py down"
    ) in result.err
    assert world.recorded() == BOTH and world.processes and world.docker.containers
    world.events.clear()
    down = world.run(demo, "down")
    assert down.code == 0 and down.lines == ["down"]
    assert world.events == ["stop stack (-INT)", "docker stop"]  # the last part first
    assert world.processes == {} and world.docker.containers == {}
    assert not world.up_file.exists()


def test_a_container_whose_image_is_not_on_the_host_fails_before_anything_starts(world: World):
    world.docker.images.clear()
    result = world.run(stack_demo(), "up")
    assert result.code == 1
    assert f"the part laptop's image {IMAGE} is not on this host" in result.err
    assert world.events == [] and not world.up_file.exists()


@pytest.mark.parametrize(
    "name", ["DEMO_SETUP", "DEMO_HOST_ADDRESS", "DEMO_BOARD_BOARD_ADDRESS", "DEMO_HOST_X"]
)
def test_the_demos_env_cannot_set_the_librarys_variables(world: World, name: str):
    result = world.run(stack_demo(env=lambda ctx: {name: "x"}), "up")
    assert result.code == 1
    assert result.err == f"demo.py: the demo's env cannot set {name!r}\n"
    assert world.events == []


# --- down -----------------------------------------------------------------------------------------


def test_down_with_the_board_unreachable_stops_the_container_and_keeps_the_board_part_exit_4(
    world: World,
):
    demo = stack_demo()
    assert world.run(demo, "up").code == 0
    world.fake.unreachable = True
    result = world.run(demo, "down")
    assert result.code == 4
    assert result.err == (
        f"demo.py: the board does not answer at {TARGET}:22: the demo may still run there; run "
        "./demo.py down again\n"
    )
    assert world.docker.containers == {}
    assert world.recorded() == [("stack", "board", None)]
    world.fake.unreachable = False
    assert world.run(demo, "down").code == 0
    assert world.processes == {} and not world.up_file.exists()


def test_down_with_docker_unusable_stops_the_board_part_and_keeps_the_container_exit_6(
    world: World,
):
    demo = stack_demo()
    assert world.run(demo, "up").code == 0
    world.docker.daemon_error = "Cannot connect to the Docker daemon at unix:///var/run/docker.sock"
    result = world.run(demo, "down")
    assert result.code == 6
    assert "Docker is not usable on this host" in result.err
    assert world.processes == {}
    assert world.recorded() == [("laptop", HOST, CONTAINER)]


def test_a_part_the_demo_no_longer_declares_is_shown_logged_and_stopped(world: World):
    assert world.run(stack_demo(), "up").code == 0
    laptop_only = Demo(
        "stack-demo", parts=[stack_demo().parts[0]], page=Page("laptop", 8090), steps=[]
    )
    assert "stack      OK" in world.run(laptop_only, "status").lines
    log = world.checkout / ".demo" / "app" / "logs" / "stack.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text("1700000000 still here\n")
    assert world.run(laptop_only, "logs", "stack").out == "1700000000 still here\n"
    world.events.clear()
    down = world.run(laptop_only, "down")
    assert down.code == 0, down.out + down.err
    assert "the part stack did not stop in 30 s: killing it" in down.lines  # the default stop
    assert world.events == ["stop stack (-TERM)", "stop stack (-KILL)", "docker stop"]
    assert world.processes == {} and world.docker.containers == {}


def test_a_part_whose_kind_changed_is_stopped_as_the_record_says(world: World):
    assert world.run(stack_demo(), "up").code == 0
    laptop_as_command = Part("laptop", HOST, Command("gateway --port 8090"))
    changed = Demo(
        "stack-demo",
        parts=[laptop_as_command, stack_demo().parts[1]],
        page=Page("laptop", 8090),
        steps=[],
    )
    world.events.clear()
    assert world.run(changed, "down").code == 0
    assert world.events == ["stop stack (-INT)", "docker stop"]
    assert world.docker.containers == {}


# --- status ---------------------------------------------------------------------------------------


def test_status_lines_for_parts_and_nodes(world: World):
    demo = stack_demo()
    down = world.run(demo, "status")
    assert down.code == 1
    assert down.lines == ["laptop     DOWN (not up)", "stack      DOWN (not up)"]
    assert world.run(demo, "up").code == 0
    status = world.run(demo, "status")
    assert status.code == 0, status.out + status.err
    assert status.lines == [
        f"board      {TARGET}:22",
        "checkout   nfs",
        "laptop     OK",
        "stack      OK",
        "  planner  OK",
        "  control  OK",
        f"page       {PAGE}",
    ]
    world.respawn_planner()
    world.docker.containers[CONTAINER].restarts = 2
    restarted = world.run(demo, "status")
    assert restarted.code == 0
    assert restarted.lines[2:5] == [
        "laptop     OK, 2 restarts",
        "stack      OK, 1 restart",
        "  planner  OK, 1 restart",
    ]
    world.docker.containers[CONTAINER].running = False
    stopped = world.run(demo, "status")
    assert stopped.code == 1
    assert stopped.lines[2] == "laptop     DOWN"
    assert stopped.lines[-1] == "hint       ./demo.py logs laptop shows why"
    world.fake.unreachable = True
    silent = world.run(demo, "status")
    assert silent.code == 1
    assert "stack      DOWN (the board does not answer)" in silent.lines
    assert not [line for line in silent.lines if line.startswith("  ")]


def test_status_names_the_setup(world: World):
    (world.checkout / "setups.toml").write_text(
        f'default = "lab"\n[setups.lab]\nlabel = "the lab"\nroles = {{ board = "{TARGET}" }}\n'
    )
    demo = stack_demo()
    assert world.run(demo, "up").code == 0
    assert "setup      lab" in world.run(demo, "status").lines
    assert "DEMO_SETUP=lab " in world.started[0]


def test_every_up_records_the_setup_as_it_is_now_also_when_it_keeps_the_parts(world: World):
    setups = world.checkout / "setups.toml"
    setups.write_text(
        f'default = "lab"\n[setups.lab]\nlabel = "the lab"\nroles = {{ board = "{TARGET}" }}\n'
    )
    demo = stack_demo()
    assert world.run(demo, "up").code == 0
    setups.write_text(setups.read_text().replace("the lab", "the lab, rewired"))
    world.events.clear()
    assert world.run(demo, "up").code == 0
    assert world.events == []  # both kept
    assert load_up(world.up_file).setup.label == "the lab, rewired"


# --- logs -----------------------------------------------------------------------------------------


def test_logs_of_a_container_part(world: World):
    demo = stack_demo()
    assert world.run(demo, "up").code == 0
    world.docker.say(CONTAINER, "gateway listening on 8090")
    world.docker.say(CONTAINER, "no data from the stack yet", stream="err")
    assert world.run(demo, "logs", "laptop").out == (
        "gateway listening on 8090\nno data from the stack yet\n"
    )
    assert world.run(demo, "logs").out == world.run(demo, "logs", "laptop").out  # the first
    assert world.docker.calls[-1] == ["logs", "--timestamps", "--tail", "50", CONTAINER]
    log = world.checkout / ".demo" / "app" / "logs" / "stack.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text("1700000000 planner ready\n")
    assert world.run(demo, "logs", "stack").out == "1700000000 planner ready\n"
    unknown = world.run(demo, "logs", "nothing")
    assert unknown.code == 2
    assert "no such log: nothing (laptop, stack, setup)" in unknown.err


# --- the page -------------------------------------------------------------------------------------


def test_page_on_a_host_part_is_localhost(world: World, tmp_path: Path):
    demo = stack_demo()
    assert make_context(demo, tmp_path / "ctx").page_url == PAGE
    on_board = Demo(
        "web",
        parts=[Part("web", "board", Command("serve"))],
        page=Page("web", 8091, path="/ui"),
        steps=[],
    )
    assert make_context(on_board, tmp_path / "web").page_url == "http://192.0.2.10:8091/ui"
    assert world.run(demo, "up").lines[-1] == f"the demo is up: {PAGE}"
    assert f"page       {PAGE}" in world.run(demo, "status").lines
