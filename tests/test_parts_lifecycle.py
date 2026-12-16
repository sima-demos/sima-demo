"""up, down, status and logs of a demo of parts: a container on the host, a command on a board.

The board is a FakeBoard with state (the stack's processes and its log, the board's clock), the
host's Docker a FakeDocker (tests/stack_world.py); waits take no real time and nothing runs.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from fakes import UNREACHABLE
from stack_world import (
    BOARD_IP,
    CONTAINER,
    HOST_IP,
    IMAGE,
    NODES,
    PAGE,
    PAIRING,
    TARGET,
    World,
    stack_demo,
)

from sima_demo import HOST, Command, Demo, Http, LogLines, Page, Part, Stop, lifecycle
from sima_demo.boards import Board
from sima_demo.readiness import SECTION
from sima_demo.safety import UnsafeDelete
from sima_demo.state import load_up
from sima_demo.testing import FakeContainer, make_context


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


def test_an_unknown_host_address_is_said_once_for_all_parts(world: World):
    pairing = Path(world.environ["HOME"]) / ".devkit-sync.rc"
    pairing.write_text(PAIRING.replace(f"export CONTAINER_HOST_IP={HOST_IP}\n", ""))
    result = world.run(stack_demo(), "up")  # the board's $SSH_CLIENT says nothing either
    assert result.code == 0, result.out + result.err
    [line] = result.err.splitlines()  # two parts, one line
    assert line.startswith(f"DEMO_HOST_ADDRESS is empty: this host's address as {TARGET}:22 ")
    assert "DEMO_HOST_ADDRESS='' " in world.started[0]
    assert world.docker.containers[CONTAINER].env["DEMO_HOST_ADDRESS"] == ""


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


def test_a_start_command_that_cannot_be_made_rolls_back_what_up_started(world: World):
    """The stack's log folder cannot be made below its root (the checkout's .demo, here the
    board user's home): up says what to do, stops the laptop it started and records
    nothing."""
    world.fake.home = str(world.checkout / ".demo")
    result = world.run(stack_demo(), "up")
    assert result.code == 5, result.out + result.err
    assert (
        f"could not start the part stack on {BOARD_IP} (cannot make the log folder "
        f"{world.checkout}/.demo/app/logs of the part stack: its root {world.checkout}/.demo is "
        "too close to /"
    ) in result.err
    assert "move the checkout into a folder of its own" in result.err
    assert world.events == ["docker run", "docker stop"]
    assert world.docker.containers == {} and not world.up_file.exists()


@pytest.mark.parametrize("error", [UnsafeDelete("refusing x"), ValueError("no y")])
def test_any_error_making_a_start_command_rolls_back(world: World, monkeypatch, error):
    """Whatever making the start command raises of these, up stops what it started."""

    def failing(*args, **kwargs):
        raise error

    monkeypatch.setattr(lifecycle, "start_command", failing)
    result = world.run(stack_demo(), "up")
    assert result.code == 5, result.out + result.err
    assert f"could not start the part stack on {BOARD_IP} ({error})" in result.err
    assert world.events == ["docker run", "docker stop"]
    assert world.docker.containers == {} and not world.up_file.exists()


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


def test_logs_of_a_container_part_with_docker_unusable_exit_6(world: World):
    demo = stack_demo()
    assert world.run(demo, "up").code == 0
    world.docker.daemon_error = "Cannot connect to the Docker daemon at unix:///var/run/docker.sock"
    result = world.run(demo, "logs", "laptop")
    assert result.code == 6, result.out + result.err
    assert result.err.startswith("demo.py: Docker is not usable on this host (Cannot connect")
    log = world.checkout / ".demo" / "app" / "logs" / "stack.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text("1700000000 planner ready\n")
    assert world.run(demo, "logs", "stack").code == 0  # a board part's log needs no Docker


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


def test_the_page_and_http_checks_of_an_ipv6_board_put_its_address_in_brackets(tmp_path: Path):
    on_board = Demo(
        "web",
        parts=[Part("web", "board", Command("serve"), ready=(Http(8091, "/health"),))],
        page=Page("web", 8443, cert="cert.pem"),
        steps=[],
    )
    ctx = make_context(on_board, tmp_path / "web", board=Board(host="fe80::2%eth0"))
    assert ctx.page_url == "https://[fe80::2%25eth0]:8443"
    [check] = on_board.parts[0].ready
    placed = lifecycle.Placed(on_board.parts[0], ctx, "instance")
    assert placed.http_url(check) == "http://[fe80::2%25eth0]:8091/health"
