"""up, down, status and logs of a demo of parts: a container on the host, a command on a board.

The board is a FakeBoard with state (the stack's processes and its log, the board's clock), the
host's Docker a FakeDocker (tests/stack_world.py); waits take no real time and nothing runs.
"""

from __future__ import annotations

from dataclasses import replace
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
    parts_demo,
    stack_demo,
    staged_demo,
)

from sima_demo import (
    HOST,
    Command,
    Container,
    Demo,
    Http,
    LogLines,
    Node,
    Page,
    PageHealth,
    Part,
    ReadyCheck,
    StepFailed,
    Stop,
    lifecycle,
)
from sima_demo.boards import Board
from sima_demo.errors import NotUp, Unreachable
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


def test_up_reads_the_stack_log_on_from_look_to_look_and_status_reads_it_whole(world: World):
    demo = stack_demo()
    assert world.run(demo, "up").code == 0
    size = len("".join(f"{line}\n" for line in world.log).encode())
    first, *later = world.reads_from
    assert first == 0 and later and set(later) == {size}  # the log did not grow after its start
    world.reads_from.clear()
    assert world.run(demo, "status").code == 0
    assert world.reads_from == [0]


def test_a_restart_starts_the_stack_log_anew(world: World):
    assert world.run(stack_demo(), "up").code == 0
    before = list(world.log)
    assert world.run(stack_demo(), "up", "--set", "rate=20").code == 0
    assert world.rotated == before
    assert len(world.log) == len(before)  # only the new start's lines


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
    assert "the part stack changed since up started it: restarting it" in result.lines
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


def subset_demo() -> Demo:
    """The stack demo whose laptop reads the setting `scene` only and whose stack `rate` only."""
    laptop, stack = stack_demo().parts
    return Demo(
        "stack-demo",
        parts=[replace(laptop, settings=("scene",)), replace(stack, settings=("rate",))],
        page=Page("laptop", 8090),
        settings={"rate": "10", "scene": "a"},
        steps=[],
    )


def test_unchanged_first_part_keeps_running_when_second_changes(world: World):
    demo = subset_demo()
    assert world.run(demo, "up").code == 0
    instance, laptop = load_up(world.up_file).instance, world.docker.containers[CONTAINER].id
    world.events.clear()
    result = world.run(demo, "up", "--set", "rate=20")
    assert result.code == 0, result.out + result.err
    assert result.lines == [
        "the settings of the part stack changed since up started it: restarting it",
        "started the part stack on 192.0.2.68",
        f"the demo is up: {PAGE}",
    ]
    assert world.events == ["stop stack (-INT)", "start stack"]
    assert world.docker.containers[CONTAINER].id == laptop
    record = load_up(world.up_file)
    assert record.instance == instance and record.settings == {"rate": "20", "scene": "a"}
    assert world.recorded() == BOTH


def test_a_changed_first_part_restarts_alone_and_the_second_keeps_running(world: World):
    demo = subset_demo()
    assert world.run(demo, "up").code == 0
    instance = load_up(world.up_file).instance
    world.events.clear()
    result = world.run(demo, "up", "--set", "scene=b")
    assert result.code == 0, result.out + result.err
    assert result.lines == [
        "the settings of the part laptop changed since up started it: restarting it",
        "started the part laptop on this host",
        f"the demo is up: {PAGE}",
    ]
    assert world.events == ["docker stop", "docker run"]  # the stack runs on, untouched
    assert len(world.started) == 1 and world.instance == instance
    assert world.docker.containers[CONTAINER].labels["sima-demo.instance"] == instance
    assert world.recorded() == BOTH  # in the demo's order
    world.events.clear()
    assert world.run(demo, "up").code == 0 and world.events == []  # both keep running


def test_a_failed_restart_stops_only_what_this_up_started(world: World):
    """The laptop restarts and never gets ready: the rollback stops it, and the stack, which
    this up did not start, runs on and stays recorded."""
    demo = subset_demo()
    assert world.run(demo, "up").code == 0
    instance = load_up(world.up_file).instance
    world.events.clear()
    host = world.host()
    host.http_status = lambda url: None
    result = world.run(demo, "up", "--set", "scene=b", host=host)
    assert result.code == 5, result.out + result.err
    assert "stopping what this up started: laptop" in result.err
    assert world.events == ["docker stop", "docker run", "docker stop"]
    assert world.processes and world.instance == instance
    assert world.recorded() == [("stack", "board", None)]
    assert load_up(world.up_file).instance == instance


def test_a_kept_part_failing_after_a_restart_rolls_back_the_restarted_one(world: World):
    """The stack keeps running but is in a crash loop when up waits for it after restarting
    the laptop: up fails and stops the laptop it started, not the stack."""
    demo = subset_demo()
    assert world.run(demo, "up").code == 0
    for _ in range(3):
        world.say("[ERROR] [planner-1]: process has died [pid 5001, exit code -11]")
    world.events.clear()
    result = world.run(demo, "up", "--set", "scene=b")
    assert result.code == 5, result.out + result.err
    assert "the part stack is in a crash loop" in result.err
    assert "stopping what this up started: laptop" in result.err
    assert world.events == ["docker stop", "docker run", "docker stop"]
    assert world.processes and world.recorded() == [("stack", "board", None)]


def test_after_a_partial_keep_rollback_status_down_and_up_see_what_runs(world: World):
    """The laptop restarts and never gets ready, so the rollback stops it and the stack runs on
    alone, recorded: status shows the laptop down and the stack up, the next up starts the
    laptop again (its setting stays until down) and keeps the stack, and down stops both."""
    demo = subset_demo()
    assert world.run(demo, "up").code == 0
    instance = load_up(world.up_file).instance
    host = world.host()
    host.http_status = lambda url: None
    assert world.run(demo, "up", "--set", "scene=b", host=host).code == 5
    started = len(world.started)

    status = world.run(demo, "status")
    assert status.code == 1, status.out + status.err
    assert status.lines[2:] == [
        "laptop     DOWN",
        "stack      OK",
        "  planner  OK",
        "  control  OK",
        f"page       {PAGE}",
        "hint       ./demo.py logs laptop shows why",
    ]

    world.events.clear()
    again = world.run(demo, "up")
    assert again.code == 0, again.out + again.err
    assert world.events == ["docker run"]  # the laptop alone; the stack kept running
    assert len(world.started) == started and world.instance == instance
    record = load_up(world.up_file)
    assert record.instance == instance and record.settings == {"rate": "10", "scene": "b"}
    assert world.recorded() == BOTH
    assert world.docker.containers[CONTAINER].labels["sima-demo.instance"] == instance
    assert world.run(demo, "status").code == 0

    world.events.clear()
    down = world.run(demo, "down")
    assert down.code == 0, down.out + down.err
    assert world.events == ["stop stack (-INT)", "docker stop"]
    assert world.processes == {} and not world.up_file.exists()


def test_after_a_partial_keep_rollback_down_stops_the_part_that_ran_on(world: World):
    demo = subset_demo()
    assert world.run(demo, "up").code == 0
    host = world.host()
    host.http_status = lambda url: None
    assert world.run(demo, "up", "--set", "scene=b", host=host).code == 5
    world.events.clear()
    down = world.run(demo, "down")
    assert down.code == 0, down.out + down.err
    assert world.events == ["stop stack (-INT)"]  # the laptop was stopped by the rollback
    assert world.processes == {} and not world.up_file.exists()
    assert world.run(demo, "status").lines == [
        "laptop     DOWN (not up)",
        "stack      DOWN (not up)",
    ]


VIEWER = "stack-demo-viewer"


def three_part_demo() -> Demo:
    """The subset demo with a third part, a viewer container on the host after the stack, that
    reads the setting `scene` as the laptop does."""
    laptop, stack = subset_demo().parts
    viewer = Part(
        "viewer", HOST, Container(IMAGE, ["viewer"]), settings=("scene",), stop=Stop((("TERM", 5),))
    )
    return Demo(
        "stack-demo",
        parts=[laptop, stack, viewer],
        page=Page("laptop", 8090),
        settings={"rate": "10", "scene": "a"},
        steps=[],
    )


def docker_runs_and_stops(world: World) -> list[str]:
    """Each `docker run` and `stop` of the world's Docker, with the container it names."""
    named = {container.id: name for name, container in world.docker.containers.items()}
    events = []
    for call in world.docker.calls:
        if call[:3] == ["run", "-d", "--name"]:
            events.append(f"run {call[3]}")
        elif call[0] == "stop":
            events.append(f"stop {named.get(call[-1], call[-1])}")
    return events


def test_changed_kept_changed_restarts_the_changed_parts_around_the_kept_one(world: World):
    """laptop and viewer read `scene`, the stack between them `rate`: a changed `scene` stops
    the viewer, then the laptop (the last first), starts the laptop, waits for the kept stack,
    then starts the viewer; the stack runs on with its log as it was."""
    demo = three_part_demo()
    assert world.run(demo, "up").code == 0
    instance, log = load_up(world.up_file).instance, list(world.log)
    ids = {name: container.id for name, container in world.docker.containers.items()}
    world.events.clear()
    world.docker.calls.clear()
    world.rotated = []

    result = world.run(demo, "up", "--set", "scene=b")

    assert result.code == 0, result.out + result.err
    assert result.lines == [
        "the settings of the part laptop changed since up started it: restarting it",
        "the settings of the part viewer changed since up started it: restarting it",
        "started the part laptop on this host",
        "started the part viewer on this host",
        f"the demo is up: {PAGE}",
    ]
    assert docker_runs_and_stops(world) == [
        f"stop {ids[VIEWER]}",
        f"stop {ids[CONTAINER]}",
        f"run {CONTAINER}",
        f"run {VIEWER}",
    ]
    assert world.instance == instance and len(world.started) == 1  # the stack kept running
    assert world.log == log and world.rotated == []  # and kept its log: no rotation
    assert [part.name for part in load_up(world.up_file).parts] == ["laptop", "stack", "viewer"]
    assert world.run(demo, "status").code == 0


def test_a_part_kept_by_its_settings_restarts_when_its_readiness_or_page_port_changes(
    world: World,
):
    """The stack names the setting `rate` only, but its LogLines nodes come from `nodes`; the
    laptop names `scene` only, but the page's port comes from `port`: changing `nodes` restarts
    the stack alone, `port` the laptop alone, and an unrelated `other` nothing."""
    laptop, stack = subset_demo().parts
    watched = replace(
        stack,
        ready=(
            LogLines(
                lambda ctx: [node for node in NODES if node.name in ctx.settings["nodes"].split()]
            ),
        ),
    )
    demo = Demo(
        "stack-demo",
        parts=[laptop, watched],
        page=Page("laptop", lambda ctx: int(ctx.settings["port"])),
        settings={"rate": "10", "scene": "a", "nodes": "planner", "port": "8090", "other": "x"},
        steps=[],
    )
    assert world.run(demo, "up").code == 0
    instance = load_up(world.up_file).instance

    world.events.clear()
    assert world.run(demo, "up", "--set", "other=y").code == 0
    assert world.events == []

    nodes = world.run(demo, "up", "--set", "nodes=planner control")
    assert nodes.code == 0, nodes.out + nodes.err
    assert "the part stack changed since up started it: restarting it" in nodes.lines
    assert world.events == ["stop stack (-INT)", "start stack"]
    assert world.instance == instance

    world.events.clear()
    port = world.run(demo, "up", "--set", "port=8091")
    assert port.code == 0, port.out + port.err
    assert "the part laptop changed since up started it: restarting it" in port.lines
    assert world.events == ["docker stop", "docker run"]
    assert world.docker.containers[CONTAINER].env["DEMO_PORT"] == "8091"
    assert port.lines[-1] == "the demo is up: http://localhost:8091"


def test_http_host_and_port_from_settings(world: World):
    """An Http's port and host and the page's port from the settings, each function called once
    in the context: the GET goes there, the page and DEMO_PORT follow."""
    calls = []

    def port(ctx) -> int:
        calls.append(ctx.role)
        return int(ctx.settings["port"])

    laptop = Part(
        "laptop",
        HOST,
        Container(IMAGE, ["gateway"]),
        ready=(Http(port, host=lambda ctx: ctx.settings["bind"], ok=(200, 503)),),
    )
    demo = Demo(
        "stack-demo",
        parts=[laptop],
        page=Page("laptop", port),
        settings={"port": "8090", "bind": "127.0.0.1"},
        steps=[],
    )
    host, asked = world.host(), []
    host.http_status = lambda url: asked.append(url) or 503
    result = world.run(demo, "up", "--set", "port=8091", "--set", "bind=127.0.0.2", host=host)
    assert result.code == 0, result.out + result.err
    assert result.lines[-1] == "the demo is up: http://localhost:8091"
    assert asked == ["http://127.0.0.2:8091/"]
    assert world.docker.containers[CONTAINER].env["DEMO_PORT"] == "8091"
    assert calls == ["board"]  # once in up's context, for the check and the page


def test_an_http_check_asks_its_host_and_localhost_is_the_parts_own_machine(tmp_path: Path):
    check = Http(8091, "/health", host="fe80::7%eth1")
    on_board = Demo("web", parts=[Part("web", "board", Command("serve"), ready=(check,))], steps=[])
    placed = lifecycle.Placed(on_board.parts[0], make_context(on_board, tmp_path / "web"), "i")
    assert placed.http_url(check) == "http://[fe80::7%25eth1]:8091/health"
    assert placed.http_url(Http(8091)) == "http://192.0.2.10:8091/"  # localhost: its board


def test_a_mistake_in_a_readiness_function_is_one_line_before_anything_starts(world: World):
    laptop, stack = stack_demo().parts
    broken = replace(laptop, ready=(Http(lambda ctx: ctx.settings["port"]),))
    demo = Demo("stack-demo", parts=[broken, stack], page=Page("laptop", 8090), steps=[])
    result = world.run(demo, "up")
    assert result.code == 1
    assert result.err == "demo.py: the demo's part laptop's Http port: KeyError: 'port'\n"
    assert world.events == [] and not world.up_file.exists()
    wrong = replace(laptop, ready=(Http(lambda ctx: "8090"),))
    demo = Demo("stack-demo", parts=[wrong, stack], page=Page("laptop", 8090), steps=[])
    result = world.run(demo, "up")
    assert result.code == 1
    assert result.err == (
        "demo.py: the part laptop's readiness: Http's port is a port from 1 to 65535, not '8090'\n"
    )


def test_timeout_from_settings(world: World):
    laptop, stack = stack_demo().parts
    waits = replace(
        stack,
        ready=(LogLines((*NODES, Node("map", r"map_node", r"map ready"))),),
        timeout_s=lambda ctx: float(ctx.settings["stack_wait_s"]),
    )
    demo = Demo(
        "stack-demo",
        parts=[laptop, waits],
        page=Page("laptop", 8090),
        settings={"stack_wait_s": "300"},
        steps=[],
    )
    result = world.run(demo, "up", "--set", "stack_wait_s=42")
    assert result.code == 5
    assert (
        "the part stack gave no result in 42 s (waiting for the nodes map): ./demo.py logs stack"
    ) in result.err
    assert 42 <= world.clock.slept < 300


def test_lognodes_from_settings(world: World):
    laptop, stack = stack_demo().parts
    watched = replace(
        stack,
        ready=(
            LogLines(
                lambda ctx: [node for node in NODES if node.name in ctx.settings["nodes"].split()]
            ),
        ),
    )
    demo = Demo(
        "stack-demo",
        parts=[laptop, watched],
        page=Page("laptop", 8090),
        settings={"nodes": "planner"},
        steps=[],
    )
    assert world.run(demo, "up").code == 0
    status = world.run(demo, "status")
    assert "  planner  OK" in status.lines and not any("control" in x for x in status.lines)
    assert world.run(demo, "up", "--set", "nodes=planner control").code == 0
    nodes = [line.split()[0] for line in world.run(demo, "status").lines if line.startswith("  ")]
    assert nodes == ["planner", "control"]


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


# --- waits ----------------------------------------------------------------------------------------


def test_wait_for_started_needs_only_the_started_nodes(world: World):
    world.never_ready = ("control",)
    stack = world.start_parts(staged_demo(), world.host())["stack"]
    lifecycle.wait_ready(stack, checks="started")
    with pytest.raises(NotUp) as raised:
        lifecycle.wait_ready(stack)
    assert str(raised.value) == (
        "the part stack gave no result in 300 s (waiting for the nodes control): "
        "./demo.py logs stack"
    )


def test_the_started_loglines_are_read_by_their_index_in_started(world: World):
    """The stack's LogLines is its second ready check, but its started one is the first."""
    stack, laptop = staged_demo().parts
    stack = replace(stack, ready=(ReadyCheck(lambda ctx: None), *stack.ready))
    world.never_ready = ("control",)
    placed = world.start_parts(parts_demo([stack, laptop]), world.host())
    lifecycle.wait_ready(placed["stack"], checks="started")


def test_the_timeout_counts_from_since(world: World):
    world.never_ready = ("control",)
    stack = world.start_parts(staged_demo(), world.host())["stack"]
    slept = world.clock.slept
    with pytest.raises(NotUp, match=r"^the part stack gave no result in 300 s "):
        lifecycle.wait_ready(stack, since=world.clock() - 300 + 1)
    assert world.clock.slept - slept == 1


def test_another_part_ending_ends_the_wait(world: World):
    """The laptop's gateway exits while up waits for the stack: the wait ends at once, with the
    laptop's last lines, not at the stack's timeout."""
    world.never_ready = ("control",)
    host = world.host()
    placed = world.start_parts(stack_demo(), host)
    world.docker.say(CONTAINER, "gateway listening on 8090")
    world.docker.say(CONTAINER, "lost the stack", stream="err")
    slept = world.clock.slept

    def sleep(seconds: float) -> None:
        world.clock.sleep(seconds)
        if world.clock.slept - slept >= 5:
            world.docker.containers[CONTAINER].running = False

    host.sleep = sleep
    with pytest.raises(NotUp) as raised:
        lifecycle.wait_ready(placed["stack"], others=[placed["laptop"]])
    assert str(raised.value) == "up failed (./demo.py logs laptop)"
    assert host.stderr.getvalue() == (
        "the part laptop ended while starting; its last lines:\n"
        "gateway listening on 8090\nlost the stack\n"
    )
    assert world.clock.slept - slept == 5


def test_another_part_on_a_silent_board_does_not_end_the_wait(world: World):
    world.silent_after_start = True
    placed = world.start_parts(staged_demo(), world.host())
    lifecycle.wait_ready(placed["laptop"], others=[placed["stack"]])  # the gateway answers


def test_a_silent_board_while_waiting_for_started_is_unreachable(world: World):
    """Review Focus 2 for the started checks: a board still silent at the stack's timeout."""
    world.silent_after_start = True
    host = world.host()
    stack = world.start_parts(staged_demo(), host)["stack"]
    with pytest.raises(Unreachable) as raised:
        lifecycle.wait_ready(stack, checks="started")
    assert str(raised.value) == (
        f"the board does not answer at {TARGET}:22 while waiting for the part stack (300 s)"
    )
    assert f"  waiting for stack: the board {BOARD_IP} to answer (15 s)" in (
        host.stdout.getvalue().splitlines()
    )
    assert world.clock.slept >= 300


# --- staged start ---------------------------------------------------------------------------------

PLANNER_READY = "[planner-1] planner ready"
CONTROL_READY = "[control-2] control ready"
AFTER_STACK = (
    "restarting the part laptop: the part stack restarts, and laptop never runs beside its start"
)


def said(world: World, line: str) -> bool:
    return any(entry.endswith(f" {line}") for entry in world.log)


def staged_shell_demo(shell: dict[str, str], laptop: list[str] | None = None) -> Demo:
    """The staged demo whose stack runs `shell["text"]` and whose laptop runs `laptop`, as they
    are at each up."""
    stack, gateway = staged_demo().parts
    stack = replace(stack, run=Command(lambda ctx: shell["text"]))
    if laptop is not None:
        gateway = replace(gateway, run=Container(IMAGE, lambda ctx: laptop))
    return parts_demo([stack, gateway])


def test_staged_up_starts_the_laptop_once_the_stack_has_started(world: World):
    """The planner's ready line (the stack's started check) comes 5 s after the start and the
    control's only after the laptop's start: up starts the laptop once the planner stayed ready
    for its hold, and is up only once the control is ready too."""
    world.never_ready = ("planner", "control")
    host = world.host()
    at_run: list[str] = []

    def sleep(seconds: float) -> None:
        world.clock.sleep(seconds)
        if world.clock.slept >= 5 and not said(world, PLANNER_READY):
            assert "docker run" not in world.events
            world.say(PLANNER_READY)
        if "docker run" in world.events and not at_run:
            at_run.extend(world.log)
            world.say(CONTROL_READY)

    host.sleep = sleep
    result = world.run(staged_demo(), "up", host=host)
    assert result.code == 0, result.out + result.err
    assert world.events == ["start stack", "docker run"]
    assert any(line.endswith(PLANNER_READY) for line in at_run)
    assert not any(line.endswith(CONTROL_READY) for line in at_run)  # held back until the run
    assert said(world, CONTROL_READY)  # up waited for it
    assert result.lines == [
        "started the part stack on 192.0.2.68",
        "started the part laptop on this host",
        f"the demo is up: {PAGE}",
    ]
    assert world.recorded() == [("stack", "board", None), ("laptop", HOST, CONTAINER)]


def test_a_stack_that_never_starts_never_starts_the_laptop(world: World):
    """Review Focus 1: no node says it is ready: up fails at the stack's timeout naming the node
    of its started check, never starts the laptop and stops the stack again."""
    world.never_ready = ("planner", "control")
    result = world.run(staged_demo(), "up")
    assert result.code == 5, result.out + result.err
    assert result.err.endswith(
        "demo.py: the part stack gave no result in 300 s (waiting for the nodes planner): "
        "./demo.py logs stack\n"
    )
    assert "stopping what this up started: stack" in result.err
    assert world.events == ["start stack", "stop stack (-INT)"]
    assert world.processes == {} and world.docker.containers == {}
    assert not world.up_file.exists()


def test_a_restarted_stack_takes_the_laptop_with_it(world: World):
    shell = {"text": "ros2 launch stack.launch"}
    demo = staged_shell_demo(shell)
    assert world.run(demo, "up").code == 0
    shell["text"] = "ros2 launch stack.launch rviz:=false"
    world.events.clear()
    result = world.run(demo, "up")
    assert result.code == 0, result.out + result.err
    assert result.lines == [
        "the part stack changed since up started it: stopping the demo",
        AFTER_STACK,
        "started the part stack on 192.0.2.68",
        "started the part laptop on this host",
        f"the demo is up: {PAGE}",
    ]
    assert world.events == ["docker stop", "stop stack (-INT)", "start stack", "docker run"]
    assert "rviz:=false" in world.started[-1]


def test_a_gone_stack_takes_the_laptop_with_it(world: World):
    """The board rebooted: the stack is gone and the laptop still runs; up stops the laptop
    before the stack's start and starts it again after."""
    demo = staged_demo()
    assert world.run(demo, "up").code == 0
    world.processes, world.instance = {}, None
    world.events.clear()
    result = world.run(demo, "up")
    assert result.code == 0, result.out + result.err
    assert result.lines == [
        "the part stack up started before is gone (./demo.py logs stack): starting it again",
        AFTER_STACK,
        "started the part stack on 192.0.2.68",
        "started the part laptop on this host",
        f"the demo is up: {PAGE}",
    ]
    assert world.events == ["docker stop", "start stack", "docker run"]


def test_a_part_kept_but_for_a_part_it_is_after_restarts_beside_a_kept_one(world: World):
    """A viewer before the staged stack reads no setting and keeps running; the stack reads
    `rate`: a changed `rate` restarts the stack, and the laptop with it, each with its reason."""
    stack, laptop = staged_demo().parts
    viewer = Part("viewer", HOST, Container(IMAGE, ["viewer"]), settings=())
    demo = parts_demo([viewer, replace(stack, settings=("rate",)), replace(laptop, settings=())])
    assert world.run(demo, "up").code == 0
    viewer_id = world.docker.containers["stack-demo-viewer"].id
    world.events.clear()
    result = world.run(demo, "up", "--set", "rate=20")
    assert result.code == 0, result.out + result.err
    assert result.lines == [
        "the settings of the part stack changed since up started it: restarting it",
        AFTER_STACK,
        "started the part stack on 192.0.2.68",
        "started the part laptop on this host",
        f"the demo is up: {PAGE}",
    ]
    assert world.events == ["docker stop", "stop stack (-INT)", "start stack", "docker run"]
    kept = world.docker.containers["stack-demo-viewer"]
    assert kept.id == viewer_id and kept.running
    assert [name for name, _, _ in world.recorded()] == ["viewer", "stack", "laptop"]


def test_a_kept_stack_still_starting_holds_the_laptop_back(world: World):
    """An up interrupted before the stack's started checks were met, then up again: the stack is
    kept, and the laptop starts only once the planner, its started check, stayed ready for its
    hold, counted from the second up."""
    world.never_ready = ("planner", "control")
    first = world.host()

    def interrupt(seconds: float) -> None:
        raise KeyboardInterrupt

    first.sleep = interrupt  # the first wait is the stack's started one
    demo = staged_demo()
    assert world.run(demo, "up", host=first).code == 130
    assert world.events == ["start stack"]
    host = world.host()
    begun = world.clock.slept
    at_run: list[str] = []

    def sleep(seconds: float) -> None:
        world.clock.sleep(seconds)
        if world.clock.slept - begun >= 5 and not said(world, PLANNER_READY):
            assert "docker run" not in world.events
            world.say(PLANNER_READY)
        if "docker run" in world.events and not at_run:
            at_run.extend(world.log)
            world.say(CONTROL_READY)

    host.sleep = sleep
    result = world.run(demo, "up", host=host)
    assert result.code == 0, result.out + result.err
    assert world.events == ["start stack", "docker run"]
    assert any(line.endswith(PLANNER_READY) for line in at_run)
    assert result.lines == ["started the part laptop on this host", f"the demo is up: {PAGE}"]
    assert world.recorded() == [("stack", "board", None), ("laptop", HOST, CONTAINER)]


def test_a_changed_laptop_restarts_alone(world: World):
    """Review Focus 3: `after` works one way: a changed laptop leaves the stack running."""
    shell = {"text": "ros2 launch stack.launch"}
    laptop = ["gateway", "--port", "8090"]
    demo = staged_shell_demo(shell, laptop)
    assert world.run(demo, "up").code == 0
    instance = world.instance
    laptop.append("--verbose")
    world.events.clear()
    result = world.run(demo, "up")
    assert result.code == 0, result.out + result.err
    assert result.lines == [
        "the part laptop changed since up started it: restarting it",
        "started the part laptop on this host",
        f"the demo is up: {PAGE}",
    ]
    assert world.events == ["docker stop", "docker run"]
    assert world.instance == instance and len(world.started) == 1


def test_the_laptop_ending_while_up_waits_for_the_stack_fails_up_at_once(world: World):
    """The gateway exits after its start while up waits for the stack's control node: up fails
    at once naming the laptop, not at the stack's timeout, and stops both."""
    world.never_ready = ("control",)
    host = world.host()

    def sleep(seconds: float) -> None:
        world.clock.sleep(seconds)
        if world.events == ["start stack", "docker run"]:
            world.docker.containers[CONTAINER].running = False

    host.sleep = sleep
    result = world.run(staged_demo(), "up", host=host)
    assert result.code == 5, result.out + result.err
    assert "the part laptop ended while starting; its last lines:" in result.err
    assert result.err.endswith("demo.py: up failed (./demo.py logs laptop)\n")
    assert "stopping what this up started: laptop, stack" in result.err
    assert world.clock.slept < 300
    assert world.events == ["start stack", "docker run", "docker stop", "stop stack (-INT)"]


def test_the_stacks_ready_wait_counts_from_its_start_not_from_the_laptops(world: World):
    """The planner says it is ready 20 s in, the control never: the stack's ready wait after the
    laptop's start still ends 300 s after the stack's start, not 300 s after its started wait."""
    world.never_ready = ("planner", "control")
    host = world.host()
    waited = []  # the clock at each sleep of up's waits, before the roll-back's stops

    def sleep(seconds: float) -> None:
        world.clock.sleep(seconds)
        if world.clock.slept >= 20 and not said(world, PLANNER_READY):
            world.say(PLANNER_READY)
        if "docker stop" not in world.events:
            waited.append(world.clock.slept)

    host.sleep = sleep
    result = world.run(staged_demo(), "up", host=host)
    assert result.code == 5, result.out + result.err
    assert result.err == (
        "stopping what this up started: laptop, stack\n"
        "demo.py: the part stack gave no result in 300 s (waiting for the nodes control): "
        "./demo.py logs stack\n"
    )
    assert world.events == ["start stack", "docker run", "docker stop", "stop stack (-INT)"]
    assert waited[-1] == 300  # not 300 s plus the ~23 s of its started wait
    assert "  waiting for stack: the nodes planner (15 s)" in result.lines  # the started wait
    assert "  waiting for stack: the nodes control (30 s)" in result.lines  # counted on


def test_the_stack_ending_while_up_waits_for_the_laptop_fails_up_at_once(world: World):
    """The stack's processes vanish while up waits for the gateway's answer: the laptop's wait,
    watching the stack, fails up at once naming the stack."""
    host = world.host()
    host.http_status = lambda url: None  # the gateway never answers

    def sleep(seconds: float) -> None:
        world.clock.sleep(seconds)
        if "docker run" in world.events and world.clock.slept >= 10:
            world.processes, world.instance = {}, None

    host.sleep = sleep
    result = world.run(staged_demo(), "up", host=host)
    assert result.code == 5, result.out + result.err
    assert "the part stack ended while starting; its last lines:" in result.err
    assert result.err.endswith("demo.py: up failed (./demo.py logs stack)\n")
    assert "stopping what this up started: laptop, stack" in result.err
    assert world.clock.slept < 20
    assert world.events[:3] == ["start stack", "docker run", "docker stop"]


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


def page_host_demo(host) -> Demo:
    return Demo(
        "web",
        parts=[Part("web", HOST, Command("serve"))],
        page=Page("web", 8091, path="/ui", host=host),
        settings={"bind": "127.0.0.1"},
        steps=[],
    )


def test_page_host_fixed(tmp_path: Path):
    ctx = make_context(page_host_demo("viewer.example"), tmp_path / "ctx")
    assert ctx.page_url == "http://viewer.example:8091/ui"
    v6 = make_context(page_host_demo("fe80::1"), tmp_path / "v6")
    assert v6.page_url == "http://[fe80::1]:8091/ui"


def test_page_host_from_context(tmp_path: Path):
    def reached_at(ctx):
        return "localhost" if ctx.settings["bind"] == "127.0.0.1" else ctx.host_address

    demo = page_host_demo(reached_at)
    loopback = make_context(demo, tmp_path / "loopback")
    assert loopback.page_url == "http://localhost:8091/ui"
    everywhere = make_context(demo, tmp_path / "all", settings={"bind": "0.0.0.0"})
    everywhere.__dict__["host_address"] = HOST_IP  # what the pairing would say
    assert everywhere.page_url == f"http://{HOST_IP}:8091/ui"


def test_page_host_default_unchanged(tmp_path: Path):
    ctx = make_context(page_host_demo(None), tmp_path / "ctx")
    assert ctx.page_url == "http://localhost:8091/ui"


@pytest.mark.parametrize("host", ["a b", "", 8, "http://x"])
def test_a_page_host_that_is_no_address_is_refused(host):
    with pytest.raises(ValueError, match="the page's host"):
        Page("web", 8091, host=host)


@pytest.mark.parametrize("gives", ["", 8, "a b"])
def test_a_page_host_function_giving_no_address_is_a_demo_bug(tmp_path: Path, gives):
    ctx = make_context(page_host_demo(lambda ctx: gives), tmp_path / "ctx")
    with pytest.raises(StepFailed, match="the page's host is a host name or address"):
        assert ctx.page_url


def test_a_page_host_function_that_raises_is_one_line(tmp_path: Path):
    ctx = make_context(page_host_demo(lambda ctx: ctx.settings["nope"]), tmp_path / "ctx")
    with pytest.raises(StepFailed, match="the demo's page's host: KeyError"):
        assert ctx.page_url


def test_a_failing_page_host_function_fails_up_before_anything_starts(world: World):
    """up renders the page's host with its port, before it starts or records anything: a
    mistake in it is one line and exit 1, not a traceback after every part has started."""
    laptop, stack = stack_demo().parts
    for host, err in (
        (lambda ctx: ctx.settings["nope"], "the demo's page's host: KeyError: 'nope'"),
        (lambda ctx: "a b", "the page's host is a host name or address, not 'a b': fix it in"),
    ):
        demo = Demo(
            "stack-demo", parts=[laptop, stack], page=Page("laptop", 8090, host=host), steps=[]
        )
        result = world.run(demo, "up")
        assert result.code == 1
        assert result.err.startswith(f"demo.py: {err}") and result.err.count("\n") == 1
        assert world.events == [] and world.started == [] and not world.up_file.exists()


def test_the_page_health_asks_the_parts_own_machine_whatever_its_host(tmp_path: Path):
    """`host` changes only the page as a person reaches it: the health check of up and status
    still asks the page's part on its own machine (here the board)."""
    asked = []

    def fetch(url: str, **options: str) -> str:
        asked.append(url)
        return '{"instance": "i", "ready": true}'

    demo = Demo(
        "web",
        parts=[Part("web", "board", Command("serve"), ready=(PageHealth(),))],
        page=Page("web", 8091, path="/ui", host="viewer.example"),
        steps=[],
    )
    ctx = make_context(demo, tmp_path / "web", fetch=fetch)
    assert ctx.page_url == "http://viewer.example:8091/ui"
    assert ctx.page_health("i") == "ready"
    assert asked == ["http://192.0.2.10:8091/api/health"]
