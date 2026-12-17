"""selftest: up, the demo's checks over a window, and the library's check that every part stayed up.

The demo is the stack demo of tests/stack_world.py: a container on the host serving the page and a
supervised stack on the board; the board's clock is the host's test clock plus EPOCH.
"""

from __future__ import annotations

import json
import re
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import pytest
from fakes import Call
from stack_world import CONTAINER, EPOCH, PAGE, TARGET, Run, World, stack_demo

from sima_demo import Command, Context, Demo, Page, Part, Result, Window
from sima_demo.cli import UsageError, parse
from sima_demo.remote import Completed
from sima_demo.selftest import selftest_check
from sima_demo.state import StateError, checkout_lock, load_up
from sima_demo.testing import Clock


@pytest.fixture
def world(tmp_path: Path) -> World:
    return World(tmp_path)


UP_LINES = [
    "started the part laptop on this host",
    "started the part stack on 192.0.2.68",
    f"the demo is up: {PAGE}",
]


def cells(line: str) -> list[str]:
    """A row of the results table: its cells, which two spaces or more separate."""
    return re.split(r"  +", line.strip())


def table(lines: list[str]) -> list[list[str]]:
    """The results table of selftest's output: the rows between its start and its verdict."""
    start = lines.index(next(line for line in lines if line.startswith("selftest: measuring")))
    return [cells(line) for line in lines[start + 1 : -1]]


def with_stack(demo: Demo, **changes) -> Demo:
    """The stack demo with its board part changed."""
    laptop, stack = demo.parts
    return Demo(
        "stack-demo",
        parts=[laptop, replace(stack, **changes)],
        page=Page("laptop", 8090),
        settings={"rate": "10"},
        steps=[],
        selftest=demo.selftest,
    )


def passing(ctx: Context, window: Window) -> list[Result]:
    window.wait_end()
    return [Result("latency", "20 ms", "<= 100 ms", True)]


def still_up(world: World) -> bool:
    return bool(world.processes) and world.docker.containers[CONTAINER].running


# --- the run --------------------------------------------------------------------------------------


def test_selftest_runs_up_then_checks_and_passes(world: World):
    seen = {}
    opened = []  # the host's test clock when selftest read the board's: the window's start

    def board_date(call: Call) -> Completed:
        opened.append(world.clock.now)
        return Completed(0, f"{world.now}.250000000\n", "")

    def latency(ctx: Context, window: Window) -> list[Result]:
        seen.update(
            board=ctx.board.host,
            duration_s=window.duration_s,
            host_start=window.host_start,
            board_start=dict(window.board_start),
        )
        window.wait_end()
        seen["ended"] = world.clock.now
        return [Result("latency", "20 ms", "<= 100 ms", True)]

    world.fake.on("date +%s.%N", respond=board_date)
    result = world.run(stack_demo(selftest=[latency]), "selftest", "--duration", "5")
    assert result.code == 0, result.out + result.err
    assert result.lines == [
        *UP_LINES,
        "selftest: measuring for 5 s",
        "ok    latency           20 ms       <= 100 ms",
        "ok    laptop stayed up  0 restarts  <= 0",
        "ok    stack stayed up   0 restarts  <= 0",
        "selftest: PASS",
    ]
    [start] = opened
    assert seen["board"] == "192.0.2.68" and seen["duration_s"] == 5
    assert seen["board_start"] == {"board": EPOCH + start + 0.25}
    assert abs(seen["host_start"] - time.time()) < 60  # the host's clock, in epoch seconds
    assert seen["ended"] >= start + 5  # selftest's own wait may move the clock on as well
    assert still_up(world) and world.up_file.exists()


def test_a_failing_result_fails_with_exit_1_and_keeps_the_demo_up(world: World):
    def slow(ctx: Context, window: Window) -> list[Result]:
        return [Result("latency", "250 ms", "<= 100 ms", False, "p99 of 40 frames")]

    result = world.run(stack_demo(selftest=[slow]), "selftest", "--duration", "5")
    assert result.code == 1, result.out + result.err
    assert table(result.lines) == [
        ["FAIL", "latency", "250 ms", "<= 100 ms", "p99 of 40 frames"],
        ["ok", "laptop stayed up", "0 restarts", "<= 0"],
        ["ok", "stack stayed up", "0 restarts", "<= 0"],
    ]
    assert result.lines[-1] == "selftest: FAIL" and result.err == ""
    assert still_up(world) and world.events == ["docker run", "start stack"]
    assert load_up(world.up_file).parts  # the record stays: down stops it


def test_a_check_that_raises_is_a_failed_result(world: World):
    def broken(ctx: Context, window: Window) -> list[Result]:
        raise RuntimeError("no frames\nfrom the stream")

    def unlisted(ctx: Context, window: Window) -> Result:
        return Result("fps", "30", ">= 25", True)  # not in a list

    demo = stack_demo(selftest=[broken, passing, unlisted])
    result = world.run(demo, "selftest", "--duration", "5")
    assert result.code == 1, result.out + result.err
    assert table(result.lines)[:3] == [
        ["FAIL", "broken", "error", "RuntimeError: no frames"],
        ["ok", "latency", "20 ms", "<= 100 ms"],
        [
            "FAIL",
            "unlisted",
            "error",
            "returned Result(name='fps', value='30', limit='>= 25', ok=True, detail=''), not a "
            "list of Result",
        ],
    ]


def test_checks_run_concurrently_over_the_window(world: World):
    second_ran = threading.Event()

    def first(ctx: Context, window: Window) -> list[Result]:
        if not second_ran.wait(timeout=10):  # one after the other, it would wait in vain
            raise TimeoutError("the second check did not run meanwhile")
        return [Result("first", "1", "", True)]

    def second(ctx: Context, window: Window) -> list[Result]:
        second_ran.set()
        return [Result("second", "2", "", True)]

    result = world.run(stack_demo(selftest=[first, second]), "selftest", "--duration", "5")
    assert result.code == 0, result.out + result.err
    assert [row[1] for row in table(result.lines)][:2] == ["first", "second"]  # as declared


def test_demo_without_checks_gets_the_librarys_check(world: World):
    result = world.run(stack_demo(), "selftest")
    assert result.code == 0, result.out + result.err
    assert result.lines == [
        *UP_LINES,
        "selftest: measuring for 60 s",
        "ok    laptop stayed up  0 restarts  <= 0",
        "ok    stack stayed up   0 restarts  <= 0",
        "selftest: PASS",
    ]
    assert world.clock.slept >= 60


def test_selftest_of_a_demo_that_is_up_keeps_it_running(world: World):
    demo = stack_demo()
    assert world.run(demo, "up").code == 0
    instance = load_up(world.up_file).instance
    world.events.clear()
    result = world.run(demo, "selftest", "--duration", "5")
    assert result.code == 0, result.out + result.err
    assert result.lines[0] == f"the demo is up: {PAGE}"
    assert world.events == [] and load_up(world.up_file).instance == instance


# --- the library's check --------------------------------------------------------------------------


def respawning(world: World):
    def respawn(ctx: Context, window: Window) -> list[Result]:
        world.respawn_planner()
        return []

    return respawn


def test_part_restarts_over_the_limit_fail_the_librarys_check(world: World):
    result = world.run(stack_demo(selftest=[respawning(world)]), "selftest", "--duration", "5")
    assert result.code == 1, result.out + result.err
    assert table(result.lines) == [
        ["ok", "laptop stayed up", "0 restarts", "<= 0"],
        ["FAIL", "stack stayed up", "1 restart", "<= 0"],
    ]
    assert result.lines[-1] == "selftest: FAIL"


def test_restarts_within_max_restarts_pass(world: World):
    demo = with_stack(stack_demo(selftest=[respawning(world)]), max_restarts=1)
    result = world.run(demo, "selftest", "--duration", "5")
    assert result.code == 0, result.out + result.err
    assert table(result.lines)[1] == ["ok", "stack stayed up", "1 restart", "<= 1"]


def test_a_crash_loop_fails_whatever_restarts_the_part_allows(world: World):
    def crash(ctx: Context, window: Window) -> list[Result]:
        for _ in range(3):
            world.say("[ERROR] [control-2]: process has died [pid 5002, exit code -11]")
        return []

    demo = with_stack(stack_demo(selftest=[crash]), max_restarts=100)
    result = world.run(demo, "selftest", "--duration", "5")
    assert result.code == 1, result.out + result.err
    assert table(result.lines)[1] == [
        "FAIL",
        "stack stayed up",
        "0 restarts",
        "<= 100",
        "crash loop: 3 process deaths in 60 s",
    ]


def test_a_node_not_ready_at_the_end_fails(world: World):
    def stall(ctx: Context, window: Window) -> list[Result]:
        del world.processes[5002]  # control's process is gone, nothing respawns it
        return []

    result = world.run(stack_demo(selftest=[stall]), "selftest", "--duration", "5")
    assert result.code == 1, result.out + result.err
    assert table(result.lines)[1] == [
        "FAIL",
        "stack stayed up",
        "0 restarts",
        "<= 0",
        "not ready at the end: control",
    ]


@pytest.mark.parametrize(
    ("change", "detail"),
    [
        (lambda container: setattr(container, "id", "e" * 64), "its container was replaced"),
        (lambda container: setattr(container, "running", False), "its container is not running"),
    ],
)
def test_a_container_that_did_not_stay_the_same_fails(world: World, change, detail: str):
    def replace_it(ctx: Context, window: Window) -> list[Result]:
        container = world.docker.containers[CONTAINER]
        container.restarts = 2  # Docker's count, reported as it is
        change(container)
        return []

    result = world.run(stack_demo(selftest=[replace_it]), "selftest", "--duration", "5")
    assert result.code == 1, result.out + result.err
    assert table(result.lines)[0] == ["FAIL", "laptop stayed up", "2 restarts", "<= 0", detail]


def test_a_part_without_log_lines_stays_up_with_the_same_processes(world: World):
    def plain(selftest) -> Demo:
        stack = Part("stack", "board", Command("source setup.bash && ros2 launch stack.launch"))
        laptop = stack_demo().parts[0]
        return Demo(
            "stack-demo",
            parts=[laptop, stack],
            page=Page("laptop", 8090),
            steps=[],
            selftest=selftest,
        )

    result = world.run(plain([]), "selftest", "--duration", "5")
    assert result.code == 0, result.out + result.err
    assert table(result.lines)[1] == ["ok", "stack stayed up", "0 restarts", "<= 0"]
    result = world.run(plain([respawning(world)]), "selftest", "--duration", "5")
    assert result.code == 1, result.out + result.err
    assert table(result.lines)[1] == [
        "FAIL",
        "stack stayed up",
        "restarted",
        "<= 0",
        "its processes changed",
    ]


def test_a_board_that_stops_answering_in_the_window_is_exit_4(world: World):
    def silence(ctx: Context, window: Window) -> list[Result]:
        world.fake.unreachable = True
        return []

    result = world.run(stack_demo(selftest=[silence]), "selftest", "--duration", "5")
    assert result.code == 4, result.out + result.err
    assert table(result.lines) == [
        ["ok", "laptop stayed up", "0 restarts", "<= 0"],
        ["FAIL", "stack stayed up", "unknown", "<= 0", "the board does not answer at 192.0.2.68"],
    ]
    assert result.lines[-1] == "selftest: FAIL"
    assert (world.checkout / ".demo" / "selftest.json").exists()


# --- up, the lock, the record ---------------------------------------------------------------------


def selftest_json(world: World) -> dict:
    return json.loads((world.checkout / ".demo" / "selftest.json").read_text())


def failed_up(world: World, breaking: Callable[[], None], *args: str) -> tuple[Run, list[Window]]:
    """A selftest after a passing one (whose selftest.json must not survive) whose up fails, as
    `breaking` makes it."""
    assert world.run(stack_demo(), "selftest", "--duration", "5").code == 0
    assert selftest_json(world)["pass"] is True
    assert world.run(stack_demo(), "down").code == 0
    breaking()
    called = []

    def check(ctx: Context, window: Window) -> list[Result]:
        called.append(window)
        return []

    return world.run(stack_demo(selftest=[check]), "selftest", "--duration", "5", *args), called


def test_up_failure_exits_5_without_checks(world: World):
    result, called = failed_up(world, lambda: setattr(world, "crashes", True))
    assert result.code == 5, result.out + result.err
    assert result.err.endswith(
        "demo.py: up failed (./demo.py logs stack); selftest checked nothing\n"
    )
    assert called == [] and "selftest: measuring" not in result.out
    written = selftest_json(world)
    assert written["pass"] is False and written["results"] == []
    assert written["error"] == "up failed (./demo.py logs stack); selftest checked nothing"


@pytest.mark.parametrize(
    ("failure", "code", "says"),
    [
        ("no image", 1, "the part laptop's image stack/laptop:1 is not on this host"),
        ("silent board", 4, "could not start the part stack on 192.0.2.68"),
        ("unknown setting", 2, "NOWHERE"),
    ],
)
def test_up_failure_keeps_ups_exit_code(world: World, failure: str, code: int, says: str):
    breaking, args = {
        "no image": (world.docker.images.clear, ()),
        "silent board": (lambda: setattr(world, "drops_at_start", True), ()),
        "unknown setting": (lambda: None, ("--set", "NOWHERE=1")),
    }[failure]
    result, called = failed_up(world, breaking, *args)
    assert result.code == code, result.out + result.err
    assert says in result.err and "; selftest checked nothing" in result.err
    assert called == []
    written = selftest_json(world)
    assert written["pass"] is False and written["results"] == [] and says in written["error"]


@pytest.mark.parametrize(
    ("args", "hint"),
    [
        (("--set", "NOWHERE=1"), True),  # a usage error, as up says it
        (("--setup", "nowhere"), True),
        (("--board", "sima@bad host"), False),  # a configuration error: no hint
    ],
)
def test_selftests_own_usage_errors_keep_the_help_hint(
    world: World, args: tuple[str, ...], hint: bool
):
    (world.checkout / "setups.toml").write_text(SETUPS)
    result = world.run(stack_demo(), "selftest", "--duration", "5", *args)
    up = world.run(stack_demo(), "up", *args)
    assert result.code == up.code == 2, result.out + result.err
    [line] = result.err.splitlines()
    assert "; selftest checked nothing" in line
    assert line.endswith(" (./demo.py --help)") == hint == up.err.rstrip().endswith("--help)")


def test_a_check_that_never_returns_is_a_failed_result(world: World, monkeypatch):
    monkeypatch.setattr("sima_demo.selftest.CHECK_GRACE_S", 0.2)
    never = threading.Event()

    def stuck(ctx: Context, window: Window) -> list[Result]:
        never.wait()
        return []

    try:
        result = world.run(stack_demo(selftest=[stuck, passing]), "selftest", "--duration", "5")
    finally:
        never.set()  # lets the thread the test left behind end
    assert result.code == 1, result.out + result.err
    assert table(result.lines)[:2] == [
        ["FAIL", "stuck", "error", "did not return within 0.2 s of the window's end"],
        ["ok", "latency", "20 ms", "<= 100 ms"],
    ]
    assert selftest_json(world)["results"][0]["ok"] is False


def test_selftest_check_grace(world: World, monkeypatch):
    monkeypatch.setattr("sima_demo.selftest.CHECK_GRACE_S", 0.1)
    never = threading.Event()

    @selftest_check(grace_s=0.3)
    def late(ctx: Context, window: Window) -> list[Result]:
        time.sleep(0.2)  # past the default grace, within its own
        return [Result("late", "1", "", True)]

    def stuck(ctx: Context, window: Window) -> list[Result]:
        never.wait()
        return []

    try:
        result = world.run(stack_demo(selftest=[late, stuck]), "selftest", "--duration", "5")
    finally:
        never.set()
    rows = table(result.lines)[:2]
    assert rows[0] == ["ok", "late", "1"]
    assert rows[1] == ["FAIL", "stuck", "error", "did not return within 0.1 s of the window's end"]


@pytest.mark.parametrize("grace", [-1, "5", True, float("nan")])
def test_selftest_check_grace_is_a_number_of_seconds(grace):
    with pytest.raises(ValueError, match="grace_s"):
        selftest_check(grace_s=grace)


def test_ctrl_c_in_the_window_ends_selftest_at_once_and_frees_the_lock(world: World):
    never = threading.Event()

    def stuck(ctx: Context, window: Window) -> list[Result]:
        never.wait()
        return []

    host = world.host()

    def sleep(seconds: float) -> None:
        if seconds >= 30:  # the window's wait: up's polls are 1 s
            raise KeyboardInterrupt
        world.clock.sleep(seconds)

    host.sleep = sleep
    begun = time.monotonic()
    try:
        result = world.run(stack_demo(selftest=[stuck]), "selftest", "--duration", "30", host=host)
    finally:
        never.set()
    assert result.code == 130 and time.monotonic() - begun < 2
    assert result.err.endswith("demo.py: interrupted\n")
    with checkout_lock(world.checkout / ".demo"):
        pass
    written = selftest_json(world)
    assert written["pass"] is False and written["error"] == "interrupted"
    assert written["duration_s"] == 30.0 and written["results"] == []
    assert still_up(world)  # Ctrl-C stops selftest, not the demo


def test_selftest_holds_the_checkout_lock_for_the_run(world: World):
    def other_command(ctx: Context, window: Window) -> list[Result]:
        with (
            pytest.raises(StateError, match="another ./demo.py"),
            checkout_lock(world.checkout / ".demo"),
        ):
            pass
        return [Result("locked", "yes", "", True)]

    result = world.run(stack_demo(selftest=[other_command]), "selftest", "--duration", "5")
    assert result.code == 0, result.out + result.err
    with checkout_lock(world.checkout / ".demo"):
        result = world.run(stack_demo(), "selftest")
    assert result.code == 1 and "is running in this checkout" in result.err
    assert world.events == ["docker run", "start stack"]  # only the first selftest's up


def test_selftest_json_is_written(world: World):
    def slow(ctx: Context, window: Window) -> list[Result]:
        return [Result("latency", "250 ms", "<= 100 ms", False, "p99")]

    assert world.run(stack_demo(selftest=[slow]), "selftest", "--duration", "5").code == 1
    written = json.loads((world.checkout / ".demo" / "selftest.json").read_text())
    assert re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d[+-]\d\d:\d\d", written.pop("started"))
    assert written == {
        "duration_s": 5.0,
        "setup": None,
        "pass": False,
        "error": None,
        "results": [
            {
                "name": "latency",
                "value": "250 ms",
                "limit": "<= 100 ms",
                "ok": False,
                "detail": "p99",
            },
            {
                "name": "laptop stayed up",
                "value": "0 restarts",
                "limit": "<= 0",
                "ok": True,
                "detail": "",
            },
            {
                "name": "stack stayed up",
                "value": "0 restarts",
                "limit": "<= 0",
                "ok": True,
                "detail": "",
            },
        ],
    }
    assert isinstance(written["duration_s"], float)
    assert world.run(stack_demo(selftest=[passing]), "selftest", "--duration", "5").code == 0
    assert selftest_json(world)["pass"] is True


def test_window_board_start_none_when_the_clock_is_unreadable(world: World):
    seen = []

    def check(ctx: Context, window: Window) -> list[Result]:
        seen.append(dict(window.board_start))
        return []

    world.fake.on("date +%s.%N", returncode=1, stderr="date: not found\n")
    result = world.run(stack_demo(selftest=[check]), "selftest", "--duration", "5")
    assert result.code == 0, result.out + result.err
    assert seen == [{"board": None}]


# --- which setup and boards it acts on -----------------------------------------------------------

SETUPS = f"""default = "lab"

[setups.lab]
label = "the lab"
roles = {{ board = "{TARGET}" }}

[setups.bench]
label = "the bench, the same board"
roles = {{ board = "{TARGET}" }}
"""


def up_on_bench(world: World) -> Path:
    """The demo up with the setup bench, which is not the setups file's default."""
    setups = world.checkout / "setups.toml"
    setups.write_text(SETUPS)
    assert world.run(stack_demo(), "up", "--setup", "bench").code == 0
    world.events.clear()
    return setups


def test_plain_selftest_measures_the_setup_up_used(world: World):
    up_on_bench(world)
    result = world.run(stack_demo(selftest=[passing]), "selftest", "--duration", "5")
    assert result.code == 0, result.out + result.err
    assert world.events == []  # both parts kept: up on the recorded setup and board
    assert selftest_json(world)["setup"] == "bench"
    assert load_up(world.up_file).setup.name == "bench"


def test_plain_selftest_takes_the_recorded_setup_when_setups_toml_no_longer_has_it(world: World):
    setups = up_on_bench(world)
    setups.write_text(SETUPS.replace("[setups.bench]", "[setups.desk]"))
    result = world.run(stack_demo(selftest=[passing]), "selftest", "--duration", "5")
    assert result.code == 0, result.out + result.err
    assert world.events == [] and selftest_json(world)["setup"] == "bench"


def test_plain_selftest_reads_the_recorded_setup_again_from_setups_toml(world: World):
    setups = up_on_bench(world)
    setups.write_text(SETUPS.replace("the bench, the same board", "the bench, rewired"))
    result = world.run(stack_demo(selftest=[passing]), "selftest", "--duration", "5")
    assert result.code == 0, result.out + result.err
    assert load_up(world.up_file).setup.label == "the bench, rewired"


@pytest.mark.parametrize(
    ("args", "says"),
    [
        (("--setup", "lab"), "the demo is up with the setup bench: ./demo.py down first"),
        (("--board", "sima@192.0.2.69"), f"the demo is up on {TARGET}:22: ./demo.py down first"),
    ],
)
def test_selftest_with_a_setup_or_board_other_than_ups_is_refused_as_up(
    world: World, args: tuple[str, ...], says: str
):
    up_on_bench(world)
    result = world.run(stack_demo(selftest=[passing]), "selftest", "--duration", "5", *args)
    assert result.code == 1, result.out + result.err
    assert says in result.err and "selftest checked nothing" in result.err
    assert world.events == []


def test_selftest_with_ups_own_setup_given_runs(world: World):
    up_on_bench(world)
    result = world.run(stack_demo(selftest=[passing]), "selftest", "--setup", "bench")
    assert result.code == 0, result.out + result.err
    assert world.events == [] and selftest_json(world)["setup"] == "bench"


# --- the command line and the demo's declaration --------------------------------------------------


def test_the_command_line_of_selftest():
    args = parse(["selftest", "--duration", "90", "--setup", "lab", "--board", "devkit"])
    assert (args.duration, args.setup, args.boards) == (90, "lab", ((None, "devkit"),))
    assert parse(["selftest", "--duration=2.5", "--set", "rate=5"]).settings == (("rate", "5"),)
    assert parse(["selftest"]).duration is None
    for argv in (
        ["selftest", "--duration"],
        ["selftest", "--duration", "0"],
        ["selftest", "--duration", "-1"],
        ["selftest", "--duration", "soon"],
        ["selftest", "--duration", "inf"],
        ["selftest", "--duration", "nan"],
        ["up", "--duration", "5"],
        ["selftest", "--check"],
    ):
        with pytest.raises(UsageError):
            parse(argv)


def test_wait_end_waits_from_the_windows_start_and_not_after_its_end():
    clock = Clock(100)
    window = Window(5, 1_700_000_000.0, {}, clock=clock, sleep=clock.sleep, begun=99)
    window.wait_end()
    assert clock.now == 104  # 5 s from when it began, not from when it was made
    window.wait_end()
    assert clock.now == 104 and clock.slept == 4


def test_a_check_that_exits_is_a_failed_result(world: World):
    def exits(ctx: Context, window: Window) -> list[Result]:
        sys.exit("no frames")

    result = world.run(stack_demo(selftest=[exits]), "selftest", "--duration", "5")
    assert result.code == 1, result.out + result.err
    assert table(result.lines)[0] == ["FAIL", "exits", "error", "SystemExit: no frames"]


@pytest.mark.parametrize("selftest", [passing, ["passing"], "passing"])
def test_selftest_is_a_list_of_functions(selftest):
    with pytest.raises(ValueError, match="selftest"):
        stack_demo(selftest=selftest)


@pytest.mark.parametrize(
    "fields",
    [
        (1, "v", "l", True),
        ("n", 20, "l", True),
        ("n", "v", "l", "yes"),
        ("n", "v", "l", True, None),
    ],
)
def test_a_result_is_text_and_a_verdict(fields):
    with pytest.raises(ValueError, match="Result"):
        Result(*fields)
