"""Parts: what `up` starts, where it runs, and how it is found and stopped."""

from __future__ import annotations

import itertools
import os
import re
import shlex
import subprocess
import time
from pathlib import Path

import pytest
from test_safety import SHELLS, run_board_command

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
    PythonApp,
    ReadyCheck,
    Stop,
)
from sima_demo.boards import Board
from sima_demo.context import Layout
from sima_demo.parts import (
    environ_search_command,
    kill_targets,
    parse_environ_search,
    part_pids,
    start_command,
    stop_part,
)
from sima_demo.remote import BoardUnreachable, Completed, Remote
from sima_demo.safety import board_folder_command
from sima_demo.state import StateError
from sima_demo.steps import StepFailed
from sima_demo.testing import BOARD_ADDRESS, Clock, FakeBoard, make_context

INSTANCE = "1700000000-42-7"
STARTED = "2026-12-15T10:00:00+01:00"  # the up's start, as its record has it
WAIT_FOR_LOG_S = 10
_RUNS = itertools.count()


def board_shell(fake: FakeBoard) -> Remote:
    return Remote(Board(host=BOARD_ADDRESS), fake)


def web_part(**overrides) -> Part:
    return Part("web", "board", Command("serve"), **overrides)


def copy_context(demo: Demo, tmp_path: Path):
    """A context of the demo's first role whose board folder is `tmp_path/board` (copy mode),
    there as setup leaves it."""
    ctx = make_context(demo, tmp_path / "checkout")
    ctx.layout = Layout.copy(str(tmp_path / "board"))
    (tmp_path / "board").mkdir(exist_ok=True)
    return ctx


class LocalShell:
    """This machine's shell, for the processes a test started here."""

    def run(self, cmd: str, *, check: bool = True, input: bytes | None = None) -> Completed:
        done = subprocess.run(["sh", "-c", cmd], capture_output=True, text=True, check=check)
        return Completed(done.returncode, done.stdout, done.stderr)


def local_instance() -> str:
    """A mark of its own for each part a test starts here."""
    return f"{int(time.time())}-{os.getpid()}-{next(_RUNS)}"


def run_detached(text: str, cwd: Path) -> None:
    """Run a start command as the board's login shell would: it returns once the part runs
    detached."""
    subprocess.run(["sh", "-c", text], cwd=cwd, check=True, timeout=WAIT_FOR_LOG_S)


def wait_gone(instance: str, part: str) -> None:
    """Wait until the part a test started here has ended by itself; fail when it has not."""
    deadline = time.monotonic() + WAIT_FOR_LOG_S
    while part_pids(LocalShell(), instance, part):
        if time.monotonic() > deadline:
            raise AssertionError(f"the part {part} still runs after {WAIT_FOR_LOG_S} s")
        time.sleep(0.05)


def wait_for(path: Path, lines: int) -> list[str]:
    """`path`'s lines once it has `lines` complete lines (a detached part writes it)."""
    deadline = time.monotonic() + WAIT_FOR_LOG_S
    while time.monotonic() < deadline:
        if path.is_file() and (text := path.read_text()).count("\n") >= lines:
            return text.splitlines()
        time.sleep(0.05)
    raise AssertionError(f"{path} did not get {lines} lines in {WAIT_FOR_LOG_S} s")


# --- the model and Demo's checks -----------------------------------------------------------------


def test_app_shorthand_is_one_python_app_part_with_the_page():
    demo = Demo(
        "cats",
        "cat_app",
        steps=[],
        page_port=9000,
        page_cert="tls/cert.pem",
        up_timeout_s=240,
        stop_timeout_s=10,
        roles=("stage0", "stage1"),
    )
    assert demo.parts == (
        Part(
            "app",
            "stage0",
            PythonApp("cat_app"),
            ready=(PageHealth(),),
            timeout_s=240,
            stop=Stop((("TERM", 10),)),
        ),
    )
    assert demo.page == Page("app", 9000, "tls/cert.pem")
    assert (demo.app, demo.page_port, demo.page_cert) == ("cat_app", 9000, "tls/cert.pem")
    assert (demo.up_timeout_s, demo.stop_timeout_s, demo.checkout) == (240, 10, True)


def test_app_shorthand_takes_a_timeout_in_fractional_seconds():
    demo = Demo("cats", "cat_app", steps=[], up_timeout_s=240.0, stop_timeout_s=7.5)
    assert (demo.parts[0].timeout_s, demo.parts[0].stop) == (240.0, Stop((("TERM", 7.5),)))


def test_app_shorthand_keeps_the_v0_2_defaults():
    demo = Demo("cats", "cat_app", steps=[])
    assert (demo.up_timeout_s, demo.stop_timeout_s, demo.settings) == (120, 30, {})
    assert demo.page == Page("app", 8090)
    assert demo.parts[0].stop == Stop()


def test_parts_and_app_together_are_refused():
    with pytest.raises(ValueError, match="either app or parts"):
        Demo("cats", "cat_app", parts=[web_part()], steps=[])
    with pytest.raises(ValueError, match="either app or parts"):
        Demo("cats", steps=[])


@pytest.mark.parametrize(
    "option", [{"page_port": 9000}, {"page_cert": "tls/cert.pem"}, {"up_timeout_s": 60}]
)
def test_app_only_options_with_parts_are_refused(option):
    with pytest.raises(ValueError, match="describes the app"):
        Demo("cats", parts=[web_part()], steps=[], **option)


def test_a_page_with_the_app_shorthand_is_refused():
    with pytest.raises(ValueError, match="page_port"):
        Demo("cats", "cat_app", page=Page("app", 9000), steps=[])


def test_a_demo_of_parts():
    parts = [
        Part("web", HOST, Container("nginx", ["nginx"])),
        Part("node", "board", Command("serve"), ready=(Http(8080),)),
    ]
    demo = Demo("cats", parts=parts, page=Page("web", 8090), steps=[])
    assert demo.parts == tuple(parts)
    assert demo.app is None
    assert (demo.page_port, demo.page_cert) == (8090, None)


def test_container_on_a_board_is_refused():
    with pytest.raises(ValueError, match="container.*host"):
        Demo("cats", parts=[Part("web", "board", Container("nginx", ["nginx"]))], steps=[])


def test_unknown_role_in_where_is_refused():
    with pytest.raises(ValueError, match="'stage9'.*board, host"):
        Demo("cats", parts=[Part("web", "stage9", Command("serve"))], steps=[])


def test_duplicate_part_names_are_refused():
    with pytest.raises(ValueError, match="two parts named web"):
        Demo("cats", parts=[web_part(), web_part()], steps=[])


def test_a_python_app_needs_the_checkout_on_a_board():
    app = Part("app", "board", PythonApp("cat_app"))
    with pytest.raises(ValueError, match="checkout=False"):
        Demo("cats", parts=[app], checkout=False, steps=[])
    with pytest.raises(ValueError, match="runs on a board"):
        Demo("cats", parts=[Part("app", HOST, PythonApp("cat_app"))], steps=[])
    assert Demo("cats", parts=[web_part()], checkout=False, steps=[]).checkout is False


def test_page_health_only_on_the_page_part():
    with pytest.raises(ValueError, match="PageHealth.*not the page's"):
        Demo("cats", parts=[web_part(ready=(PageHealth(),))], steps=[])
    with pytest.raises(ValueError, match="PageHealth.*not the page's"):
        Demo(
            "cats",
            parts=[web_part(ready=(PageHealth(),)), Part("ui", "board", Command("ui"))],
            page=Page("ui", 8090),
            steps=[],
        )


def test_an_unknown_page_part_is_refused():
    with pytest.raises(ValueError, match="page's part 'ui'"):
        Demo("cats", parts=[web_part()], page=Page("ui", 8090), steps=[])


@pytest.mark.parametrize(
    ("make", "message"),
    [
        (lambda: Part("Web", "board", Command("serve")), "not a part name"),
        (lambda: Part("setup", "board", Command("serve")), "not a part name"),
        (lambda: Part("web", "board", "serve"), "PythonApp, Command or Container"),
        (lambda: web_part(ready=(Http(0),)), "port"),
        (lambda: web_part(ready=[ReadyCheck(lambda ctx: None), "ready"]), "readiness"),
        (lambda: web_part(timeout_s=0), "timeout_s"),
        (lambda: web_part(timeout_s=float("inf")), "timeout_s"),
        (lambda: web_part(timeout_s=True), "timeout_s"),
        (lambda: web_part(max_restarts=-1), "max_restarts"),
        (lambda: Stop((("SIGTERM", 5),)), "signal"),
        (lambda: Stop((("TERM; reboot", 5),)), "signal"),
        (lambda: Stop((("TERM", -1),)), "wait"),
        (lambda: PythonApp("cat-app"), "module"),
        (lambda: Container("nginx", "nginx -g daemon"), "command"),
        (lambda: LogLines(()), "Node"),
        (lambda: LogLines((Node("planning", "planner", "ready("),)), "regex"),
        (lambda: Http(8080, "health"), "path"),
        (lambda: Page("web", 8090, "/etc/cert.pem"), "certificate"),
    ],
)
def test_a_mistake_in_a_part_is_refused(make, message):
    with pytest.raises(ValueError, match=message):
        make()


# --- starting -------------------------------------------------------------------------------------


def test_command_start_quotes_env_with_shell_text(tmp_path):
    value = "$(touch x); echo\n"
    demo = Demo("cats", parts=[web_part()], settings={"motto": "plain"}, steps=[])
    ctx = copy_context(demo, tmp_path)
    ctx.settings["motto"] = value  # as `--set motto=...` gives it
    part = Part(
        "web",
        "board",
        Command(lambda ctx: 'printf %s "$MOTTO" > motto.tmp && mv motto.tmp motto.txt'),
    )

    instance = local_instance()
    text = start_command(ctx, part, instance, {"MOTTO": ctx.settings["motto"]}, started=STARTED)

    assert f"MOTTO={shlex.quote(value)}" in text
    assert text.count("touch x") == 1  # only inside the quoted value
    run_detached(text, tmp_path)
    motto = tmp_path / "board" / "state" / "motto.txt"
    wait_for(motto, 1)  # the part moves it into place whole
    wait_gone(instance, "web")
    assert motto.read_text() == value  # the part got it as it is
    assert not [path for path in tmp_path.rglob("x")]  # and nothing ran it


def test_command_log_lines_carry_the_epoch(tmp_path):
    demo = Demo("cats", parts=[web_part()], steps=[])
    ctx = copy_context(demo, tmp_path)
    part = Part("web", "board", Command("echo one; printf two >&2"))
    before, instance = int(time.time()), local_instance()

    run_detached(start_command(ctx, part, instance, {}, started=STARTED), tmp_path)

    lines = wait_for(tmp_path / "board" / "state" / "logs" / "web.log", 2)
    wait_gone(instance, "web")
    stamped = [re.fullmatch(r"(\d+) (.*)", line) for line in lines]
    assert all(stamped), lines
    assert [match[2] for match in stamped] == ["one", "two"]
    assert all(before <= int(match[1]) <= time.time() for match in stamped)


def test_a_part_starts_with_sigint_not_ignored(tmp_path):
    ctx = copy_context(Demo("cats", parts=[web_part()], steps=[]), tmp_path)
    part = Part("web", "board", Command("grep SigIgn /proc/self/status"))
    instance = local_instance()

    run_detached(start_command(ctx, part, instance, {}, started=STARTED), tmp_path)

    [line] = wait_for(tmp_path / "board" / "state" / "logs" / "web.log", 1)
    wait_gone(instance, "web")
    ignored = re.fullmatch(r"\d+ SigIgn:\s+([0-9a-f]+)", line)
    assert ignored, line
    assert not int(ignored[1], 16) & 0x2  # SIGINT (2) reaches the part


def test_command_start_marks_the_part_and_runs_it_detached_in_the_state_folder(tmp_path):
    demo = Demo("cats", parts=[web_part()], page=Page("web", 8091), steps=[])
    ctx = copy_context(demo, tmp_path)
    state = str(tmp_path / "board" / "state")

    text = start_command(ctx, demo.parts[0], INSTANCE, {"CATS": "3"}, started=STARTED)

    logs = board_folder_command(f"{state}/logs", str(tmp_path / "board"), home=FakeBoard.home)
    assert text.startswith(f"{logs} || exit 1; cd {state} || exit 1; ")
    assert (
        f"env DEMO_INSTANCE={INSTANCE} DEMO_PART=web CATS=3 DEMO_PORT=8091 "
        f"DEMO_STATE_DIR={state} setsid -f nohup bash -c "
    ) in text
    assert text.endswith(f" >> {state}/logs/web.log 2>&1 < /dev/null")


@pytest.mark.parametrize("shell", SHELLS)
@pytest.mark.parametrize("kind", ["command", "python app"])
def test_a_part_whose_log_is_a_symlink_is_not_started(tmp_path, kind: str, shell: str):
    """`>>` would append through the symlink, out of the board folder: the start refuses
    before any redirect (the app's header line, the detached part's output). Run in tmp_path
    with `rm` recorded; the link points to a file outside and to a missing one there."""
    top = Path(os.path.realpath(tmp_path))
    if kind == "command":
        demo = Demo("cats", parts=[web_part()], page=Page("web", 8091), steps=[])
    else:
        demo = Demo("cats", "cat_app", steps=[], python="/opt/py/bin/python3")
        (top / "board" / "checkout" / "board").mkdir(parents=True)
    ctx = copy_context(demo, top)
    part = demo.parts[0]
    logs = top / "board" / "state" / "logs"
    logs.mkdir(parents=True)
    outside = top / "outside"
    outside.mkdir()
    (outside / "victim").write_text("keep me\n")
    log = logs / f"{part.name}.log"
    for target in (outside / "victim", outside / "made"):
        log.unlink(missing_ok=True)  # the test's own link, made just below
        log.symlink_to(target)
        text = start_command(ctx, part, INSTANCE, {}, started=STARTED)
        status, calls, stderr = run_board_command(
            top, text, str(top / "home"), top, deletes=0, tools=("mkdir",), shell=SHELLS[shell]
        )
        assert (status, calls) == (1, [])
        assert f"sima-demo: {log} is a symlink: not writing through it" in stderr
        assert sorted(os.listdir(outside)) == ["victim"]
        assert (outside / "victim").read_text() == "keep me\n"


def test_python_app_start_is_todays_app(tmp_path):
    demo = Demo("cats", "cat_app", steps=[], python="/opt/py/bin/python3")
    ctx = copy_context(demo, tmp_path)
    state, board = tmp_path / "board" / "state", tmp_path / "board"

    text = start_command(ctx, demo.parts[0], INSTANCE, {"CATS": "3"}, started=STARTED)

    assert f"cd {board}/checkout/board || exit 1; " in text
    assert text.endswith(
        f"env DEMO_INSTANCE={INSTANCE} DEMO_PART=app CATS=3 DEMO_PORT=8090 "
        f"DEMO_STATE_DIR={state} "
        f'PYTHONPATH={board}/lib"${{PYTHONPATH:+:$PYTHONPATH}}" '
        f"setsid -f nohup bash -c 'exec /opt/py/bin/python3 -u -m cat_app' "
        f">> {state}/logs/app.log 2>&1 < /dev/null"
    )


def test_a_host_command_logs_in_the_checkouts_host_folder(tmp_path):
    demo = Demo("cats", parts=[Part("bag", HOST, Command("play"))], steps=[])
    ctx = copy_context(demo, tmp_path)
    folder = tmp_path / "checkout" / ".demo" / "host"

    text = start_command(ctx, demo.parts[0], INSTANCE, {}, started=STARTED)

    assert f"cd {folder} || exit 1; " in text
    assert f">> {folder}/logs/bag.log 2>&1" in text


@pytest.mark.parametrize("mode", ["copy", "nfs", "none"])
def test_board_part_start_makes_logs_below_the_layout_root(tmp_path, mode: str):
    demo = Demo("cats", parts=[web_part()], steps=[])
    ctx = make_context(demo, tmp_path / "checkout")
    folder = str(tmp_path / "board")
    ctx.layout = {
        "copy": Layout.copy(folder),
        "nfs": Layout.nfs(str(tmp_path / "checkout")),
        "none": Layout.none(folder),
    }[mode]

    text = start_command(ctx, demo.parts[0], INSTANCE, {}, started=STARTED)

    logs = f"{ctx.layout.state_dir}/logs"
    made = board_folder_command(logs, ctx.layout.root, home=FakeBoard.home)
    assert text.startswith(f"{made} || exit 1; ")
    assert "mkdir -p" not in text


def host_checkout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    """A tmp home (the host user's, for the root checks) and a checkout in it."""
    home = Path(os.path.realpath(tmp_path)) / "home"
    checkout = home / "checkout"
    checkout.mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    return home, checkout


def test_host_part_start_makes_logs_below_the_checkout(tmp_path, monkeypatch):
    home, checkout = host_checkout(tmp_path, monkeypatch)
    demo = Demo("cats", parts=[Part("bag", HOST, Command("echo started"))], steps=[])
    ctx = make_context(demo, checkout)
    logs = checkout / ".demo" / "host" / "logs"
    instance = local_instance()

    text = start_command(ctx, demo.parts[0], instance, {}, started=STARTED)

    made = board_folder_command(str(logs), str(checkout), home=str(home))
    assert text.startswith(f"{made} || exit 1; ")
    run_detached(text, tmp_path)
    [line] = wait_for(logs / "bag.log", 1)
    wait_gone(instance, "bag")
    assert line.endswith(" started")


@pytest.mark.parametrize("linked", [".demo", ".demo/host"])
def test_host_part_start_makes_nothing_through_a_symlinked_state_folder(
    tmp_path, monkeypatch, linked: str
):
    """The start is refused before it starts anything: no process, nothing made outside."""
    _, checkout = host_checkout(tmp_path, monkeypatch)
    outside = Path(os.path.realpath(tmp_path)) / "outside"
    outside.mkdir()
    (checkout / linked).parent.mkdir(parents=True, exist_ok=True)
    (checkout / linked).symlink_to(outside)
    demo = Demo("cats", parts=[Part("bag", HOST, Command("echo started"))], steps=[])
    ctx = make_context(demo, checkout)

    text = start_command(ctx, demo.parts[0], local_instance(), {}, started=STARTED)
    done = subprocess.run(["sh", "-c", text], capture_output=True, text=True, check=False)

    assert done.returncode == 1
    assert f"sima-demo: {checkout}/{linked} on the board is a symlink or inside one" in done.stderr
    assert os.listdir(outside) == []


def test_a_shell_function_that_gives_no_text_is_a_step_failure_naming_the_part(tmp_path):
    ctx = copy_context(Demo("cats", parts=[web_part()], steps=[]), tmp_path)
    part = Part("web", "board", Command(lambda ctx: ["serve"]))
    with pytest.raises(StepFailed, match="part web's shell gave a list, not a bash text"):
        start_command(ctx, part, INSTANCE, {}, started=STARTED)


@pytest.mark.parametrize("name", ["DEMO_PART", "PYTHONPATH", "A B", "X=Y"])
def test_start_refuses_an_env_name_it_cannot_give(tmp_path, name):
    ctx = copy_context(Demo("cats", parts=[web_part()], steps=[]), tmp_path)
    with pytest.raises(ValueError, match="cannot set"):
        start_command(ctx, web_part(), INSTANCE, {name: "1"}, started=STARTED)


# --- finding --------------------------------------------------------------------------------------


def environs(*entries: tuple[int, str]) -> str:
    """What the board answers the search of a part's processes: one `file:variable` a line."""
    return "".join(f"/proc/{pid}/environ:{variable}\n" for pid, variable in entries)


def test_the_environ_search_finds_whole_entries_of_the_processes_it_is_given(tmp_path):
    marked = subprocess.Popen(
        ["sleep", "30"], env={"PATH": os.environ["PATH"], "DEMO_X": f"a.b-{tmp_path.name}"}
    )
    try:
        entry = f"DEMO_X=a\\.b-{tmp_path.name}"  # a basic regex: the dot is escaped
        search = environ_search_command(entry, pids='"$pid"')
        one = LocalShell().run(f"pid={marked.pid}; {search}")
        every = LocalShell().run(environ_search_command(entry)).stdout
        found = parse_environ_search(one.stdout, ("DEMO_X",), "the search")
        assert found == [(marked.pid, "DEMO_X", f"a.b-{tmp_path.name}")]
        assert parse_environ_search(every, ("DEMO_X",), "the search") == found
        assert LocalShell().run(environ_search_command("DEMO_X=a\\.b")).stdout == ""  # whole
    finally:
        marked.kill()
        marked.wait()


def test_part_pids_needs_instance_and_part():
    fake = FakeBoard()
    fake.on(
        "DEMO_INSTANCE=",
        stdout=environs(
            (101, f"DEMO_INSTANCE={INSTANCE}"),
            (101, "DEMO_PART=web"),
            (102, f"DEMO_INSTANCE={INSTANCE}"),
            (102, "DEMO_PART=bag"),
            (103, f"DEMO_INSTANCE={INSTANCE}"),
            (104, "DEMO_PART=web"),
        ),
    )
    assert part_pids(board_shell(fake), INSTANCE, "web") == [101]
    [search] = fake.remote_commands
    assert f"-e DEMO_INSTANCE={INSTANCE} " in search


def test_part_pids_of_a_v1_app_by_instance_alone():
    fake = FakeBoard()
    fake.on(
        "DEMO_INSTANCE=",
        stdout=environs(
            (101, f"DEMO_INSTANCE={INSTANCE}"),  # v0.2's app: no DEMO_PART
            (102, f"DEMO_INSTANCE={INSTANCE}"),
            (102, "DEMO_PART=app"),
            (103, f"DEMO_INSTANCE={INSTANCE}"),
            (103, "DEMO_PART=bag"),
        ),
    )
    assert part_pids(board_shell(fake), INSTANCE, "app") == [101, 102]
    assert part_pids(board_shell(fake), INSTANCE, "bag") == [103]


def test_no_output_from_the_search_means_no_processes():
    assert part_pids(board_shell(FakeBoard()), INSTANCE, "app") == []


def test_part_pids_refuses_an_instance_that_could_inject_a_command():
    fake = FakeBoard()
    for bad in ("", "a b", "x; reboot", "a$(id)", "a\nb", "a_b"):
        with pytest.raises(StateError):
            part_pids(board_shell(fake), bad, "app")
    assert fake.remote_commands == []


def test_part_pids_raises_when_the_board_does_not_answer():
    with pytest.raises(BoardUnreachable):
        part_pids(board_shell(FakeBoard(unreachable=True)), INSTANCE, "app")


def test_part_pids_refuses_an_answer_that_is_no_process_list():
    fake = FakeBoard()
    fake.on("DEMO_INSTANCE=", stdout="grep: unknown option\n")
    with pytest.raises(StateError, match="something else than"):
        part_pids(board_shell(fake), INSTANCE, "web")


# --- stopping -------------------------------------------------------------------------------------


def stopping_board(clock: Clock, *, gone_after: str | None = None):
    """A board where part `web` runs as process 4242 in group 4240 until `gone_after` is sent
    (never, by default); returns it and the kill commands with the time each was sent."""
    fake = FakeBoard()
    sent: list[tuple[str, float]] = []
    gone = False

    def search(call) -> Completed:
        alive = environs((4242, f"DEMO_INSTANCE={INSTANCE}"), (4242, "DEMO_PART=web"))
        return Completed(0, "" if gone else alive, "")

    def kill(call) -> Completed:
        nonlocal gone
        sent.append((call.remote, clock.now))
        gone = gone or (gone_after is not None and f"-{gone_after} " in call.remote)
        return Completed(0, "", "")

    fake.on("DEMO_INSTANCE=", respond=search)
    fake.on("/stat", stdout="4242 S 4240 4240 4240 0 -1 4194560\n")
    fake.on("kill -", respond=kill)
    return fake, sent


def test_stop_sends_each_signal_to_the_group_then_kill():
    clock = Clock()
    fake, sent = stopping_board(clock)
    part = web_part(stop=Stop((("INT", 10), ("TERM", 5))))

    left = stop_part(board_shell(fake), part, INSTANCE, clock=clock, sleep=clock.sleep)

    start = 1000.0
    assert sent == [
        ("kill -INT -4240", start),
        ("kill -TERM -4240", start + 10),
        ("kill -KILL -4240", start + 15),
    ]
    assert left == [4242]


def test_stop_ends_early_when_the_processes_are_gone():
    clock = Clock()
    fake, sent = stopping_board(clock, gone_after="TERM")

    left = stop_part(board_shell(fake), web_part(), INSTANCE, clock=clock, sleep=clock.sleep)

    assert left == []
    assert [command for command, _ in sent] == ["kill -TERM -4240"]
    assert clock.slept == 1


def test_stop_of_a_part_that_is_not_running_sends_nothing():
    clock = Clock()
    fake = FakeBoard()
    assert stop_part(board_shell(fake), web_part(), INSTANCE, clock=clock, sleep=clock.sleep) == []
    assert not [command for command in fake.remote_commands if "kill" in command]


def test_kill_targets_never_name_init_or_every_process():
    stats = "101 S 1 100 100\n102 S 1 1 1\n103 S 1 0 0\n104 S 1 104 104\n"
    assert kill_targets([101, 102, 103, 104, 105], stats) == ["-100", "102", "103", "-104"]
    assert kill_targets([1], "1 S 0 1 1\n") == []
