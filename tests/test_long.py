"""Long board commands (`ctx.run_long`): started detached, followed, picked up again by the next
setup.

The board is a `LongBoard`, FakeBoard rules that play one long command: whether its wrapper runs,
its exit, taken and script files and its log; each look of setup's moves it on by one tick. The
tests at the end run the real commands on this machine's shell instead, in `tmp_path` only.
"""

from __future__ import annotations

import hashlib
import os
import re
import signal
import subprocess
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import pytest
from test_safety import SHELLS, run_board_command

from sima_demo import Command, Demo, Part
from sima_demo.boards import describe
from sima_demo.context import Context, Layout
from sima_demo.long_commands import (
    SIGNALLED,
    _Long,
    _signal_command,
    _start,
    _Wrapper,
    stop_long_commands,
)
from sima_demo.readiness import SECTION
from sima_demo.remote import Completed
from sima_demo.safety import folder_made
from sima_demo.steps import StepFailed
from sima_demo.testing import BOARD_ADDRESS, Call, FakeBoard, make_context

FOLDER = "/home/sima/sima-demo/cats"  # the demo's board folder (copy mode)
LOGS = f"{FOLDER}/state/logs"
SCRIPT = "colcon build --packages-up-to 'my pkg' && echo \"done: $HOME\""
HEADER = b"\n--- 2026-12-16T10:00:00+01:00: ./demo.py setup starts build\n"  # a start's log line
SUFFIXES = (
    ".exit",
    ".taken",
    ".script",
    ".pid",
    ".exit.partial",
    ".script.partial",
    ".pid.partial",
)
REMOVAL = f"rm -f -- {' '.join(f'{LOGS}/build{suffix}' for suffix in SUFFIXES)}"
REAL_LOGS = (
    f'{{ [ "$(CDPATH= cd -P {LOGS} 2>/dev/null && pwd -P)" = {LOGS} ] || '
    f"{{ printf '%s\\n' 'sima-demo: {LOGS} on the board is a symlink or inside one: not writing "
    "into it; make it a real folder on the board' >&2; false; }; }"
)
TAKE = f"{REAL_LOGS} && {{ mv -f -T -- {LOGS}/build.exit {LOGS}/build.taken 2>/dev/null || true; }}"


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def mark(demo: str, state: str) -> str:
    """The mark of the long command `build` of `demo` whose state folder is `state`."""
    return f"{demo}:build:{sha256(state)[:12]}"


MARK = f"DEMO_LONG={mark('cats', f'{FOLDER}/state')}"


def demo(name: str = "cats") -> Demo:
    return Demo(name, parts=[Part("web", "board", Command("serve"))], steps=[])


def context(fake: FakeBoard, tmp_path: Path) -> Context:
    ctx = make_context(demo(), tmp_path / "checkout", fake=fake)
    ctx.layout = Layout.copy(FOLDER)
    return ctx


@dataclass
class Tick:
    """What happens on the board before a look: lines appended to the log, the command ending
    with an exit status (`exit`) or without one (`gone`), the board going silent."""

    log: bytes = b""
    exit: int | None = None
    gone: bool = False
    silent: bool = False


@dataclass
class LongBoard:
    """The board of one long command `build` of the demo `cats`: `running` (its wrapper), `exit`
    and `taken` (the status in its exit or taken file, None: no file), `script` (the hash in its
    script file) and `log`. Each look with a log offset applies the next of `ticks` first. A
    start says `running` while the wrapper runs; `start_fails` (what the failed start left in
    the log) plays a wrapper that did not start. `starts` and `takes` count those commands."""

    fake: FakeBoard
    running: bool = False
    exit: int | None = None
    taken: int | None = None
    script: str | None = None
    log: bytes = b""
    ticks: list[Tick] = field(default_factory=list)
    start_fails: bytes | None = None
    starts: list[str] = field(default_factory=list)
    takes: int = 0

    def __post_init__(self) -> None:
        self.fake.on(TAKE, respond=self._take)
        self.fake.on(SECTION, respond=self.look)
        self.fake.on("flock -w", respond=self.start)

    def _take(self, call: Call) -> Completed:
        self.takes += 1
        if self.exit is not None:
            self.exit, self.taken = None, self.exit
        return Completed(0, "", "")

    def start(self, call: Call) -> Completed:
        assert REMOVAL in call.remote
        self.starts.append(call.remote)
        if self.running:
            return Completed(0, "running\n", "")
        self.exit = self.taken = None  # removed first
        [self.script] = re.findall(r"printf '%s\\n' ([0-9a-f]{64}) > ", call.remote)
        assert '"$(date +%FT%T%:z)" >> ' in call.remote  # the library's one log format
        self.log += HEADER
        size = len(self.log)
        if self.start_fails is not None:
            self.log += self.start_fails
            return Completed(0, "failed\n" + self.log.decode(), "")
        self.running = True
        return Completed(0, f"started {size}\n", "")

    def look(self, call: Call) -> Completed:
        since = re.search(r"tail -c \+(\d+) ", call.remote)
        if since is not None and self.ticks:
            tick = self.ticks.pop(0)
            self.log += tick.log
            if tick.exit is not None or tick.gone:
                self.running = False
                self.exit = tick.exit
            if tick.silent:
                self.fake.unreachable = True
        found = f"/proc/4242/environ:{MARK}" if self.running else ""
        files = [
            "" if value is None else f"{value}\n" for value in (self.exit, self.taken, self.script)
        ]
        content = b""
        if since is not None and len(self.log) > int(since[1]) - 1:
            content = self.log[int(since[1]) - 1 :]
        out = "".join(f"{part}\n{SECTION}\n" for part in [f"{found}\n", *files, len(self.log)])
        return Completed(0, out + content.decode(), "")


def printed(ctx: Context) -> list[str]:
    return ctx.host.stdout.getvalue().splitlines()


def setup_log(ctx: Context) -> str:
    return ctx.log_path("setup").read_text()


def test_long_command_starts_detached_with_its_mark(tmp_path):
    fake = FakeBoard()
    board = LongBoard(fake, ticks=[Tick(b"compiling\n"), Tick(b"linked\n", exit=0)])
    ctx = context(fake, tmp_path)

    ctx.run_long("build", SCRIPT, poll_s=5)

    [start] = board.starts
    assert f"env {MARK} setsid -f nohup bash -c " in start
    assert f">> {LOGS}/build.log 2>&1 < /dev/null 9>&-\n" in start  # without the lock
    assert f"{LOGS}/build.exit" in start
    assert f"printf '%s\\n' {sha256(SCRIPT)} > {LOGS}/build.script.partial" in start
    assert printed(ctx) == [
        f"started build on the board, where it runs on without this host ({LOGS}/build.log)"
    ]
    log = setup_log(ctx)
    assert "compiling\nlinked\n" in log  # the board's log, copied as it arrives
    assert "build: exit status 0" in log
    assert ctx.host.clock.slept == 5  # one poll between the two looks
    # the result is taken: the next run_long starts afresh
    assert fake.remote_commands[-1].startswith(TAKE)
    assert (board.exit, board.taken) == (None, 0)


def test_the_check_and_the_start_happen_under_the_lock(tmp_path):
    fake = FakeBoard()
    board = LongBoard(fake, exit=3, ticks=[Tick(b"ok\n", exit=0)])  # files of a run before
    ctx = context(fake, tmp_path)

    ctx.run_long("build", SCRIPT)

    [start] = board.starts
    assert "mkdir -p" not in start and f"mkdir -- {FOLDER} " not in start
    order = [
        f"{{ [ -e {FOLDER} ] || [ -L {FOLDER} ] || ",  # the demo's folder is not made
        folder_made(f"{FOLDER}/state"),
        f"{folder_made(LOGS)} && {REAL_LOGS} || exit 1",
        "flock -w 30 9",
        f"cat -- {LOGS}/build.pid",  # does its wrapper run?
        REMOVAL,  # the files of the run before, partial ones too
        f"> {LOGS}/build.script.partial",  # its new script, written
        "setsid -f nohup",
        f"9>> {LOGS}/build.lock",
    ]
    assert [start.index(text) for text in order] == sorted(start.index(text) for text in order)


def test_run_long_script_on_stdin(tmp_path):
    """The check-and-start goes to the board on ssh's stdin and carries the script in a
    here-document, written to `<name>.sh` under the lock; the wrapper runs that file. No
    argument holds the script, whatever its size."""
    fake = FakeBoard()
    board = LongBoard(fake, ticks=[Tick(b"done\n", exit=0)])
    ctx = context(fake, tmp_path)
    script = f"{SCRIPT}\n: {'x' * 500_000}\necho end"

    ctx.run_long("build", script)

    [call] = [call for call in fake.calls if "flock -w" in call.text]
    assert call.script is not None and call.argv[-1] == "bash -s"
    assert max(len(argument) for call in fake.calls for argument in call.argv) <= 4096
    [start] = board.starts
    end = f"SIMA_DEMO_SCRIPT_{sha256(script)}"
    text = f"{LOGS}/build.sh"
    write = f"> {text}.partial ) && mv -f -T -- {text}.partial {text}; }} <<'{end}' || exit 1\n"
    assert f"{write}{script}\n{end}\n" in start
    assert f"bash {text}; status=$?" in start
    order = [REMOVAL, write, f"> {LOGS}/build.script.partial", "setsid -f nohup"]
    assert [start.index(text) for text in order] == sorted(start.index(text) for text in order)


def test_a_start_that_finds_it_running_follows_it(tmp_path):
    fake = FakeBoard()
    board = LongBoard(fake, ticks=[Tick(b"[2/2] b\n", exit=0)])
    ctx = context(fake, tmp_path)
    looks = []

    def another_setup_starts_it(call: Call) -> Completed:
        looks.append(call)
        answer = board.look(call)
        if len(looks) == 1:  # between this setup's look and its start
            board.running, board.script = True, sha256(SCRIPT)
        return answer

    fake.on(SECTION, respond=another_setup_starts_it)

    ctx.run_long("build", SCRIPT, progress=r"^\[")

    assert len(board.starts) == 1
    assert board.log == b"[2/2] b\n"  # this setup's start did not start it
    assert printed(ctx) == [
        f"build already runs on the board: following it ({LOGS}/build.log)",
        "build: [2/2] b",
    ]


def test_a_start_that_fails_says_what_its_log_says(tmp_path):
    fake = FakeBoard()
    LongBoard(fake, start_fails=b"nohup: failed to run command 'bash': No such file\n")
    ctx = context(fake, tmp_path)

    with pytest.raises(StepFailed) as failed:
        ctx.run_long("build", SCRIPT)
    assert str(failed.value) == (
        "build did not start on the board: nohup: failed to run command 'bash': No such file"
    )


def test_a_busy_lock_says_to_run_setup_again(tmp_path):
    fake = FakeBoard()
    LongBoard(fake)
    fake.on("flock -w", stdout="busy\n")
    ctx = context(fake, tmp_path)

    with pytest.raises(StepFailed, match="another setup has been starting build"):
        ctx.run_long("build", SCRIPT)


def test_a_finished_run_of_the_same_script_is_collected_not_restarted(tmp_path):
    fake = FakeBoard()
    log = b"[9/9] of a run before\n" + HEADER + b"[1/2] a\n[2/2] b\nSummary: 2 packages\n"
    board = LongBoard(fake, exit=0, script=sha256(SCRIPT), log=log)
    ctx = context(fake, tmp_path)

    ctx.run_long("build", SCRIPT, progress=r"^\[")

    assert board.starts == []
    assert printed(ctx) == [
        f"build ended on the board while no setup followed it ({LOGS}/build.log)",
        "build: [2/2] b",
    ]
    assert "[2/2] b\nSummary: 2 packages\nbuild: exit status 0\n" in setup_log(ctx)
    assert "of a run before" not in setup_log(ctx)
    assert board.takes == 1
    assert (board.exit, board.taken) == (None, 0)


def test_a_failed_run_of_the_same_script_is_collected_with_its_last_line(tmp_path):
    fake = FakeBoard()
    log = HEADER + b"compiling\nerror: no rule for 'x'\n"
    board = LongBoard(fake, exit=2, script=sha256(SCRIPT), log=log)
    ctx = context(fake, tmp_path)

    with pytest.raises(
        StepFailed, match=r"^build failed with exit status 2: error: no rule for 'x'$"
    ):
        ctx.run_long("build", SCRIPT)

    assert board.starts == []
    assert (board.exit, board.taken) == (None, 2)


@pytest.mark.parametrize(
    "files",
    [{"exit": 0, "script": sha256("colcon build")}, {"taken": 0, "script": sha256(SCRIPT)}],
    ids=["another script", "taken already"],
)
def test_a_finished_run_is_started_again_unless_it_is_this_scripts_untaken(tmp_path, files):
    fake = FakeBoard()
    board = LongBoard(fake, **files, ticks=[Tick(b"linked\n", exit=0)])
    ctx = context(fake, tmp_path)

    ctx.run_long("build", SCRIPT)

    assert len(board.starts) == 1
    assert printed(ctx)[0].startswith("started build on the board")


def test_running_long_command_is_attached_not_restarted(tmp_path):
    fake = FakeBoard()
    board = LongBoard(
        fake,
        running=True,
        script=sha256(SCRIPT),
        log=b"from the earlier setup\n",
        ticks=[Tick(b"[5/6] still going\n"), Tick(b"[6/6] done\n", exit=0)],
    )
    ctx = context(fake, tmp_path)

    ctx.run_long("build", SCRIPT, progress=r"^\[\d+/\d+\]")

    assert board.starts == []
    assert printed(ctx) == [
        f"build already runs on the board: following it ({LOGS}/build.log)",
        "build: [5/6] still going",
        "build: [6/6] done",
    ]
    assert "from the earlier setup" not in setup_log(ctx)  # followed from where it was


@pytest.mark.parametrize("end", [Tick(b"[3/3] old\n", exit=1), Tick(b"[3/3] old\n", gone=True)])
def test_a_running_command_of_another_script_ends_before_this_one_starts(tmp_path, end):
    fake = FakeBoard()
    board = LongBoard(
        fake,
        running=True,
        script=sha256("colcon build"),
        log=b"[2/3] old\n",
        ticks=[end, Tick(b"[1/1] new\n", exit=0)],
    )
    ctx = context(fake, tmp_path)

    ctx.run_long("build", SCRIPT, progress=r"^\[")  # the old command's failure is not this one's

    assert printed(ctx) == [
        "an earlier build with another command still runs: following it, then starting this one",
        "build: [3/3] old",
        f"started build on the board, where it runs on without this host ({LOGS}/build.log)",
        "build: [1/1] new",
    ]
    [start] = board.starts
    assert f"printf '%s\\n' {sha256(SCRIPT)} > " in start  # this script's run
    assert fake.remote_commands.index(start) > fake.remote_commands.index(
        next(c for c in fake.remote_commands if "tail -c +" in c)
    )  # after the earlier run was followed
    assert (board.exit, board.taken) == (None, 0)


def test_progress_lines_are_printed(tmp_path):
    fake = FakeBoard()
    LongBoard(
        fake,
        ticks=[
            Tick(b"Starting >>> a\n[1/2] comp"),  # a line the board has not ended yet
            Tick(b"iling a\nwarning: x\r\n"),
            Tick(b"[2/2] linking b\nFinished"),  # the last line, without its newline
            Tick(exit=0),
        ],
    )
    ctx = context(fake, tmp_path)

    ctx.run_long("build", SCRIPT, progress=r"^\[\d+/\d+\]|^Finished")

    assert printed(ctx)[1:] == [
        "build: [1/2] compiling a",
        "build: [2/2] linking b",
        "build: Finished",
    ]
    assert "[1/2] compiling a\n" in setup_log(ctx)


def test_non_zero_exit_fails_with_the_last_line(tmp_path):
    fake = FakeBoard()
    LongBoard(fake, ticks=[Tick(b"compiling\nerror: no rule for 'x'\n\n", exit=2)])
    ctx = context(fake, tmp_path)

    with pytest.raises(
        StepFailed, match=r"^build failed with exit status 2: error: no rule for 'x'$"
    ):
        ctx.run_long("build", SCRIPT)
    assert "build: exit status 2" in setup_log(ctx)


def test_a_command_gone_without_an_exit_status_fails(tmp_path):
    fake = FakeBoard()
    LongBoard(fake, ticks=[Tick(b"compiling\n"), Tick(b"[1/2] half a li", gone=True)])
    ctx = context(fake, tmp_path)

    with pytest.raises(StepFailed, match="ended on the board without an exit status"):
        ctx.run_long("build", SCRIPT, progress=r"^\[")
    assert "compiling\n[1/2] half a li\n" in setup_log(ctx)  # its unfinished last line too
    assert printed(ctx)[-1] == "build: [1/2] half a li"


def test_unreachable_longer_than_the_limit_says_how_to_follow(tmp_path):
    fake = FakeBoard()
    LongBoard(fake, ticks=[Tick(b"compiling\n", silent=True)])
    ctx = context(fake, tmp_path)
    start = ctx.host.clock()

    with pytest.raises(StepFailed) as failed:
        ctx.run_long("build", SCRIPT, poll_s=10, unreachable_s=600)

    assert str(failed.value).endswith(
        "build still runs on the board: run ./demo.py setup again to follow it"
    )
    assert 600 < ctx.host.clock() - start <= 620
    assert printed(ctx)[-1].startswith("the board does not answer")


def test_a_short_silence_is_waited_out(tmp_path):
    fake = FakeBoard()
    board = LongBoard(fake, ticks=[Tick(b"compiling\n", silent=True), Tick(b"linked\n", exit=0)])
    ctx = context(fake, tmp_path)
    clock = ctx.host.clock

    def back_after_a_while(seconds: float) -> None:
        clock.sleep(seconds)
        if clock.slept >= 300:
            fake.unreachable = False

    ctx.host.sleep = back_after_a_while
    ctx.run_long("build", SCRIPT, poll_s=10, unreachable_s=600)

    assert len(board.starts) == 1
    assert "compiling\nlinked\n" in setup_log(ctx)


def test_ctrl_c_says_it_keeps_running_and_reraises(tmp_path):
    fake = FakeBoard()
    LongBoard(fake, ticks=[Tick(b"compiling\n")])
    ctx = context(fake, tmp_path)

    ctx.host.sleep = interrupted
    with pytest.raises(KeyboardInterrupt):
        ctx.run_long("build", SCRIPT)
    assert printed(ctx)[-1] == (
        "build keeps running on the board: ./demo.py setup follows it again"
    )


def test_a_garbled_answer_fails_the_step(tmp_path):
    fake = FakeBoard()
    fake.on(SECTION, stdout="nothing to see")
    ctx = context(fake, tmp_path)
    with pytest.raises(StepFailed, match="answered with something else"):
        ctx.run_long("build", SCRIPT)


@pytest.mark.parametrize("name", ["", "Build", "../x", "a b", "a;b", "web", 7])
def test_a_long_command_has_a_plain_name_of_its_own(tmp_path, name):
    fake = FakeBoard()
    ctx = context(fake, tmp_path)
    with pytest.raises(ValueError):
        ctx.run_long(name, SCRIPT)
    assert fake.calls == []


def test_progress_must_be_a_regex(tmp_path):
    fake = FakeBoard()
    ctx = context(fake, tmp_path)
    with pytest.raises(ValueError, match="progress"):
        ctx.run_long("build", SCRIPT, progress="[unclosed")
    assert fake.calls == []


# --- the start's guards, run in tmp_path with rm recorded -----------------------------------------


def start_text(tmp_path: Path, root: Path) -> str:
    """The board command `run_long` starts `build` with, for the demo folder `root` (copy mode),
    as the board gets it (the fake answers that the command already runs)."""
    fake = FakeBoard(home=str(root.parent))
    texts = []

    def running(call: Call) -> Completed:
        texts.append(call.remote)
        return Completed(0, "running\n", "")

    fake.on("flock -w", respond=running)
    ctx = make_context(demo(), tmp_path / "checkout", fake=fake)
    ctx.layout = Layout.copy(str(root))
    long = _Long("build", "cats:build:0", f"{root}/state/logs", str(root), str(root.parent))
    assert _start(ctx, long, SCRIPT, sha256(SCRIPT)) is None
    [text] = texts
    return text


@pytest.mark.parametrize("shell", SHELLS)
@pytest.mark.parametrize("name", ["build.lock", "build.log"])
def test_a_start_refuses_a_lock_or_log_that_is_a_symlink(tmp_path, name: str, shell: str):
    """`9>> <name>.lock` and `>> <name>.log` would follow the link out of the board folder."""
    top = Path(os.path.realpath(tmp_path))
    root, outside = top / "home" / "cats", top / "outside"
    logs = root / "state" / "logs"
    logs.mkdir(parents=True)
    outside.mkdir()
    (outside / "victim").write_text("keep me\n")
    text = start_text(tmp_path, root)
    for target in (outside / "victim", outside / "made"):
        (logs / name).unlink(missing_ok=True)  # the test's own link, made just below
        (logs / name).symlink_to(target)
        status, calls, stderr = run_board_command(
            top, text, str(top / "home"), top, deletes=0, tools=("mkdir",), shell=SHELLS[shell]
        )
        assert (status, calls) == (1, [])
        assert f"sima-demo: {logs / name} is a symlink: not writing through it" in stderr
        assert sorted(os.listdir(outside)) == ["victim"]
        assert (outside / "victim").read_text() == "keep me\n"
        assert os.listdir(logs) == [name]  # nothing else made


def test_a_start_without_the_demo_folder_says_which_step_must_come_first(tmp_path):
    top = Path(os.path.realpath(tmp_path))
    (top / "home").mkdir()
    root = top / "home" / "cats"
    status, calls, stderr = run_board_command(
        top, start_text(tmp_path, root), str(top / "home"), top, deletes=0, tools=("mkdir",)
    )
    assert (status, calls) == (1, [])
    assert stderr == (
        f"sima-demo: {root} does not exist on the board: make sure a step that creates the "
        "demo's board folder (board.checkout()) runs before build, then ./demo.py setup\n"
    )
    assert os.listdir(top / "home") == []


# --- setup --stop, on a fake board's process table -----------------------------------------------

STATE = sha256(f"{FOLDER}/state")[:12]  # the hash in the marks of the demo's state folder
OWN = 900  # the process (and group) of the ssh session's shell on the fake board
BOARD = f"sima@{BOARD_ADDRESS}:22"  # the board as messages name it
STOP = ["setup", "--stop", "--board", f"sima@{BOARD_ADDRESS}"]


@dataclass
class Proc:
    """A process of the fake board: its process group, the value of its DEMO_LONG (None: no
    mark), its start time and the signals it survives (KILL too: stuck in the kernel)."""

    group: int
    mark: str | None = None
    start: int = 100
    survives: tuple[str, ...] = ()


@dataclass
class ProcessBoard:
    """FakeBoard rules that play a board's process table and the pid files in LOGS for `setup
    --stop` (in copy mode). The table it answers lists every process with a mark, whatever the
    demo and state folder (stricter than the board's search), so the library's own checks
    decide. A signal command's `kill` is recorded in `kills` (nothing is sent), ends the
    processes of that group that do not survive it and prints what the board's prints when it
    sent the signal; `takes` names the long commands whose result was taken. With
    `ends_by_itself`, every process ends right after the first look, as a run that finishes
    just then; with `ends_before_kill`, they end between the first look and the board's checks
    before its kill, which then does not run."""

    fake: FakeBoard
    processes: dict[int, Proc]
    pid_files: dict[str, int]
    kills: list[str] = field(default_factory=list)
    signal_commands: list[str] = field(default_factory=list)
    takes: list[str] = field(default_factory=list)
    ends_by_itself: bool = False
    ends_before_kill: bool = False

    def __post_init__(self) -> None:
        self.fake.on("test -f", returncode=1)  # the board does not see the checkout: copy mode
        self.fake.on(f"{LOGS}/*.pid", respond=self.table)
        self.fake.on("stat_of() {", respond=self.signal)
        self.fake.on("mv -f -T --", respond=self.take)

    @staticmethod
    def stat(proc: Proc) -> str:
        """/proc/<pid>/stat after the name: state, parent, group, session, ..., start time."""
        return f"S 1 {proc.group} {proc.group} 0 -1 0 {'0 ' * 12}{proc.start} 0 0"

    def table(self, call: Call) -> Completed:
        found = "".join(
            f"/proc/{pid}/environ:DEMO_LONG={proc.mark}\n"
            for pid, proc in self.processes.items()
            if proc.mark is not None
        )
        everyone = {OWN: Proc(OWN), **self.processes}
        stats = "".join(f"{pid} {self.stat(proc)}\n" for pid, proc in everyone.items())
        files = "".join(f"{name}.pid {pid}\n" for name, pid in self.pid_files.items())
        sections = [f"{OWN}\n", found, stats, files]
        if self.ends_by_itself:
            self.processes.clear()
        return Completed(0, f"\n{SECTION}\n".join(sections), "")

    def signal(self, call: Call) -> Completed:
        self.signal_commands.append(call.remote)
        if self.ends_before_kill:
            self.processes.clear()  # the board's checks find no process of the group
            return Completed(0, "", "")
        [(name, group)] = re.findall(r"kill -([A-Z]+) -(\d+)", call.remote)
        self.kills.append(f"-{name} -{group}")
        for pid, proc in list(self.processes.items()):
            if proc.group == int(group) and name not in proc.survives:
                del self.processes[pid]
        return Completed(0, f"{SIGNALLED}\n", "")

    def take(self, call: Call) -> Completed:
        self.takes += re.findall(rf"mv -f -T -- {LOGS}/([a-z0-9_-]+)\.exit ", call.remote)
        return Completed(0, "", "")


def stop_context(tmp_path: Path) -> tuple[Context, FakeBoard]:
    fake = FakeBoard()
    return make_context(demo(), tmp_path / "checkout", fake=fake), fake


def test_setup_stop_signals_group(tmp_path):
    ctx, fake = stop_context(tmp_path)
    mark = f"cats:build:{STATE}"
    board = ProcessBoard(
        fake,
        {
            4242: Proc(4242, mark),  # the wrapper, which leads its process group
            4250: Proc(4242, mark, survives=("INT",)),  # the build, which ignores INT
            5000: Proc(5000, mark),  # a daemon a run left behind: never counts
        },
        {"build": 4242},
    )

    assert ctx.demo.run(STOP, host=ctx.host) == 0

    assert board.kills == ["-INT -4242", "-TERM -4242"]
    assert printed(ctx) == [
        f"the long command build on {BOARD} did not stop in 10 s: sending TERM",
        f"stopped the long command build on {BOARD}",
    ]
    assert list(board.processes) == [5000]
    # each signal is checked again on the board: not the session's group, the wrapper's start
    for command in board.signal_commands:
        assert '[ "$group" != 4242 ]' in command and '[ "$start" = 100 ]' in command
        assert f"grep -lzx -e DEMO_LONG={mark} " in command
    assert ctx.host.clock.slept == 10 + 1  # INT's wait, then one poll after TERM
    assert board.takes == ["build"]  # whatever the wrapper wrote, the next setup starts it again
    assert "build: stopped by ./demo.py setup --stop" in setup_log(ctx)


def test_setup_stop_nothing_running(tmp_path):
    ctx, fake = stop_context(tmp_path)
    board = ProcessBoard(
        fake,
        {5000: Proc(5000, f"cats:build:{STATE}")},  # left behind by a run that ended
        {"build": 4242},  # the pid file of that run, whose wrapper is gone
    )

    assert ctx.demo.run(STOP, host=ctx.host) == 0

    assert printed(ctx) == [f"no long command of cats runs on {BOARD}"]
    assert (board.kills, board.takes) == ([], [])


@pytest.mark.parametrize(
    "wrapper",
    [
        Proc(4242, f"catsx:build:{STATE}"),  # a demo whose name starts with this one's
        Proc(4242, f"cat:build:{STATE}"),  # a demo whose name this one's starts with
        Proc(4242, f"cats:build:{'0' * 12}"),  # this demo, another state folder
        Proc(4242, f"cats:msgs:{STATE}"),  # another long command of this demo
        Proc(4242),  # no mark
        Proc(4000, f"cats:build:{STATE}"),  # not leading its own group
    ],
    ids=["longer name", "shorter name", "other state folder", "other command", "unmarked", "group"],
)
def test_setup_stop_other_demo_untouched(tmp_path, wrapper):
    """The pid file's process is the wrapper only with exactly its mark, leading its group:
    a stale pid file whose id another demo's process (or any other) got is never signalled."""
    ctx, fake = stop_context(tmp_path)
    board = ProcessBoard(fake, {4242: wrapper}, {"build": 4242})

    assert ctx.demo.run(STOP, host=ctx.host) == 0

    assert printed(ctx) == [f"no long command of cats runs on {BOARD}"]
    assert (board.kills, list(board.processes)) == ([], [4242])


def test_setup_stop_never_signals_the_sessions_own_group(tmp_path):
    ctx, fake = stop_context(tmp_path)
    mark = f"cats:build:{STATE}"
    board = ProcessBoard(fake, {OWN: Proc(OWN, mark)}, {"build": OWN})

    assert ctx.demo.run(STOP, host=ctx.host) == 0

    assert board.kills == []


def test_setup_stop_names_what_survives_kill_and_stops_the_next(tmp_path):
    ctx, fake = stop_context(tmp_path)
    stuck = ("INT", "TERM", "KILL")  # in the kernel: no signal ends it
    board = ProcessBoard(
        fake,
        {
            4242: Proc(4242, f"cats:build:{STATE}", survives=stuck),
            4300: Proc(4300, f"cats:msgs:{STATE}"),
        },
        {"build": 4242, "msgs": 4300},
    )

    assert ctx.demo.run(STOP, host=ctx.host) == 1

    assert board.kills == ["-INT -4242", "-TERM -4242", "-KILL -4242", "-INT -4300"]
    assert printed(ctx) == [
        f"the long command build on {BOARD} did not stop in 10 s: sending TERM",
        f"the long command build on {BOARD} did not stop in 15 s: killing it",
        f"the long command build on {BOARD} did not stop: its process 4242 survived KILL, "
        "maybe stuck in the kernel: check it on the board",
        f"stopped the long command msgs on {BOARD}",
    ]
    assert ctx.host.stderr.getvalue() == (
        "demo.py: not every long command stopped (see above): check them on the board, then run "
        "./demo.py setup --stop again\n"
    )
    assert board.takes == ["msgs"]


def test_setup_stop_goes_on_to_the_next_board_after_a_garbled_answer(tmp_path):
    two = Demo("cats", parts=[Part("web", "a", Command("serve"))], steps=[], roles=("a", "b"))
    fake = FakeBoard()
    ctx = make_context(two, tmp_path / "checkout", fake=fake)
    board = ProcessBoard(fake, {4242: Proc(4242, f"cats:build:{STATE}")}, {"build": 4242})
    first = "192.0.2.11"

    def table(call: Call) -> Completed:
        if any(first in argument for argument in call.argv):
            return Completed(0, "Segmentation fault\n", "")
        return board.table(call)

    fake.on(f"{LOGS}/*.pid", respond=table)
    boards = ["--board", f"a=sima@{first}", "--board", f"b=sima@{BOARD_ADDRESS}"]

    assert ctx.demo.run(["setup", "--stop", *boards], host=ctx.host) == 1

    assert printed(ctx) == [
        f"the search for cats's long commands on sima@{first}:22 answered with something else: "
        "'Segmentation fault'; run ./demo.py setup --stop again",
        f"stopped the long command build on {BOARD}",
    ]
    assert board.kills == ["-INT -4242"]
    assert "not every long command stopped (see above)" in ctx.host.stderr.getvalue()


def test_a_garbled_look_while_stopping_one_command_still_stops_the_next(tmp_path):
    """The look after build's INT answers with something else: build is named as not stopped
    (its result stays), msgs is still stopped, and setup --stop exits 1."""
    ctx, fake = stop_context(tmp_path)
    board = ProcessBoard(
        fake,
        {
            4242: Proc(4242, f"cats:build:{STATE}", survives=("INT",)),
            4300: Proc(4300, f"cats:msgs:{STATE}"),
        },
        {"build": 4242, "msgs": 4300},
    )
    looks = []

    def table(call: Call) -> Completed:
        looks.append(call.remote)
        if len(looks) == 3:  # the first look, build's look before INT, the look after it
            return Completed(0, "Segmentation fault\n", "")
        return board.table(call)

    fake.on(f"{LOGS}/*.pid", respond=table)

    assert ctx.demo.run(STOP, host=ctx.host) == 1

    assert board.kills == ["-INT -4242", "-INT -4300"]
    assert printed(ctx) == [
        f"the long command build on {BOARD} was not stopped: the search for cats's long commands "
        f"on {BOARD} answered with something else: 'Segmentation fault'; run ./demo.py setup "
        "--stop again",
        f"stopped the long command msgs on {BOARD}",
    ]
    assert board.takes == ["msgs"]
    assert "not every long command stopped (see above)" in ctx.host.stderr.getvalue()


def two_role_demo(**options) -> Demo:
    return Demo(
        "cats", parts=[Part("web", "a", Command("serve"))], steps=[], roles=("a", "b"), **options
    )


A_BOARD = "192.0.2.11"
TWO_BOARDS = ["--board", f"a=sima@{A_BOARD}", "--board", f"b=sima@{BOARD_ADDRESS}"]


def broken_on_a(ctx: Context) -> list[str]:
    if ctx.board.host == A_BOARD:
        raise KeyError("stack_dir")
    return []


@pytest.mark.parametrize(
    ("folders", "why"),
    [
        (broken_on_a, "the demo's board_folders: KeyError: 'stack_dir'"),
        (
            lambda ctx: ["/"] if ctx.board.host == A_BOARD else [],
            "the demo's board_folders: '/' cannot be a demo's board folder",
        ),
    ],
    ids=["raises", "refused folder"],
)
def test_setup_stop_goes_on_to_the_next_board_after_one_fails(tmp_path, folders, why):
    """A board where the stop fails (here the demo's board_folders, which setup --stop does not
    check up front) is named; the next board's long command is still stopped; exit 1."""
    fake = FakeBoard()
    ctx = make_context(two_role_demo(board_folders=folders), tmp_path / "checkout", fake=fake)
    board = ProcessBoard(fake, {4242: Proc(4242, f"cats:build:{STATE}")}, {"build": 4242})

    assert ctx.demo.run(["setup", "--stop", *TWO_BOARDS], host=ctx.host) == 1

    first, second = printed(ctx)
    assert first.startswith(f"setup --stop on sima@{A_BOARD}:22 failed: {why}")
    assert second == f"stopped the long command build on {BOARD}"
    assert board.kills == ["-INT -4242"]
    assert "not every long command stopped (see above)" in ctx.host.stderr.getvalue()


def test_setup_stop_ignores_check_settings(tmp_path):
    """Settings the demo's check_settings refuses fail setup (exit 2) but not setup --stop."""
    fake = FakeBoard()
    refusing = Demo(
        "cats",
        parts=[Part("web", "board", Command("serve"))],
        steps=[],
        check_settings=lambda settings: "rate and scene do not go together",
    )
    ctx = make_context(refusing, tmp_path / "checkout", fake=fake)
    board = ProcessBoard(fake, {4242: Proc(4242, f"cats:build:{STATE}")}, {"build": 4242})
    assert ctx.demo.run(STOP[:1] + STOP[2:], host=ctx.host) == 2

    assert ctx.demo.run(STOP, host=ctx.host) == 0

    assert board.kills == ["-INT -4242"]
    assert printed(ctx)[-1] == f"stopped the long command build on {BOARD}"


def test_setup_stop_leaves_the_result_of_a_run_that_just_ended(tmp_path):
    ctx, fake = stop_context(tmp_path)
    board = ProcessBoard(
        fake, {4242: Proc(4242, f"cats:build:{STATE}")}, {"build": 4242}, ends_by_itself=True
    )

    assert ctx.demo.run(STOP, host=ctx.host) == 0

    assert printed(ctx) == [f"no long command of cats runs on {BOARD}"]
    assert (board.kills, board.takes) == ([], [])  # its exit file stays for setup to collect
    assert "build: had ended by itself when ./demo.py setup --stop came" in setup_log(ctx)


def test_setup_stop_leaves_the_result_of_a_run_that_ended_just_before_the_kill(tmp_path):
    """The wrapper ran at the last look but was gone when the board checked it again before its
    kill: no signal was sent, so the run ended by itself and its exit file stays."""
    ctx, fake = stop_context(tmp_path)
    board = ProcessBoard(
        fake, {4242: Proc(4242, f"cats:build:{STATE}")}, {"build": 4242}, ends_before_kill=True
    )

    assert ctx.demo.run(STOP, host=ctx.host) == 0

    assert len(board.signal_commands) == 1  # the board was asked to signal it
    assert printed(ctx) == [f"no long command of cats runs on {BOARD}"]
    assert (board.kills, board.takes) == ([], [])  # its exit file stays for setup to collect
    assert "build: had ended by itself when ./demo.py setup --stop came" in setup_log(ctx)


def test_setup_stop_on_a_silent_board_exits_4(tmp_path):
    ctx, fake = stop_context(tmp_path)
    fake.unreachable = True

    assert ctx.demo.run(STOP, host=ctx.host) == 4

    assert "run ./demo.py setup --stop again once it answers" in ctx.host.stderr.getvalue()


@pytest.mark.parametrize(
    "argv",
    [["setup", "--stop", "--check"], ["setup", "--stop", "--only", "x"], ["up", "--stop"]],
)
def test_stop_is_setups_alone(tmp_path, argv):
    ctx, _ = stop_context(tmp_path)
    assert ctx.demo.run(argv, host=ctx.host) == 2


@pytest.mark.parametrize("group", [-1, 0, 1])
def test_a_signal_command_refuses_group_zero_and_one(group):
    long = _Long("build", f"cats:build:{STATE}", LOGS, FOLDER, "/home/sima")
    with pytest.raises(ValueError, match="not signalling"):
        _signal_command(_Wrapper(long, group, 100), "INT")


# --- the real commands, on this machine's shell -----------------------------------------------


def run_here(call: Call) -> Completed:
    """Runs what an ssh call sends to the board, with its stdin, in `sh` on this machine, as
    sshd runs it on the board."""
    assert call.remote is not None, call.argv
    done = subprocess.run(
        ["sh", "-c", call.argv[-1]], input=call.input, capture_output=True, timeout=60
    )
    return Completed(done.returncode, done.stdout.decode(), done.stderr.decode())


def real_context(root: Path, name: str, checkout: str = "checkout") -> Context:
    """A context of the demo `name` whose board is this machine, its board folder `root/board`
    (copy mode, made as setup makes it), with real time."""
    (root / "board").mkdir(exist_ok=True)
    fake = FakeBoard()
    fake.on("", respond=run_here)  # every command
    ctx = make_context(demo(name), root / checkout, fake=fake)
    ctx.layout = Layout.copy(str(root / "board"))
    ctx.host.clock, ctx.host.sleep = time.monotonic, time.sleep
    return ctx


def interrupted(seconds: float) -> None:
    raise KeyboardInterrupt


def own_name() -> str:
    """A demo name, so a mark, that no other run on this machine shares."""
    return f"cats-{os.getpid()}-{time.time_ns()}"


@pytest.fixture
def root(tmp_path) -> Path:
    return Path(os.path.realpath(tmp_path))


def test_long_command_runs_detached_on_a_real_shell(root):
    name = own_name()
    ctx = real_context(root, name)
    logs = root / "board" / "state" / "logs"
    logs.mkdir(parents=True)
    (logs / "build.exit").write_text("0\n")  # files of a run before
    (logs / "build.script.partial").write_text("half")
    marker = root / "ran"
    script = (
        f"printf '%s\\n' \"[1/2] $0 'quoted' $DEMO_LONG\"; sleep 0.3; touch {marker}; "
        "echo '[2/2] failing'; exit 3"
    )

    with pytest.raises(StepFailed, match=r"^build failed with exit status 3: \[2/2\] failing$"):
        ctx.run_long("build", script, progress=r"^\[", poll_s=0.05)

    assert marker.exists()  # the stale exit file did not end it early
    assert (logs / "build.taken").read_text() == "3\n"  # taken
    assert not (logs / "build.exit").exists()
    assert (logs / "build.script").read_text() == f"{sha256(script)}\n"
    state = str(root / "board" / "state")
    assert printed(ctx)[1:] == [
        f"build: [1/2] {logs / 'build.sh'} 'quoted' {mark(name, state)}",
        "build: [2/2] failing",
    ]
    assert not list(logs.glob("*.partial"))


def test_a_long_script_runs_whole_on_a_real_shell(root):
    """A script far beyond one argument's limit (128 KiB) runs detached, whole: from its file."""
    ctx = real_context(root, own_name())
    script = f"echo '[1/2] start'\n: {'x' * 300_000}\necho '[2/2] end'"

    ctx.run_long("build", script, progress=r"^\[", poll_s=0.05)

    assert printed(ctx)[1:] == ["build: [1/2] start", "build: [2/2] end"]
    logs = root / "board" / "state" / "logs"
    assert (logs / "build.sh").read_text() == f"{script}\n"
    assert (logs / "build.script").read_text() == f"{sha256(script)}\n"


def test_an_interrupted_long_command_is_followed_again_on_a_real_shell(root):
    ctx = real_context(root, own_name())
    runs = root / "runs"
    script = f"echo run >> {runs}; echo '[1/2] a'; sleep 1; echo '[2/2] b'"

    ctx.host.sleep = interrupted
    with pytest.raises(KeyboardInterrupt):
        ctx.run_long("build", script, progress=r"^\[", poll_s=0.05)
    ctx.host.sleep = time.sleep
    ctx.run_long("build", script, progress=r"^\[", poll_s=0.05)

    assert runs.read_text() == "run\n"  # started once
    log = root / "board" / "state" / "logs" / "build.log"
    attached = printed(ctx).index(f"build already runs on the board: following it ({log})")
    assert printed(ctx)[attached - 1] == (
        "build keeps running on the board: ./demo.py setup follows it again"
    )
    assert printed(ctx)[-1] == "build: [2/2] b"


def test_a_run_that_ended_unfollowed_is_collected_on_a_real_shell(root):
    ctx = real_context(root, own_name())
    logs = root / "board" / "state" / "logs"
    runs = root / "runs"
    script = f"echo run >> {runs}; sleep 0.3; echo '[1/2] a'; echo '[2/2] b'"

    ctx.host.sleep = interrupted
    with pytest.raises(KeyboardInterrupt):
        ctx.run_long("build", script, progress=r"^\[", poll_s=0.05)
    deadline = time.monotonic() + 10
    while not (logs / "build.exit").exists():  # it ends while no setup follows it
        assert time.monotonic() < deadline, "the long command did not end in 10 s"
        time.sleep(0.05)

    ctx.host.sleep = time.sleep
    ctx.run_long("build", script, progress=r"^\[", poll_s=0.05)

    assert runs.read_text() == "run\n"  # collected, not started again
    assert printed(ctx)[-2:] == [
        f"build ended on the board while no setup followed it ({logs / 'build.log'})",
        "build: [2/2] b",
    ]
    assert not (logs / "build.exit").exists()
    assert (logs / "build.taken").read_text() == "0\n"

    ctx.run_long("build", script, progress=r"^\[", poll_s=0.05)  # the result was taken once
    assert runs.read_text() == "run\nrun\n"


def test_two_setups_at_once_start_it_once_and_both_follow_it_on_a_real_shell(root):
    name = own_name()
    runs = root / "runs"
    script = f"echo run >> {runs}; sleep 1; echo '[1/1] done'"
    # two checkouts that copy to the same board folder
    setups = [real_context(root, name, checkout) for checkout in ("one", "two")]

    with ThreadPoolExecutor(2) as pool:
        done = [
            pool.submit(ctx.run_long, "build", script, progress=r"^\[", poll_s=0.05)
            for ctx in setups
        ]
        for future in done:
            future.result()  # neither failed

    assert runs.read_text() == "run\n"
    log = root / "board" / "state" / "logs" / "build.log"
    assert sorted(printed(ctx)[0] for ctx in setups) == [
        f"build already runs on the board: following it ({log})",
        f"started build on the board, where it runs on without this host ({log})",
    ]
    assert all(printed(ctx)[-1] == "build: [1/1] done" for ctx in setups)


def test_processes_a_run_left_behind_do_not_count_as_running_on_a_real_shell(root):
    name = own_name()
    ctx = real_context(root, name)
    runs, leftovers = root / "runs", root / "leftovers"
    script = f"echo run >> {runs}; sleep 60 & echo $! >> {leftovers}; echo '[1/1] done'"
    try:
        ctx.run_long("build", script, progress=r"^\[", poll_s=0.05)
        [first] = leftovers.read_text().split()
        environ = Path(f"/proc/{first}/environ").read_bytes()
        assert f"DEMO_LONG={mark(name, str(root / 'board' / 'state'))}".encode() in environ

        began = time.monotonic()
        ctx.run_long("build", script, progress=r"^\[", poll_s=0.05)  # the leftover still runs
        assert time.monotonic() - began < 10
        assert runs.read_text() == "run\nrun\n"  # started afresh, not waiting on the leftover
        assert "already runs" not in ctx.host.stdout.getvalue()
    finally:
        for pid in leftovers.read_text().split() if leftovers.exists() else ():
            if int(pid) > 1:
                os.kill(int(pid), signal.SIGTERM)


# --- setup --stop on this machine's shell: `kill` is a function that records its arguments and
# passes on only a signal to a process group the test started


def run_with_kill(
    record: Path, groups: list[int], shell: str = "sh", status: int = 0
) -> Callable[[Call], Completed]:
    """`run_here` (in `shell`), with `kill` a shell function that appends its arguments to
    `record`, sends only `kill -SIG -<group>` for one of `groups`, process groups the test
    started, and returns `status` (as a kill that found no such group returns 1)."""
    allowed = " ".join(f"-{group}" for group in groups)
    stub = (
        f"kill() {{ printf '%s\\n' \"$*\" >> {record}; for g in {allowed}; do "
        '[ "$#" = 2 ] && [ "$2" = "$g" ] && command kill "$1" "$2"; done; '
        f"return {status}; }}\n"
    )

    def run(call: Call) -> Completed:
        assert call.remote is not None, call.argv
        done = subprocess.run(
            [shell, "-c", stub + call.argv[-1]], input=call.input, capture_output=True, timeout=60
        )
        return Completed(done.returncode, done.stdout.decode(), done.stderr.decode())

    return run


def start_detached(ctx: Context, name: str, script: str) -> int:
    """Start the long command `name` and leave it running, as a Ctrl-C of setup does; its
    wrapper's process id."""
    sleep, ctx.host.sleep = ctx.host.sleep, interrupted
    with pytest.raises(KeyboardInterrupt):
        ctx.run_long(name, script, poll_s=0.05)
    ctx.host.sleep = sleep
    return int((Path(ctx.state_dir) / "logs" / f"{name}.pid").read_text())


def end_started(groups: dict[int, str]) -> None:
    """KILL the process groups the test started, each `{wrapper pid: its DEMO_LONG}`, while
    their leader still carries that mark."""
    for pid, value in groups.items():
        try:
            environ = Path(f"/proc/{pid}/environ").read_bytes().split(b"\0")
        except OSError:
            continue
        if pid > 1 and f"DEMO_LONG={value}".encode() in environ:
            os.killpg(pid, signal.SIGKILL)


def test_setup_stop_stops_its_own_group_alone_on_a_real_shell(root):
    name = own_name()
    other = f"{name}x"  # a demo whose name starts with this one's, in the same board folder
    ctx, other_ctx = real_context(root, name), real_context(root, other, "other")
    state = str(root / "board" / "state")
    runs, go, record = root / "runs", root / "go", root / "kills"
    script = f"echo run >> {runs}; [ -e {go} ] || sleep 60; echo '[1/1] done'"
    started: dict[int, str] = {}
    try:
        ours = start_detached(ctx, "build", script)
        started[ours] = mark(name, state)
        theirs = start_detached(other_ctx, "msgs", "sleep 60")
        started[theirs] = f"{other}:msgs:{sha256(state)[:12]}"
        ctx.host.runner.fake.on("", respond=run_with_kill(record, [ours]))

        stop_long_commands(ctx)

        assert record.read_text() == f"-INT -{ours}\n"
        assert printed(ctx)[-1] == f"stopped the long command build on {describe(ctx.board)}"
        environ = Path(f"/proc/{theirs}/environ").read_bytes()
        assert f"DEMO_LONG={started[theirs]}".encode() in environ  # the other demo's runs on

        go.touch()
        ctx.run_long("build", script, progress=r"^\[", poll_s=0.05)  # started again
        assert runs.read_text() == "run\nrun\n"
        assert printed(ctx)[-1] == "build: [1/1] done"
    finally:
        end_started(started)


@pytest.mark.parametrize("shell", ["sh", "bash"])
@pytest.mark.parametrize(
    "case", ["wrapper", "reused id", "longer name", "shorter name", "part of the mark"]
)
def test_a_signal_is_checked_again_on_the_board_on_a_real_shell(root, case, shell):
    name = own_name()
    ctx = real_context(root, name)
    state = sha256(str(root / "board" / "state"))[:12]
    record = root / "kills"
    started: dict[int, str] = {}
    try:
        pid = start_detached(ctx, "build", "sleep 60")
        started[pid] = f"{name}:build:{state}"
        stat = Path(f"/proc/{pid}/stat").read_text()
        start = int(stat.rpartition(") ")[2].split()[19])
        demos = {"longer name": f"{name}x", "shorter name": name[:-1]}  # the demo it stops
        value = f"{demos.get(case, name)}:build:{state}"
        if case == "part of the mark":
            value = value[:-1]  # the whole entry must match, not its start
        long = _Long("build", value, str(root / "board" / "state" / "logs"), "", "")
        wrapper = _Wrapper(long, pid, start + 1 if case == "reused id" else start)
        board = run_with_kill(record, [], shell)  # records, sends nothing

        done = board(Call(["ssh", "--", "board", _signal_command(wrapper, "INT")], None))

        assert (record.read_text() if record.exists() else "") == (
            f"-INT -{pid}\n" if case == "wrapper" else ""
        )
        assert done.stdout == (f"{SIGNALLED}\n" if case == "wrapper" else "")
    finally:
        end_started(started)


@pytest.mark.parametrize("shell", ["sh", "bash"])
def test_a_kill_that_sends_nothing_is_not_counted_on_a_real_shell(root, shell):
    """The board's checks pass but its kill fails (the group ended in between): the command
    prints nothing, so setup --stop does not count the run as stopped."""
    name = own_name()
    ctx = real_context(root, name)
    state = sha256(str(root / "board" / "state"))[:12]
    record = root / "kills"
    started: dict[int, str] = {}
    try:
        pid = start_detached(ctx, "build", "sleep 60")
        started[pid] = f"{name}:build:{state}"
        stat = Path(f"/proc/{pid}/stat").read_text()
        start = int(stat.rpartition(") ")[2].split()[19])
        long = _Long("build", started[pid], str(root / "board" / "state" / "logs"), "", "")
        board = run_with_kill(record, [], shell, status=1)  # records, sends nothing, fails

        done = board(
            Call(["ssh", "--", "board", _signal_command(_Wrapper(long, pid, start), "INT")], None)
        )

        assert record.read_text() == f"-INT -{pid}\n"  # the board ran its kill
        assert done.stdout == ""
    finally:
        end_started(started)
