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
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import pytest
from test_safety import SHELLS, run_board_command

from sima_demo import Command, Demo, Part
from sima_demo.context import Context, Layout
from sima_demo.long_commands import _Long, _start
from sima_demo.readiness import SECTION
from sima_demo.remote import Completed
from sima_demo.safety import folder_made
from sima_demo.steps import StepFailed
from sima_demo.testing import Call, FakeBoard, make_context

FOLDER = "/home/sima/sima-demo/cats"  # the demo's board folder (copy mode)
LOGS = f"{FOLDER}/state/logs"
SCRIPT = "colcon build --packages-up-to 'my pkg' && echo \"done: $HOME\""
HEADER = b"\n--- 2026-12-16 10:00:00: ./demo.py setup starts build\n"  # a start's log line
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
