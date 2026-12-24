"""The verbs of a demo's ./demo.py against a board played by a FakeBoard with state.

Each test that replaces one of today's `tests/demo_sh/test_demo_sh.py` cases (demo-template) has
that case's name. Nothing runs on a real board, waits take no real time (a fake clock moves when
the code sleeps) and deletes go to a stub that only records them.
"""

from __future__ import annotations

import errno
import fcntl
import io
import json
import os
import shlex
import shutil
import stat
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

import pytest
from fakes import UNREACHABLE, Call, FakeBoard

from sima_demo import (
    Command,
    Context,
    Demo,
    Host,
    Page,
    PageHealth,
    Part,
    Problem,
    StepFailed,
    Window,
)
from sima_demo.boards import Board, BoardError
from sima_demo.context import BASE_PACKAGE, NVME_PROBE, Layout
from sima_demo.demo import same_board
from sima_demo.remote import (
    COPY_EXCLUDES,
    BoardUnreachable,
    CommandFailed,
    Completed,
    _make_folder,
    copy_fingerprint,
)
from sima_demo.safety import UnsafeDelete, board_delete_command
from sima_demo.state import (
    HOST,
    BoardRecord,
    PageCertificateError,
    PageCertificateMismatch,
    StateError,
    load_up,
)
from sima_demo.steps import ReportOnly, wrapped
from sima_demo.testing import Clock, make_context

BOARD_IP = "192.0.2.68"  # documentation addresses (RFC 5737)
OTHER_IP = "192.0.2.99"
HOST_IP = "192.0.2.1"
TARGET = f"sima@{BOARD_IP}"
PAGE = f"http://{BOARD_IP}:8090"
PID = 4242
BOARD_FOLDER = "/home/sima/sima-demo/demo-template"

PAIRING = f"""# written by the SDK's pairing (abridged)
export DEVKIT_SYNC_DEVKIT_IP={BOARD_IP}
export CONTAINER_HOST_IP={HOST_IP}
export DEVKIT_SYNC_DEVKIT_USER=sima
export DEVKIT_SYNC_DEVKIT_PORT=22
"""


@dataclass
class Result:
    code: int
    out: str
    err: str

    @property
    def lines(self) -> list[str]:
        return self.out.splitlines()


@dataclass
class World:
    """The checkout, the host's home and a board whose app starts, answers and stops."""

    root: Path
    fake: FakeBoard = field(default_factory=FakeBoard)
    clock: Clock = field(default_factory=Clock)
    environ: dict[str, str] = field(default_factory=dict)
    app: str | None = None  # the running app's DEMO_INSTANCE mark
    health_state: str = "ready"  # ready, starting, failing, other or none
    health_after: int = 0  # answers "starting" this many times first
    health_calls: int = 0
    dies: bool = False  # the app ends at once
    stubborn: bool = False  # the app ignores TERM
    launch_drops: bool = False  # the connection drops after the start
    removed: list[str] = field(default_factory=list)  # every host delete, in order
    page: str = PAGE  # where the app's page answers
    fetch_options: list[dict] = field(default_factory=list)  # what each fetch got beside its URL
    certificate_fails: bool = False  # the page shows another certificate than the demo's
    certificate_missing: bool = False  # the demo's certificate file is not there
    euid: int = 1000  # the host's user: root is 0
    given: list[tuple[str, int, int, int]] = field(default_factory=list)  # chown: path, ids, starts
    # As root (`as_root`): the owners os.lstat reports in the test's folder, which a test cannot
    # chown; a path not listed is root's. The host's chown updates them.
    owners: dict[Path, int] = field(default_factory=dict)
    monkeypatch: pytest.MonkeyPatch | None = None

    def __post_init__(self):
        self.checkout = self.root / "workspace" / "demo-template"
        (self.checkout / "board" / "tracker_demo").mkdir(parents=True)
        (self.checkout / "board" / "tracker_demo" / "__main__.py").write_text("# the app\n")
        self.home = self.root / "home"
        self.home.mkdir()
        self.pairing = self.home / ".devkit-sync.rc"
        self.pairing.write_text(PAIRING)
        self.environ["HOME"] = str(self.home)
        self.fake.on("setsid -f nohup", respond=self._start)
        self.fake.on("grep -Hzx -e DEMO_INSTANCE=", respond=self._pids)
        self.fake.on("cat /proc/$pid/stat", stdout=f"{PID} S 1 {PID} {PID} 0\n")  # its own group
        self.fake.on("kill -TERM", respond=self._term)
        self.fake.on("kill -KILL", respond=self._kill)

    def _start(self, call: Call) -> Completed:
        mark = call.remote.split("DEMO_INSTANCE=", 1)[1].split()[0]
        if not self.dies:
            self.app = mark
        if self.launch_drops:
            return Completed(255, "", f"Connection to {BOARD_IP} closed by remote host.\n")
        return Completed(0, "", "")

    def _pids(self, call: Call) -> Completed:
        asked = call.remote.split("DEMO_INSTANCE=", 1)[1].split()[0]
        if self.app != asked:
            return Completed(0, "", "")
        found = f"/proc/{PID}/environ:DEMO_INSTANCE={asked}\n/proc/{PID}/environ:DEMO_PART=app\n"
        return Completed(0, found, "")

    def _term(self, call: Call) -> Completed:
        if not self.stubborn:
            self.app = None
        return Completed(0, "", "")

    def _kill(self, call: Call) -> Completed:
        self.app = None
        return Completed(0, "", "")

    def fetch(self, url: str, **options) -> str:
        self.fetch_options.append(options)
        if url != f"{self.page}/api/health":
            raise OSError("nothing answers")
        if self.certificate_missing:
            raise PageCertificateError(f"no certificate {options['cafile']} to check the page with")
        if self.certificate_fails:
            raise PageCertificateMismatch("the page does not show the certificate")
        calls, self.health_calls = self.health_calls, self.health_calls + 1
        state = "starting" if calls < self.health_after else self.health_state
        answers = {
            "ready": {"ready": True, "instance": self.app},
            "starting": {"ready": False, "instance": self.app},
            "waiting": {
                "ready": False,
                "waiting": "loading  models\n(2/3)",
                "instance": self.app,
            },
            "failing": {
                "ready": False,
                "error": "the pipeline stopped:\n no frame",
                "instance": self.app,
            },
            "other": {"ready": True, "instance": "1-2-3"},
        }
        if state not in answers:
            raise OSError("nothing answers")
        return json.dumps(answers[state])

    def host(self) -> Host:
        return Host(
            environ=self.environ,
            runner=self.fake,
            fetch=self.fetch,
            clock=self.clock,
            sleep=self.clock.sleep,
            remover=self.remove,
            euid=lambda: self.euid,
            chown=self.chown,
            checkout=self.checkout,
            stdout=io.StringIO(),
            stderr=io.StringIO(),
        )

    def run(self, demo: Demo, *args: str) -> Result:
        host = self.host()
        with pytest.raises(SystemExit) as exit:
            demo.main(list(args), host=host)
        return Result(exit.value.code, host.stdout.getvalue(), host.stderr.getvalue())

    def remove(self, path: str) -> None:
        """The host's remover: records the delete and deletes, only inside the test's temporary
        folder (the checkout's `.demo`, where the base is staged)."""
        assert Path(path).is_relative_to(self.checkout / ".demo"), path
        self.removed.append(path)
        if os.path.isdir(path) and not os.path.islink(path):
            shutil.rmtree(path)
        elif os.path.lexists(path):
            os.unlink(path)

    def chown(self, path: str, uid: int, gid: int) -> None:
        """The host's chown: records the path, the ids and how many starts came before; changes
        only the owner os.lstat reports as root (`owners`)."""
        self.given.append((path, uid, gid, len(self.started())))
        self.owners[Path(path)] = uid

    def run_as_root(self) -> None:
        """The host runs as root: what it made in the test's folder is root's, unless `owners`
        says otherwise."""
        self.euid = 0
        real = os.lstat

        def lstat(path, *args, **kwargs):
            result = real(path, *args, **kwargs)
            where = Path(os.fspath(path))
            if not where.is_relative_to(self.root):
                return result
            fields = list(result)
            fields[4] = self.owners.get(where, 0)  # st_uid
            return os.stat_result(fields)

        self.monkeypatch.setattr(os, "lstat", lstat)

    def started(self) -> list[str]:
        return [command for command in self.fake.remote_commands if "setsid -f nohup" in command]

    def kills(self) -> list[str]:
        return [command for command in self.fake.remote_commands if command.startswith("kill ")]

    def clear_calls(self) -> None:
        self.fake.calls.clear()

    @property
    def up_file(self) -> Path:
        return self.checkout / ".demo" / "up.json"


# --- Test-only steps (the ready-made ones arrive with their own tests) ----------------------------


class Pairing:
    name = "pairing"
    fixable = False

    def check(self, ctx: Context) -> Problem | None:
        if ctx.remote.answers():
            return None
        return Problem(f"the board does not answer at {ctx.board.ssh_target}", "Pairing")

    def fix(self, ctx: Context) -> None:
        raise AssertionError("pairing cannot be fixed")


@dataclass
class Insight:
    up: bool = True
    name: str = "insight"
    fixable: bool = False

    def check(self, ctx: Context) -> Problem | None:
        return None if self.up else Problem(f"Insight does not answer at {HOST_IP}", "Insight")

    def fix(self, ctx: Context) -> None:
        raise AssertionError("insight cannot be fixed")

    def status(self, ctx: Context) -> str:
        return "OK" if self.up else "DOWN"


@dataclass
class Source:
    live: bool = True
    name: str = "source"

    def status(self, ctx: Context) -> str:
        return "OK" if self.live else "DOWN (src1 not live)"


@dataclass
class Parts:
    """The test-only steps of one demo, and how often its model was fetched."""

    insight: Insight
    source: Source
    fixes: int = 0
    download_fails: bool = False


def make_demo(world: World, **options) -> tuple[Demo, Parts]:
    parts = Parts(Insight(), Source())
    options.setdefault(
        "env",
        lambda ctx: {
            "DEMO_INSIGHT_HOST": ctx.host_address,
            "DEMO_INSIGHT_OFFER_URL": (
                f"https://{ctx.host_address}:9900/api/channels/{{channel}}/offer"
            ),
            "DEMO_CHANNEL": ctx.settings["channel"],
        },
    )
    options.setdefault("status_parts", [parts.insight, parts.source])
    demo = Demo(
        "demo-template",
        "tracker_demo",
        steps=[Pairing(), parts.insight],
        settings={"channel": "0"},
        **options,
    )

    @demo.step("model", readme="Model").check
    def model_present(ctx: Context) -> str | None:
        return None if (ctx.checkout / "models" / "m.bin").is_file() else "models/m.bin is missing"

    @demo.step("model").fix
    def fetch_model(ctx: Context) -> None:
        parts.fixes += 1
        if parts.download_fails:
            raise StepFailed("the download failed")
        (ctx.checkout / "models").mkdir(exist_ok=True)
        (ctx.checkout / "models" / "m.bin").write_text("model")

    return demo, parts


@pytest.fixture
def world(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> World:
    return World(tmp_path, monkeypatch=monkeypatch)


def ready(world: World, demo: Demo) -> None:
    assert world.run(demo, "setup").code == 0
    world.clear_calls()


def tree(folder: Path) -> list[tuple[str, bytes | None]]:
    return sorted(
        (str(path.relative_to(folder)), path.read_bytes() if path.is_file() else None)
        for path in folder.rglob("*")
    )


V1_BOARD_KEYS = ("host", "user", "port", "folder", "name", "hostname")  # v0.2.8's Board


def as_v1_record(world: World) -> dict:
    """The running demo's record as sima-demo v0.2.8 wrote it (one board, no version), saved."""
    data = json.loads(world.up_file.read_text())
    [board] = data["boards"].values()
    v1 = {
        "instance": data["instance"],
        "board": {key: board["board"][key] for key in V1_BOARD_KEYS},
        **{key: board[key] for key in ("mode", "board_dir", "state_dir", "transport")},
        "started": data["started"],
        "pushed": board["pushed"],
        "settings": data["settings"],
    }
    world.up_file.write_text(json.dumps(v1, indent=2) + "\n")
    return v1


def copy_mode(world: World) -> None:
    """The board does not see the checkout: up copies it."""
    world.fake.on("test -f", returncode=1)


# --- The command line -----------------------------------------------------------------------------


def test_usage(world: World):
    demo, _ = make_demo(world)
    help = world.run(demo, "--help")
    assert help.code == 0 and "Usage: ./demo.py setup" in help.out
    assert "user@2001:db8::7" in help.out and "user@[2001:db8::7]:port" in help.out
    assert world.run(demo).code == 2
    for args in (
        ["start"],
        ["down", "--board", "devkit"],
        ["status", "--board", "devkit"],
        ["logs", "--board", "devkit"],
        ["up", "--check"],
        ["up", "--board"],
        ["logs", "nothing"],
        ["up", "app"],
        ["up", "--set", "channel"],
        ["status", "--set", "channel=1"],
        ["down", "--set", "channel=1"],
        ["logs", "--set", "channel=1"],
        ["up", "--set", "NOWHERE=1"],
    ):
        result = world.run(demo, *args)
        assert result.code == 2, args
        assert "(./demo.py --help)" in result.err, args
    assert world.fake.calls == []


def test_settings_from_the_environment_and_the_command_line(world: World):
    demo, _ = make_demo(world)
    ready(world, demo)
    world.environ["SIMA_DEMO_CHANNEL"] = "2"
    assert world.run(demo, "up").code == 0
    assert "DEMO_CHANNEL=2 " in world.started()[0]
    assert world.run(demo, "down").code == 0
    channel = "it's 3"
    assert world.run(demo, "up", "--set", f"channel={channel}").code == 0
    assert f"DEMO_CHANNEL={shlex.quote(channel)} " in world.started()[-1]


@pytest.mark.parametrize("key", ["Channel", "CHANNEL", "a-b", "a.b", ""])
def test_a_setting_is_named_so_that_its_environment_variable_sets_it(world: World, key: str):
    with pytest.raises(ValueError, match="setting"):
        Demo("demo-template", "tracker_demo", steps=[], settings={key: "0"})


def test_a_checkout_without_the_demos_board_app_is_refused(world: World):
    demo, _ = make_demo(world)
    (world.checkout / "board" / "tracker_demo" / "__main__.py").unlink()
    for verb in ("setup", "up", "down", "status", "logs"):
        result = world.run(demo, verb)
        assert result.code == 1, verb
        assert result.err == (
            f"demo.py: {world.checkout} is not the checkout of demo-template: it has no "
            "board/tracker_demo/__main__.py (run the demo's own ./demo.py)\n"
        )
    assert world.fake.calls == [] and not (world.checkout / ".demo").exists()


def test_a_host_error_is_one_line(world: World):
    demo, _ = make_demo(world)
    (world.checkout / ".demo").write_text("not a folder")
    result = world.run(demo, "setup")
    assert result.code == 1
    assert result.err.startswith("demo.py: [Errno 17] File exists: ")
    assert result.err.count("\n") == 1


# --- setup ----------------------------------------------------------------------------------------


def test_check_lists_what_is_missing_and_changes_nothing(world: World):
    demo, parts = make_demo(world)
    before = tree(world.root)
    result = world.run(demo, "setup", "--check")
    assert result.code == 1
    assert result.lines == [
        f"setup --check on {TARGET}:22:",
        "  ok        pairing",
        "  ok        insight",
        "  missing   model: models/m.bin is missing [README.md, Requirements: Model]",
    ]
    assert parts.fixes == 0
    assert tree(world.root) == before  # no .demo, no lock, no log


def test_setup_makes_what_is_missing_once(world: World):
    demo, parts = make_demo(world)
    result = world.run(demo, "setup")
    assert result.code == 0, result.out + result.err
    assert result.lines[-1] == "setup done: ./demo.py up starts the demo"
    assert parts.fixes == 1 and (world.checkout / "models" / "m.bin").is_file()
    assert world.run(demo, "setup").code == 0
    assert parts.fixes == 1
    assert world.run(demo, "setup", "--check").lines[-1] == "ready"


def test_setup_reports_what_it_cannot_fix(world: World):
    demo, parts = make_demo(world)
    world.fake.unreachable = True
    parts.insight.up = False
    parts.download_fails = True
    result = world.run(demo, "setup")
    assert result.code == 4  # the board does not answer: pairing found it, no other step asks
    assert result.lines == [
        f"  missing   pairing: the board does not answer at {TARGET} "
        "[README.md, Requirements: Pairing]",
        f"  missing   insight: Insight does not answer at {HOST_IP} "
        "[README.md, Requirements: Insight]",
        "  missing   model: model could not be made ready: the download failed "
        "(./demo.py logs setup) [README.md, Requirements: Model]",
        "setup stopped at model: the steps after it did not run",
    ]
    assert "setup is not complete" in result.err


@pytest.mark.parametrize("verb", [("setup",), ("setup", "--check"), ("up",)])
def test_a_silent_board_that_only_pairing_asks_exits_4(world: World, verb: tuple[str, ...]):
    """Only the pairing step asks the board (the demo's other steps are on the host): the
    session notices the board that gave up, so setup, setup --check and up exit 4, not 1."""
    demo, _ = make_demo(world)
    ready(world, demo)
    world.fake.unreachable = True
    result = world.run(demo, *verb)
    assert result.code == 4, result.out + result.err
    assert f"  missing   pairing: the board does not answer at {TARGET} " in result.out
    if verb != ("setup", "--check"):
        assert "demo.py: setup is not complete: fix what is listed above" in result.err
    assert world.started() == []


class Cable(ReportOnly):
    name = "cable"
    readme = "Camera"

    def check(self, ctx: Context) -> Problem | None:
        return Problem("the camera is not plugged in", self.readme)


def test_a_report_only_step_is_reported_and_never_fixed(world: World):
    demo = Demo("demo-template", "tracker_demo", steps=[Cable()])
    result = world.run(demo, "setup")
    assert result.code == 1
    assert result.lines == [
        "  missing   cable: the camera is not plugged in [README.md, Requirements: Camera]"
    ]
    log = (world.checkout / ".demo" / "logs" / "setup.log").read_text()
    assert "cable: the camera is not plugged in (setup cannot fix this)\n" in log
    with pytest.raises(StepFailed, match=r"^setup cannot fix the cable step$"):
        Cable().fix(Context(demo, world.host(), {"board": Board(host=BOARD_IP)}, {}))


def test_a_step_that_fixes_nothing_is_reported_after_its_fix(world: World):
    demo, parts = make_demo(world)

    @demo.step("cats", readme="Cats").check
    def cats(ctx: Context) -> Problem | None:
        return Problem("no cats in cats/", "Cats")

    @demo.step("cats").fix
    def fetch_cats(ctx: Context) -> None:
        ctx.say("  fetching cats")

    result = world.run(demo, "setup")
    assert result.code == 1
    assert "  fetching cats" in result.lines
    assert (
        "  missing   cats: cats could not be made ready: no cats in cats/ (./demo.py logs setup) "
        "[README.md, Requirements: Cats]" in result.lines
    )


def three_steps(demo: Demo, calls: list[str], *, b_fix) -> None:
    """Steps a, b and c, each not ready until fixed; `b_fix` is b's fix."""
    made: set[str] = set()
    for name in ("a", "b", "c"):

        @demo.step(name, readme=name.upper()).check
        def check(ctx: Context, name: str = name) -> str | None:
            calls.append(f"check {name}")
            return None if name in made else f"{name} is missing"

        @demo.step(name).fix
        def fix(ctx: Context, name: str = name) -> None:
            calls.append(f"fix {name}")
            if name == "b":
                b_fix()
            made.add(name)


def fail_b() -> None:
    raise StepFailed("no network")


def test_setup_stops_after_failed_fix(world: World):
    demo = Demo("demo-template", "tracker_demo", steps=[])
    calls: list[str] = []
    three_steps(demo, calls, b_fix=fail_b)
    result = world.run(demo, "setup")
    assert result.code == 1
    assert calls == ["check a", "fix a", "check a", "check b", "fix b"]
    assert result.lines[-3:] == [
        "  missing   b: b could not be made ready: no network (./demo.py logs setup) "
        "[README.md, Requirements: B]",
        "setup stopped at b: the steps after it did not run",
        "  NOT RUN   c",
    ]
    log = (world.checkout / ".demo" / "logs" / "setup.log").read_text()
    assert "setup stopped at b: the steps after it did not run\n" in log


class Gate(Cable):
    name = "gate"
    gate = True


def test_setup_stops_after_report_only_problem(world: World):
    demo = Demo("demo-template", "tracker_demo", steps=[Gate()])
    calls: list[str] = []
    three_steps(demo, calls, b_fix=lambda: None)
    result = world.run(demo, "setup")
    assert result.code == 1
    assert calls == []  # no later check or fix ran
    assert result.lines[-4:] == [
        "setup stopped at gate: the steps after it did not run",
        "  NOT RUN   a",
        "  NOT RUN   b",
        "  NOT RUN   c",
    ]


def test_non_gate_report_does_not_stop(world: World):
    demo = Demo("demo-template", "tracker_demo", steps=[Cable()])
    calls: list[str] = []
    three_steps(demo, calls, b_fix=lambda: None)
    result = world.run(demo, "setup")
    assert result.code == 1  # the camera is still missing
    assert calls == [
        "check a",
        "fix a",
        "check a",
        "check b",
        "fix b",
        "check b",
        "check c",
        "fix c",
        "check c",
    ]
    assert "setup stopped" not in result.out and "NOT RUN" not in result.out


def test_baseline_and_pairing_are_gates():
    from sima_demo.steps.board import baseline, pairing

    assert pairing().gate and baseline().gate
    assert ReportOnly.gate is False


def test_a_fixable_step_whose_check_finds_the_board_silent_is_not_fixed(world: World):
    demo = Demo("demo-template", "tracker_demo", steps=[])
    calls: list[str] = []

    @demo.step("net", readme="Net").check
    def net(ctx: Context) -> str | None:
        return None if ctx.remote.answers() else "the board is silent"

    @demo.step("net").fix
    def reach(ctx: Context) -> None:
        calls.append("fix net")

    three_steps(demo, calls, b_fix=lambda: None)
    world.fake.unreachable = True
    result = world.run(demo, "setup")
    assert result.code == 4
    assert "fix net" not in calls and "setup stopped" not in result.out
    assert "  missing   net: the board is silent" in result.out


def test_setup_stop_lists_the_optional_rule_and_logs_not_run(world: World):
    demo = Demo("demo-template", "tracker_demo", steps=[])
    calls: list[str] = []
    three_steps(demo, calls, b_fix=fail_b)
    long_step(demo, calls, ready_at=world.checkout / "built", optional=True)
    result = world.run(demo, "setup")
    assert result.code == 1 and result.lines[-1] == "  NOT RUN   c"
    assert "NOT RUN   build" not in result.out
    log = (world.checkout / ".demo" / "logs" / "setup.log").read_text()
    assert "NOT RUN   c\n" in log


def test_setup_stop_lists_only_the_steps_it_would_have_run(world: World):
    demo = Demo("demo-template", "tracker_demo", steps=[])
    calls: list[str] = []
    three_steps(demo, calls, b_fix=fail_b)
    long_step(demo, calls, ready_at=world.checkout / "built", optional=True)
    result = world.run(demo, "setup", "--only", "a,b,c")
    assert result.code == 1 and "  NOT RUN   c" in result.lines
    assert "NOT RUN   build" not in result.out
    assert world.run(demo, "setup", "--only", "b,c").lines[-2:] == [
        "setup stopped at b: the steps after it did not run",
        "  NOT RUN   c",
    ]


def test_setup_check_reports_all(world: World):
    demo = Demo("demo-template", "tracker_demo", steps=[])
    calls: list[str] = []
    three_steps(demo, calls, b_fix=fail_b)
    result = world.run(demo, "setup", "--check")
    assert result.code == 1
    assert calls == ["check a", "check b", "check c"]
    assert [line.split(":")[0] for line in result.lines[1:]] == [
        "  missing   a",
        "  missing   b",
        "  missing   c",
    ]


def test_up_stops_before_parts(world: World):
    demo, _ = make_demo(world)
    ready(world, demo)
    calls: list[str] = []
    three_steps(demo, calls, b_fix=fail_b)
    result = world.run(demo, "up")
    assert result.code == 1
    assert calls == ["check a", "fix a", "check a", "check b", "fix b"]
    assert "setup stopped at b: the steps after it did not run" in result.lines
    assert "  NOT RUN   c" in result.lines
    assert "demo.py: setup is not complete" in result.err
    assert world.started() == [] and not world.up_file.exists()


def test_a_demo_step_needs_a_check_and_a_fix_unless_it_only_reports(world: World):
    demo, _ = make_demo(world)
    demo.step("half", readme="Half")
    assert world.run(demo, "--help").code == 0  # help needs no complete steps
    with pytest.raises(ValueError, match="half"):
        world.run(demo, "setup", "--check")
    with pytest.raises(ValueError, match="readme"):
        demo.step("unknown")
    with pytest.raises(ValueError, match="only reports"):
        demo.step("report", readme="Report", fixable=False).fix(lambda ctx: None)


def test_a_check_that_fails_is_listed_as_a_problem(world: World):
    demo, _ = make_demo(world)
    failures = {
        "board-tool": CommandFailed("`probe` on the board failed with exit status 3: no probe", 3),
        "own-check": StepFailed("the cats folder is unreadable"),
        "host-file": PermissionError(13, "Permission denied", "/workspace/x"),
    }
    for name, error in failures.items():

        def fails(ctx: Context, error: Exception = error) -> None:
            raise error

        demo.step(name, readme="Odd", fixable=False).check(fails)
    result = world.run(demo, "setup", "--check")
    assert result.code == 1
    assert result.lines[-3:] == [
        "  missing   board-tool: board-tool could not be checked: `probe` on the board failed "
        "with exit status 3: no probe [README.md, Requirements: Odd]",
        "  missing   own-check: own-check could not be checked: the cats folder is unreadable "
        "[README.md, Requirements: Odd]",
        "  missing   host-file: host-file could not be checked: [Errno 13] Permission denied: "
        "'/workspace/x' [README.md, Requirements: Odd]",
    ]


def test_check_board_error_is_the_steps_problem(world: World):
    demo, _ = make_demo(world)
    seen: list[str] = []

    def passes(name: str):
        def check(ctx: Context) -> None:
            seen.append(name)

        return check

    def no_host_address(ctx: Context) -> None:
        raise BoardError("no host address")

    demo.step("a", readme="Odd", fixable=False).check(passes("a"))
    demo.step("b", readme="Odd", fixable=False).check(no_host_address)
    demo.step("c", readme="Odd", fixable=False).check(passes("c"))
    result = world.run(demo, "setup", "--check")
    assert result.code == 1
    assert seen == ["a", "c"]
    assert result.lines[-3:] == [
        "  ok        a",
        "  missing   b: b could not be checked: no host address [README.md, Requirements: Odd]",
        "  ok        c",
    ]


def test_setup_log_has_each_run_and_what_its_fixes_did(world: World):
    demo, parts = make_demo(world)
    parts.download_fails = True
    assert world.run(demo, "setup").code == 1
    log = (world.checkout / ".demo" / "logs" / "setup.log").read_text()
    assert f"./demo.py setup on {TARGET}:22\n" in log
    assert "model: models/m.bin is missing: fixing\n" in log
    assert (
        "model: model could not be made ready: the download failed (./demo.py logs setup)\n" in log
    )
    parts.download_fails = False
    parts.insight.up = False
    assert world.run(demo, "up").code == 1
    log = (world.checkout / ".demo" / "logs" / "setup.log").read_text()
    assert f"./demo.py up on {TARGET}:22\n" in log
    assert "model: fixed\n" in log
    assert f"insight: Insight does not answer at {HOST_IP} (setup cannot fix this)\n" in log


def test_a_fix_runs_its_tools_with_their_output_in_the_setup_log(world: World):
    demo, _ = make_demo(world)
    world.fake.on("npm run build", returncode=1, stdout="building\n", stderr="npm ERR! no src\n")

    @demo.step("page", readme="Page").check
    def page_built(ctx: Context) -> str | None:
        return "the page is not built"

    @demo.step("page").fix
    def build_page(ctx: Context) -> None:
        ctx.run_logged(["npm", "ci"], cwd=ctx.checkout / "ui", input=b"a-secret-token")
        ctx.run_logged(["npm", "run", "build"], cwd=ctx.checkout / "ui", env={"PATH": "/node"})

    result = world.run(demo, "setup")
    assert (
        "  missing   page: page could not be made ready: npm failed with exit status 1: npm ERR! "
        "no src (./demo.py logs setup) [README.md, Requirements: Page]" in result.lines
    )
    log = world.run(demo, "logs", "setup").out
    ui = world.checkout / "ui"
    assert f"$ npm ci (in {ui})\n[exit status 0]\n" in log
    assert f"$ npm run build (in {ui})\nbuilding\nnpm ERR! no src\n[exit status 1]\n" in log
    assert "a-secret-token" not in log
    ci, build = [call for call in world.fake.calls if call.argv[0] == "npm"][:2]
    no_prompts = {**world.environ, "SIMA_CLI_CHECK_FOR_UPDATE": "0"}
    assert (ci.cwd, ci.env, ci.input) == (ui, no_prompts, b"a-secret-token")
    assert build.env == {**no_prompts, "PATH": "/node"}


def test_ctrl_c_outside_the_wait_ends_with_130(world: World):
    demo, _ = make_demo(world)

    @demo.step("slow", readme="Slow", fixable=False).check
    def interrupted(ctx: Context) -> None:
        raise KeyboardInterrupt

    result = world.run(demo, "setup", "--check")
    assert result.code == 130 and result.err.endswith("demo.py: interrupted\n")


# --- up -------------------------------------------------------------------------------------------


def test_up_starts_the_app_and_waits_for_its_first_results(world: World):
    demo, _ = make_demo(world)
    ready(world, demo)
    world.health_after = 3
    result = world.run(demo, "up")
    assert result.code == 0, result.out + result.err
    assert result.lines[-1] == f"the demo is up: {PAGE}"
    [started] = world.started()
    state = f"{world.checkout}/.demo/app"
    for part in (
        f"cd {world.checkout}/board || exit 1;",
        f"DEMO_INSTANCE={world.app} ",
        f"DEMO_INSIGHT_HOST={HOST_IP} ",
        f"DEMO_INSIGHT_OFFER_URL='https://{HOST_IP}:9900/api/channels/{{channel}}/offer' ",
        "DEMO_CHANNEL=0 ",
        "DEMO_PORT=8090 ",
        f"DEMO_STATE_DIR={state} ",
        f'PYTHONPATH={world.checkout}/.demo/board-lib"${{PYTHONPATH:+:$PYTHONPATH}}" ',
        "setsid -f nohup bash -c 'exec ~/pyneat/bin/python -u -m tracker_demo' ",
        f">> {state}/logs/app.log 2>&1 < /dev/null",
    ):
        assert part in started, part
    record = load_up(world.up_file)
    assert record.instance == world.app
    header = shlex.quote(f"--- {record.started}: ./demo.py up on {TARGET}:22")
    assert f"printf '\\n%s\\n' {header} >> {state}/logs/app.log;" in started
    board = record.boards["board"]
    assert board.board.host == BOARD_IP
    assert (board.mode, board.board_dir, board.state_dir) == ("nfs", str(world.checkout), state)
    assert world.health_calls == 4  # three times starting, then ready


def test_up_says_how_long_it_waits_and_what_the_app_reports(world: World):
    demo, _ = make_demo(world, up_timeout_s=40)
    ready(world, demo)
    world.health_after = 20
    world.health_state = "failing"
    result = world.run(demo, "up")
    assert result.code == 5
    assert [line for line in result.lines if "waiting" in line] == [
        "  waiting for the first results (15 s)",
        "  waiting for the first results (30 s); the app says: the pipeline stopped: no frame",
    ]


def test_up_says_the_detail(world: World):
    demo, _ = make_demo(world, up_timeout_s=40)
    ready(world, demo)
    world.health_state = "waiting"
    result = world.run(demo, "up")
    assert result.code == 5
    assert [line for line in result.lines if "waiting" in line] == [
        "  waiting for the first results (loading models (2/3)) (15 s)",
        "  waiting for the first results (loading models (2/3)) (30 s)",
    ]


def test_status_shows_the_detail(world: World):
    demo, _ = make_demo(world)
    ready(world, demo)
    world.run(demo, "up")
    world.health_state = "waiting"
    assert world.run(demo, "status").lines[2] == "app        STARTING (loading models (2/3))"


def test_up_again_changes_nothing(world: World):
    demo, _ = make_demo(world)
    ready(world, demo)
    assert world.run(demo, "up").code == 0
    world.clear_calls()
    again = world.run(demo, "up")
    assert again.code == 0 and again.lines[-1] == f"the demo is up: {PAGE}"
    assert world.started() == [] and world.kills() == []


def test_up_starts_a_dead_app_again(world: World):
    demo, _ = make_demo(world)
    ready(world, demo)
    world.run(demo, "up")
    world.app = None
    result = world.run(demo, "up")
    assert (
        "the demo up started before is gone (./demo.py logs app): starting it again" in result.lines
    )
    assert result.code == 0 and world.app is not None


def test_up_runs_setup_first(world: World):
    demo, parts = make_demo(world)
    result = world.run(demo, "up")
    assert result.code == 0
    assert parts.fixes == 1 and world.app is not None


def test_up_refuses_when_setup_cannot_finish(world: World):
    demo, parts = make_demo(world)
    parts.insight.up = False
    result = world.run(demo, "up")
    assert result.code == 1 and any(line.startswith("  missing   insight") for line in result.lines)
    assert "setup is not complete" in result.err
    assert world.started() == [] and not world.up_file.exists()


def test_an_app_that_dies_while_starting(world: World):
    demo, _ = make_demo(world)
    ready(world, demo)
    world.health_state = "none"
    world.dies = True
    log = world.checkout / ".demo" / "app" / "logs" / "app.log"
    log.parent.mkdir(parents=True)  # as the board's start makes it
    log.write_text("".join(f"line {i}\n" for i in range(30)) + "Traceback: no model\n")
    result = world.run(demo, "up")
    assert result.code == 5 and "the app ended while starting" in result.err
    assert "Traceback: no model" in result.err and "line 9\n" not in result.err  # its last 20
    assert "up failed (./demo.py logs app)" in result.err
    assert not world.up_file.exists()
    assert world.run(demo, "logs").out.endswith("Traceback: no model\n")


def test_up_gives_up_after_its_timeout_and_stops_the_app_again(world: World):
    demo, _ = make_demo(world, up_timeout_s=3)
    ready(world, demo)
    world.health_state = "starting"
    result = world.run(demo, "up")
    assert result.code == 5 and "gave no result in 3 s" in result.err
    assert world.clock.slept == 3 + 1  # the wait, then 1 s for TERM to end it
    assert world.app is None and not world.up_file.exists()
    assert world.run(demo, "down").lines == ["nothing is up"]


def test_up_stops_waiting_on_ctrl_c_and_keeps_its_record(world: World):
    demo, _ = make_demo(world)
    ready(world, demo)
    world.health_state = "starting"

    def interrupt(seconds: float) -> None:
        raise KeyboardInterrupt

    host = world.host()
    host.sleep = interrupt
    with pytest.raises(SystemExit) as exit:
        demo.main(["up"], host=host)
    assert exit.value.code == 130
    assert "up stopped waiting; the demo keeps starting (app)" in host.stderr.getvalue()
    assert world.up_file.exists() and world.app is not None
    assert world.run(demo, "down").code == 0 and world.app is None


def test_one_board_written_two_ways_is_the_same_board():
    assert same_board(Board(host="2001:DB8::7"), Board(host="2001:db8:0::7"))
    assert not same_board(Board(host="fe80::2%eth0"), Board(host="fe80::2%eth1"))
    assert not same_board(Board(host="2001:db8::7"), Board(host="2001:db8::7", port=2222))


def test_up_on_another_board_is_refused(world: World):
    demo, _ = make_demo(world)
    ready(world, demo)
    world.run(demo, "up")
    world.clear_calls()
    result = world.run(demo, "up", "--board", f"sima@{OTHER_IP}")
    assert result.code == 1
    assert f"the demo is up on {TARGET}:22: ./demo.py down first" in result.err
    assert world.fake.remote_commands == []


def test_up_does_not_take_another_apps_answer_for_its_own(world: World):
    demo, _ = make_demo(world)
    ready(world, demo)
    world.health_state = "other"
    result = world.run(demo, "up")
    assert result.code == 5 and f"another app answers on {PAGE}" in result.err
    assert world.app is None and not world.up_file.exists()  # up stopped its own again


def test_up_stops_an_app_whose_start_lost_its_connection(world: World):
    demo, _ = make_demo(world)
    ready(world, demo)
    world.launch_drops = True
    result = world.run(demo, "up")
    assert result.code == 4 and "could not start the app" in result.err
    assert world.app is None and not world.up_file.exists()  # stopped again: the board answers


def test_an_up_of_a_demo_that_needs_no_host_address_comes_up_without_one(world: World):
    world.pairing.write_text(PAIRING.replace(f"export CONTAINER_HOST_IP={HOST_IP}\n", ""))
    world.fake.on("SSH_CLIENT", stdout="fe80::1%e/th")  # an address commands cannot carry
    demo, _ = make_demo(world, env=lambda ctx: {"DEMO_CHANNEL": ctx.settings["channel"]})
    ready(world, demo)
    result = world.run(demo, "up")
    assert result.code == 0, result.out + result.err
    [started] = world.started()
    assert "DEMO_HOST_ADDRESS='' " in started
    assert result.err == (  # said once, with what to do
        f"DEMO_HOST_ADDRESS is empty: this host's address as {TARGET}:22 reaches it is unknown; "
        "a part that needs it: give it as host_address in the setup (setups.toml) or as "
        "CONTAINER_HOST_IP in the pairing\n"
    )
    world.clear_calls()
    again = world.run(demo, "up")  # an up that keeps the part says it again, once
    assert again.code == 0 and again.err == result.err and world.started() == []


def test_a_look_the_board_does_not_answer_while_up_waits_is_no_failure(world: World):
    demo, _ = make_demo(world)
    ready(world, demo)
    world.health_after = 3
    searches = []

    def drops_the_first_search(call: Call) -> Completed:
        searches.append(call)
        return UNREACHABLE if len(searches) == 1 else world._pids(call)

    world.fake.on("grep -Hzx -e DEMO_INSTANCE=", respond=drops_the_first_search)
    result = world.run(demo, "up")
    assert result.code == 0, result.out + result.err
    assert result.lines[-1] == f"the demo is up: {PAGE}"
    assert len(searches) > 1 and world.app is not None


def test_up_keeps_its_record_while_the_recorded_board_does_not_answer(world: World):
    demo, _ = make_demo(world)
    ready(world, demo)
    world.run(demo, "up")
    world.fake.on("grep -Hzx", respond=lambda call: UNREACHABLE)  # silent since setup's checks
    world.clear_calls()
    result = world.run(demo, "up")
    assert result.code == 4
    assert result.err == (
        f"demo.py: the board does not answer at {TARGET}:22: the demo may still run there; "
        "./demo.py status, or ./demo.py down when it answers\n"
    )
    assert world.up_file.exists() and world.started() == []


def test_up_records_the_settings_that_status_and_down_use(world: World):
    class Channel:
        name = "channel"

        def status(self, ctx: Context) -> str:
            return f"OK on {ctx.settings['channel']}"

    demo, _ = make_demo(world, status_parts=[Channel()])
    ready(world, demo)
    assert world.run(demo, "up", "--set", "channel=3").code == 0
    assert load_up(world.up_file).settings == {"channel": "3"}
    world.environ["SIMA_DEMO_CHANNEL"] = "4"
    assert "channel    OK on 3" in world.run(demo, "status").lines


def test_up_starts_the_app_again_when_the_settings_changed(world: World):
    demo, _ = make_demo(world)
    ready(world, demo)
    world.run(demo, "up")
    first = world.app
    world.clear_calls()
    result = world.run(demo, "up", "--set", "channel=3")
    assert result.code == 0, result.out + result.err
    assert "the settings changed since up started the demo: stopping it" in result.lines
    assert world.kills() == [f"kill -TERM -{PID}"]
    [started] = world.started()
    assert "DEMO_CHANNEL=3 " in started and world.app not in (None, first)
    assert load_up(world.up_file).settings == {"channel": "3"}
    world.clear_calls()
    again = world.run(demo, "up", "--set", "channel=3")  # the same settings: kept running
    assert again.code == 0 and world.started() == [] and world.kills() == []


def test_a_plain_up_keeps_the_recorded_settings(world: World):
    demo, _ = make_demo(world)
    ready(world, demo)
    world.run(demo, "up", "--set", "channel=3")
    world.clear_calls()
    plain = world.run(demo, "up")
    assert plain.code == 0, plain.out + plain.err
    assert world.started() == [] and world.kills() == []  # kept running, not restarted
    assert load_up(world.up_file).settings == {"channel": "3"}


def test_a_plain_up_of_a_gone_app_starts_it_with_the_recorded_settings(world: World):
    demo, _ = make_demo(world)
    ready(world, demo)
    world.run(demo, "up", "--set", "channel=3")
    world.app = None
    world.clear_calls()
    assert world.run(demo, "up").code == 0
    [started] = world.started()
    assert "DEMO_CHANNEL=3 " in started


def test_an_explicit_value_beats_the_recorded_one_and_then_stays(world: World):
    demo, _ = make_demo(world)
    ready(world, demo)
    world.run(demo, "up", "--set", "channel=3")
    world.clear_calls()
    world.environ["SIMA_DEMO_CHANNEL"] = "5"
    result = world.run(demo, "up")
    assert "the settings changed since up started the demo: stopping it" in result.lines
    [started] = world.started()
    assert "DEMO_CHANNEL=5 " in started
    del world.environ["SIMA_DEMO_CHANNEL"]
    world.clear_calls()
    assert world.run(demo, "up").code == 0
    assert world.started() == [] and load_up(world.up_file).settings == {"channel": "5"}


def test_the_defaults_apply_again_after_down(world: World):
    demo, _ = make_demo(world)
    ready(world, demo)
    world.run(demo, "up", "--set", "channel=3")
    assert world.run(demo, "down").code == 0
    world.clear_calls()
    assert world.run(demo, "up").code == 0
    assert load_up(world.up_file).settings == {"channel": "0"}
    [started] = world.started()
    assert "DEMO_CHANNEL=0 " in started


def test_a_changed_checkout_and_changed_settings_are_both_named(world: World):
    demo, _ = make_demo(world)
    ready(world, demo)
    copy_mode(world)
    world.run(demo, "up")
    (world.checkout / "board" / "tracker_demo" / "server.py").write_text("# changed\n")
    result = world.run(demo, "up", "--set", "channel=3")
    assert result.code == 0, result.out + result.err
    assert (
        "the checkout and the settings changed since up copied and started the demo: "
        "stopping it to copy it again"
    ) in result.lines


@pytest.mark.parametrize("trouble", ["a bad env name", "no host address"])
@pytest.mark.parametrize("change", ["settings", "copied checkout"])
def test_a_restart_whose_env_fails_keeps_the_running_app_and_its_record(
    world: World, trouble: str, change: str
):
    broken = {"env": False}

    def env(ctx: Context) -> dict[str, str]:
        if broken["env"] and trouble == "a bad env name":
            return {"BAD NAME": "x"}
        return {"DEMO_INSIGHT_HOST": ctx.host_address}

    demo, _ = make_demo(world, env=env)
    ready(world, demo)
    if change == "copied checkout":
        copy_mode(world)
    assert world.run(demo, "up").code == 0
    running, record = world.app, load_up(world.up_file)
    broken["env"] = True
    if trouble == "no host address":  # the board is no longer the paired one by its port
        world.pairing.write_text(PAIRING.replace("PORT=22", "PORT=2222"))
    world.clear_calls()
    if change == "copied checkout":
        (world.checkout / "board" / "tracker_demo" / "server.py").write_text("# changed\n")
        result = world.run(demo, "up", "--board", f"sima@{BOARD_IP}")
    else:
        result = world.run(demo, "up", "--board", f"sima@{BOARD_IP}", "--set", "channel=3")
    assert result.code == 1
    assert world.kills() == [] and world.started() == []
    assert world.app == running and load_up(world.up_file) == record


@pytest.mark.parametrize("name", ["BAD NAME", "1X", "DEMO_INSTANCE", "DEMO_PORT", "PYTHONPATH"])
def test_an_env_the_demo_cannot_set_fails_before_anything_is_copied_or_recorded(
    world: World, name: str
):
    demo, _ = make_demo(world, env=lambda ctx: {name: "x"})
    ready(world, demo)
    copy_mode(world)
    result = world.run(demo, "up")
    assert result.code == 1
    assert result.err == f"demo.py: the demo's env cannot set {name!r}\n"
    assert world.started() == [] and not world.up_file.exists()
    assert not [argv for argv in world.fake.host_commands if argv[0] in ("rsync", "bash")]


def test_an_up_whose_host_address_is_unusable_fails_before_it_starts(world: World):
    world.pairing.write_text(PAIRING.replace(f"export CONTAINER_HOST_IP={HOST_IP}\n", ""))
    demo, _ = make_demo(world)
    ready(world, demo)
    result = world.run(demo, "up")
    assert result.code == 1 and "SSH_CLIENT" in result.err and "is empty" in result.err
    assert world.started() == [] and not world.up_file.exists()


def test_a_page_with_its_own_certificate_is_waited_for_over_https_against_it(world: World):
    world.page = f"https://{BOARD_IP}:8443"
    demo, _ = make_demo(world, page_port=8443, page_cert=".demo/tls/cert.pem")
    ready(world, demo)
    result = world.run(demo, "up")
    assert result.code == 0, result.out + result.err
    assert result.lines[-1] == f"the demo is up: https://{BOARD_IP}:8443"
    cert = str(world.checkout / ".demo" / "tls" / "cert.pem")
    assert world.fetch_options and all(o == {"cafile": cert} for o in world.fetch_options)
    status = world.run(demo, "status")
    assert status.code == 0 and f"page       https://{BOARD_IP}:8443" in status.lines


def test_a_page_without_a_certificate_is_fetched_as_before(world: World):
    demo, _ = make_demo(world)
    ready(world, demo)
    assert world.run(demo, "up").code == 0
    assert world.fetch_options and all(options == {} for options in world.fetch_options)


def test_a_page_that_does_not_show_the_demos_certificate_fails_up_and_status(world: World):
    world.page = f"https://{BOARD_IP}:8090"
    demo, _ = make_demo(world, page_cert="tls/cert.pem")
    ready(world, demo)
    world.certificate_fails = True
    up = world.run(demo, "up")
    assert up.code == 5 and "does not show the certificate" in up.err
    assert "stop what answers there, then ./demo.py up" in up.err
    assert world.app is None and not world.up_file.exists()  # up stopped its own again
    world.certificate_fails = False
    assert world.run(demo, "up").code == 0
    world.certificate_fails = True
    status = world.run(demo, "status")
    assert status.code == 1 and "does not show the certificate" in status.err
    assert "./demo.py down, then ./demo.py up" in status.err


def test_a_missing_certificate_file_fails_up_and_status_without_the_mismatchs_advice(
    world: World,
):
    world.page = f"https://{BOARD_IP}:8090"
    demo, _ = make_demo(world, page_cert="tls/cert.pem")
    ready(world, demo)
    world.certificate_missing = True
    up = world.run(demo, "up")
    assert up.code == 5 and "no certificate " in up.err
    assert "stop what answers there" not in up.err
    world.certificate_missing = False
    assert world.run(demo, "up").code == 0
    world.certificate_missing = True
    status = world.run(demo, "status")
    assert status.code == 1 and "no certificate " in status.err
    assert "./demo.py down, then ./demo.py up" not in status.err


@pytest.mark.parametrize("cert", ["../cert.pem", "/etc/ssl/cert.pem", "", "a/../../b"])
def test_a_page_certificate_outside_the_checkout_is_refused(world: World, cert: str):
    with pytest.raises(ValueError, match="certificate"):
        make_demo(world, page_cert=cert)


def test_selftest_of_an_app_demo_checks_that_the_app_stayed_up(world: World):
    def app_ends(ctx: Context, window: Window) -> list:
        world.app = None  # its processes are gone
        return []

    demo, _ = make_demo(world)
    ready(world, demo)
    result = world.run(demo, "selftest", "--duration", "5")
    assert result.code == 0, result.out + result.err
    assert result.lines[-2:] == ["ok    app stayed up  0 restarts  <= 0", "selftest: PASS"]
    demo, _ = make_demo(world, selftest=[app_ends])
    result = world.run(demo, "selftest", "--duration", "5")
    assert result.code == 1, result.out + result.err
    assert result.lines[-2:] == ["FAIL  app stayed up  0 restarts  <= 0  down", "selftest: FAIL"]


# --- down -----------------------------------------------------------------------------------------


def test_down_stops_what_up_started(world: World):
    demo, _ = make_demo(world)
    ready(world, demo)
    world.run(demo, "up")
    result = world.run(demo, "down")
    assert result.code == 0 and result.lines == ["down"]
    assert world.app is None and not world.up_file.exists()
    assert world.kills() == [f"kill -TERM -{PID}"]
    again = world.run(demo, "down")
    assert again.code == 0 and again.lines == ["nothing is up"]


def test_down_kills_an_app_that_ignores_term(world: World):
    demo, _ = make_demo(world, stop_timeout_s=30)
    ready(world, demo)
    world.run(demo, "up")
    world.stubborn = True
    world.clock.slept = 0
    result = world.run(demo, "down")
    assert result.code == 0 and "the app did not stop in 30 s: killing it" in result.lines
    assert world.kills() == [f"kill -TERM -{PID}", f"kill -KILL -{PID}"]
    assert world.clock.slept == 31  # 30 s for TERM, 1 s after KILL


def test_down_after_a_crash(world: World):
    demo, _ = make_demo(world)
    ready(world, demo)
    world.run(demo, "up")
    world.app = None
    world.clear_calls()
    assert world.run(demo, "down").code == 0
    assert world.kills() == []


def test_down_keeps_its_record_while_the_board_is_unreachable(world: World):
    demo, _ = make_demo(world)
    ready(world, demo)
    world.run(demo, "up")
    world.fake.unreachable = True
    result = world.run(demo, "down")
    assert result.code == 4
    assert "the demo may still run there; run ./demo.py down again" in result.err
    assert world.up_file.exists()


def test_down_keeps_its_record_when_the_board_stops_answering_while_it_stops(world: World):
    demo, _ = make_demo(world)
    ready(world, demo)
    world.run(demo, "up")
    world.stubborn = True

    def term_then_silence(call: Call) -> Completed:
        world.fake.unreachable = True
        return Completed(0, "", "")

    world.fake.on("kill -TERM", respond=term_then_silence)
    result = world.run(demo, "down")
    assert result.code == 4
    assert "the demo may still run there; run ./demo.py down again" in result.err
    assert world.up_file.exists()


def test_a_process_with_another_mark_is_not_the_app(world: World):
    demo, _ = make_demo(world)
    ready(world, demo)
    world.run(demo, "up")
    world.app = "0-0-0"  # the app is gone, its process id now someone else's
    world.clear_calls()
    assert world.run(demo, "status").lines[2].split() == ["app", "DOWN"]
    assert world.run(demo, "down").code == 0
    assert world.kills() == [] and world.app == "0-0-0"


def test_one_up_or_down_at_a_time(world: World):
    demo, _ = make_demo(world)
    ready(world, demo)
    with open(world.checkout / ".demo" / "lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)  # as a running up holds it
        for verb in ("up", "down", "setup"):
            result = world.run(demo, verb)
            assert result.code == 1 and "is running in this checkout" in result.err, verb
    assert world.run(demo, "up").code == 0


# --- status ---------------------------------------------------------------------------------------


def test_status(world: World):
    demo, parts = make_demo(world)
    ready(world, demo)
    down = world.run(demo, "status")
    assert down.code == 1 and down.lines == ["app        DOWN (not up)"]
    world.run(demo, "up")
    up = world.run(demo, "status")
    assert up.code == 0
    assert up.lines == [
        f"board      {TARGET}:22",
        "checkout   nfs",
        "app        OK",
        "insight    OK",
        "source     OK",
        f"page       {PAGE}",
    ]
    world.health_state = "starting"
    assert world.run(demo, "status").lines[2] == "app        STARTING"
    world.health_state = "failing"
    failing = world.run(demo, "status")
    assert failing.code == 1
    assert failing.lines[2] == "app        FAILING (the pipeline stopped: no frame; trying again)"
    assert failing.lines[-1] == "hint       ./demo.py logs app shows why"
    assert "hint" not in " ".join(up.lines)
    world.health_state = "other"
    assert world.run(demo, "status").lines[2] == (
        "app        STARTING (another app answers on the page's port)"
    )
    world.health_state = "ready"
    parts.source.live = False
    source_down = world.run(demo, "status")
    assert source_down.code == 1 and source_down.lines[4] == "source     DOWN (src1 not live)"
    world.app = None
    gone = world.run(demo, "status")
    assert gone.code == 1 and gone.lines[2] == "app        DOWN"
    assert gone.lines[-1] == "hint       ./demo.py logs app shows why"
    world.fake.unreachable = True
    assert world.run(demo, "status").lines[2] == "app        DOWN (the board does not answer)"


def test_status_parts_default_to_the_steps_that_report_a_status(world: World):
    demo, _ = make_demo(world, status_parts=None)
    ready(world, demo)
    world.run(demo, "up")
    assert [line.split()[0] for line in world.run(demo, "status").lines] == [
        "board",
        "checkout",
        "app",
        "insight",
        "page",
    ]


def test_a_wrapped_step_given_as_a_status_part_keeps_its_status_line(world: World):
    class Channel:
        name, fixable = "channel", False

        def check(self, ctx: Context) -> None:
            return None

        def fix(self, ctx: Context) -> None:
            raise AssertionError("only reports")

        def status(self, ctx: Context) -> str:
            return "OK 3 clients"

    step = wrapped(Channel(), check=lambda ctx, step: step.check(ctx))
    demo, _ = make_demo(world, status_parts=[step])
    ready(world, demo)
    world.run(demo, "up")
    assert "channel    OK 3 clients" in world.run(demo, "status").lines


def test_status_part_several_lines(world: World):
    class Streams:
        name = "streams"

        def status(self, ctx: Context) -> list[str]:
            return ["OK detections rois0: 10.1 Hz", "OK objects: 8.0 Hz"]

    demo, _ = make_demo(world, status_parts=[Streams()])
    ready(world, demo)
    world.run(demo, "up")
    status = world.run(demo, "status")
    assert status.code == 0
    first = status.lines.index("streams    OK detections rois0: 10.1 Hz")
    assert status.lines[first + 1] == "streams    OK objects: 8.0 Hz"


@pytest.mark.parametrize(
    ("lines", "code"),
    [
        ("OK", 0),
        ("OK 10 Hz", 0),
        (["OK 10 Hz", "OK  3 Hz"], 0),
        ("SLOW 3 Hz", 1),
        ("OKAY", 1),
        ("ok", 1),
        ("", 1),
        ("  ", 1),
        ([], 1),
        (["OK 10 Hz", "SLOW 3 Hz"], 1),
        (["OK 10 Hz", ""], 1),
    ],
)
def test_status_line_first_word_ok(world: World, lines, code: int):
    class Probe:
        name = "probe"

        def status(self, ctx: Context):
            return lines

    demo, _ = make_demo(world, status_parts=[Probe()])
    ready(world, demo)
    world.run(demo, "up")
    status = world.run(demo, "status")
    assert status.code == code, status.lines
    assert [line for line in status.lines if line.startswith("probe")] != []


@pytest.mark.parametrize(
    ("returns", "says"),
    [
        (None, "the status of probe returned None, not a line of text or a list of lines"),
        (3, "the status of probe returned 3, not a line of text or a list of lines"),
        (b"OK", "the status of probe returned b'OK', not a line of text or a list of lines"),
        (
            ["OK", None],
            "the status of probe returned ['OK', None], not a line of text or a list of lines",
        ),
        (KeyError("rate"), "the demo's status of probe: KeyError: 'rate'"),
    ],
    ids=["None", "number", "bytes", "list with None", "raises"],
)
def test_a_status_part_mistake_is_one_down_line(world: World, returns, says: str):
    """A status that raises or returns anything but its lines is one DOWN line saying so, not
    a traceback; the other parts are still shown and status exits 1."""

    class Probe:
        name = "probe"

        def status(self, ctx: Context):
            if isinstance(returns, Exception):
                raise returns
            return returns

    demo, _ = make_demo(world, status_parts=[Probe()])
    ready(world, demo)
    world.run(demo, "up")
    status = world.run(demo, "status")
    assert status.code == 1, status.out + status.err
    assert f"probe      DOWN ({says})" in status.lines
    assert "app        OK" in status.lines and status.err == ""


def test_status_part_without_lines_says_so(world: World):
    class Probe:
        name = "probe"

        def status(self, ctx: Context) -> list[str]:
            return []

    demo, _ = make_demo(world, status_parts=[Probe()])
    ready(world, demo)
    world.run(demo, "up")
    assert "probe      DOWN (no status line)" in world.run(demo, "status").lines


def test_check_settings_exit_2(world: World):
    seen = []

    def check(settings):
        seen.append(dict(settings))
        return "channel must differ from 7 while it is on" if settings["channel"] == "7" else None

    demo, _ = make_demo(world, check_settings=check)
    ready(world, demo)
    for verb in ("setup", "up"):
        result = world.run(demo, verb, "--set", "channel=7")
        assert result.code == 2, (verb, result.err)
        assert result.err == "demo.py: the settings: channel must differ from 7 while it is on\n"
    assert not world.up_file.exists()
    assert seen[-1] == {"channel": "7"}
    assert world.run(demo, "up", "--set", "channel=3").code == 0


def test_check_settings_none_passes(world: World):
    demo, _ = make_demo(world, check_settings=lambda settings: None)
    ready(world, demo)
    assert world.run(demo, "setup", "--check").code == 0
    assert world.run(demo, "up").code == 0


def test_check_settings_that_raises_is_one_line(world: World):
    def check(settings):
        return settings["nope"]

    demo, _ = make_demo(world, check_settings=check)
    result = world.run(demo, "up")
    assert result.code == 1
    assert result.err == "demo.py: the demo's check_settings: KeyError: 'nope'\n"


def test_check_settings_that_returns_not_text_is_one_line(world: World):
    demo, _ = make_demo(world, check_settings=lambda settings: 3)
    result = world.run(demo, "up")
    assert result.code == 1
    assert result.err == "demo.py: the demo's check_settings returned 3, not a message or None\n"


def test_check_settings_must_be_callable():
    with pytest.raises(ValueError, match="check_settings"):
        Demo("x", "app", steps=[], check_settings="no")


# --- logs -----------------------------------------------------------------------------------------


def test_logs(world: World):
    demo, _ = make_demo(world)
    no_log = world.run(demo, "logs")
    assert no_log.code == 1 and "no app log yet" in no_log.err
    no_setup_log = world.run(demo, "logs", "setup")
    assert no_setup_log.code == 1 and "no setup log yet" in no_setup_log.err
    ready(world, demo)
    world.run(demo, "up")
    log = world.checkout / ".demo" / "app" / "logs" / "app.log"
    log.parent.mkdir(parents=True)
    log.write_text("".join(f"line {i}\n" for i in range(100)))
    assert world.run(demo, "logs").lines == [f"line {i}" for i in range(50, 100)]
    world.environ["DEMO_LOG_LINES"] = "5"
    assert len(world.run(demo, "logs", "app").lines) == 5
    del world.environ["DEMO_LOG_LINES"]
    world.environ["LINES"] = "5"  # a terminal's LINES
    assert len(world.run(demo, "logs", "app").lines) == 50
    assert f"./demo.py setup on {TARGET}:22" in world.run(demo, "logs", "setup").out
    (world.checkout / ".demo" / "logs" / "setup.log").write_text("built\n")
    assert world.run(demo, "logs", "setup").out == "built\n"
    world.environ["DEMO_LOG_LINES"] = "many"
    assert world.run(demo, "logs").code == 2


# --- the board and the host's address -----------------------------------------------------------


def test_the_host_address_on_the_paired_board_is_the_pairings(world: World):
    demo, _ = make_demo(world)
    ready(world, demo)
    assert world.run(demo, "up").code == 0
    assert f"DEMO_INSIGHT_HOST={HOST_IP} " in world.started()[0]
    assert f"https://{HOST_IP}:9900/api/channels/{{channel}}/offer" in world.started()[0]
    assert not [command for command in world.fake.remote_commands if "SSH_CLIENT" in command]


def test_the_host_address_without_one_in_the_pairing_is_where_the_boards_ssh_comes_from(
    world: World,
):
    world.pairing.write_text(PAIRING.replace(f"export CONTAINER_HOST_IP={HOST_IP}\n", ""))
    world.fake.on("SSH_CLIENT", stdout="192.0.2.77")
    demo, _ = make_demo(world)
    ready(world, demo)
    assert world.run(demo, "up").code == 0
    assert "DEMO_INSIGHT_HOST=192.0.2.77 " in world.started()[0]
    probes = [command for command in world.fake.remote_commands if "SSH_CLIENT" in command]
    assert probes == ['printf %s "${SSH_CLIENT%% *}"']


def test_the_paired_board_written_another_way_still_takes_the_pairings_host_address(
    world: World,
):
    world.pairing.write_text(PAIRING.replace(BOARD_IP, "2001:db8::7"))
    demo, _ = make_demo(world)
    paired = Context(demo, world.host(), {"board": Board(host="2001:DB8:0::7")}, {})
    assert paired.host_address == HOST_IP


def test_the_host_address_on_another_board_is_where_its_ssh_comes_from(world: World):
    demo, _ = make_demo(world)
    world.fake.on("SSH_CLIENT", stdout="192.0.2.77")
    other = Context(demo, world.host(), {"board": Board(host=OTHER_IP)}, {})
    assert other.host_address == "192.0.2.77"
    on_another_port = Context(demo, world.host(), {"board": Board(host=BOARD_IP, port=2222)}, {})
    assert on_another_port.host_address == "192.0.2.77"
    paired = Context(demo, world.host(), {"board": Board(host=BOARD_IP)}, {})
    assert paired.host_address == HOST_IP


def test_the_host_address_the_board_sees_may_be_ipv6(world: World):
    demo, _ = make_demo(world)
    world.fake.on("SSH_CLIENT", stdout="fe80::1%eth0")
    other = Context(demo, world.host(), {"board": Board(host="fe80::2%eth0")}, {})
    assert other.host_address == "fe80::1%eth0"


@pytest.mark.parametrize("answer", ["", "-oProxyCommand=x", "fe80::1%e/th", "[::1]", "a;b"])
def test_a_host_address_the_board_reports_that_commands_cannot_carry_is_refused(
    world: World, answer: str
):
    demo, _ = make_demo(world)
    world.fake.on("SSH_CLIENT", stdout=answer)
    with pytest.raises(BoardError, match="SSH_CLIENT"):
        _ = Context(demo, world.host(), {"board": Board(host=OTHER_IP)}, {}).host_address


def test_an_ssh_host_runs_as_its_config_says_and_its_page_is_at_its_address(world: World):
    world.fake.on("ssh -G board-alias", stdout=f"hostname {BOARD_IP}\nuser sima\nport 22\n")
    world.fake.on(
        "ssh -F /dev/null -G board-alias", stdout="hostname board-alias\nuser me\nport 22\n"
    )
    demo, _ = make_demo(world)
    result = world.run(demo, "up", "--board", "board-alias")
    assert result.code == 0, result.out + result.err
    assert result.lines[-1] == f"the demo is up: {PAGE}"
    targets = {call.argv[call.argv.index("--") + 1] for call in world.fake.calls if call.remote}
    assert targets == {"sima@board-alias"}
    assert load_up(world.up_file).boards["board"].board == Board(
        host="board-alias", hostname=BOARD_IP
    )
    assert f"page       {PAGE}" in world.run(demo, "status").lines
    # the paired board by another name: the pairing's host address
    assert f"DEMO_INSIGHT_HOST={HOST_IP} " in world.started()[0]


def test_the_board_data_dir_is_the_nvme_drive_when_one_is_mounted(world: World):
    demo, _ = make_demo(world)
    world.fake.on("/proc/self/mounts", returncode=0)
    ctx = Context(demo, world.host(), {"board": Board(host=BOARD_IP)}, {})
    assert ctx.board_data_dir == "/media/nvme"
    assert ctx.board_data_dir == "/media/nvme"
    probes = [command for command in world.fake.remote_commands if "/proc/self/mounts" in command]
    assert probes == [NVME_PROBE]  # asked once per context


def test_the_board_data_dir_without_an_nvme_drive_is_the_board_users_home(world: World):
    demo, _ = make_demo(world)
    world.fake.on("/proc/self/mounts", returncode=1)
    world.fake.home = "/home/demo-user"
    assert Context(demo, world.host(), {"board": Board(host=BOARD_IP)}, {}).board_data_dir == (
        "/home/demo-user"
    )


@pytest.mark.parametrize("home", ["", "/", "relative", "/home/../etc"])
def test_a_home_the_board_data_dir_cannot_use_is_refused(world: World, home: str):
    demo, _ = make_demo(world)
    world.fake.on("/proc/self/mounts", returncode=1)
    world.fake.home = home
    with pytest.raises(BoardError, match="home folder"):
        _ = Context(demo, world.host(), {"board": Board(host=BOARD_IP)}, {}).board_data_dir


def test_the_board_data_dir_of_a_board_that_does_not_answer(world: World):
    demo, _ = make_demo(world)
    world.fake.unreachable = True
    with pytest.raises(BoardUnreachable):
        _ = Context(demo, world.host(), {"board": Board(host=BOARD_IP)}, {}).board_data_dir


@pytest.mark.parametrize(
    ("mounts", "mounted"),
    [
        ("/dev/nvme0n1p1 /media/nvme ext4 rw,relatime 0 0\n", True),
        ("/dev/mmcblk0p2 / ext4 rw 0 0\n/dev/nvme0n1p1 /media/nvme ext4 rw 0 0\n", True),
        ("/dev/mmcblk0p2 / ext4 rw 0 0\n", False),
        ("/dev/nvme0n1p1 /media/nvme0 ext4 rw 0 0\n", False),
        ("/dev/nvme0n1p1 /media/nvme/data ext4 rw 0 0\n", False),
        ("/media/nvme /mnt ext4 rw 0 0\n", False),
    ],
)
def test_the_nvme_probe_finds_only_a_filesystem_mounted_at_media_nvme(
    tmp_path: Path, mounts: str, mounted: bool
):
    table = tmp_path / "mounts"
    table.write_text(mounts)
    probe = NVME_PROBE.replace("/proc/self/mounts", str(table))
    assert probe != NVME_PROBE
    assert (subprocess.run(["sh", "-c", probe], check=False).returncode == 0) is mounted


# --- the board up used ----------------------------------------------------------------------------


def test_down_and_status_act_on_the_board_up_used(world: World):
    demo, _ = make_demo(world)
    ready(world, demo)
    world.run(demo, "up")
    world.pairing.write_text(PAIRING.replace(BOARD_IP, OTHER_IP))
    world.clear_calls()
    assert f"page       {PAGE}" in world.run(demo, "status").lines
    assert world.run(demo, "down").code == 0
    targets = {call.argv[call.argv.index("--") + 1] for call in world.fake.calls}
    assert targets == {TARGET}


def test_status_down_and_logs_keep_the_checkout_up_used_when_the_board_sees_it_differently(
    world: World,
):
    """Review Focus 2: up ran with the checkout over NFS; then the board stops seeing it (the PC
    exports to a new address). status, logs and down act on the record and never probe again;
    a status part that asks the context where the demo runs gets the record's answer too."""

    class Where:
        name = "where"

        def status(self, ctx: Context) -> str:
            return f"{ctx.mode} {ctx.state_dir}"

    demo, _ = make_demo(world, status_parts=[Where()])
    ready(world, demo)
    world.run(demo, "up")
    copy_mode(world)
    world.clear_calls()
    status = world.run(demo, "status").lines
    assert "checkout   nfs" in status
    assert f"where      nfs {world.checkout}/.demo/app" in status
    log = world.checkout / ".demo" / "app" / "logs" / "app.log"
    log.parent.mkdir(parents=True)
    log.write_text("from the checkout\n")
    assert world.run(demo, "logs").out == "from the checkout\n"
    assert world.run(demo, "down").code == 0 and world.app is None
    assert not [command for command in world.fake.remote_commands if "test -f" in command]
    assert not [argv for argv in world.fake.host_commands if argv[0] in ("rsync", "bash")]


# --- copy mode ------------------------------------------------------------------------------------


def test_copy_mode_copies_the_checkout_before_it_starts_the_app(world: World):
    demo, _ = make_demo(world)
    ready(world, demo)
    copy_mode(world)
    result = world.run(demo, "up")
    assert result.code == 0, result.out + result.err
    texts = [call.text for call in world.fake.calls]
    rsync = next(i for i, text in enumerate(texts) if text.startswith("rsync -a"))
    start = next(i for i, text in enumerate(texts) if "setsid -f nohup" in text)
    assert rsync < start
    assert f"{world.checkout}/ {TARGET}:{BOARD_FOLDER}/checkout.partial/" in texts[rsync]
    started = texts[start]
    assert f"; cd {BOARD_FOLDER}/checkout/board || exit 1;" in started
    assert f"DEMO_STATE_DIR={BOARD_FOLDER}/state " in started
    assert f'PYTHONPATH={BOARD_FOLDER}/lib"${{PYTHONPATH:+:$PYTHONPATH}}" ' in started
    assert f">> {BOARD_FOLDER}/state/logs/app.log 2>&1" in started
    record = load_up(world.up_file).boards["board"]
    assert (record.mode, record.transport) == ("copy", "rsync")
    assert (record.board_dir, record.state_dir) == (
        f"{BOARD_FOLDER}/checkout",
        f"{BOARD_FOLDER}/state",
    )
    assert record.pushed == copy_fingerprint(world.checkout, COPY_EXCLUDES)
    assert world.run(demo, "status").lines[1] == "checkout   copy (rsync)"


def test_the_copy_s_warnings_go_to_the_setup_log_when_it_worked(world: World):
    demo, _ = make_demo(world)
    ready(world, demo)
    copy_mode(world)
    world.fake.on("rsync -a", stderr="rsync: --link-dest arg does not exist: /x\n")
    assert world.run(demo, "up").code == 0
    assert (
        "rsync: rsync: --link-dest arg does not exist: /x\n" in world.run(demo, "logs", "setup").out
    )


def test_copy_mode_copies_again_before_every_start(world: World):
    demo, _ = make_demo(world)
    ready(world, demo)
    copy_mode(world)
    world.run(demo, "up")
    world.app = None  # crashed; the copy on the board may be gone too
    world.clear_calls()
    assert world.run(demo, "up").code == 0
    assert [argv for argv in world.fake.host_commands if argv[0] == "rsync" and "-a" in argv]


def test_copy_mode_adopts_a_running_app_while_the_checkout_is_unchanged(world: World):
    demo, _ = make_demo(world)
    ready(world, demo)
    copy_mode(world)
    world.run(demo, "up")
    world.clear_calls()
    again = world.run(demo, "up")
    assert again.code == 0 and again.lines[-1] == f"the demo is up: {PAGE}"
    assert world.started() == [] and world.kills() == []
    assert not [argv for argv in world.fake.host_commands if argv[0] == "rsync" and "-a" in argv]


def test_copy_mode_stops_the_app_before_it_copies_a_changed_checkout(world: World):
    demo, _ = make_demo(world)
    ready(world, demo)
    copy_mode(world)
    world.run(demo, "up")
    first = world.app
    (world.checkout / "board" / "tracker_demo" / "server.py").write_text("# changed\n")
    world.clear_calls()
    result = world.run(demo, "up")
    assert result.code == 0, result.out + result.err
    texts = [call.text for call in world.fake.calls]
    term = next(i for i, text in enumerate(texts) if text == f"kill -TERM -{PID}")
    rsync = next(i for i, text in enumerate(texts) if text.startswith("rsync -a"))
    start = next(i for i, text in enumerate(texts) if "setsid -f nohup" in text)
    assert term < rsync < start
    assert world.app not in (None, first)


def test_copy_mode_keeps_the_app_when_only_python_caches_appear(world: World):
    demo, _ = make_demo(world)
    ready(world, demo)
    copy_mode(world)
    world.run(demo, "up")
    cache = world.checkout / "board" / "tracker_demo" / "__pycache__"
    cache.mkdir()
    (cache / "__main__.cpython-313.pyc").write_bytes(b"cache")
    (world.checkout / "board" / "loose.pyc").write_bytes(b"cache")
    world.clear_calls()
    assert world.run(demo, "up").code == 0
    assert world.started() == [] and world.kills() == []


def test_copy_mode_keeps_its_record_and_copies_nothing_when_the_app_does_not_stop(world: World):
    demo, _ = make_demo(world)
    ready(world, demo)
    copy_mode(world)
    world.run(demo, "up")
    running = world.app
    (world.checkout / "board" / "tracker_demo" / "server.py").write_text("# changed\n")
    world.stubborn = True
    world.fake.on("kill -KILL", returncode=0)  # and KILL does not end it either
    world.clear_calls()
    result = world.run(demo, "up")
    assert result.code == 1 and "could not make sure the app stopped" in result.err
    assert load_up(world.up_file).instance == running
    assert not [argv for argv in world.fake.host_commands if argv[0] == "rsync" and "-a" in argv]
    assert world.started() == []


def test_copy_mode_logs_come_from_the_board_also_after_down(world: World):
    demo, _ = make_demo(world)
    ready(world, demo)
    copy_mode(world)
    world.run(demo, "up")
    log = f"{BOARD_FOLDER}/state/logs/app.log"
    world.fake.on(f"tail -n 50 -- {log}", stdout="from the board\n")
    assert world.run(demo, "logs").out == "from the board\n"
    assert world.run(demo, "down").code == 0
    assert world.run(demo, "logs").out == "from the board\n"
    world.fake.on(f"tail -n 50 -- {log}", returncode=1, stderr="tail: cannot open\n")
    missing = world.run(demo, "logs")
    assert missing.code == 1 and "no app log yet" in missing.err


# --- a demo without its checkout on the board -----------------------------------------------------


def board_command_demo(**options) -> Demo:
    """A demo of one part: a command on the board that serves the page; no board app."""
    return Demo(
        "demo-template",
        parts=[Part("app", "board", Command("serve --port 8090"), ready=(PageHealth(),))],
        page=Page("app", 8090),
        steps=[Pairing()],
        **options,
    )


def test_checkout_false_copies_nothing_and_probes_nothing(world: World):
    (world.checkout / "demo.py").write_text("# the demo\n")
    demo = board_command_demo(checkout=False)
    assert world.run(demo, "setup").code == 0
    result = world.run(demo, "up")
    assert result.code == 0, result.out + result.err
    texts = [call.text for call in world.fake.calls]
    assert not [text for text in texts if text.startswith("test -f")]  # no probe
    copies = [text for text in texts if text.startswith(("rsync -a", "bash -o pipefail"))]
    assert copies == []  # neither the checkout nor the board-side base, which nothing reads
    made = texts.index(_make_folder(BOARD_FOLDER))
    assert made < next(i for i, text in enumerate(texts) if "setsid -f nohup" in text)
    assert not (world.checkout / ".demo" / "board-lib").exists()
    [started] = world.started()
    assert f"; cd {BOARD_FOLDER}/state || exit 1;" in started
    assert f"DEMO_STATE_DIR={BOARD_FOLDER}/state " in started
    assert f">> {BOARD_FOLDER}/state/logs/app.log 2>&1" in started
    board = load_up(world.up_file).boards["board"]
    assert (board.mode, board.board_dir, board.state_dir, board.transport, board.pushed) == (
        "none",
        None,
        f"{BOARD_FOLDER}/state",
        None,
        None,
    )
    assert world.run(demo, "status").lines[1] == (
        f"checkout   not on the board (folder {BOARD_FOLDER})"
    )
    world.fake.on(f"tail -n 50 -- {BOARD_FOLDER}/state/logs/app.log", stdout="from the board\n")
    assert world.run(demo, "logs").out == "from the board\n"
    world.clear_calls()
    assert world.run(demo, "down").code == 0
    assert world.app is None
    assert not [text for text in world.fake.remote_commands if text.startswith("test -f")]


def test_a_record_without_the_checkout_on_the_board_gives_its_layout_back():
    board = Board(host=BOARD_IP)
    record = BoardRecord(board, "none", None, f"{BOARD_FOLDER}/state", None, None)
    assert Layout.of_record(record, boards=1) == Layout.none(BOARD_FOLDER)
    assert Layout.none(BOARD_FOLDER) == Layout(
        "none", None, f"{BOARD_FOLDER}/state", f"{BOARD_FOLDER}/lib", BOARD_FOLDER
    )
    damaged = BoardRecord(board, "none", None, f"{BOARD_FOLDER}/elsewhere", None, None)
    with pytest.raises(StateError, match="do not fit its none checkout"):
        Layout.of_record(damaged, boards=1)


def test_checkout_false_fails_before_the_start_when_its_board_folder_is_no_real_folder(
    world: World,
):
    (world.checkout / "demo.py").write_text("# the demo\n")
    demo = board_command_demo(checkout=False)
    ready(world, demo)
    world.fake.on(
        _make_folder(BOARD_FOLDER),
        returncode=1,
        stderr=f"sima-demo: the board folder {BOARD_FOLDER} is a symlink or inside one\n",
    )
    result = world.run(demo, "up")
    assert result.code == 1
    assert f"could not make the demo's board folder {BOARD_FOLDER}: " in result.err
    assert "is a symlink or inside one" in result.err
    assert world.started() == [] and not world.up_file.exists()


@pytest.mark.parametrize("checkout", [True, False])
def test_a_checkout_without_demo_py_is_refused_for_a_demo_without_a_board_app(
    world: World, checkout: bool
):
    demo = board_command_demo(checkout=checkout)
    for verb in ("setup", "up", "down", "status", "logs"):
        result = world.run(demo, verb)
        assert result.code == 1, verb
        assert result.err == (
            f"demo.py: {world.checkout} is not the checkout of demo-template: it has no demo.py "
            "(run the demo's own ./demo.py)\n"
        )
    assert world.fake.calls == [] and not (world.checkout / ".demo").exists()


# --- the context's deletes ------------------------------------------------------------------------


def test_the_context_deletes_only_inside_its_roots(world: World):
    demo, _ = make_demo(world)
    copy_mode(world)
    host = world.host()
    ctx = Context(demo, host, {"board": Board(host=BOARD_IP)}, {})
    inside = f"{world.checkout}/.demo/download"
    ctx.delete_host(world.checkout / ".demo" / "download")
    assert world.removed == [inside]
    for outside in (world.checkout, world.checkout / ".demo", world.home):
        with pytest.raises(UnsafeDelete):
            ctx.delete_host(outside)
    assert world.removed == [inside]
    app = world.checkout / ".demo" / "app"
    (app / "logs").mkdir(parents=True)
    for board_users in (app, app / "logs", app / "logs" / "app.log"):
        with pytest.raises(UnsafeDelete, match="the app's folder"):
            ctx.delete_host(board_users)
        with pytest.raises(UnsafeDelete, match="the app's folder"):
            ctx.delete_host_if_present(board_users)
    assert world.removed == [inside]
    ctx.delete_host_if_present(world.checkout / ".demo" / "nothing-here")
    for outside in (world.checkout / "absent", world.home / "absent"):
        with pytest.raises(UnsafeDelete):
            ctx.delete_host_if_present(outside)  # refused even with nothing there
    assert world.removed == [inside]
    ctx.delete_board(f"{BOARD_FOLDER}/lib")
    expected = board_delete_command(f"{BOARD_FOLDER}/lib", BOARD_FOLDER, home="/home/sima")
    assert world.fake.remote_commands[-1] == expected
    with pytest.raises(UnsafeDelete):
        ctx.delete_board(BOARD_FOLDER)


NVME_STACK = "/media/nvme/stack"  # a folder the demo declares on the board


def stack_folders(ctx: Context) -> list[str]:
    return [ctx.settings["stack_dir"]]


def declared_context(world: World, **options) -> Context:
    """The context of a demo without its checkout on the board that declares the board folder
    `stack_dir` (by default NVME_STACK); its board is the FakeBoard, which runs nothing."""
    demo = board_command_demo(
        checkout=False,
        board_folders=stack_folders,
        settings={"stack_dir": NVME_STACK},
        **options,
    )
    return Context(demo, world.host(), {"board": Board(host=BOARD_IP)}, demo.settings)


def test_board_folder_root_is_accepted_for_deletes(world: World):
    ctx = declared_context(world)
    assert ctx.board_roots == (BOARD_FOLDER, NVME_STACK)
    ctx.delete_board(f"{NVME_STACK}/build")
    expected = board_delete_command(f"{NVME_STACK}/build", NVME_STACK, home="/home/sima")
    assert world.fake.remote_commands[-1] == expected
    ctx.delete_board(f"{BOARD_FOLDER}/state/cache")
    expected = board_delete_command(f"{BOARD_FOLDER}/state/cache", BOARD_FOLDER, home="/home/sima")
    assert world.fake.remote_commands[-1] == expected
    sent = list(world.fake.remote_commands)
    for outside in (NVME_STACK, BOARD_FOLDER, "/media/nvme/other", "/home/sima/x", "/"):
        with pytest.raises(UnsafeDelete, match="refusing to delete"):
            ctx.delete_board(outside)
    assert world.fake.remote_commands == sent  # nothing refused reaches the board


@pytest.mark.parametrize(
    ("folder", "why"),
    [
        *[
            (folder, f"{folder!r} cannot be a demo's board folder: refusing")
            for folder in (
                "/home/sima",
                "/home/sima/",
                "/home",
                "/",
                "~",
                "~/stack",
                "",
                "stack",
                "/media/../home/sima",
                "/workspace-rsync",  # one folder below /: too shallow before the mirror check
            )
        ],
        *[
            (folder, f"the board folder {shown} is under /workspace-rsync, which the SDK mirrors")
            for folder, shown in (
                ("/workspace-rsync/x", "/workspace-rsync/x"),
                ("/workspace-rsync//x/y/", "/workspace-rsync/x/y"),
            )
        ],
        *[
            (folder, f"refusing to delete under {folder!r}: it is or contains {BOARD_FOLDER}")
            for folder in (BOARD_FOLDER, "/home/sima/sima-demo")
        ],
    ],
)
def test_declared_board_folder_that_is_the_home_is_refused(world: World, folder: str, why: str):
    ctx = declared_context(world)
    ctx.settings["stack_dir"] = folder
    with pytest.raises(UnsafeDelete) as refused:
        _ = ctx.board_roots
    assert str(refused.value).startswith(f"the demo's board_folders: {why}")
    with pytest.raises(UnsafeDelete):
        ctx.delete_board(f"{BOARD_FOLDER}/state/cache")  # no delete while a root is refused
    assert world.fake.remote_commands == ['printf %s "$HOME"']  # the board's home, asked once


@pytest.mark.parametrize("verb", [["setup", "--check"], ["setup"], ["up"]])
def test_a_declared_board_folder_is_checked_before_any_step_runs(world: World, verb: list[str]):
    (world.checkout / "demo.py").write_text("# the demo\n")
    checked: list[str] = []
    demo = board_command_demo(
        checkout=False, board_folders=stack_folders, settings={"stack_dir": NVME_STACK}
    )

    @demo.step("seen", readme="Seen").check
    def seen(ctx: Context) -> None:
        checked.append("seen")

    @demo.step("seen").fix
    def never(ctx: Context) -> None:
        raise AssertionError("nothing to fix")

    result = world.run(demo, *verb, "--set", "stack_dir=/home/sima")
    assert result.code == 1 and result.out == "" and checked == []
    assert result.err == (
        "demo.py: the demo's board_folders: '/home/sima' cannot be a demo's board folder: refusing "
        "to delete under '/home/sima': it is or contains '/home/sima'\n"
    )
    assert not [text for text in world.fake.remote_commands if "rm -rf" in text]
    assert world.run(demo, *verb).code == 0  # the default folder is one
    assert checked


@pytest.mark.parametrize(
    ("inside", "why"),
    [
        (".", "it is or contains {checkout}/.demo, the demo's own folder"),
        ("..", "it is or contains {checkout}/.demo, the demo's own folder"),
        (".demo", "it is or contains {checkout}/.demo, the demo's own folder"),
        ("src", "it is, contains or lies in the checkout {checkout}, which the board sees"),
        (
            "board/models",
            "it is, contains or lies in the checkout {checkout}, which the board sees",
        ),
    ],
)
def test_a_declared_board_folder_in_or_around_the_checkout_in_nfs_mode_is_refused(
    world: World, inside: str, why: str
):
    declared = os.path.normpath(world.checkout / inside)
    demo = board_command_demo(board_folders=lambda ctx: [declared])
    ctx = Context(demo, world.host(), {"board": Board(host=BOARD_IP)}, {})
    assert ctx.mode == "nfs"
    with pytest.raises(UnsafeDelete) as refused:
        _ = ctx.board_roots
    assert str(refused.value) == (
        f"the demo's board_folders: refusing to delete under {declared!r}: "
        + why.format(checkout=world.checkout)
    )
    assert not [text for text in world.fake.remote_commands if "rm -rf" in text]


def test_a_layout_root_the_board_home_makes_unusable_names_the_demos_board_folder(world: World):
    world.fake.home = f"{world.checkout}/.demo/home"  # a home inside the nfs root
    ctx = Context(board_command_demo(), world.host(), {"board": Board(host=BOARD_IP)}, {})
    with pytest.raises(UnsafeDelete) as refused:
        _ = ctx.board_roots
    assert str(refused.value).startswith(
        f"the demo's board folder '{world.checkout}/.demo': refusing to delete under "
    )


def test_a_board_folders_function_that_deletes_on_the_board_is_refused(world: World):
    def deleting(ctx: Context) -> list[str]:
        ctx.delete_board(f"{NVME_STACK}/x")
        return [NVME_STACK]

    demo = board_command_demo(checkout=False, board_folders=deleting)
    ctx = Context(demo, world.host(), {"board": Board(host=BOARD_IP)}, {})
    with pytest.raises(StepFailed, match="board_folders cannot delete on the board"):
        ctx.delete_board(f"{NVME_STACK}/x")
    assert not [text for text in world.fake.remote_commands if "rm -rf" in text]


@pytest.mark.parametrize("given", ["/media/nvme/stack", [None], 42])
def test_board_folders_gives_a_list_of_folders(world: World, given):
    demo = board_command_demo(checkout=False, board_folders=lambda ctx: given)
    ctx = Context(demo, world.host(), {"board": Board(host=BOARD_IP)}, {})
    with pytest.raises(StepFailed, match="the demo's board_folders gave .*, not a list"):
        _ = ctx.board_roots
    with pytest.raises(ValueError, match="board_folders is a function"):
        board_command_demo(board_folders=["/media/nvme/stack"])


@pytest.mark.parametrize(
    "folders",
    [
        "build",
        ["/abs/build"],
        ["../build"],
        ["a/../../build"],
        ["."],
        ["./"],
        [""],
        [None],
        ["a\0b"],
    ],
)
def test_host_folder_outside_the_checkout_is_refused(folders):
    with pytest.raises(ValueError, match="host_folders|the host folder"):
        board_command_demo(host_folders=folders)


@pytest.mark.parametrize(
    "target", ["elsewhere", "workspace/demo-template", "workspace/demo-template/.demo/app"]
)
def test_a_host_folder_that_a_symlink_leads_elsewhere_is_refused(tmp_path: Path, target: str):
    checkout = tmp_path / "workspace" / "demo-template"
    for folder in (tmp_path / "elsewhere", checkout / ".demo" / "app"):
        (folder / "build").mkdir(parents=True)
    ctx = make_context(board_command_demo(host_folders=["out/logs", "out"]), checkout)
    (checkout / "out").symlink_to(tmp_path / target)
    with pytest.raises(UnsafeDelete, match="'out/logs': it resolves to .*inside the checkout"):
        _ = ctx.host_roots
    with pytest.raises(UnsafeDelete):
        ctx.delete_host(checkout / "out" / "build")
    assert ctx.host.remover.removed == []
    assert (tmp_path / "elsewhere" / "build").is_dir()
    assert (checkout / ".demo" / "app" / "build").is_dir()


def test_host_delete_inside_a_declared_host_folder(tmp_path: Path):
    checkout = tmp_path / "workspace" / "demo-template"
    ctx = make_context(board_command_demo(host_folders=["build/", "./cache"]), checkout)
    assert ctx.host_roots == (checkout / ".demo", checkout / "build", checkout / "cache")
    (checkout / "build" / "obj").mkdir(parents=True)
    (checkout / "build" / "obj" / "x.o").write_text("x")
    (checkout / "src").mkdir()
    ctx.delete_host(checkout / "build" / "obj")
    ctx.delete_host_if_present(checkout / "cache" / "absent")
    assert ctx.host.remover.removed == [str(checkout / "build" / "obj")]
    assert (checkout / "build").is_dir() and not (checkout / "build" / "obj").exists()
    for refused in (checkout / "build", checkout / "src", checkout, checkout / ".demo" / "app"):
        with pytest.raises(UnsafeDelete):
            ctx.delete_host(refused)
    assert ctx.host.remover.removed == [str(checkout / "build" / "obj")]
    assert (checkout / "src").is_dir()


# --- the board-side base --------------------------------------------------------------------------


def base_files(folder: Path) -> list[tuple[str, bytes]]:
    return sorted(
        (str(path.relative_to(folder)), path.read_bytes())
        for path in folder.rglob("*")
        if path.is_file() and "__pycache__" not in path.parts
    )


def test_up_places_the_board_side_base_where_the_app_finds_it(world: World):
    demo, _ = make_demo(world)
    ready(world, demo)
    assert world.run(demo, "up").code == 0
    base = world.checkout / ".demo" / "board-lib"
    assert base_files(base / "sima_demo_board") == base_files(BASE_PACKAGE)
    assert sorted(path.name for path in base.iterdir()) == ["sima_demo_board"]
    assert f'PYTHONPATH={base}"' in world.started()[0]


def test_every_start_replaces_the_base_and_an_adopted_app_keeps_it(world: World):
    demo, _ = make_demo(world)
    ready(world, demo)
    world.run(demo, "up")
    demo_folder = world.checkout / ".demo"
    stale = demo_folder / "board-lib" / "sima_demo_board" / "stale.py"
    stale.write_text("# from an older library\n")
    assert world.run(demo, "up").code == 0  # adopts the running app
    assert stale.exists()
    for _ in range(2):
        world.app = None  # crashed
        assert world.run(demo, "up").code == 0
        assert not stale.exists()
        assert base_files(demo_folder / "board-lib" / "sima_demo_board") == base_files(BASE_PACKAGE)
    assert sorted(path.name for path in demo_folder.iterdir() if "board-lib" in path.name) == [
        "board-lib"
    ]
    assert world.removed == [str(demo_folder / "board-lib.old")] * 2


def test_place_base_restores_after_a_stopped_swap(world: World):
    demo, _ = make_demo(world)
    ready(world, demo)
    world.run(demo, "up")
    demo_folder = world.checkout / ".demo"
    # a swap stopped between its two renames: only board-lib.old is left, whole
    os.rename(demo_folder / "board-lib", demo_folder / "board-lib.old")
    world.app = None  # crashed: the next up places the base again
    assert world.run(demo, "up").code == 0
    assert sorted(path.name for path in demo_folder.iterdir() if "board-lib" in path.name) == [
        "board-lib"
    ]
    assert base_files(demo_folder / "board-lib" / "sima_demo_board") == base_files(BASE_PACKAGE)


def test_copy_mode_copies_the_board_side_base_after_the_checkout(world: World):
    demo, _ = make_demo(world)
    ready(world, demo)
    copy_mode(world)
    assert world.run(demo, "up").code == 0
    texts = [call.text for call in world.fake.calls]
    copies = [i for i, text in enumerate(texts) if text.startswith("rsync -a")]
    start = next(i for i, text in enumerate(texts) if "setsid -f nohup" in text)
    assert len(copies) == 2 and copies[1] < start
    assert f"{world.checkout}/ {TARGET}:{BOARD_FOLDER}/checkout.partial/" in texts[copies[0]]
    assert (
        f"{world.checkout}/.demo/board-lib/ {TARGET}:{BOARD_FOLDER}/lib.partial/"
        in texts[copies[1]]
    )
    assert f"--link-dest={BOARD_FOLDER}/lib " in texts[copies[1]]
    swap = texts[copies[1] + 1]
    assert f"mv -- {BOARD_FOLDER}/lib.partial {BOARD_FOLDER}/lib" in swap
    assert [argv for argv in world.fake.host_commands if argv[:2] == ["rsync", "--version"]] == [
        ["rsync", "--version"]
    ]  # one choice of transfer for both copies


def test_up_fails_before_the_start_when_the_base_cannot_be_copied(world: World):
    demo, _ = make_demo(world)
    ready(world, demo)
    copy_mode(world)
    world.fake.on("lib.partial/", returncode=23, stderr="rsync error: some files were not copied\n")
    result = world.run(demo, "up")
    assert result.code == 1
    assert "could not place the board-side base in " + f"{BOARD_FOLDER}/lib" in result.err
    assert "rsync error" in result.err
    assert world.started() == []


def test_up_keeps_its_context_when_a_base_path_is_a_symlink(world: World):
    demo, _ = make_demo(world)
    ready(world, demo)
    elsewhere = world.root / "elsewhere"
    elsewhere.mkdir()
    (world.checkout / ".demo" / "board-lib.partial").symlink_to(elsewhere)
    result = world.run(demo, "up")
    assert result.code == 1
    assert "could not place the board-side base in " in result.err
    assert "refusing to delete" in result.err and "is a symlink" in result.err
    assert world.started() == [] and world.removed == []


# --- A python that depends on the board -----------------------------------------------------------


def board_python(ctx: Context) -> str:
    return f"{ctx.board_data_dir}/venv/bin/python"


def test_a_python_of_the_context_is_evaluated_per_board_for_the_app(world: World):
    demo, _ = make_demo(world, python=board_python)
    ready(world, demo)
    world.fake.on("/proc/self/mounts", returncode=0)
    assert world.run(demo, "up").code == 0
    assert "exec /media/nvme/venv/bin/python -u -m tracker_demo'" in world.started()[0]
    assert world.run(demo, "down").code == 0
    world.fake.on("/proc/self/mounts", returncode=1)
    world.fake.home = "/home/demo-user"
    assert world.run(demo, "up").code == 0
    assert "exec /home/demo-user/venv/bin/python -u -m tracker_demo'" in world.started()[-1]


@pytest.mark.parametrize("python", ["venv/bin/python", "/opt/x; rm -r y", "~/../x/python", 3])
def test_a_python_of_the_context_that_is_no_board_path_fails_before_anything_starts(
    world: World, python
):
    demo, _ = make_demo(world, python=lambda ctx: python)
    ready(world, demo)
    result = world.run(demo, "up")
    assert result.code == 1 and "python" in result.err
    assert world.started() == [] and not world.up_file.exists()


# --- setup and up use the same settings -----------------------------------------------------------


def with_channel_step(world: World) -> Demo:
    demo, _ = make_demo(world)

    @demo.step("seen", readme="Seen", fixable=False).check
    def seen(ctx: Context) -> str | None:
        return f"channel {ctx.settings['channel']}"

    return demo


def test_setup_check_uses_the_settings_of_up_the_recorded_ones_and_the_explicit_ones(
    world: World,
):
    demo = with_channel_step(world)
    ready_demo, _ = make_demo(world)
    ready(world, ready_demo)
    assert "missing   seen: channel 0" in world.run(demo, "setup", "--check").out
    assert world.run(ready_demo, "up", "--set", "channel=3").code == 0
    assert "missing   seen: channel 3" in world.run(demo, "setup", "--check").out
    assert "missing   seen: channel 3" in world.run(demo, "setup").out
    explicit = world.run(demo, "setup", "--check", "--set", "channel=4").out
    assert "missing   seen: channel 4" in explicit
    world.environ["SIMA_DEMO_CHANNEL"] = "5"
    assert "missing   seen: channel 5" in world.run(demo, "setup", "--check").out
    assert world.run(ready_demo, "down").code == 0
    del world.environ["SIMA_DEMO_CHANNEL"]
    assert "missing   seen: channel 0" in world.run(demo, "setup", "--check").out


def test_up_records_settings_from_the_local_file(world: World):
    demo, _ = make_demo(world)
    ready(world, demo)
    (world.checkout / "demo.local.toml").write_text("[settings]\nchannel = 7\n")
    assert world.run(demo, "up").code == 0
    assert "DEMO_CHANNEL=7 " in world.started()[0]
    assert load_up(world.up_file).settings == {"channel": "7"}
    # the recorded value stays while up, even when the file changes; --set beats it
    (world.checkout / "demo.local.toml").write_text("[settings]\nchannel = 8\n")
    assert world.run(demo, "up").code == 0
    assert load_up(world.up_file).settings == {"channel": "7"}
    assert world.run(demo, "up", "--set", "channel=9").code == 0
    assert load_up(world.up_file).settings == {"channel": "9"}


def test_setup_check_reports_a_removed_key_with_exit_2(world: World):
    demo, _ = make_demo(world, removed={"chan": "it is called channel"})
    (world.checkout / "demo.local.toml").write_text('[settings]\nchan = "3"\n')
    result = world.run(demo, "setup", "--check")
    assert result.code == 2
    assert "chan no longer exists: it is called channel; remove it from demo.local.toml" in (
        result.err
    )
    assert world.fake.calls == []


def test_down_and_status_work_with_a_broken_local_file(world: World):
    demo, _ = make_demo(world)
    ready(world, demo)
    assert world.run(demo, "up").code == 0
    (world.checkout / "demo.local.toml").write_text("[settings\n")
    assert world.run(demo, "status").code == 0
    assert world.run(demo, "logs").code != 2
    assert world.run(demo, "down").code == 0
    assert world.app is None
    again = world.run(demo, "up")
    assert again.code == 2 and "demo.local.toml" in again.err


# --- running as root: the board user gets the app's folder ----------------------------------------

BOARD_IDS = "1001\n1002\n"  # the board user's `id -u` and `id -g`


def as_root(world: World) -> None:
    world.run_as_root()
    world.fake.on("id -u", stdout=BOARD_IDS)


def id_probes(world: World) -> list[str]:
    return [command for command in world.fake.remote_commands if "id -u" in command]


def app_folder(world: World) -> Path:
    return world.checkout / ".demo" / "app"


def test_up_as_root_in_nfs_mode_gives_the_board_user_the_app_s_folder_and_its_logs(world: World):
    demo, _ = make_demo(world)
    ready(world, demo)
    as_root(world)
    assert world.run(demo, "up").code == 0
    app = app_folder(world)
    assert world.given == [(str(app / "logs"), 1001, 1002, 0), (str(app), 1001, 1002, 0)]
    assert id_probes(world) == ["id -u && id -g"]  # asked once
    assert world.started() and f"DEMO_STATE_DIR={app} " in world.started()[0]


def test_up_as_root_gives_nothing_once_the_app_s_folder_is_the_board_users(world: World):
    demo, _ = make_demo(world)
    ready(world, demo)
    as_root(world)
    world.run(demo, "up")
    world.given.clear()
    world.app = None  # a new start
    assert world.run(demo, "up").code == 0
    assert (app_folder(world) / "logs").is_dir()
    assert world.given == [] and world.started()


def test_up_as_root_makes_the_app_s_folder_and_its_logs_readable_by_all_whatever_the_umask(
    world: World,
):
    demo, _ = make_demo(world)
    ready(world, demo)
    as_root(world)
    umask = os.umask(0)
    try:
        assert world.run(demo, "up").code == 0
    finally:
        os.umask(umask)
    app = app_folder(world)
    assert [stat.S_IMODE(path.stat().st_mode) for path in (app, app / "logs")] == [0o755] * 2


def test_up_as_root_gives_an_app_folder_root_made_but_never_gave_and_makes_its_logs(world: World):
    demo, _ = make_demo(world)
    ready(world, demo)
    as_root(world)
    app = app_folder(world)
    app.mkdir()  # an up that stopped before its chown
    assert world.run(demo, "up").code == 0
    assert world.given == [(str(app / "logs"), 1001, 1002, 0), (str(app), 1001, 1002, 0)]


def test_up_as_root_refuses_an_app_folder_of_another_user_and_gives_nothing_in_it(world: World):
    demo, _ = make_demo(world)
    ready(world, demo)
    as_root(world)
    app = app_folder(world)
    (app / "logs").mkdir(parents=True)
    world.owners[app] = 4242  # the user of another board
    result = world.run(demo, "up")
    assert result.code == 1
    assert "belongs to user 4242, not to the board's user 1001" in result.err
    assert "./demo.py down, then remove" in result.err
    assert world.given == [] and world.started() == [] and not world.up_file.exists()


@pytest.mark.parametrize("where", ["folder", "logs"])
@pytest.mark.parametrize("what", ["symlink out", "symlink inside", "file"])
def test_up_as_root_refuses_an_app_folder_that_is_not_where_it_should_be(
    world: World, where: str, what: str
):
    demo, _ = make_demo(world)
    ready(world, demo)
    as_root(world)
    outside = world.root / "outside"
    (outside / "logs").mkdir(parents=True)
    app = app_folder(world)
    path = app if where == "folder" else app / "logs"
    path.parent.mkdir(parents=True, exist_ok=True)
    if what == "symlink out":
        path.symlink_to(outside if where == "folder" else outside / "logs")
    elif what == "symlink inside":
        path.symlink_to(world.checkout / "board")
    else:
        path.write_text("not a folder")
    result = world.run(demo, "up")
    assert result.code == 1
    assert "could not give the board's user the app's folder" in result.err
    assert world.given == [] and world.started() == [] and not world.up_file.exists()


def test_up_as_another_user_makes_and_checks_no_app_folder(world: World):
    demo, _ = make_demo(world)
    ready(world, demo)
    outside = world.root / "outside"
    outside.mkdir()
    assert world.run(demo, "up").code == 0
    assert not app_folder(world).exists()  # the board's start makes it
    assert world.run(demo, "down").code == 0
    app_folder(world).symlink_to(outside)  # not looked at: nothing is given
    assert world.run(demo, "up").code == 0
    assert world.given == [] and id_probes(world) == []


@pytest.mark.parametrize("link", ["log", "logs folder", "pipe"])
def test_logs_app_does_not_follow_a_symlink_in_the_app_s_folder(world: World, link: str):
    demo, _ = make_demo(world)
    ready(world, demo)
    world.run(demo, "up")
    secret = world.root / "outside" / "app.log"
    secret.parent.mkdir()
    secret.write_text("root's secret\n")
    logs = app_folder(world) / "logs"
    if link == "log":
        logs.mkdir(parents=True)
        (logs / "app.log").symlink_to(secret)
    elif link == "pipe":  # nothing writes to it: a blocking read would wait forever
        logs.mkdir(parents=True)
        os.mkfifo(logs / "app.log")
    else:
        app_folder(world).mkdir()
        logs.symlink_to(secret.parent)
    result = world.run(demo, "logs", "app")
    assert result.code == 1 and "root's secret" not in result.out
    assert "cannot read the app log" in result.err


def test_logs_app_reads_a_log_under_an_nfs_lease(world: World, monkeypatch: pytest.MonkeyPatch):
    """In nfs mode the board writes the log over NFS, and the host's NFS server may hold a lease
    on it: a non-blocking open then fails with EAGAIN (2026-12-22, the first `logs` after `up`),
    where a blocking one waits the moment the recall takes."""
    demo, _ = make_demo(world)
    ready(world, demo)
    world.run(demo, "up")
    logs = app_folder(world) / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    (logs / "app.log").write_text("started\n")
    real_open = os.open

    def leased(path, flags, *args, **kwargs):
        if str(path).endswith("app.log") or str(path).startswith("/proc/self/fd/"):
            if flags & os.O_NONBLOCK:
                raise BlockingIOError(errno.EAGAIN, os.strerror(errno.EAGAIN))
        return real_open(path, flags, *args, **kwargs)

    monkeypatch.setattr(os, "open", leased)
    result = world.run(demo, "logs", "app")
    assert result.code == 0, result.err
    assert result.out == "started\n"


def test_status_logs_and_down_of_an_up_before_the_app_s_folder_use_its_record(world: World):
    """An nfs up of v0.2.4 or before recorded the checkout's .demo as the app's state folder."""
    demo, _ = make_demo(world)
    ready(world, demo)
    world.run(demo, "up")
    data = as_v1_record(world)
    data["state_dir"] = f"{world.checkout}/.demo"
    world.up_file.write_text(json.dumps(data))
    (world.checkout / ".demo" / "logs" / "app.log").write_text("from before\n")
    assert world.run(demo, "status").code == 0
    assert world.run(demo, "logs").out == "from before\n"
    assert world.run(demo, "down").code == 0 and world.app is None


def test_up_as_root_never_gives_the_base_which_the_board_only_reads(world: World):
    demo, _ = make_demo(world)
    ready(world, demo)
    as_root(world)
    world.run(demo, "up")
    world.app = None  # a new start places the base again
    assert world.run(demo, "up").code == 0
    base = world.checkout / ".demo" / "board-lib"
    assert not [path for path, *_ in world.given if Path(path).is_relative_to(base)]


def test_up_gives_nothing_when_the_host_does_not_run_as_root(world: World):
    demo, _ = make_demo(world)
    ready(world, demo)
    assert world.run(demo, "up").code == 0
    assert world.given == [] and id_probes(world) == []


def test_up_as_root_in_copy_mode_gives_nothing(world: World):
    demo, _ = make_demo(world)
    ready(world, demo)
    as_root(world)
    copy_mode(world)
    assert world.run(demo, "up").code == 0
    assert world.given == [] and id_probes(world) == []


@pytest.mark.parametrize(
    "answer",
    [
        "",
        "1001\n",
        "x\n1002\n",
        "-1\n1002\n",
        "1 2 3\n",
        "1٣\n2\n",
        "4294967295\n1002\n",  # (uid_t)-1: chown's "leave as it is"
        "1001\n4294967295\n",
        "99999999999999999999999\n1002\n",  # too big for chown: OverflowError
        "1" * 5000 + "\n1002\n",  # too long for int(): ValueError
    ],
)
def test_up_as_root_fails_before_the_start_when_the_board_user_s_ids_are_no_numbers(
    world: World, answer: str
):
    demo, _ = make_demo(world)
    ready(world, demo)
    world.euid = 0
    world.fake.on("id -u", stdout=answer)
    result = world.run(demo, "up")
    assert result.code == 1
    assert "could not give the board's user the app's folder" in result.err
    assert "not its user's and group's ids" in result.err
    assert world.given == [] and world.started() == [] and not world.up_file.exists()


def test_up_as_root_fails_before_the_start_when_the_board_stops_answering(world: World):
    demo, _ = make_demo(world)
    ready(world, demo)
    world.euid = 0
    world.fake.on("id -u", returncode=255, stderr="ssh: connect to host: No route to host\n")
    result = world.run(demo, "up")
    assert result.code == 4 and "could not give the board's user" in result.err
    assert world.given == [] and world.started() == [] and not world.up_file.exists()


def root_context(world: World) -> Context:
    demo, _ = make_demo(world)
    return Context(demo, world.host(), {"board": Board(host=BOARD_IP, user="sima")}, {})


def test_give_to_board_gives_the_demos_own_files_in_the_checkout_to_the_board_user(world: World):
    as_root(world)
    tls = world.checkout / "tls"
    tls.mkdir()
    (tls / "key.pem").write_text("key")
    (tls / "cert.pem").write_text("cert")
    (world.checkout / "cert-link.pem").symlink_to(tls / "cert.pem")  # a symlink inside
    ctx = root_context(world)
    ctx.give_to_board("tls/key.pem", tls / "cert.pem", world.checkout / "cert-link.pem")
    assert world.given == [
        (str(tls / "key.pem"), 1001, 1002, 0),
        (str(tls / "cert.pem"), 1001, 1002, 0),
        (str(tls / "cert.pem"), 1001, 1002, 0),
    ]
    assert id_probes(world) == ["id -u && id -g"]


def test_give_to_board_does_nothing_unless_root_in_nfs_mode(world: World):
    (world.checkout / "key.pem").write_text("key")
    ctx = root_context(world)
    ctx.give_to_board("key.pem")  # not root
    as_root(world)
    copy_mode(world)
    copied = root_context(world)
    copied.give_to_board("key.pem")
    assert world.given == [] and id_probes(world) == []


@pytest.mark.parametrize("root", [False, True])
@pytest.mark.parametrize("where", ["above", "home", "checkout", "symlink out", "symlink folder"])
def test_give_to_board_refuses_what_lies_outside_the_checkout(world: World, root: bool, where: str):
    if root:
        as_root(world)
    outside = world.root / "outside"
    outside.mkdir()
    (outside / "key.pem").write_text("key")
    (world.checkout / "out.pem").symlink_to(outside / "key.pem")
    (world.checkout / "out").symlink_to(outside)
    path = {
        "above": world.checkout / ".." / ".." / "outside" / "key.pem",
        "home": world.home,
        "checkout": world.checkout,
        "symlink out": "out.pem",
        "symlink folder": "out/key.pem",
    }[where]
    ctx = root_context(world)
    (world.checkout / "inside.pem").write_text("key")
    with pytest.raises(StepFailed, match="inside the checkout"):
        ctx.give_to_board("inside.pem", path)
    assert world.given == []


@pytest.mark.parametrize("root", [False, True])
@pytest.mark.parametrize(
    "path", ["tls", ".demo/up.json", ".demo/board-lib/sima_demo_board/__init__.py", "demo-link"]
)
def test_give_to_board_gives_only_files_outside_the_demo_folder(
    world: World, root: bool, path: str
):
    """A folder given away lets the board user swap what root writes in it later; `.demo` is
    root's (the app's folder is given by up)."""
    if root:
        as_root(world)
    demo, _ = make_demo(world)
    ready(world, demo)
    world.run(demo, "up")
    world.given.clear()
    (world.checkout / "tls").mkdir()
    (world.checkout / "demo-link").symlink_to(world.checkout / ".demo" / "up.json")
    ctx = root_context(world)
    with pytest.raises(StepFailed, match="only files outside"):
        ctx.give_to_board(path)
    assert world.given == []


def test_give_to_board_fails_for_a_path_that_is_not_there(world: World):
    ctx = root_context(world)
    with pytest.raises(FileNotFoundError):
        ctx.give_to_board("tls/key.pem")
    assert world.given == []


def test_a_step_that_gives_its_files_to_the_board_user_in_setup(world: World):
    demo, _ = make_demo(world)

    @demo.step("tls", readme="TLS").check
    def tls_present(ctx: Context) -> str | None:
        return None if (ctx.checkout / "tls" / "key.pem").is_file() else "no key"

    @demo.step("tls").fix
    def make_tls(ctx: Context) -> None:
        key = ctx.checkout / "tls" / "key.pem"
        key.parent.mkdir()
        key.write_text("key")
        key.chmod(0o600)
        ctx.give_to_board(key)

    as_root(world)
    assert world.run(demo, "setup").code == 0
    assert world.given == [(str(world.checkout / "tls" / "key.pem"), 1001, 1002, 0)]


# --- a demo's python or env that raises -----------------------------------------------------------


def raises_key_error(ctx: Context):
    return {}["channel"]


@pytest.mark.parametrize("what", ["python", "env"])
def test_a_python_or_env_that_raises_fails_up_with_one_line(world: World, what: str):
    demo, _ = make_demo(world, **{what: raises_key_error})
    ready(world, demo)
    result = world.run(demo, "up")
    assert result.code == 1
    assert result.err == f"demo.py: the demo's {what}: KeyError: 'channel'\n"
    assert world.started() == [] and not world.up_file.exists()


@pytest.mark.parametrize("what", ["python", "env"])
def test_a_python_or_env_passes_the_librarys_own_errors_on(world: World, what: str):
    def fails(ctx: Context):
        raise StepFailed("no venv on the board yet")

    def board_error(ctx: Context):
        raise BoardError("the board reports the home folder /")

    for function, message in ((fails, "no venv on the board yet"), (board_error, "home folder /")):
        demo, _ = make_demo(world, **{what: function})
        ready(world, demo)
        result = world.run(demo, "up")
        assert result.code == 1
        assert result.err.startswith("demo.py: ") and message in result.err
        assert "the demo's" not in result.err and "Traceback" not in result.err


def test_a_python_that_raises_is_a_problem_of_the_step_that_needs_it_in_setup(world: World):
    demo = Demo(
        "demo-template",
        "tracker_demo",
        steps=[],
        python=raises_key_error,
    )

    @demo.step("venv", readme="Venv", fixable=False).check
    def venv(ctx: Context) -> str | None:
        return f"no {ctx.python}"

    result = world.run(demo, "setup", "--check")
    assert result.code == 1
    assert "venv could not be checked: the demo's python: KeyError: 'channel'" in result.out


# --- a checkout whose .demo v0.2.4 gave to the board user -----------------------------------------

# Neither root nor the checkout's owner, whoever runs the tests (CI's runner is user 1001).
STRANGER = os.getuid() + 4242


@pytest.mark.parametrize("verb", ["setup", "up"])
@pytest.mark.parametrize("given", [".demo", ".demo/logs"])
def test_root_refuses_a_demo_folder_v0_2_4_gave_to_the_board_user(
    world: World, verb: str, given: str
):
    demo, _ = make_demo(world)
    ready(world, demo)
    as_root(world)
    world.owners[world.checkout / given] = STRANGER
    result = world.run(demo, verb)
    assert result.code == 1
    assert (
        "this .demo was given away by sima-demo v0.2.4: ./demo.py down, then remove .demo"
        in result.err
    )
    assert world.given == [] and world.started() == []


def test_root_downs_a_demo_folder_v0_2_4_gave_away_as_the_refusal_says(world: World):
    demo, _ = make_demo(world)
    ready(world, demo)
    assert world.run(demo, "up").code == 0
    as_root(world)
    world.owners[world.checkout / ".demo"] = STRANGER
    assert world.run(demo, "down").code == 0 and world.app is None


def test_root_uses_a_demo_folder_of_the_checkouts_owner(world: World):
    demo, _ = make_demo(world)
    ready(world, demo)
    as_root(world)
    owner = os.stat(world.checkout).st_uid
    world.owners[world.checkout / ".demo"] = owner
    world.owners[world.checkout / ".demo" / "logs"] = owner
    assert world.run(demo, "up").code == 0


def test_another_user_refuses_nothing(world: World):
    demo, _ = make_demo(world)
    ready(world, demo)
    as_root(world)
    world.euid = 1000  # the owners stay as the test reports them, but the host is not root
    world.owners[world.checkout / ".demo"] = STRANGER
    assert world.run(demo, "setup").code == 0


@pytest.mark.parametrize("name", ["lock", "logs/setup.log", "up.json.tmp"])
def test_the_librarys_own_files_in_the_demo_folder_are_never_written_through_a_symlink(
    world: World, name: str
):
    demo, _ = make_demo(world)
    ready(world, demo)
    target = world.root / "outside" / "file"
    target.parent.mkdir()
    target.write_text("root's file\n")
    planted = world.checkout / ".demo" / name
    planted.unlink(missing_ok=True)
    planted.symlink_to(target)
    result = world.run(demo, "up")
    assert result.code == 1 and "symbolic links" in result.err
    assert target.read_text() == "root's file\n"
    assert world.started() == []


def test_down_on_an_unreachable_board_exits_4(world: World):
    demo, _ = make_demo(world)
    ready(world, demo)
    world.run(demo, "up")
    world.fake.unreachable = True
    result = world.run(demo, "down")
    assert result.code == 4
    assert result.err == (
        f"demo.py: the board does not answer at {TARGET}:22: the demo may still run there; run "
        "./demo.py down again\n"
    )


def test_up_that_times_out_exits_5(world: World):
    demo, _ = make_demo(world, up_timeout_s=3)
    ready(world, demo)
    world.health_state = "starting"
    result = world.run(demo, "up")
    assert result.code == 5
    assert result.err.endswith(
        "demo.py: the demo gave no result in 3 s (waiting for the first results): ./demo.py "
        "logs app\n"
    )


def test_up_whose_app_ends_while_starting_exits_5(world: World):
    demo, _ = make_demo(world)
    ready(world, demo)
    world.health_state = "none"
    world.dies = True
    result = world.run(demo, "up")
    assert result.code == 5
    assert result.err.endswith("demo.py: up failed (./demo.py logs app)\n")


def test_status_on_an_unreachable_board_still_exits_1(world: World):
    demo, _ = make_demo(world)
    ready(world, demo)
    world.run(demo, "up")
    world.fake.unreachable = True
    result = world.run(demo, "status")
    assert result.code == 1
    assert result.lines[2] == "app        DOWN (the board does not answer)"


def test_logs_on_an_unreachable_board_exits_4(world: World):
    demo, _ = make_demo(world)
    ready(world, demo)
    copy_mode(world)
    world.run(demo, "up")
    world.fake.unreachable = True
    result = world.run(demo, "logs")
    assert result.code == 4
    assert result.err.startswith(f"demo.py: the board does not answer at {BOARD_IP}: the app's log")


def test_up_exits_4_when_the_copy_hits_an_unreachable_board(world: World):
    demo, _ = make_demo(world)
    ready(world, demo)
    copy_mode(world)
    world.fake.on("rsync -a", respond=lambda call: UNREACHABLE)
    result = world.run(demo, "up")
    assert result.code == 4
    assert "could not copy the checkout to the board" in result.err
    assert world.started() == []


# --- roles, setups and the record -----------------------------------------------------------------

SETUPS = f"""\
default = "one"

[setups.one]
label = "one board for both"
host_address = "192.0.2.50"
roles = {{ stage0 = "sima@{BOARD_IP}", stage1 = "sima@{BOARD_IP}" }}
options = {{ link_label = "Ethernet" }}

[setups.two]
label = "two boards"
roles = {{ stage0 = "sima@{BOARD_IP}", stage1 = "sima@{OTHER_IP}" }}

[setups.same]
label = "the boards of two under another name"
roles = {{ stage0 = "sima@{BOARD_IP}", stage1 = "sima@{OTHER_IP}" }}
"""


def staged_demo(world: World, **options) -> Demo:
    (world.checkout / "setups.toml").write_text(SETUPS)
    demo, _ = make_demo(world, roles=("stage0", "stage1"), **options)
    ready(world, demo)
    return demo


def test_status_and_down_act_on_a_v1_record(world: World):
    """Review Focus 1: a demo up with sima-demo v0.2 is still seen and stopped after the update."""
    demo, _ = make_demo(world)
    ready(world, demo)
    copy_mode(world)
    world.run(demo, "up")
    as_v1_record(world)
    world.pairing.write_text(PAIRING.replace(BOARD_IP, OTHER_IP))
    world.clear_calls()
    status = world.run(demo, "status")
    assert status.code == 0, status.out + status.err
    assert status.lines[:3] == [
        f"board      {TARGET}:22",
        "checkout   copy (rsync)",
        "app        OK",
    ]
    assert world.run(demo, "down").code == 0 and world.app is None
    assert not world.up_file.exists()
    targets = {
        call.argv[call.argv.index("--") + 1] for call in world.fake.calls if "--" in call.argv
    }
    assert targets == {TARGET}


def test_up_over_a_v1_record_restarts_once_saying_why(world: World):
    demo, _ = make_demo(world)
    ready(world, demo)
    world.run(demo, "up", "--set", "channel=3")
    first = world.app
    as_v1_record(world)
    result = world.run(demo, "up")
    assert result.code == 0, result.out + result.err
    assert "the demo was started by an older sima-demo: starting it again" in result.lines
    assert world.app != first and len(world.kills()) == 1
    record = load_up(world.up_file)
    assert record.version == 2 and record.settings == {"channel": "3"}  # kept over the restart
    [part] = record.parts
    assert (part.name, part.where) == ("app", "board") and part.fingerprint
    world.clear_calls()
    again = world.run(demo, "up")
    assert again.code == 0 and world.started() == [] and world.kills() == []


def test_a_changed_setting_still_restarts_a_v2_record(world: World):
    demo, _ = make_demo(world)
    ready(world, demo)
    world.run(demo, "up")
    fingerprint = load_up(world.up_file).parts[0].fingerprint
    result = world.run(demo, "up", "--set", "channel=3")
    assert "the settings changed since up started the demo: stopping it" in result.lines
    assert load_up(world.up_file).parts[0].fingerprint != fingerprint


def test_up_records_the_setup_and_each_roles_board(world: World):
    demo = staged_demo(world)
    result = world.run(demo, "up", "--setup", "two")
    assert result.code == 0, result.out + result.err
    record = load_up(world.up_file)
    assert record.setup.name == "two"
    assert {role: board.board for role, board in record.boards.items()} == {
        "stage0": Board(host=BOARD_IP),
        "stage1": Board(host=OTHER_IP),
    }
    assert [(part.name, part.where) for part in record.parts] == [("app", "stage0")]
    [started] = world.started()
    assert f"DEMO_INSIGHT_HOST={HOST_IP} " in started  # two has no host_address: the pairing's
    # down and status act on the record: the app's role, whatever the setups file says now
    (world.checkout / "setups.toml").write_text("broken [")
    assert world.run(demo, "status").code == 0
    assert world.run(demo, "down").code == 0 and world.app is None


def test_up_takes_the_setups_default_and_its_host_address(world: World):
    demo = staged_demo(world)
    result = world.run(demo, "up")
    assert result.code == 0, result.out + result.err
    assert load_up(world.up_file).setup.name == "one"
    [started] = world.started()
    assert "DEMO_INSIGHT_HOST=192.0.2.50 " in started


def test_up_on_another_setup_than_the_running_one_is_refused(world: World):
    demo = staged_demo(world)
    assert world.run(demo, "up", "--setup", "two").code == 0
    world.clear_calls()
    result = world.run(demo, "up", "--setup", "same")
    assert result.code == 1
    assert "the demo is up with the setup two: ./demo.py down first" in result.err
    other = world.run(demo, "up", "--setup", "two", "--board", f"stage1=sima@{BOARD_IP}")
    assert other.code == 1
    assert (
        f"the demo is up on stage0 {TARGET}:22, stage1 sima@{OTHER_IP}:22: ./demo.py down first"
        in other.err
    )
    assert world.fake.remote_commands == [] and world.started() == []
    assert world.run(demo, "up", "--setup", "two").code == 0


def test_a_multi_role_demo_without_a_setup_names_the_boards_it_needs(world: World):
    demo, _ = make_demo(world, roles=("stage0", "stage1"))
    result = world.run(demo, "setup", "--board", f"stage0={TARGET}")
    assert result.code == 2
    assert "no board for stage1" in result.err
    assert world.fake.remote_commands == []


@pytest.mark.parametrize("verb", ["setup", "up", "selftest"])
@pytest.mark.parametrize("case", ["no board", "bad --board", "broken boards.toml", "ssh -G fails"])
def test_a_board_that_cannot_be_resolved_is_a_configuration_error_exit_2(
    world: World, verb: str, case: str
):
    demo, _ = make_demo(world)
    args: tuple[str, ...] = ()
    if case == "no board":
        world.pairing.unlink()  # the test's own pairing file: no board, no --board
        says = "no board: DEVKIT_SYNC_DEVKIT_IP is not set in "
    elif case == "bad --board":
        args, says = ("--board", "sima@bad host"), "--board: 'bad host' is not a valid host"
    elif case == "broken boards.toml":
        (world.checkout / "boards.toml").write_text("broken [")
        args, says = ("--board", "lab"), "cannot read the boards file "
    else:
        world.fake.on("ssh -G lab-host", returncode=255, stderr="ssh: bad configuration option\n")
        args, says = ("--board", "lab-host"), "ssh -G lab-host failed with exit status 255"
    result = world.run(demo, verb, *args)
    assert result.code == 2, result.out + result.err
    [line] = result.err.splitlines()
    assert line.startswith("demo.py: ") and says in line
    assert "./demo.py --help" not in line  # a configuration error, not a usage error
    assert world.fake.remote_commands == []


def test_board_errors_from_a_record_or_at_runtime_stay_exit_1(world: World):
    demo, _ = make_demo(world)
    ready(world, demo)
    assert world.run(demo, "up").code == 0
    data = json.loads(world.up_file.read_text())
    data["boards"]["board"]["board"]["host"] = "bad host"
    world.up_file.write_text(json.dumps(data))
    status = world.run(demo, "status")
    assert status.code == 1 and "is damaged" in status.err and "--help" not in status.err
    # at runtime: test_an_up_whose_host_address_is_unusable_fails_before_it_starts (exit 1)


def test_logs_of_a_v1_copy_mode_record_come_from_its_board(world: World):
    demo, _ = make_demo(world)
    ready(world, demo)
    copy_mode(world)
    world.run(demo, "up")
    as_v1_record(world)
    world.fake.on(f"tail -n 50 -- {BOARD_FOLDER}/state/logs/app.log", stdout="from the board\n")
    result = world.run(demo, "logs")
    assert (result.code, result.out) == (0, "from the board\n")


def test_a_record_whose_app_runs_on_no_role_is_damaged(world: World):
    demo, _ = make_demo(world)
    ready(world, demo)
    world.run(demo, "up")
    data = json.loads(world.up_file.read_text())
    data["parts"][0]["where"] = "host"
    world.up_file.write_text(json.dumps(data))
    for verb in ("status", "down"):
        result = world.run(demo, verb)
        assert result.code == 1, verb
        assert result.err == (
            f"demo.py: {world.up_file} is damaged (the app runs on 'host', which is no role of "
            "the record): remove it and stop the app on the board by hand\n"
        )


def test_status_and_down_get_the_recorded_setup_whatever_setups_toml_says(world: World):
    class Link:
        name = "link"

        def status(self, ctx: Context) -> str:
            return f"OK over {ctx.setup.options['link_label']} from {ctx.host_address}"

    demo = staged_demo(world, status_parts=[Link()])
    assert world.run(demo, "up", "--setup", "one").code == 0
    (world.checkout / "setups.toml").write_text("broken [")
    status = world.run(demo, "status")
    assert "link       OK over Ethernet from 192.0.2.50" in status.lines
    assert load_up(world.up_file).setup.label == "one board for both"
    assert world.run(demo, "down").code == 0 and world.app is None


def one_board_setups(world: World, board: str) -> None:
    (world.checkout / "setups.toml").write_text(
        f'default = "lab"\n[setups.lab]\nlabel = "the lab"\nroles = {{ board = "{board}" }}\n'
    )


def test_up_on_a_setup_of_a_v1_records_board_restarts_it_once(world: World):
    demo, _ = make_demo(world)
    ready(world, demo)
    world.run(demo, "up")
    as_v1_record(world)
    one_board_setups(world, TARGET)
    result = world.run(demo, "up")
    assert result.code == 0, result.out + result.err
    assert "the demo was started by an older sima-demo: starting it again" in result.lines
    assert len(world.kills()) == 1 and load_up(world.up_file).setup.name == "lab"
    world.clear_calls()
    assert world.run(demo, "up").code == 0 and world.started() == [] and world.kills() == []


def test_up_on_a_setup_of_another_board_than_a_v1_records_is_refused(world: World):
    demo, _ = make_demo(world)
    ready(world, demo)
    world.run(demo, "up")
    running = world.app
    as_v1_record(world)
    one_board_setups(world, f"sima@{OTHER_IP}")
    world.clear_calls()
    result = world.run(demo, "up")
    assert result.code == 1
    assert f"the demo is up on {TARGET}:22: ./demo.py down first" in result.err
    assert world.app == running and world.fake.remote_commands == []


# --- Step flags: checked only in up, optional, --only, states, roles ------------------------------


def long_step(demo: Demo, calls: list[str], *, ready_at: Path, **options) -> None:
    """A step that takes long: `ready_at` is what its fix makes."""

    @demo.step("build", readme="Build", **options).check
    def built(ctx: Context) -> str | None:
        calls.append("check")
        return None if ready_at.exists() else "the build is missing"

    @demo.step("build").fix
    def build(ctx: Context) -> None:
        calls.append("fix")
        ready_at.write_text("built")


def test_up_does_not_fix_a_check_only_step_and_names_setup(world: World):
    demo, _ = make_demo(world)
    ready(world, demo)
    calls: list[str] = []
    long_step(demo, calls, ready_at=world.checkout / "built", in_up="check")
    result = world.run(demo, "up")
    assert result.code == 1
    assert "demo.py: build is not ready (the build is missing): run ./demo.py setup" in result.err
    assert calls == ["check"] and world.started() == [] and not world.up_file.exists()


def test_up_names_every_check_only_step_that_is_not_ready(world: World):
    demo, parts = make_demo(world)
    ready(world, demo)
    calls: list[str] = []
    long_step(demo, calls, ready_at=world.checkout / "built", in_up="check")

    @demo.step("bags", readme="Bags", in_up="check").check
    def bags(ctx: Context) -> str:
        return "no bags"

    @demo.step("bags").fix
    def convert(ctx: Context) -> None:
        raise AssertionError("up must not fix")

    @demo.step("late", readme="Late").check
    def late(ctx: Context) -> str:
        return "late is missing"

    @demo.step("late").fix
    def make_late(ctx: Context) -> None:
        raise AssertionError("nothing is fixed after the first check-only step")

    result = world.run(demo, "up")
    assert result.code == 1
    assert (
        "demo.py: build is not ready (the build is missing); bags is not ready (no bags): "
        "run ./demo.py setup" in result.err
    )
    log = (world.checkout / ".demo" / "logs" / "setup.log").read_text()
    assert "build: the build is missing (up only checks this step)\n" in log
    assert "bags: no bags (up only checks this step)\n" in log
    assert calls == ["check"] and world.started() == []


def test_setup_fixes_a_check_only_step(world: World):
    demo, _ = make_demo(world)
    ready(world, demo)
    calls: list[str] = []
    long_step(demo, calls, ready_at=world.checkout / "built", in_up="check")
    assert world.run(demo, "setup").code == 0
    assert calls == ["check", "fix", "check"]
    assert world.run(demo, "up").code == 0  # ready now: up only checks


def stated_step(demo: Demo, name: str, state: str, calls: list[str], **options) -> None:
    """A step whose check finds it not ready in `state` until its fix ran (`calls` says)."""

    @demo.step(name, readme=name.title(), **options).check
    def looked(ctx: Context) -> Problem | None:
        calls.append(f"check {name}")
        return None if f"fix {name}" in calls else Problem(f"{name} is {state}", "X", state=state)

    @demo.step(name).fix
    def made(ctx: Context) -> None:
        calls.append(f"fix {name}")


OUTDATED_IN_UP = (
    "  OUTDATED  bags: bags is outdated [README.md, Requirements: X]; up runs with it, "
    "./demo.py setup brings it up to date"
)


def test_up_runs_with_a_present_step_that_is_outdated(world: World):
    demo, _ = make_demo(world)
    ready(world, demo)
    calls: list[str] = []
    stated_step(demo, "bags", "outdated", calls, in_up="present")
    stated_step(demo, "late", "missing", calls)
    result = world.run(demo, "up")
    assert result.code == 0, result.out + result.err
    assert OUTDATED_IN_UP in result.lines
    log = (world.checkout / ".demo" / "logs" / "setup.log").read_text()
    assert f"{OUTDATED_IN_UP.strip()}\n" in log
    assert calls == ["check bags", "check late", "fix late", "check late"]
    assert world.started() and world.up_file.exists()


@pytest.mark.parametrize("state", ["missing", "badsum"])
def test_up_refuses_a_present_step_in_any_other_state(world: World, state: str):
    demo, _ = make_demo(world)
    ready(world, demo)
    calls: list[str] = []
    stated_step(demo, "bags", state, calls, in_up="present")
    result = world.run(demo, "up")
    assert result.code == 1
    assert f"demo.py: bags is not ready (bags is {state}): run ./demo.py setup" in result.err
    assert "OUTDATED" not in result.out
    assert calls == ["check bags"] and world.started() == [] and not world.up_file.exists()


def test_up_still_refuses_a_check_only_step_that_is_outdated(world: World):
    demo, _ = make_demo(world)
    ready(world, demo)
    calls: list[str] = []
    stated_step(demo, "bags", "outdated", calls, in_up="check")
    result = world.run(demo, "up")
    assert result.code == 1
    assert "demo.py: bags is not ready (bags is outdated): run ./demo.py setup" in result.err
    assert calls == ["check bags"] and world.started() == []


def test_up_on_a_silent_board_still_names_an_outdated_check_only_step(world: World):
    demo, _ = make_demo(world)
    ready(world, demo)
    calls: list[str] = []
    stated_step(demo, "bags", "outdated", calls, in_up="check")
    world.fake.unreachable = True
    result = world.run(demo, "up")
    assert result.code == 4
    assert "demo.py: bags is not ready (bags is outdated): run ./demo.py setup" in result.err
    assert "OUTDATED" not in result.out and world.started() == []


def test_up_on_a_silent_board_blames_the_board_not_an_outdated_present_step(world: World):
    """The board's own problem refuses up; the present step is not named as a blocker, so the
    user is not sent to a long setup when a board that answers is all that is missing."""
    demo, _ = make_demo(world)
    ready(world, demo)
    calls: list[str] = []
    stated_step(demo, "bags", "outdated", calls, in_up="present")
    world.fake.unreachable = True
    result = world.run(demo, "up")
    assert result.code == 4
    assert f"  missing   pairing: the board does not answer at {TARGET} " in result.out
    assert OUTDATED_IN_UP in result.lines
    assert result.err.splitlines()[-1] == (
        "demo.py: setup is not complete: fix what is listed above, then run ./demo.py up again"
    )
    assert "bags is not ready" not in result.err and world.started() == []


@pytest.mark.parametrize("present_first", [False, True])
def test_up_names_only_the_check_only_step_beside_an_outdated_present_one(
    world: World, present_first: bool
):
    demo, _ = make_demo(world)
    ready(world, demo)
    calls: list[str] = []
    if present_first:
        stated_step(demo, "bags", "outdated", calls, in_up="present")
    long_step(demo, calls, ready_at=world.checkout / "built", in_up="check")
    if not present_first:
        stated_step(demo, "bags", "outdated", calls, in_up="present")
    result = world.run(demo, "up")
    assert result.code == 1
    assert result.err.splitlines()[-1] == (
        "demo.py: build is not ready (the build is missing): run ./demo.py setup"
    )
    assert OUTDATED_IN_UP in result.lines
    order = ["check bags", "check"] if present_first else ["check", "check bags"]
    assert calls == order and world.started() == []


def test_setup_treats_a_present_step_as_any_step(world: World):
    demo, _ = make_demo(world)
    ready(world, demo)
    calls: list[str] = []
    stated_step(demo, "bags", "outdated", calls, in_up="present")
    check = world.run(demo, "setup", "--check")
    assert check.code == 1
    assert "  OUTDATED  bags: bags is outdated [README.md, Requirements: X]" in check.lines
    assert calls == ["check bags"]
    assert world.run(demo, "setup").code == 0
    assert calls == ["check bags", "check bags", "fix bags", "check bags"]
    up = world.run(demo, "up")
    assert up.code == 0 and "OUTDATED" not in up.out


@pytest.mark.parametrize("wrap", [False, True])
def test_a_class_step_with_an_unknown_in_up_is_refused(world: World, wrap: bool):
    class Bags:
        name = "bags"
        fixable = False

        def __init__(self, in_up: str):
            self.in_up = in_up

        def check(self, ctx: Context) -> None:
            return None

        def fix(self, ctx: Context) -> None:
            raise AssertionError("never fixed")

    def demo_with(in_up: str) -> Demo:
        step = wrapped(Bags(in_up)) if wrap else Bags(in_up)
        return Demo("demo-template", "tracker_demo", steps=[step])

    for verb in (("setup", "--check"), ("up",), ("status",), ("down",)):
        for wrong in ("sometimes", None):
            result = world.run(demo_with(wrong), *verb)
            assert (result.code, result.out) == (1, ""), verb
            assert result.err == (
                f"demo.py: the step 'bags': in_up is 'fix', 'check' or 'present', not {wrong!r}\n"
            )
    assert world.run(demo_with("present"), "setup", "--check").code == 0


def test_optional_step_runs_only_with_only(world: World):
    demo, _ = make_demo(world)
    ready(world, demo)
    calls: list[str] = []
    long_step(demo, calls, ready_at=world.checkout / "built", optional=True)
    assert world.run(demo, "setup").code == 0 and calls == []
    assert world.run(demo, "up").code == 0 and calls == []
    check = world.run(demo, "setup", "--check")
    assert check.code == 0 and calls == []
    assert "  SKIPPED   build (optional: setup --only build)" in check.lines
    only = world.run(demo, "setup", "--only", "build")
    assert only.code == 0 and calls == ["check", "fix", "check"]
    assert only.lines == ["setup done: ./demo.py up starts the demo"]  # the others did not run
    assert world.run(demo, "setup", "--check", "--only=build").lines[-2:] == [
        "  ok        build",
        "ready",
    ]


def test_only_with_an_unknown_step_is_a_usage_error(world: World):
    demo, _ = make_demo(world)
    result = world.run(demo, "setup", "--only", "pairing,cats")
    assert result.code == 2
    assert "--only names no step cats (the steps: pairing, insight, model)" in result.err
    assert world.run(demo, "up", "--only", "pairing").code == 2


def test_check_prints_outdated_state(world: World):
    demo, _ = make_demo(world)

    @demo.step("tool", readme="Tool", fixable=False).check
    def tool(ctx: Context) -> Problem:
        return Problem("tool 1 is installed, 2 is needed", "Tool", state="outdated")

    @demo.step("data", readme="Data", fixable=False).check
    def data(ctx: Context) -> Problem:
        return Problem("data does not match its checksum", "Data", state="badsum")

    lines = world.run(demo, "setup", "--check").lines
    assert (
        "  OUTDATED  tool: tool 1 is installed, 2 is needed [README.md, Requirements: Tool]"
        in lines
    )
    assert (
        "  BADSUM    data: data does not match its checksum [README.md, Requirements: Data]"
        in lines
    )
    assert "  missing   model: models/m.bin is missing [README.md, Requirements: Model]" in lines
    assert Problem("m", "R") == Problem("m", "R", state="missing")
    with pytest.raises(ValueError, match="state"):
        Problem("m", "R", state="skipped")


def test_step_runs_with_its_roles_context(world: World):
    demo = staged_demo(world)
    seen: dict[str, str] = {}

    def record(name: str, **options) -> None:
        @demo.step(name, readme=name.title(), fixable=False, **options).check
        def look(ctx: Context) -> None:
            seen[name] = ctx.board.host

    record("first")
    record("second", role="stage1")
    record("on-host", role=HOST)
    world.run(demo, "setup", "--check", "--setup", "two")
    assert seen == {"first": BOARD_IP, "second": OTHER_IP, "on-host": BOARD_IP}
    with pytest.raises(ValueError, match="'stage9'"):
        demo.step("lost", readme="Lost", role="stage9")


def test_a_failed_fix_keeps_the_problems_state(world: World):
    demo, _ = make_demo(world)

    @demo.step("tool", readme="Tool").check
    def tool(ctx: Context) -> Problem:
        return Problem("tool 1 is installed, 2 is needed", "Tool", state="outdated")

    @demo.step("tool").fix
    def upgrade(ctx: Context) -> None:
        raise StepFailed("no network")

    lines = world.run(demo, "setup").lines
    assert any(
        line.startswith("  OUTDATED  tool: tool could not be made ready: no network")
        for line in lines
    )
