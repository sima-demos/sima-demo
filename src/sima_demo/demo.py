"""A demo and its verbs: setup, up, down, status and logs, as today's demo.sh has them.

A demo's `demo.py` builds one `Demo` (its name, board app, steps and settings) and calls
`demo.main()`. `up` records the board, the checkout's layout there and the mark (`DEMO_INSTANCE`)
it gives the app in `.demo/up.json` before it starts anything, so `down`, `status` and `logs` act
on what `up` used, never on what the board looks like now.
"""

from __future__ import annotations

import os
import re
import secrets
import shlex
import stat
import sys
import time
from collections import deque
from collections.abc import Callable, Mapping
from datetime import datetime
from functools import cached_property
from pathlib import Path
from typing import NoReturn

from sima_demo.boards import (
    Board,
    BoardError,
    boards_files,
    resolve_board,
)
from sima_demo.cli import (
    EXIT_DOCKER,
    EXIT_FAILED,
    EXIT_NOT_UP,
    EXIT_OK,
    EXIT_UNREACHABLE,
    EXIT_USAGE,
    USAGE,
    Args,
    UsageError,
    parse,
)
from sima_demo.context import (
    HOST_STATE,
    Context,
    Host,
    Layout,
    demo_code,
    refuse_a_given_demo_folder,
)
from sima_demo.remote import (
    COPY_EXCLUDES,
    DEMO_NAME,
    NOT_CHECKED,
    BoardUnreachable,
    CommandFailed,
    check_python,
    copy_fingerprint,
    shell_python,
)
from sima_demo.safety import UnsafeDelete
from sima_demo.settings import (
    SETTINGS_ENV_PREFIX,
    LocalConfig,
    Setting,
    load_local,
    resolve_settings,
)
from sima_demo.state import (
    Failing,
    StateError,
    UpRecord,
    app_pids,
    checkout_lock,
    forget_up,
    load_up,
    save_up,
)
from sima_demo.steps import (
    Detailed,
    FunctionStep,
    Problem,
    StatusPart,
    Step,
    StepBuilder,
    StepFailed,
)
from sima_demo.steps._files import checkout_file

DEFAULT_PYTHON = "~/pyneat/bin/python"
PROGRESS_EVERY_S = 15
APP_LOG_TAIL = 20  # lines of the app's log shown when it ends while starting
DEFAULT_LOG_LINES = 50
APP_LOG = "logs/app.log"  # in the app's state folder
DOWN_UNREACHABLE = "DOWN (the board does not answer)"
ENV_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
RESERVED_ENV = ("DEMO_INSTANCE", "DEMO_PORT", "DEMO_STATE_DIR", "PYTHONPATH")  # up sets these
SETTING_KEY = re.compile(r"[a-z0-9_]+")  # so that SIMA_DEMO_<KEY upper-cased> names one setting
# What preparing the board side in up (the .demo's owner, the base) can fail with.
PREPARE_ERRORS = (BoardError, BoardUnreachable, CommandFailed, OSError, StepFailed, UnsafeDelete)


class _NotChecked(Problem):
    """A step that needs the board, after pairing found it does not answer: not checked, so
    not fixed either."""


class Failed(Exception):
    """The verb failed; the message says why and what to do (exit 1)."""


class Unreachable(Failed):
    """A board the verb acts on does not answer (exit 4)."""


class NotUp(Failed):
    """A part of the demo did not come up (exit 5)."""


class DockerUnavailable(Failed):
    """Docker is not usable on this host (exit 6)."""


def _failure(error: Exception) -> type[Failed]:
    """The exception for a failed board action: Unreachable when the board did not answer."""
    return Unreachable if isinstance(error, BoardUnreachable) else Failed


def describe(board: Board) -> str:
    target = f"{board.ssh_target}:{board.port}"
    return f"{board.name} ({target})" if board.name else target


def same_board(one: Board, other: Board) -> bool:
    return (one.user, one.host, one.port, one.folder) == (
        other.user,
        other.host,
        other.port,
        other.folder,
    )


class Demo:
    """One demo: its name (the board folder's name in copy mode), its board app (the module in
    `board/<app>/`), the steps setup runs in order and the settings they and `env` read. The
    app's page answers on `page_port`, over HTTPS when the demo gives its certificate
    (`page_cert`, a path in the checkout such as `tls/cert.pem`). The board's Python (`python`)
    is a path, or a function of the context for one that depends on the board (`ctx.python`)."""

    def __init__(
        self,
        name: str,
        app: str,
        *,
        steps: list[Step],
        settings: Mapping[str, str | Setting] | None = None,
        removed: Mapping[str, str] | None = None,
        env: Callable[[Context], Mapping[str, str]] | None = None,
        page_port: int = 8090,
        page_cert: str | None = None,
        up_timeout_s: int = 120,
        stop_timeout_s: int = 30,
        status_parts: list[StatusPart] | None = None,
        python: str | Callable[[Context], str] = DEFAULT_PYTHON,
    ):
        if not DEMO_NAME.fullmatch(name):
            raise ValueError(
                f"the demo name {name!r} is not one folder name (letters, digits, '.', '_' and "
                "'-', starting with a letter or digit)"
            )
        if not (app.isascii() and app.isidentifier()):
            raise ValueError(f"the app {app!r} is not a Python module name")
        if not callable(python):
            check_python(python)
        for key in [*(settings or {}), *(removed or {})]:
            if not (isinstance(key, str) and SETTING_KEY.fullmatch(key)):
                raise ValueError(
                    f"the setting {key!r} is not a setting name (a-z, 0-9 and '_', so that "
                    f"{SETTINGS_ENV_PREFIX}<KEY> sets it)"
                )
        self.name = name
        self.app = app
        self.steps: list[Step] = []
        for step in steps:
            self._add(step)
        self.setting_specs = {
            key: spec if isinstance(spec, Setting) else Setting(spec)
            for key, spec in (settings or {}).items()
        }
        for key, spec in self.setting_specs.items():
            if problem := spec.problem(spec.default):
                raise ValueError(f"the default of the setting {key!r} is invalid: {problem}")
        self.settings = {key: spec.default for key, spec in self.setting_specs.items()}
        self.removed = dict(removed or {})
        if both := sorted(set(self.removed) & set(self.setting_specs)):
            raise ValueError(f"{', '.join(both)} is both a setting and a removed setting")
        self.env = env or (lambda ctx: {})
        self.page_port = page_port
        # The page's own certificate (a path in the checkout): the page is HTTPS, checked
        # against exactly this certificate.
        self.page_cert = None if page_cert is None else checkout_file(page_cert, "page certificate")
        self.up_timeout_s = up_timeout_s
        self.stop_timeout_s = stop_timeout_s
        self._status_parts = status_parts
        self.python = python

    def _add(self, step: Step) -> None:
        if any(known.name == step.name for known in self.steps):
            raise ValueError(f"the demo has a step named {step.name!r} already")
        self.steps.append(step)

    @property
    def status_parts(self) -> list[StatusPart]:
        """The parts `status` shows beside the app: as given, else the steps that have a
        status."""
        if self._status_parts is not None:
            return list(self._status_parts)
        return [step for step in self.steps if isinstance(step, StatusPart)]

    def step(self, name: str, *, readme: str | None = None, fixable: bool = True) -> StepBuilder:
        """A demo's own step, run after the steps given to Demo in the order they are defined:

            @demo.step("cats", readme="Cats").check
            def cats_present(ctx): ...   # None, or what is missing (a message or a Problem)

            @demo.step("cats").fix
            def fetch_cats(ctx): ...     # raises StepFailed when it cannot

        The first call names the README section (under Requirements) its problems point to.
        """
        for known in self.steps:
            if known.name == name:
                if not isinstance(known, FunctionStep):
                    raise ValueError(f"the step {name!r} is not one of the demo's own")
                return StepBuilder(known)
        if readme is None:
            raise ValueError(f"the new step {name!r} needs a readme section")
        step = FunctionStep(name, readme, fixable)
        self._add(step)
        return StepBuilder(step)

    def _check_steps(self) -> None:
        """Every own step has what it needs to run (a demo author's mistake otherwise)."""
        for step in self.steps:
            if isinstance(step, FunctionStep) and (missing := step.missing()):
                raise ValueError(missing)

    def main(self, argv: list[str] | None = None, *, host: Host | None = None) -> NoReturn:
        """Run the command line `argv` (default: the script's) and exit with its code."""
        raise SystemExit(self.run(argv, host=host))

    def run(self, argv: list[str] | None = None, *, host: Host | None = None) -> int:
        """Run the command line `argv`; returns the exit code (see the exit codes in USAGE)."""
        host = host or Host()
        argv = list(sys.argv[1:] if argv is None else argv)
        try:
            args = parse(argv)
            if args is None:
                print(USAGE, end="", file=host.out)
                return EXIT_OK
            self._check_steps()
            self._check_checkout(host.checkout)
            return _Session(self, host, args).run()
        except UsageError as error:
            if not argv:
                print(USAGE, end="", file=host.err)
            print(f"demo.py: {error} (./demo.py --help)", file=host.err)
            return EXIT_USAGE
        except (Unreachable, BoardUnreachable) as error:
            print(f"demo.py: {error}", file=host.err)
            return EXIT_UNREACHABLE
        except NotUp as error:
            print(f"demo.py: {error}", file=host.err)
            return EXIT_NOT_UP
        except DockerUnavailable as error:
            print(f"demo.py: {error}", file=host.err)
            return EXIT_DOCKER
        except (
            Failed,
            BoardError,
            CommandFailed,
            StateError,
            UnsafeDelete,
            OSError,  # on the host: a read-only or full disk, a .demo that is no folder
        ) as error:
            print(f"demo.py: {error}", file=host.err)
            return EXIT_FAILED
        except KeyboardInterrupt:
            print("\ndemo.py: interrupted", file=host.err)
            return 130

    def _check_checkout(self, checkout: Path) -> None:
        """The checkout is this demo's: it has the board app. The default checkout is the running
        script's folder, which is not the demo's when it runs from elsewhere (a REPL, a test)."""
        app = f"board/{self.app}/__main__.py"
        if not (checkout / app).is_file():
            raise Failed(
                f"{checkout} is not the checkout of {self.name}: it has no {app} (run the demo's "
                "own ./demo.py)"
            )


class _Session:
    """One verb of one demo on this host."""

    def __init__(self, demo: Demo, host: Host, args: Args):
        self.demo = demo
        self.host = host
        self.args = args
        self.state = host.checkout / HOST_STATE
        self.up_file = self.state / "up.json"
        self.last_up_file = self.state / "last-up.json"
        self.board_silent = False  # a step found the board not answering: setup ends with 4

    @cached_property
    def local(self) -> LocalConfig:
        """`demo.local.toml`, read on first use: only setup and up resolve settings from it, so
        `down`, `status` and `logs` (they act on the record) work with a broken file."""
        return load_local(self.host.checkout)

    def _settings_over(self, record: UpRecord | None) -> dict[str, str]:
        """The settings `setup` and `up` run with: the demo's defaults, `demo.local.toml`, the
        recorded ones (they stay until `down`), then `SIMA_DEMO_<KEY>` and `--set`."""
        return resolve_settings(
            self.demo.setting_specs,
            self.demo.removed,
            local=self.local,
            recorded={} if record is None else record.settings,
            environ=self.host.environ,
            given=self.args.settings,
        )

    def run(self) -> int:
        verbs = {
            "setup": self.setup,
            "up": self.up,
            "down": self.down,
            "status": self.status,
            "logs": self.logs,
        }
        return verbs[self.args.verb]()

    # --- contexts ----------------------------------------------------------------------------

    def _board(self) -> Board:
        env = self.host.environ
        return resolve_board(
            self.args.board,
            pairing=self.host.pairing_file,
            boards_files=boards_files(env, self.host.checkout),
            env=env,
            runner=self.host.runner,
        )

    def _context(self, board: Board, settings: Mapping[str, str]) -> Context:
        return Context(self.demo, self.host, board, settings, local=self.local)

    def _recorded(self, record: UpRecord) -> Context:
        """The context up used: its board, layout and settings (a later --set changes none)."""
        settings = {**self.demo.settings, **record.settings}
        return Context(
            self.demo,
            self.host,
            record.board,
            settings,
            layout=Layout.of_record(record),
        )

    def _forget(self) -> None:
        forget_up(self.up_file, self.last_up_file)

    # --- setup -------------------------------------------------------------------------------

    def setup(self) -> int:
        board = self._board()
        if self.args.check:
            ctx = self._context(board, self._settings_over(load_up(self.up_file)))
            self.host.say(f"setup --check on {describe(board)}:")
            if self._run_setup(ctx, fix=False):
                return EXIT_UNREACHABLE if self.board_silent else EXIT_FAILED
            self.host.say("ready")
            return 0
        refuse_a_given_demo_folder(self.host)
        with checkout_lock(self.state):
            ctx = self._context(board, self._settings_over(load_up(self.up_file)))
            if self._run_setup(ctx, fix=True):
                raise self._incomplete("fix what is listed above, then run it again")
        self.host.say("setup done: ./demo.py up starts the demo")
        return 0

    def _run_setup(self, ctx: Context, *, fix: bool) -> bool:
        """Every step's check, and its fix when `fix` and it has one; lists what is left.
        True when something is left. With `fix`, setup.log gets what was found and done."""
        left = False
        if fix:
            now = datetime.now().astimezone().isoformat(timespec="seconds")
            ctx.log_setup(f"\n--- {now}: ./demo.py {self.args.verb} on {describe(ctx.board)}")
        for step in self.demo.steps:
            problem = self._check(ctx, step)
            if problem is not None and fix:
                if isinstance(problem, _NotChecked):
                    ctx.log_setup(f"{step.name}: {problem.message}")
                elif step.fixable:
                    ctx.log_setup(f"{step.name}: {problem.message}: fixing")
                    problem = self._fix(ctx, step, problem)
                    ctx.log_setup(f"{step.name}: {problem.message if problem else 'fixed'}")
                else:
                    ctx.log_setup(f"{step.name}: {problem.message} (setup cannot fix this)")
            if problem is None:
                if not fix:
                    detail = f" ({step.detail(ctx)})" if isinstance(step, Detailed) else ""
                    self.host.say(f"  {'ok':<9} {step.name}{detail}")
                continue
            self.host.say(
                f"  {'missing':<9} {step.name}: {problem.message} "
                f"[README.md, Requirements: {problem.readme}]"
            )
            left = True
        return left

    def _incomplete(self, what_to_do: str) -> Failed:
        """Setup left something: exit 4 when a step found the board not answering, else 1."""
        error = Unreachable if self.board_silent else Failed
        return error(f"setup is not complete: {what_to_do}")

    def _check(self, ctx: Context, step: Step) -> Problem | None:
        try:
            return step.check(ctx)
        except BoardUnreachable as error:
            self.board_silent = True
            if str(error) == NOT_CHECKED:
                return _NotChecked(NOT_CHECKED, "Pairing")
            return Problem(str(error), "Pairing")
        except (CommandFailed, StepFailed, OSError) as error:
            readme = getattr(step, "readme", None) or step.name
            return Problem(f"{step.name} could not be checked: {error}", readme)

    def _fix(self, ctx: Context, step: Step, problem: Problem) -> Problem | None:
        try:
            step.fix(ctx)
        except (StepFailed, CommandFailed, BoardUnreachable, OSError, UnsafeDelete) as error:
            self.board_silent = self.board_silent or isinstance(error, BoardUnreachable)
            reason, readme = str(error), problem.readme
        else:
            after = self._check(ctx, step)
            if after is None:
                return None
            reason, readme = after.message, after.readme
        return Problem(
            f"{step.name} could not be made ready: {reason} (./demo.py logs setup)", readme
        )

    # --- up ----------------------------------------------------------------------------------

    def up(self) -> int:
        board = self._board()
        refuse_a_given_demo_folder(self.host)
        with checkout_lock(self.state):
            record = load_up(self.up_file)
            if record is not None and not same_board(record.board, board):
                raise Failed(f"the demo is up on {describe(record.board)}: ./demo.py down first")
            ctx = self._context(board, self._settings_over(record))
            if self._run_setup(ctx, fix=True):
                raise self._incomplete("fix what is listed above, then run ./demo.py up again")
            self._python(ctx)  # a demo's mistake fails before anything changes
            own_env = None
            if record is not None:
                recorded = self._recorded(record)
                try:
                    pids = app_pids(recorded.remote, record.instance)
                except BoardUnreachable:
                    raise Unreachable(
                        f"the board does not answer at {describe(record.board)}: the demo may "
                        "still run there; ./demo.py status, or ./demo.py down when it answers"
                    ) from None
                if pids:
                    why = self._why_restart(record, ctx.settings)
                    if why is None:
                        self._wait_ready(recorded, record)
                        return 0
                    own_env = self._own_env(ctx)  # a demo's mistake keeps the running app
                    self.host.say(why)
                    self._stop(recorded, record, pids)
                else:
                    self.host.say(
                        "the demo up started before is gone (./demo.py logs app): starting it again"
                    )
                self._forget()
            record = self._start(ctx, self._own_env(ctx) if own_env is None else own_env)
            self._wait_ready(ctx, record)
        return 0

    def _why_restart(self, record: UpRecord, settings: Mapping[str, str]) -> str | None:
        """Why the app `record` started cannot be kept running (what up says before it stops
        it), None when it can: the checkout up copied changed since, or the settings (`settings`,
        what this up runs with) did."""
        checkout = record.mode == "copy" and record.pushed != copy_fingerprint(
            self.host.checkout, COPY_EXCLUDES
        )
        changed = record.settings != dict(settings)
        if checkout and changed:
            return (
                "the checkout and the settings changed since up copied and started the demo: "
                "stopping it to copy it again"
            )
        if checkout:
            return "the checkout changed since up copied it: stopping the demo to copy it"
        if changed:
            return "the settings changed since up started the demo: stopping it"
        return None

    def _start(self, ctx: Context, own_env: Mapping[str, str]) -> UpRecord:
        """Copy (copy mode), give the board user the app's folder (nfs, as root), place the
        base, record and start the app with `own_env` (the demo's env, evaluated by the caller
        before anything changes)."""
        pushed = transport = None
        if ctx.mode == "copy":
            pushed = copy_fingerprint(self.host.checkout, COPY_EXCLUDES)
            try:
                transport = ctx.push()
            except BoardUnreachable as error:
                raise Unreachable(f"could not copy the checkout to the board: {error}") from error
            except CommandFailed as error:
                raise Failed(f"could not copy the checkout to the board: {error}") from error
        try:
            ctx.give_app_folder_to_board()
        except PREPARE_ERRORS as error:
            raise _failure(error)(
                f"could not give the board's user the app's folder {ctx.app_folder}: {error}"
            ) from error
        try:
            ctx.place_base()
        except PREPARE_ERRORS as error:
            raise _failure(error)(
                f"could not place the board-side base in {ctx.base_dir}: {error}"
            ) from error
        record = UpRecord(
            instance=f"{int(time.time())}-{os.getpid()}-{secrets.randbelow(1 << 16)}",
            board=ctx.board,
            mode=ctx.mode,
            board_dir=ctx.board_dir,
            state_dir=ctx.state_dir,
            transport=transport,
            started=datetime.now().astimezone().isoformat(timespec="seconds"),
            pushed=pushed,
            settings=dict(ctx.settings),
        )
        save_up(self.up_file, record)  # before anything starts: down finds what did
        try:
            ctx.remote.run(self._start_command(ctx, record, own_env))
        except (BoardUnreachable, CommandFailed) as error:
            raise _failure(error)(
                f"could not start the app on the board ({error}): ./demo.py down cleans up "
                "whatever did start"
            ) from error
        self.host.say(f"started the app on {ctx.board.host}")
        return record

    def _python(self, ctx: Context) -> str:
        try:
            return ctx.python
        except StepFailed as error:
            raise Failed(str(error)) from error

    def _own_env(self, ctx: Context) -> dict[str, str]:
        """The variables the demo's `env` gives the app, when it may set them."""
        try:
            with demo_code("env"):
                own = {name: str(value) for name, value in self.demo.env(ctx).items()}
        except StepFailed as error:
            raise Failed(str(error)) from error
        for name in own:
            if not (isinstance(name, str) and ENV_NAME.fullmatch(name)) or name in RESERVED_ENV:
                raise Failed(f"the demo's env cannot set {name!r}")
        return own

    def _start_command(self, ctx: Context, record: UpRecord, own_env: Mapping[str, str]) -> str:
        """The board command that starts the app in the background, detached from ssh."""
        q = shlex.quote
        env = {
            "DEMO_INSTANCE": record.instance,
            **own_env,
            "DEMO_PORT": str(self.demo.page_port),
            "DEMO_STATE_DIR": record.state_dir,
        }
        assignments = " ".join(f"{name}={q(value)}" for name, value in env.items())
        python_path = f'PYTHONPATH={q(ctx.base_dir)}"${{PYTHONPATH:+:$PYTHONPATH}}"'
        logs = f"{record.state_dir}/logs"
        log = q(f"{record.state_dir}/{APP_LOG}")
        header = q(f"--- {record.started}: ./demo.py up on {describe(record.board)}")
        return (
            f"cd {q(record.board_dir + '/board')} || exit 1; "
            f"mkdir -p -- {q(logs)} || exit 1; "
            f"printf '\\n%s\\n' {header} >> {log}; "
            f"env {assignments} {python_path} "
            f"setsid nohup {shell_python(ctx.python)} -u -m {self.demo.app} "
            f">> {log} 2>&1 < /dev/null &"
        )

    def _wait_ready(self, ctx: Context, record: UpRecord) -> None:
        """Wait until the page says the app `up` started is ready, with a line every 15 s."""
        started, shown = self.host.clock(), 0
        try:
            while True:
                try:
                    alive = bool(app_pids(ctx.remote, record.instance))
                except BoardUnreachable:
                    alive = True  # not known: the page or the timeout decides
                if not alive:
                    self._forget()
                    self.host.warn("the app ended while starting; its last lines:")
                    try:
                        self.host.err.write(self._app_log(record, APP_LOG_TAIL))
                    except Failed as error:
                        self.host.warn(f"  ({error})")
                    raise NotUp("up failed (./demo.py logs app)")
                state = ctx.page_health(record.instance)
                if state == "ready":
                    self.host.say(f"the demo is up: {ctx.page_url}")
                    return
                if state == "other":
                    raise Failed(
                        f"another app answers on {ctx.page_url}, not the one up started: stop "
                        "it, then ./demo.py down and ./demo.py up"
                    )
                waited = int(self.host.clock() - started)
                if waited >= self.demo.up_timeout_s:
                    raise NotUp(
                        f"the demo gave no result in {self.demo.up_timeout_s} s: ./demo.py logs "
                        "app, ./demo.py status, ./demo.py down"
                    )
                mark = waited // PROGRESS_EVERY_S * PROGRESS_EVERY_S
                if mark > shown:
                    shown = mark
                    says = f"; the app says: {state.reason}" if isinstance(state, Failing) else ""
                    self.host.say(f"  waiting for the first results ({mark} s){says}")
                self.host.sleep(1)
        except KeyboardInterrupt:
            self.host.warn("")
            raise Failed(
                "up stopped waiting; the demo keeps starting: ./demo.py status, or ./demo.py down"
            ) from None

    # --- down --------------------------------------------------------------------------------

    def down(self) -> int:
        with checkout_lock(self.state):
            record = load_up(self.up_file)
            if record is None:
                self.host.say("nothing is up")
                return 0
            ctx = self._recorded(record)
            pids = self._pids_or_fail(ctx, record)
            if pids:
                self._stop(ctx, record, pids)
            self._forget()
        self.host.say("down")
        return 0

    def _unreachable(self, board: Board) -> Unreachable:
        return Unreachable(
            f"the board does not answer at {describe(board)}: the demo may still run there; run "
            "./demo.py down again"
        )

    def _pids_or_fail(self, ctx: Context, record: UpRecord) -> list[int]:
        try:
            return app_pids(ctx.remote, record.instance)
        except BoardUnreachable:
            raise self._unreachable(record.board) from None

    def _stop(self, ctx: Context, record: UpRecord, pids: list[int]) -> None:
        """TERM, up to stop_timeout_s for the app to end, then KILL; fails unless it is gone."""
        instance = record.instance
        try:
            ctx.remote.run(f"kill -TERM {' '.join(map(str, pids))}", check=False)
            started = self.host.clock()
            while pids and self.host.clock() - started < self.demo.stop_timeout_s:
                self.host.sleep(1)
                pids = app_pids(ctx.remote, instance)
            if pids:
                self.host.say(f"the app did not stop in {self.demo.stop_timeout_s} s: killing it")
                ctx.remote.run(f"kill -KILL {' '.join(map(str, pids))}", check=False)
                self.host.sleep(1)
                pids = app_pids(ctx.remote, instance)
        except BoardUnreachable:
            raise self._unreachable(ctx.board) from None
        if pids:
            raise Failed(
                f"could not make sure the app stopped (processes {' '.join(map(str, pids))} on "
                f"{ctx.board.host}): run ./demo.py down again"
            )

    # --- status ------------------------------------------------------------------------------

    def status(self) -> int:
        record = load_up(self.up_file)
        if record is None:
            self._line("app", "DOWN (not up)")
            return 1
        ctx = self._recorded(record)
        app = self._app_status(ctx, record)
        parts = [(part.name, self._part_status(ctx, part)) for part in self.demo.status_parts]
        checkout = f"{record.mode} ({record.transport})" if record.transport else record.mode
        self._line("board", describe(record.board))
        self._line("checkout", checkout)
        self._line("app", app)
        for name, state in parts:
            self._line(name, state)
        self._line("page", ctx.page_url)
        if app.startswith(("DOWN", "FAILING")) and app != DOWN_UNREACHABLE:
            self._line("hint", "./demo.py logs app shows why")
        return 0 if app == "OK" and all(state == "OK" for _, state in parts) else 1

    def _line(self, part: str, state: str) -> None:
        self.host.say(f"{part:<10} {state}")

    def _app_status(self, ctx: Context, record: UpRecord) -> str:
        try:
            if not app_pids(ctx.remote, record.instance):
                return "DOWN"
        except BoardUnreachable:
            return DOWN_UNREACHABLE
        state = ctx.page_health(record.instance)
        if state == "ready":
            return "OK"
        if state == "other":
            return "STARTING (another app answers on the page's port)"
        if isinstance(state, Failing):
            return f"FAILING ({state.reason}; trying again)"
        return "STARTING"

    def _part_status(self, ctx: Context, part: StatusPart) -> str:
        try:
            return part.status(ctx)
        except BoardUnreachable:
            return "DOWN (the board does not answer)"

    # --- logs --------------------------------------------------------------------------------

    def logs(self) -> int:
        text = self.host.environ.get("DEMO_LOG_LINES", str(DEFAULT_LOG_LINES))
        if not (text.isascii() and text.isdigit() and int(text) > 0):
            raise UsageError(f"DEMO_LOG_LINES={text} is not a number of lines")
        lines = int(text)
        if self.args.part == "setup":
            self.host.out.write(_tail(self.state / "logs" / "setup.log", lines, "setup"))
        else:
            record = load_up(self.up_file) or load_up(self.last_up_file)
            self.host.out.write(self._app_log(record, lines))
        return 0

    def _app_log(self, record: UpRecord | None, lines: int) -> str:
        """The app's last `lines` log lines: on the host unless up copied the checkout."""
        if record is None:
            return _tail(Path(Layout.nfs(str(self.host.checkout)).state_dir, APP_LOG), lines, "app")
        if record.mode == "nfs":
            return _tail(Path(record.state_dir, APP_LOG), lines, "app")
        path = f"{record.state_dir}/{APP_LOG}"
        ctx = self._recorded(record)
        try:
            result = ctx.remote.run(f"tail -n {lines} -- {shlex.quote(path)}", check=False)
        except BoardUnreachable:
            raise Unreachable(
                f"the board does not answer at {record.board.host}: the app's log is there, in "
                f"{path}"
            ) from None
        if result.returncode != 0:
            raise Failed(f"no app log yet on {record.board.ssh_target} ({path})")
        return result.stdout


def _tail(path: Path, lines: int, part: str) -> str:
    """The last `lines` lines of the log `path`, a plain file read without following a symlink
    at it or its folder and without waiting on a pipe: the app's folder may belong to the board
    user."""
    try:
        folder = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
            log = os.open(path.name, flags, dir_fd=folder)
        finally:
            os.close(folder)
    except FileNotFoundError:
        raise Failed(f"no {part} log yet") from None
    except OSError as error:
        raise Failed(
            f"cannot read the {part} log {path}: {error.strerror} (a symlink is not followed)"
        ) from None
    with open(log, errors="replace") as file:
        if not stat.S_ISREG(os.fstat(file.fileno()).st_mode):
            raise Failed(f"cannot read the {part} log {path}: it is no plain file")
        return "".join(deque(file, maxlen=lines))
