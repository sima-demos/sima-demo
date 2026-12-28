"""A demo and its verbs: setup, up, down, status, logs and selftest.

A demo's `demo.py` builds one `Demo` (its name, board app or parts, roles, steps and settings)
and calls `demo.main()`. `up` records the setup, each role's board, the checkout's layout there,
the mark (`DEMO_INSTANCE`) it gives the parts and each part before it starts it in
`.demo/up.json`, so `down`, `status` and `logs` act on what `up` used, never on what the boards
look like now. The app of `Demo(name, app)` is one part on the demo's first role; a demo of
`parts` (sima_demo.parts) says where each part runs. sima_demo.lifecycle has what a verb does
with one part, sima_demo.selftest what `selftest` measures.
"""

from __future__ import annotations

import os
import secrets
import sys
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import datetime
from functools import cached_property, partial
from pathlib import Path
from types import MappingProxyType
from typing import NoReturn, TypeGuard

from sima_demo.boards import (
    Board,
    BoardError,
    boards_files,
    describe,
    resolve_board,
    same_address,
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
from sima_demo.errors import (
    ConfigurationError,
    DockerUnavailable,
    ExitError,
    Failed,
    NotUp,
    Unreachable,
)
from sima_demo.host_parts import (
    container_name,
    container_state,
    docker_available,
    refuse_foreign,
)
from sima_demo.lifecycle import (
    DOWN_UNREACHABLE,
    Placed,
    Watch,
    called,
    not_stopped,
    tail,
    wait_ready,
    with_restarts,
)
from sima_demo.long_commands import stop_long_commands
from sima_demo.names import NAME
from sima_demo.parts import (
    HOST_ADDRESS_ENV,
    HOST_PART_STATE,
    LOGS_KEYWORD,
    Command,
    Container,
    Page,
    PageHealth,
    Part,
    PythonApp,
    Stop,
    check_env,
    library_env,
    page_host,
    page_port,
    part_fingerprint,
    part_timeout,
    rendered_ready,
)
from sima_demo.remote import (
    COPY_EXCLUDES,
    DEMO_NAME,
    NOT_CHECKED,
    BoardUnreachable,
    CommandFailed,
    check_python,
    copy_fingerprint,
    make_board_folder,
)
from sima_demo.safety import UnsafeDelete
from sima_demo.selftest import (
    DEFAULT_DURATION_S,
    Check,
    PartCheck,
    Report,
    one_line,
    open_window,
    run_checks,
    table,
)
from sima_demo.settings import (
    SETTINGS_ENV_PREFIX,
    LocalConfig,
    Setting,
    load_local,
    resolve_settings,
)
from sima_demo.setups import SETUPS_FILE, Resolved, load_setups, resolve_roles
from sima_demo.state import (
    APP_PART,
    HOST,
    V1_VERSION,
    BoardRecord,
    PageCertificateMismatch,
    PartRecord,
    StateError,
    UpRecord,
    checkout_lock,
    forget_up,
    load_up,
    save_up,
)
from sima_demo.steps import (
    DEFAULT_STATE,
    Detailed,
    FunctionStep,
    InUp,
    Problem,
    StatusPart,
    Step,
    StepBuilder,
    StepFailed,
    fixable_now,
    in_up_value,
    kind_of,
    status_lines,
    status_ok,
)
from sima_demo.steps.files import check_board_files
from sima_demo.steps.trees import check_board_trees, check_build_dependencies
from sima_demo.tools import Tool, ToolContext, check_tools, help_lines

DEFAULT_PYTHON = "~/pyneat/bin/python"
# What makes a folder the checkout of a demo without a board app (one with the app has the app).
CHECKOUT_MARKER = "demo.py"
# What `Demo(name, app)` gives its app part and page when the demo does not say.
APP_DEFAULTS = {"page_port": 8090, "page_cert": None, "up_timeout_s": 120, "stop_timeout_s": 30}
DEFAULT_LOG_LINES = 50
# What preparing the board side in up (the .demo's owner, the base) can fail with.
PREPARE_ERRORS = (BoardError, BoardUnreachable, CommandFailed, OSError, StepFailed, UnsafeDelete)
# What starting a part or waiting for it can fail with: up stops what it started, then fails.
UP_ERRORS = (Failed, StateError, BoardError, BoardUnreachable, CommandFailed, OSError, StepFailed)
# What a verb fails with for exit 1 (Failed's subclasses have their own codes). OSError: on the
# host, a read-only or full disk, a .demo that is no folder.
FAILED_ERRORS = (Failed, BoardError, CommandFailed, StateError, UnsafeDelete, OSError)
# What a step's check or fix may raise that the library knows: setup reports StepFailed, a verb
# ends with the exit code of each other one. `steps.wrapped` passes them from a demo's callables
# unchanged, so a wrapped step fails as the step itself does.
STEP_ERRORS = (
    UsageError,
    ConfigurationError,
    ExitError,
    BoardUnreachable,
    StepFailed,
    *FAILED_ERRORS,
)
# What a record says of a part the demo no longer declares: never started, only stopped.
GONE_IMAGE = "gone"
GONE_COMMAND = ":"


class _Unanswered(Problem):
    """A problem found because the board does not answer (a check that raised BoardUnreachable
    or made the board give up): the step is not fixed and setup goes on without stopping, so the
    steps that need the board report themselves as not checked; setup ends with 4."""


class _NotChecked(_Unanswered):
    """A step that needs the board, after pairing found it does not answer: not checked."""


# How a verb's failure ends it: the exit code of the first kind of error that matches.
EXIT_CODES: tuple[tuple[type[Exception] | tuple[type[Exception], ...], int], ...] = (
    ((UsageError, ConfigurationError), EXIT_USAGE),
    ((Unreachable, BoardUnreachable), EXIT_UNREACHABLE),
    (NotUp, EXIT_NOT_UP),
    (DockerUnavailable, EXIT_DOCKER),
    (FAILED_ERRORS, EXIT_FAILED),
)


def exit_code(error: Exception) -> int | None:
    """The exit code a verb that failed with `error` ends with; None for an error that is no
    failure the library knows (a bug: its traceback shows)."""
    if isinstance(error, ExitError):
        return error.code
    return next((code for kinds, code in EXIT_CODES if isinstance(error, kinds)), None)


def _failure(error: Exception) -> type[Failed]:
    """The exception for a failed board action: Unreachable when the board did not answer."""
    return Unreachable if isinstance(error, BoardUnreachable) else Failed


def describe_boards(boards: Mapping[str, Board]) -> str:
    """The boards of a demo's roles: one role's as `describe` has it, several with their role."""
    if len(boards) == 1:
        [board] = boards.values()
        return describe(board)
    return ", ".join(f"{role} {describe(board)}" for role, board in boards.items())


DOWN_AGAIN = "run ./demo.py down again"


def _silent(boards: Iterable[Board], then: str) -> str:
    """What to say of boards that do not answer while the demo may run there, and what to do."""
    named = ", ".join(describe(board) for board in boards)
    return f"the board does not answer at {named}: the demo may still run there; {then}"


def _with_setup(name: str | None) -> str:
    return "without a setup" if name is None else f"with the setup {name}"


def same_board(one: Board, other: Board) -> bool:
    return same_address(one.host, other.host) and (one.user, one.port, one.folder) == (
        other.user,
        other.port,
        other.folder,
    )


class Demo:
    """One demo: its name (the board folder's name in copy mode), what `up` starts, the steps
    setup runs in order and the settings they and `env` read. The board's Python (`python`) is a
    path, or a function of the context for one that depends on the board (`ctx.python`). `roles`
    name the boards the demo runs on (setups.toml maps them to boards).

    What `up` starts is either its board `app` (the module in `board/<app>/`) on the first role,
    whose page answers on `page_port`, over HTTPS when the demo gives its certificate
    (`page_cert`, a path in the checkout such as `tls/cert.pem`); or its `parts`, in start order,
    with the `page` one of them serves. `checkout=False` keeps the checkout off the boards.
    `selftest` lists the demo's own checks, `fn(ctx, window) -> list[Result]`, which `selftest`
    runs at once over its window (sima_demo.selftest). `tools` are the demo's own commands
    (`./demo.py TOOL`, sima_demo.tools).

    The library deletes only inside the demo's folders: on a board its board folder (or the
    checkout's `.demo` there in nfs mode) and the folders `board_folders` gives for a context; on
    the host the checkout's `.demo` and `host_folders`, folders inside the checkout given
    relative to it."""

    def __init__(
        self,
        name: str,
        app: str | None = None,
        *,
        steps: list[Step],
        parts: Sequence[Part] | None = None,
        page: Page | None = None,
        checkout: bool = True,
        board_folders: Callable[[Context], Sequence[str]] | None = None,
        host_folders: Sequence[str] = (),
        settings: Mapping[str, str | Setting] | None = None,
        removed: Mapping[str, str] | None = None,
        env: Callable[[Context], Mapping[str, str]] | None = None,
        page_port: int | None = None,
        page_cert: str | None = None,
        up_timeout_s: int | None = None,
        stop_timeout_s: int | None = None,
        status_parts: list[StatusPart] | None = None,
        python: str | Callable[[Context], str] = DEFAULT_PYTHON,
        roles: Sequence[str] = ("board",),
        selftest: Sequence[Check] = (),
        check_settings: Callable[[Mapping[str, str]], str | None] | None = None,
        tools: Sequence[Tool] = (),
    ):
        if not DEMO_NAME.fullmatch(name):
            raise ValueError(
                f"the demo name {name!r} is not one folder name (letters, digits, '.', '_' and "
                "'-', starting with a letter or digit)"
            )
        if not callable(python):
            check_python(python)
        if isinstance(roles, str) or not roles:
            raise ValueError(f"roles is a list of role names, not {roles!r}")
        for role in roles:
            if not (isinstance(role, str) and NAME.fullmatch(role)) or role == HOST:
                raise ValueError(
                    f"the role {role!r} is not a role name (a-z, 0-9 and '_', not {HOST})"
                )
        if len(set(roles)) != len(roles):
            raise ValueError(f"the roles {', '.join(roles)} name a role twice")
        for key in [*(settings or {}), *(removed or {})]:
            if not (isinstance(key, str) and NAME.fullmatch(key)):
                raise ValueError(
                    f"the setting {key!r} is not a setting name (a-z, 0-9 and '_', so that "
                    f"{SETTINGS_ENV_PREFIX}<KEY> sets it)"
                )
        self.name = name
        self.roles = tuple(roles)
        if not isinstance(checkout, bool):
            raise ValueError(f"checkout is True or False, not {checkout!r}")
        self.checkout = checkout
        if board_folders is not None and not callable(board_folders):
            raise ValueError(
                f"board_folders is a function of the context that gives the demo's board "
                f"folders, not {board_folders!r}"
            )
        self.board_folders = board_folders
        self.host_folders = _host_folders(host_folders)
        app_options = {
            "page_port": page_port,
            "page_cert": page_cert,
            "up_timeout_s": up_timeout_s,
            "stop_timeout_s": stop_timeout_s,
        }
        if (app is None) == (parts is None):
            raise ValueError("a demo has either app or parts")
        if app is not None:
            if page is not None:
                raise ValueError(
                    "the app's page is page_port and page_cert; page= is for a demo of parts"
                )
            app_options = {
                key: APP_DEFAULTS[key] if value is None else value
                for key, value in app_options.items()
            }
            page = Page(APP_PART, app_options["page_port"], app_options["page_cert"])
            parts = [
                Part(
                    APP_PART,
                    self.roles[0],
                    PythonApp(app),
                    ready=(PageHealth(),),
                    timeout_s=app_options["up_timeout_s"],
                    stop=Stop((("TERM", app_options["stop_timeout_s"]),)),
                )
            ]
        elif given := [key for key, value in app_options.items() if value is not None]:
            raise ValueError(
                f"{', '.join(given)} describes the app; a demo of parts gives its page as "
                "page=Page(...) and each part its timeout_s and stop"
            )
        self.app = app
        self.parts = self._check_parts(parts, page)
        self.page = page
        # The page as `Demo(name, app)` had it (the app's, until the session starts parts).
        self.page_port = None if page is None else page.port
        self.page_cert = None if page is None else page.cert
        self.up_timeout_s = app_options["up_timeout_s"]
        self.stop_timeout_s = app_options["stop_timeout_s"]
        self.steps: list[Step] = []
        for step in steps:
            self._add(step)
        check_board_trees(self.steps, self.roles[0])
        check_board_files(self.steps, self.roles[0])
        check_build_dependencies(self.steps, self.roles[0])
        self._check_long_commands()
        self.setting_specs = {
            key: spec if isinstance(spec, Setting) else Setting(spec)
            for key, spec in (settings or {}).items()
        }
        for key, spec in self.setting_specs.items():
            if problem := spec.problem(spec.default):
                raise ValueError(f"the default of the setting {key!r} is invalid: {problem}")
        self.settings = {key: spec.default for key, spec in self.setting_specs.items()}
        for part in self.parts:
            for key in part.settings or ():
                if key not in self.setting_specs:
                    raise ValueError(
                        f"the part {part.name} reads the setting {key!r}, which the demo does not "
                        "have"
                    )
        self.removed = dict(removed or {})
        if both := sorted(set(self.removed) & set(self.setting_specs)):
            raise ValueError(f"{', '.join(both)} is both a setting and a removed setting")
        self.env = env or (lambda ctx: {})
        self._status_parts = status_parts
        self.python = python
        if (
            not isinstance(selftest, Sequence)
            or isinstance(selftest, str)
            or not all(callable(check) for check in selftest)
        ):
            raise ValueError(
                f"selftest is a list of functions fn(ctx, window) -> list[Result], not {selftest!r}"
            )
        self.selftest = tuple(selftest)
        if check_settings is not None and not callable(check_settings):
            raise ValueError(
                f"check_settings is a function fn(settings) -> message or None, not "
                f"{check_settings!r}"
            )
        self.check_settings = check_settings
        self.tools = check_tools(tools)

    def _check_parts(self, parts: Sequence[Part], page: Page | None) -> tuple[Part, ...]:
        """`parts`, when each runs where it can and the page is one of theirs."""
        if isinstance(parts, Part) or not parts:
            raise ValueError(f"parts is a list of Part, not {parts!r}")
        if page is not None and not isinstance(page, Page):
            raise ValueError(f"page is a Page, not {page!r}")
        names: set[str] = set()
        for part in parts:
            if not isinstance(part, Part):
                raise ValueError(f"a demo's part is a Part, not {part!r}")
            if part.name in names:
                raise ValueError(f"the demo has two parts named {part.name}")
            names.add(part.name)
            if part.where != HOST and part.where not in self.roles:
                raise ValueError(
                    f"the part {part.name} runs on {part.where!r}, which is none of "
                    f"{', '.join([*self.roles, HOST])}"
                )
            if isinstance(part.run, Container) and part.where != HOST:
                raise ValueError(f"the part {part.name} is a container, which runs on the host")
            if isinstance(part.run, PythonApp):
                if part.where == HOST:
                    raise ValueError(f"the part {part.name} is a PythonApp, which runs on a board")
                if not self.checkout:
                    raise ValueError(
                        f"the part {part.name} is a PythonApp, which runs from the checkout on "
                        "the board: not with checkout=False"
                    )
            for other in part.after:
                if other not in names - {part.name}:
                    raise ValueError(
                        f"the part {part.name} runs after {other!r}, which is not an earlier part"
                    )
            if any(
                isinstance(check, PageHealth) for check in (*part.ready, *(part.started or ()))
            ) and (page is None or page.part != part.name):
                raise ValueError(
                    f"the part {part.name} waits for PageHealth but is not the page's part"
                )
        if page is not None and page.part not in names:
            raise ValueError(f"the page's part {page.part!r} is none of the demo's parts")
        return tuple(parts)

    @property
    def board_apps(self) -> list[str]:
        """The modules of the demo's PythonApp parts (`board/<module>/` in the checkout)."""
        return [part.run.module for part in self.parts if isinstance(part.run, PythonApp)]

    def _check_long_commands(self) -> None:
        """ValueError when a step's long board command (its `long_command`) has the name of one
        of the demo's parts, whose log on the board it would share."""
        parts = {part.name for part in self.parts}
        for step in self.steps:
            if (name := getattr(step, "long_command", None)) in parts:
                raise ValueError(
                    f"the step {step.name!r} runs a long board command named {name!r}, as one of "
                    "the demo's parts is named (their logs would be one): give the step another "
                    "name"
                )

    def _add(self, step: Step) -> None:
        if any(known.name == step.name for known in self.steps):
            raise ValueError(f"the demo has a step named {step.name!r} already")
        self.steps.append(step)

    @property
    def status_parts(self) -> list[StatusPart]:
        """The parts `status` shows beside the app: as given, else the steps that have a
        status; a wrapped step as the library step inside it (`kind_of`), whose status it is."""
        if self._status_parts is not None:
            return [kind_of(part) for part in self._status_parts]
        kinds = [kind_of(step) for step in self.steps]
        return [step for step in kinds if isinstance(step, StatusPart)]

    def step(
        self,
        name: str,
        *,
        readme: str | None = None,
        fixable: bool = True,
        in_up: InUp = "fix",
        optional: bool = False,
        role: str | None = None,
    ) -> StepBuilder:
        """A demo's own step, run after the steps given to Demo in the order they are defined:

            @demo.step("cats", readme="Cats").check
            def cats_present(ctx): ...   # None, or what is missing (a message or a Problem)

            @demo.step("cats").fix
            def fetch_cats(ctx): ...     # raises StepFailed when it cannot

        The first call names the README section (under Requirements) its problems point to, and
        may set: `in_up="check"` (`up` only checks the step and fails with `run ./demo.py setup`
        when it is not ready, for work that takes long; fix steps listed before it still run in
        `up`), `in_up="present"` (as `"check"`, but `up` runs with the step when its problem is
        `outdated` and says so), `optional=True` (setup runs it only
        for `setup --only NAME`) and `role` (the role whose board the step's context is for;
        default the first role; `HOST` for a step on the host, with the first role's context).
        """
        for known in self.steps:
            if known.name == name:
                if not isinstance(own := kind_of(known), FunctionStep):
                    raise ValueError(f"the step {name!r} is not one of the demo's own")
                return StepBuilder(own)
        if readme is None:
            raise ValueError(f"the new step {name!r} needs a readme section")
        if role is not None and role != HOST and role not in self.roles:
            raise ValueError(self._role_error(name, role))
        step = FunctionStep(name, readme, fixable, in_up=in_up, optional=optional, role=role)
        self._add(step)
        return StepBuilder(step)

    def _check_steps(self) -> None:
        """Every own step has what it needs to run (a demo author's mistake otherwise). A step's
        unknown `in_up` (one of the demo's own step classes: the library's steps refuse it when
        made) fails every verb in one line, exit 1: 0.4.3 ran such a step as `"fix"`."""
        for step in self.steps:
            if isinstance(own := kind_of(step), FunctionStep) and (missing := own.missing()):
                raise ValueError(missing)
            try:
                in_up_value(step.name, getattr(step, "in_up", "fix"))
            except ValueError as error:  # a step class of the demo's own: one line, exit 1
                raise Failed(str(error)) from error
            role = getattr(step, "role", None)
            if role is not None and role != HOST and role not in self.roles:
                raise ValueError(self._role_error(step.name, role))

    def _role_error(self, name: str, role: str) -> str:
        return (
            f"the step {name!r} runs on {role!r}, which is not one of the demo's roles: "
            f"{', '.join([*self.roles, HOST])}"
        )

    def main(self, argv: list[str] | None = None, *, host: Host | None = None) -> NoReturn:
        """Run the command line `argv` (default: the script's) and exit with its code."""
        raise SystemExit(self.run(argv, host=host))

    def run(self, argv: list[str] | None = None, *, host: Host | None = None) -> int:
        """Run the command line `argv`; returns the exit code (see the exit codes in USAGE)."""
        host = host or Host()
        argv = list(sys.argv[1:] if argv is None else argv)
        try:
            args = parse(argv, [tool.name for tool in self.tools])
            if args is None:
                print(USAGE + help_lines(self.tools), end="", file=host.out)
                return EXIT_OK
            self._check_steps()
            self._check_checkout(host.checkout)
            return _Session(self, host, args).run()
        except KeyboardInterrupt:
            print("\ndemo.py: interrupted", file=host.err)
            return 130
        except Exception as error:
            code = exit_code(error)
            if code is None:
                raise
            if isinstance(error, UsageError):
                if not argv:
                    print(USAGE + help_lines(self.tools), end="", file=host.err)
                print(f"demo.py: {error} (./demo.py --help)", file=host.err)
            else:
                print(f"demo.py: {error}", file=host.err)
            return code

    def _check_checkout(self, checkout: Path) -> None:
        """The checkout is this demo's: it has the board apps, or `demo.py` for a demo without
        one. The default checkout is the running script's folder, which is not the demo's when
        it runs from elsewhere (a REPL, a test)."""
        markers = [f"board/{module}/__main__.py" for module in self.board_apps] or [CHECKOUT_MARKER]
        for marker in markers:
            if not (checkout / marker).is_file():
                raise Failed(
                    f"{checkout} is not the checkout of {self.name}: it has no {marker} (run the "
                    "demo's own ./demo.py)"
                )


def _host_folders(folders: Sequence[str]) -> tuple[str, ...]:
    """`folders` normalised, when each is a folder inside the checkout given relative to it:
    not empty, not absolute, without `..`, and not the checkout itself."""
    if isinstance(folders, str):
        raise ValueError(f"host_folders is a list of folders in the checkout, not {folders!r}")
    checked = []
    for folder in folders:
        text = folder if isinstance(folder, str) else ""
        parts = [part for part in text.split("/") if part not in ("", ".")]
        if not parts or ".." in parts or text.startswith("/") or "\0" in text:
            raise ValueError(
                f"the host folder {folder!r} is not a folder inside the checkout (a path relative "
                "to it, without '..')"
            )
        checked.append("/".join(parts))
    return tuple(checked)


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

    def _settings_over(self, record: UpRecord | None, *, together: bool = True) -> dict[str, str]:
        """The settings `setup` and `up` run with: the demo's defaults, `demo.local.toml`, the
        recorded ones (they stay until `down`), then `SIMA_DEMO_<KEY>` and `--set`; then, unless
        not `together`, the demo's `check_settings` has its say on them together."""
        settings = resolve_settings(
            self.demo.setting_specs,
            self.demo.removed,
            local=self.local,
            recorded={} if record is None else record.settings,
            environ=self.host.environ,
            given=self.args.settings,
        )
        if together:
            self._check_together(settings)
        return settings

    def _check_together(self, settings: Mapping[str, str]) -> None:
        """Refuse settings that the demo's `check_settings` finds wrong together (exit 2)."""
        check = self.demo.check_settings
        if check is None:
            return
        try:
            with demo_code("check_settings"):
                message = check(MappingProxyType(dict(settings)))
                if message is not None and not (isinstance(message, str) and message.strip()):
                    raise StepFailed(
                        f"the demo's check_settings returned {message!r}, not a message or None"
                    )
        except StepFailed as error:
            raise Failed(str(error)) from error
        if message is not None:
            raise ConfigurationError(f"the settings: {message}")

    def tool(self, tool: Tool) -> int:
        """Run the demo's tool; its exit code is the int it returns (0-255)."""
        record = load_up(self.up_file)
        settings = self._settings_over(record)  # a bad setting fails before the tool runs
        ctx = ToolContext(
            self.demo,
            self.host,
            settings,
            self.local,
            is_up=record is not None,
            verb_args=self.args.tool_options,
            make_context=lambda: self._tool_context(record, settings),
        )
        try:
            code = tool.run(ctx, list(self.args.tool_args))
        except StepFailed as error:  # the demo's code says a failure as a step does
            raise Failed(str(error)) from error
        if isinstance(code, bool) or not isinstance(code, int) or not 0 <= code <= 255:
            raise Failed(f"the tool {tool.name} returned {code!r}, not an exit code 0-255")
        return code

    def _tool_context(self, record: UpRecord | None, settings: Mapping[str, str]) -> Context:
        """A tool's board context: while up and neither `--setup` nor `--board` is given, the one
        `up` recorded; else as `up` resolves it, refusing (exit 2) a setup or board other than
        the running one."""
        if self._follows(record):
            return self._recorded(record, settings, self.local)
        resolved = self._resolve()
        if record is not None:
            try:
                self._refuse_another(record, resolved)
            except Failed as error:
                raise ConfigurationError(str(error)) from error
        return self._context(resolved, settings)

    def _follows(self, record: UpRecord | None) -> TypeGuard[UpRecord]:
        """Whether this run acts on what the up `record` recorded: the demo is up and neither
        `--setup` nor `--board` names another setup or board."""
        return record is not None and self.args.setup is None and not self.args.boards

    def run(self) -> int:
        for tool in self.demo.tools:
            if tool.name == self.args.verb:
                return self.tool(tool)
        verbs = {
            "setup": self.setup,
            "up": self.up,
            "down": self.down,
            "status": self.status,
            "logs": self.logs,
            "selftest": self.selftest,
        }
        return verbs[self.args.verb]()

    # --- contexts ----------------------------------------------------------------------------

    def _resolve(self) -> Resolved:
        """The setup and each role's board of this run (setup and up): from `--setup`,
        `--board`, demo.local.toml's setup and setups.toml, else the pairing. A board that
        cannot be resolved (none, a `--board` or setup that names none, a boards file that
        cannot be read) is a configuration error (exit 2)."""
        env = self.host.environ
        resolve = partial(
            resolve_board,
            pairing=self.host.pairing_file,
            boards_files=boards_files(env, self.host.checkout),
            env=env,
            runner=self.host.runner,
        )
        try:
            return resolve_roles(
                self.demo.roles,
                setup_arg=self.args.setup,
                board_args=self.args.boards,
                local_setup=self.local.setup,
                setups=load_setups(self.host.checkout / SETUPS_FILE, self.demo.roles),
                resolve=resolve,
            )
        except BoardError as error:
            raise ConfigurationError(str(error)) from error

    def _context(self, resolved: Resolved, settings: Mapping[str, str]) -> Context:
        """The context of the demo's first role, where the app runs."""
        return Context(
            self.demo,
            self.host,
            resolved.boards,
            settings,
            setup=resolved.setup,
            local=self.local,
            install_key=self.args.install_key,
        )

    def _recorded(
        self,
        record: UpRecord,
        settings: Mapping[str, str] | None = None,
        local: LocalConfig | None = None,
    ) -> Context:
        """The context up used: the demo's first role's (the record's first role when the demo
        has other roles now), every role's board and layout, the setup and the settings, as
        recorded (a later --set or setups.toml changes none), unless `settings` are given."""
        if settings is None:
            settings = {**self.demo.settings, **record.settings}
        first = self.demo.roles[0]
        return Context(
            self.demo,
            self.host,
            {role: board.board for role, board in record.boards.items()},
            settings,
            role=first if first in record.boards else next(iter(record.boards)),
            setup=record.setup,
            layouts={
                role: Layout.of_record(board, boards=len(record.boards))
                for role, board in record.boards.items()
            },
            local=local,
        )

    def _forget(self) -> None:
        forget_up(self.up_file, self.last_up_file)

    # --- setup -------------------------------------------------------------------------------

    def setup(self) -> int:
        self._check_only_names()
        resolved = self._resolve()
        if self.args.check:
            ctx = self._context(resolved, self._settings_over(load_up(self.up_file)))
            self._check_board_folders(ctx)
            self.host.say(f"setup --check on {describe_boards(resolved.boards)}:")
            if self._run_setup(ctx, fix=False):
                return EXIT_UNREACHABLE if self.board_silent else EXIT_FAILED
            self.host.say("ready")
            return 0
        refuse_a_given_demo_folder(self.host)
        with checkout_lock(self.state):
            if self.args.stop:  # no check_settings, no board folders' check: neither blocks it
                settings = self._settings_over(load_up(self.up_file), together=False)
                self._stop_long_commands(self._context(resolved, settings))
                return 0
            ctx = self._context(resolved, self._settings_over(load_up(self.up_file)))
            self._check_board_folders(ctx)
            if self._run_setup(ctx, fix=True):
                raise self._incomplete("fix what is listed above, then run it again")
        self.host.say("setup done: ./demo.py up starts the demo")
        return 0

    def _stop_long_commands(self, ctx: Context) -> None:
        """`setup --stop`: the demo's long commands on each board of its roles, once a board
        (`stop_long_commands`). What did not stop, and a board that does not answer or fails
        (a mistake in the demo's `board_folders` for that board too), do not keep the others
        from being stopped; they fail it at the end (exit 4 when a board did not answer, else
        1). The demo's `check_settings` and the board folders' check of setup are left out: a
        mistake there must not keep a long command running."""
        done: list[Board] = []
        silent: list[Board] = []
        failed = False
        for role in ctx.boards:
            role_ctx = ctx.for_role(role)
            if any(same_board(role_ctx.board, board) for board in done):
                continue
            done.append(role_ctx.board)
            try:
                failed |= not stop_long_commands(role_ctx)
            except BoardUnreachable:
                silent.append(role_ctx.board)
            except (*FAILED_ERRORS, StepFailed) as error:
                self.host.say(f"setup --stop on {describe(role_ctx.board)} failed: {error}")
                failed = True
        problems = []
        if failed:
            problems.append(
                "not every long command stopped (see above): check them on the board, then run "
                "./demo.py setup --stop again"
            )
        if silent:
            named = ", ".join(describe(board) for board in silent)
            problems.append(
                f"the board does not answer at {named}: the demo's long commands may still run "
                "there; run ./demo.py setup --stop again once it answers"
            )
        if problems:
            raise (Unreachable if silent else Failed)("; ".join(problems))

    def _check_only_names(self) -> None:
        """`setup --only` names steps the demo has."""
        names = [step.name for step in self.demo.steps]
        if unknown := [name for name in self.args.only if name not in names]:
            raise UsageError(
                f"--only names no step {', '.join(unknown)} (the steps: {', '.join(names)})"
            )

    def _check_board_folders(self, ctx: Context) -> None:
        """Fail before any step runs when the folders the demo's `board_folders` gives are not
        ones the library may delete in (`ctx.board_roots`), on each role's board that answers;
        the steps report a board that does not, or whose own folder is unusable."""
        if self.demo.board_folders is None:
            return
        for role in ctx.boards:
            role_ctx = ctx.for_role(role)
            if not role_ctx.remote.answers():
                continue
            try:
                _ = role_ctx.board_roots
            except (BoardError, BoardUnreachable, CommandFailed):
                continue  # the board's own folder or home: the steps say what is wrong
            except (StepFailed, UnsafeDelete) as error:
                raise Failed(str(error)) from error

    def _run_setup(self, ctx: Context, *, fix: bool, up: bool = False) -> bool:
        """Every step's check, and its fix when `fix` and it has one; lists what is left.
        True when something is left. With `fix`, setup.log gets what was found and done.

        Optional steps run only when `--only` names them (`--check` lists the others as
        SKIPPED); with `--only`, only the named steps run. In `up`, a step with `in_up="check"`
        is only checked: `up` fails when it is not ready, naming every such step that is not (the
        fix steps listed before the first one still run). A step with `in_up="present"` is only
        checked too, and counts as one of those, unless its problem is `outdated`: then `up`
        says it runs with it OUTDATED and goes on.

        With `fix`, it stops at the first step whose fix failed or did not make it ready, or
        whose problem is a gate's (`ReportOnly.gate`), and lists the later steps as NOT RUN, so no
        step runs on one that is not ready. Other report steps are reported and setup goes on. A
        step whose check found the board not answering is neither fixed nor a stop (the steps
        after it that need the board say "not checked"), nor is an `up` check-only step, which
        `up` names with the others."""
        only = self.args.only
        left = False
        not_ready: list[str] = []  # up: the check-only steps that are not ready
        if fix:
            now = datetime.now().astimezone().isoformat(timespec="seconds")
            on = describe_boards(ctx.boards)
            ctx.log_setup(f"\n--- {now}: ./demo.py {self.args.verb} on {on}")
        for index, step in enumerate(self.demo.steps):
            if not self._selected(step):
                if not fix and not only:  # an optional step that --check does not run
                    self.host.say(
                        f"  {'SKIPPED':<9} {step.name} (optional: setup --only {step.name})"
                    )
                continue
            in_up = getattr(step, "in_up", "fix") if up else "fix"
            check_only = in_up != "fix"
            if not_ready and not check_only:
                continue  # up fails: nothing more is fixed, only the check-only steps are asked
            step_ctx = self._step_context(ctx, step)
            silent = self.board_silent
            problem = self._check(step_ctx, step)
            fixable = fixable_now(step, step_ctx)
            if problem is not None and fix:
                if isinstance(problem, _Unanswered) and not (
                    fixable and getattr(step, "answers_the_board", False)
                ):
                    ctx.log_setup(f"{step.name}: {problem.message}")
                elif in_up == "present" and problem.state == "outdated":
                    line = (
                        f"{self._problem_line(step, problem)}; up runs with it, "
                        "./demo.py setup brings it up to date"
                    )
                    self.host.say(line)
                    ctx.log_setup(line.strip())
                    continue
                elif check_only:
                    not_ready.append(f"{step.name} is not ready ({problem.message})")
                    ctx.log_setup(f"{step.name}: {problem.message} (up only checks this step)")
                    continue
                elif fixable:
                    ctx.log_setup(f"{step.name}: {problem.message}: fixing")
                    problem = self._fix(step_ctx, step, problem)
                    ctx.log_setup(f"{step.name}: {problem.message if problem else 'fixed'}")
                    if problem is None:
                        self.board_silent = silent  # the fix made the board answer (pairing)
                else:
                    ctx.log_setup(f"{step.name}: {problem.message} (setup cannot fix this)")
            if problem is None:
                if not fix:
                    kind = kind_of(step)
                    detail = f" ({kind.detail(step_ctx)})" if isinstance(kind, Detailed) else ""
                    self.host.say(f"  {'ok':<9} {step.name}{detail}")
                continue
            self.host.say(self._problem_line(step, problem))
            left = True
            if (
                fix
                and not isinstance(problem, _Unanswered)
                and not check_only
                and (fixable or getattr(step, "gate", False))
            ):
                later = [s for s in self.demo.steps[index + 1 :] if self._selected(s)]
                self._say_stopped(ctx, step, later)
                break
        if not_ready:
            error = Unreachable if self.board_silent else Failed
            raise error(f"{'; '.join(not_ready)}: run ./demo.py setup")
        return left

    @staticmethod
    def _problem_line(step: Step, problem: Problem) -> str:
        """The line setup lists `step`'s problem with: its state, message and README section."""
        # v0.2's text for the default state, the other states upper-case
        state = problem.state if problem.state == DEFAULT_STATE else problem.state.upper()
        return (
            f"  {state:<9} {step.name}: {problem.message} "
            f"[README.md, Requirements: {problem.readme}]"
        )

    def _selected(self, step: Step) -> bool:
        """Whether this run goes through `step`: the `--only` ones, and an optional step only
        when `--only` names it."""
        only = self.args.only
        if only and step.name not in only:
            return False
        return step.name in only or not getattr(step, "optional", False)

    def _say_stopped(self, ctx: Context, failed: Step, later: list[Step]) -> None:
        """Setup stops at `failed`: no step runs on a step that is not ready."""
        stopped = f"setup stopped at {failed.name}: the steps after it did not run"
        self.host.say(stopped)
        ctx.log_setup(stopped)
        for step in later:
            line = f"  {'NOT RUN':<9} {step.name}"
            self.host.say(line)
            ctx.log_setup(line.strip())

    def _step_context(self, ctx: Context, step: Step) -> Context:
        """The context a step runs with: its role's, the first role's by default and for HOST."""
        role = getattr(step, "role", None)
        return ctx if role is None or role == HOST else ctx.for_role(role)

    def _incomplete(self, what_to_do: str) -> Failed:
        """Setup left something: exit 4 when a step found the board not answering, else 1."""
        error = Unreachable if self.board_silent else Failed
        return error(f"setup is not complete: {what_to_do}")

    def _check(self, ctx: Context, step: Step) -> Problem | None:
        """`step`'s check; a board that does not answer is noted (setup and up end with 4), also
        when the check only found it so (`ctx.remote.answers()`, as the pairing step asks)."""
        silent_before = ctx.remote.gave_up
        try:
            problem = step.check(ctx)
            self.board_silent = self.board_silent or ctx.remote.gave_up
            if problem is not None and ctx.remote.gave_up and not silent_before:
                return _Unanswered(problem.message, problem.readme, state=problem.state)
            return problem
        except BoardUnreachable as error:
            self.board_silent = True
            if str(error) == NOT_CHECKED:
                return _NotChecked(NOT_CHECKED, "Pairing")
            return _Unanswered(str(error), "Pairing")
        except (BoardError, CommandFailed, StepFailed, OSError) as error:
            readme = getattr(step, "readme", None) or step.name
            return Problem(f"{step.name} could not be checked: {error}", readme)

    def _fix(self, ctx: Context, step: Step, problem: Problem) -> Problem | None:
        try:
            step.fix(ctx)
        except (
            StepFailed,
            CommandFailed,
            BoardError,
            BoardUnreachable,
            OSError,
            UnsafeDelete,
        ) as error:
            self.board_silent = self.board_silent or isinstance(error, BoardUnreachable)
            reason, readme, state = str(error), problem.readme, problem.state
        else:
            after = self._check(ctx, step)
            if after is None:
                return None
            reason, readme, state = after.message, after.readme, after.state
        return Problem(
            f"{step.name} could not be made ready: {reason} (./demo.py logs setup)",
            readme,
            state=state,
        )

    # --- up ----------------------------------------------------------------------------------

    def up(self) -> int:
        resolved = self._resolve()
        refuse_a_given_demo_folder(self.host)
        with checkout_lock(self.state):
            self._up(resolved)
        return 0

    def _up(self, resolved: Resolved) -> tuple[Context, UpRecord]:
        """Up on `resolved`, under the checkout lock the caller holds; the context it used and
        the record of what runs."""
        record = load_up(self.up_file)
        if record is not None:
            self._refuse_another(record, resolved)
        ctx = self._context(resolved, self._settings_over(record))
        self._check_board_folders(ctx)
        if self._run_setup(ctx, fix=True, up=True):
            raise self._incomplete("fix what is listed above, then run ./demo.py up again")
        plan = self._plan(ctx, record)  # a demo's mistake fails before anything changes
        self._stop_changed(ctx, plan)
        return ctx, self._bring_up(ctx, plan)

    def _refuse_another(self, record: UpRecord, resolved: Resolved) -> None:
        """Fail when the demo is up on other boards or with another setup than `resolved`; a
        record of sima-demo v0.2 has no setup, so only its board counts."""
        boards = {role: board.board for role, board in record.boards.items()}
        if boards.keys() != resolved.boards.keys() or not all(
            same_board(board, resolved.boards[role]) for role, board in boards.items()
        ):
            raise Failed(f"the demo is up on {describe_boards(boards)}: ./demo.py down first")
        if record.version == V1_VERSION:
            return  # sima-demo v0.2 knew no setups: the same boards are the same demo
        recorded = None if record.setup is None else record.setup.name
        setup = None if resolved.setup is None else resolved.setup.name
        if recorded != setup:
            raise Failed(f"the demo is up {_with_setup(recorded)}: ./demo.py down first")

    def _plan(self, ctx: Context, record: UpRecord | None) -> _Plan:
        """What this up does, decided before anything changes: each part's env and
        fingerprint, which recorded parts run, and which parts keep running (those whose
        recorded fingerprint is unchanged and that run, wherever they are in the order, unless a
        part they are `after` restarts). Each part's readiness, timeout and the page's port and
        host are rendered too, so a mistake in a function of the demo's fails here."""
        apps = [part for part in self.demo.parts if isinstance(part.run, PythonApp)]
        for role in dict.fromkeys(part.where for part in apps):
            self._python(ctx.for_role(role))
        recorded = [] if record is None else record.parts
        if any(isinstance(part.run, Container) for part in self.demo.parts) or any(
            part.container for part in recorded
        ):
            docker_available(ctx)
        for part in self.demo.parts:
            if isinstance(part.run, Container):
                try:  # another program's container under the part's name: nothing starts
                    refuse_foreign(ctx, part.name, container_state(ctx, part.name))
                except StepFailed as error:
                    raise Failed(str(error)) from error
        running = {}
        for part in recorded:
            running[part.name] = self._runs(self._placed(ctx, part, record.instance))
        roles = dict.fromkeys(part.where for part in self.demo.parts if part.where != HOST)
        copied = [role for role in roles if ctx.for_role(role).mode == "copy"]
        checkout = copy_fingerprint(self.host.checkout, COPY_EXCLUDES) if copied else None
        pushed = {role: checkout if role in copied else None for role in roles}
        envs, fingerprints = {}, {}
        unknown: dict[str, Board] = {}  # the boards whose view of this host's address is unknown
        for part in self.demo.parts:
            where = self._context_of(ctx, part)
            envs[part.name] = self._env(where, part)
            if not envs[part.name][HOST_ADDRESS_ENV]:
                unknown[where.role] = where.board
            try:
                fingerprints[part.name] = part_fingerprint(
                    where, part, envs[part.name], pushed.get(part.where)
                )
                rendered_ready(where, part)
                part_timeout(where, part)
            except StepFailed as error:
                raise Failed(str(error)) from error
        if self.demo.page is not None:
            try:
                page_port(ctx)
                page_host(ctx)
            except StepFailed as error:
                raise Failed(str(error)) from error
        if unknown:
            self.host.warn(
                f"{HOST_ADDRESS_ENV} is empty: this host's address as {describe_boards(unknown)} "
                "reaches it is unknown; a part that needs it: give it as host_address in the "
                "setup (setups.toml) or as CONTAINER_HOST_IP in the pairing"
            )
        by_name = {part.name: part for part in recorded}
        unchanged = frozenset(
            part.name
            for part in self.demo.parts
            if (found := by_name.get(part.name)) is not None
            and found.where == part.where
            and running[part.name]
            and found.fingerprint == fingerprints[part.name]
        )
        kept = set(unchanged)
        for part in self.demo.parts:  # in order: a part after one that restarts restarts too
            if any(name not in kept for name in part.after):
                kept.discard(part.name)
        return _Plan(
            record=record,
            settings=dict(ctx.settings),
            envs=envs,
            fingerprints=fingerprints,
            pushed=pushed,
            running=running,
            unchanged=unchanged,
            kept=frozenset(kept),
        )

    def _runs(self, placed: Placed) -> bool:
        try:
            return placed.running()
        except BoardUnreachable:
            raise Unreachable(
                _silent([placed.ctx.board], "./demo.py status, or ./demo.py down when it answers")
            ) from None
        except StepFailed as error:
            raise Failed(str(error)) from error

    def _env(self, ctx: Context, part: Part) -> dict[str, str]:
        """The variables `part` gets beyond its mark: the demo's `env`, the part's own and the
        library's, each name checked."""
        try:
            with demo_code("env"):
                own = dict(self.demo.env(ctx).items())
            env = check_env(own, "the demo's env")
            if isinstance(part.run, Command | Container) and part.run.env is not None:
                with demo_code(f"part {part.name}'s env"):
                    own = dict(part.run.env(ctx).items())
                env.update(check_env(own, f"the part {part.name}'s env"))
        except (StepFailed, ValueError) as error:
            raise Failed(str(error)) from error
        return {**env, **library_env(ctx)}

    def _why(self, plan: _Plan, part: Part) -> str | None:
        """Why `part`, which does not keep running, starts again, as up says it before it stops
        it; for the whole demo when no part keeps running (said of its first part), except for a
        part that would run on but for a part it is `after`. None for a part up never
        started."""
        record = plan.record
        found = next((p for p in record.parts if p.name == part.name), None) if record else None
        if found is None:
            return None
        if part.name in plan.unchanged:
            other = next(name for name in part.after if name not in plan.kept)
            return (
                f"restarting the part {part.name}: the part {other} restarts, and {part.name} "
                "never runs beside its start"
            )
        the = self._the(part.name)
        if not plan.running[part.name]:
            return (
                f"{the} up started before is gone (./demo.py logs {part.name}): starting it again"
            )
        if not found.fingerprint:
            return "the demo was started by an older sima-demo: starting it again"
        board = record.boards.get(part.where)
        checkout = (
            board is not None
            and board.mode == "copy"
            and board.pushed != plan.pushed.get(part.where)
        )
        if part.settings is None:
            changed = record.settings != plan.settings
        else:
            changed = any(record.settings.get(key) != plan.settings[key] for key in part.settings)
        if plan.kept:  # the others run on: this part alone restarts
            if checkout and changed:
                return (
                    f"the checkout and the settings of {the} changed since up copied and "
                    "started it: restarting it"
                )
            if checkout:
                return f"the checkout changed since up copied it: restarting {the}"
            if changed:
                return f"the settings of {the} changed since up started it: restarting it"
            return f"{the} changed since up started it: restarting it"
        if checkout and changed:
            return (
                "the checkout and the settings changed since up copied and started the demo: "
                "stopping it to copy it again"
            )
        if checkout:
            return "the checkout changed since up copied it: stopping the demo to copy it"
        if changed:
            return "the settings changed since up started the demo: stopping it"
        return f"{the} changed since up started it: stopping the demo"

    def _the(self, name: str) -> str:
        """How up's messages name the part `name`: a demo of one part is the demo."""
        return "the demo" if len(self.demo.parts) == 1 else f"the part {name}"

    def _stop_changed(self, ctx: Context, plan: _Plan) -> None:
        """Stop the recorded parts that do not keep running, the last first, saying why for each
        (for the demo, when none keeps running, and for each part that restarts for a part it is
        `after`); fails, keeping the record, unless each stopped."""
        if plan.record is None:
            return
        restarting = [part for part in self.demo.parts if part.name not in plan.kept]
        said = restarting
        if not plan.kept:  # the demo's first part speaks for it, beside the parts after one
            said = [*restarting[:1], *(p for p in restarting if p.name in plan.unchanged)]
        for part in said:
            if why := self._why(plan, part):
                self.host.say(why)
        for recorded in reversed(plan.record.parts):
            if recorded.name in plan.kept or not plan.running[recorded.name]:
                continue
            placed = self._placed(ctx, recorded, plan.record.instance)
            try:
                left = placed.stop()
            except BoardUnreachable:
                raise Unreachable(_silent([placed.ctx.board], DOWN_AGAIN)) from None
            except StepFailed as error:
                raise Failed(str(error)) from error
            if left:
                raise Failed(not_stopped(placed, left))

    def _bring_up(self, ctx: Context, plan: _Plan) -> UpRecord:
        """Keep the parts that keep running, start the others, each in its place in the order
        and only once the one before has started: its `started` checks are met, or, for a part
        without them, its `ready` ones (each counted from its start; a kept part's from now: an
        interrupted up may have left it starting). Then up waits, in order, for the `ready`
        checks of the parts with `started` ones, from the start of each (a kept one's from
        now). A wait ends at once when a part placed before it ends (in these last waits: any
        other part). The record has each part, in the demo's order, before it starts; when one
        fails, or a kept one is not ready, the parts this up started are stopped again, the
        last first, and the kept ones run on. Returns the record."""
        record = plan.record
        order = {part.name: index for index, part in enumerate(self.demo.parts)}

        def in_order(parts: list[PartRecord]) -> list[PartRecord]:
            return sorted(parts, key=lambda part: order[part.name])

        if plan.kept:
            instance, started = record.instance, record.started
            kept_records = in_order([part for part in record.parts if part.name in plan.kept])
        else:
            if record is not None:
                self._forget()
            instance = f"{int(time.time())}-{os.getpid()}-{secrets.randbelow(1 << 16)}"
            started = datetime.now().astimezone().isoformat(timespec="seconds")
            kept_records = []
        current = UpRecord(
            instance=instance,
            setup=ctx.setup,
            boards=self._boards(ctx, plan),
            parts=kept_records,
            started=started,
            settings=dict(ctx.settings),
        )
        if plan.kept:
            save_up(self.up_file, current)  # the setup as resolved now, also when all run on
        begun: list[Placed] = []
        placed_parts: list[Placed] = []
        starts: dict[str, float] = {}  # by part this up starts: the host's clock at its start
        try:
            for part in self.demo.parts:
                placed = self._placed(ctx, part, instance)
                try:
                    if part.name not in plan.kept:
                        container = container_name(self.demo.name, part.name)
                        recorded = PartRecord(
                            part.name,
                            part.where,
                            plan.fingerprints[part.name],
                            container if placed.is_container else None,
                        )
                        adding = replace(current, parts=in_order([*current.parts, recorded]))
                        save_up(self.up_file, adding)  # before it starts: down finds what did
                        current = adding
                        begun.append(placed)
                        starts[part.name] = self.host.clock()
                        self._start(placed, plan, started)
                    since, others = starts.get(part.name), list(placed_parts)
                    if part.started is None:  # its started checks are its ready ones: as v0.4.4
                        wait_ready(placed, since=since, others=others)
                    else:
                        wait_ready(placed, checks="started", since=since, others=others)
                except UP_ERRORS as error:
                    self._roll_back(current, begun, error)
                placed_parts.append(placed)
            for placed in placed_parts:  # the ready checks of the parts paced by their started
                if placed.part.started is None:
                    continue
                others = [other for other in placed_parts if other is not placed]
                try:
                    wait_ready(placed, since=starts.get(placed.name), others=others)
                except UP_ERRORS as error:
                    self._roll_back(current, begun, error)
        except KeyboardInterrupt:
            names = ", ".join(part.name for part in current.parts)
            self.host.warn("")
            self.host.warn(
                f"up stopped waiting; the demo keeps starting ({names}): ./demo.py status, or "
                "./demo.py down"
            )
            raise
        page = ctx.page_url
        self.host.say(f"the demo is up: {page}" if page else "the demo is up")
        return current

    def _boards(self, ctx: Context, plan: _Plan) -> dict[str, BoardRecord]:
        """Every role's board record of this up. A role with a part to start and none that keeps
        running gets the checkout copied (copy mode), the app's folder given to its user (nfs,
        as root) and the base placed; one with a part that keeps running keeps its record; any
        other is recorded as it is."""
        kept = {part.where for part in self.demo.parts if part.name in plan.kept}
        starting = {part.where for part in self.demo.parts if part.name not in plan.kept} - kept
        boards = {}
        for role in ctx.boards:
            if role in kept:
                boards[role] = plan.record.boards[role]
            elif role not in starting:
                boards[role] = self._board_record(ctx.for_role(role), None, None)
        for role in ctx.boards:
            if role in starting:
                boards[role] = self._prepare(ctx.for_role(role), plan.pushed[role])
        return {role: boards[role] for role in ctx.boards}

    def _prepare(self, ctx: Context, pushed: str | None) -> BoardRecord:
        """Copy the checkout (copy mode), give the board user the app's folder (nfs, as root)
        and place the base on the role's board; without the checkout there (none), only make
        the demo's board folder. Its record."""
        if ctx.mode == "none":
            try:
                make_board_folder(ctx.remote, ctx.layout.root)
            except PREPARE_ERRORS as error:
                raise _failure(error)(
                    f"could not make the demo's board folder {ctx.layout.root}: {error}"
                ) from error
            return self._board_record(ctx, None, pushed)
        transport = None
        if ctx.mode == "copy":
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
        return self._board_record(ctx, transport, pushed)

    def _board_record(self, ctx: Context, transport: str | None, pushed: str | None) -> BoardRecord:
        return BoardRecord(ctx.board, ctx.mode, ctx.board_dir, ctx.state_dir, transport, pushed)

    def _start(self, placed: Placed, plan: _Plan, started: str) -> None:
        name = placed.name
        try:
            placed.start(plan.envs[name], plan.fingerprints[name], started=started)
        except (BoardUnreachable, CommandFailed, StepFailed, UnsafeDelete, ValueError) as error:
            # UnsafeDelete, ValueError: a start command that could not be made; up still stops
            # what it started before
            raise _failure(error)(
                f"could not start {called(name)} on {placed.where} ({error})"
            ) from error
        self.host.say(f"started {called(name)} on {placed.where}")

    def _roll_back(self, record: UpRecord, begun: list[Placed], error: Exception) -> NoReturn:
        """After `error`: stop the parts this up started (`begun`), the last first; the record
        keeps the parts that run on and those that could not be stopped. Raises NotUp, or
        Unreachable when a board did not answer; `error` itself when nothing started."""
        if not begun:
            raise error
        names = [placed.name for placed in reversed(begun)]
        self.host.warn(f"stopping what this up started: {', '.join(names)}")
        silent = isinstance(error, Unreachable | BoardUnreachable)
        left = []
        for placed in reversed(begun):
            try:
                if placed.stop():
                    left.append(placed.name)
            except BoardUnreachable:
                silent = True
                left.append(placed.name)
            except StepFailed:
                left.append(placed.name)
        stopped = set(names) - set(left)
        keep = [part for part in record.parts if part.name not in stopped]
        if keep:
            save_up(self.up_file, replace(record, parts=keep))
        else:
            self._forget()
        if isinstance(error, DockerUnavailable):
            raise error  # exit 6: Docker, not a part, is what failed
        message = str(error)
        if left:
            message += f" ({', '.join(left)} may still run: ./demo.py down)"
        raise (Unreachable if silent else NotUp)(message) from error

    def _python(self, ctx: Context) -> str:
        try:
            return ctx.python
        except StepFailed as error:
            raise Failed(str(error)) from error

    def _placed(self, ctx: Context, part: Part | PartRecord, instance: str) -> Placed:
        """`part` (the demo's, or a recorded one) as the up that marked it with `instance` put
        it, in its context."""
        if isinstance(part, PartRecord):
            part = self._definition(part)
        return Placed(part, self._context_of(ctx, part), instance)

    def _context_of(self, ctx: Context, part: Part) -> Context:
        """The context of `part`: its role's, or `ctx` (the demo's first role's) on this host."""
        return ctx if part.where == HOST else ctx.for_role(part.where)

    def _definition(self, recorded: PartRecord) -> Part:
        """The demo's part that `recorded` is; for one the demo no longer has (or no longer of
        the recorded kind: a container, or processes), what the record says of it, stopped as a
        part is by default."""
        for part in self.demo.parts:
            if (part.name, part.where) == (recorded.name, recorded.where) and isinstance(
                part.run, Container
            ) == bool(recorded.container):
                return part
        run = Container(GONE_IMAGE, ()) if recorded.container else Command(GONE_COMMAND)
        return Part(recorded.name, recorded.where, run)

    # --- down --------------------------------------------------------------------------------

    def down(self) -> int:
        with checkout_lock(self.state):
            record = load_up(self.up_file)
            if record is None:
                self.host.say("nothing is up")
                return 0
            left, problem = self._stop_all(self._recorded(record), record)
            if left:
                save_up(self.up_file, replace(record, parts=left))
                raise problem
            self._forget()
        self.host.say("down")
        return 0

    def _stop_all(self, ctx: Context, record: UpRecord) -> tuple[list[PartRecord], Failed]:
        """Stop every recorded part, the last first; a board that does not answer or Docker that
        is not usable keeps its parts and the others are stopped. Returns the parts left (in
        record order) and the error that says why."""
        silent: dict[str, Board] = {}  # role: its board, which did not answer
        docker: DockerUnavailable | None = None
        docker_asked = False
        failures: list[str] = []
        left: set[str] = set()
        for recorded in reversed(record.parts):
            placed = self._placed(ctx, recorded, record.instance)
            if recorded.where in silent:
                left.add(recorded.name)
                continue
            if placed.is_container and not docker_asked:
                docker_asked = True
                try:
                    docker_available(ctx)
                except DockerUnavailable as error:
                    docker = error
            if placed.is_container and docker is not None:
                left.add(recorded.name)
                continue
            try:
                pids = placed.stop()
            except BoardUnreachable:
                silent[recorded.where] = placed.ctx.board
                left.add(recorded.name)
                continue
            except StepFailed as error:
                failures.append(str(error))
                left.add(recorded.name)
                continue
            if pids:
                failures.append(not_stopped(placed, pids))
                left.add(recorded.name)
        messages = failures
        error: type[Failed] = Failed
        if docker is not None:
            messages, error = [str(docker), *messages], DockerUnavailable
        if silent:
            messages, error = [_silent(silent.values(), DOWN_AGAIN), *messages], Unreachable
        kept = [part for part in record.parts if part.name in left]
        return kept, error("; ".join(messages))

    # --- status ------------------------------------------------------------------------------

    def status(self) -> int:
        record = load_up(self.up_file)
        if record is None:
            for part in self.demo.parts:
                self._line(part.name, "DOWN (not up)")
            return 1
        ctx = self._recorded(record)
        looks = [(name, self._look(ctx, part, record)) for name, part in self._shown(record)]
        parts = [
            (part.name, line)
            for part in self.demo.status_parts
            for line in self._part_status(ctx, part)
        ]
        several = len(record.boards) > 1
        for role, board in record.boards.items():
            self._line(f"board {role}" if several else "board", describe(board.board))
        for role, board in record.boards.items():
            if board.mode == "none":  # the recorded layout: no probe
                checkout = f"not on the board (folder {ctx.for_role(role).layout.root})"
            elif board.transport:
                checkout = f"{board.mode} ({board.transport})"
            else:
                checkout = board.mode
            self._line(f"checkout {role}" if several else "checkout", checkout)
        if record.setup is not None:
            self._line("setup", record.setup.name)
        for name, (state, nodes, _) in looks:
            self._line(name, state)
            for node, node_state, restarts in nodes:
                self._line(f"  {node}", node_state + with_restarts(restarts))
        for name, state in parts:
            self._line(name, state)
        if ctx.page_url is not None:
            self._line("page", ctx.page_url)
        for name, (state, _, _) in looks:
            if state.startswith(("DOWN", "FAILING")) and state != DOWN_UNREACHABLE:
                self._line("hint", f"./demo.py logs {name} shows why")
                break
        ready = all(ok for _, (_, _, ok) in looks)
        return 0 if ready and all(status_ok(state) for _, state in parts) else 1

    def _shown(self, record: UpRecord) -> list[tuple[str, PartRecord | None]]:
        """The parts status shows: the demo's in order (None for one up did not start), then
        any recorded one the demo no longer has."""
        recorded = {part.name: part for part in record.parts}
        shown = [(part.name, recorded.pop(part.name, None)) for part in self.demo.parts]
        return shown + list(recorded.items())

    def _look(
        self, ctx: Context, recorded: PartRecord | None, record: UpRecord
    ) -> tuple[str, list[tuple[str, str, int]], bool]:
        """A part's state, its LogLines nodes and whether it is ready, at one look."""
        if recorded is None:
            return "DOWN", [], False
        try:
            look = Watch(self._placed(ctx, recorded, record.instance)).look(hold=False)
        except BoardUnreachable:
            return DOWN_UNREACHABLE, [], False
        except StepFailed as error:
            return f"DOWN ({error})", [], False
        except PageCertificateMismatch as error:
            raise PageCertificateMismatch(f"{error}: ./demo.py down, then ./demo.py up") from error
        return look.state, look.nodes, look.ready

    def _line(self, part: str, state: str) -> None:
        self.host.say(f"{part:<10} {state}")

    def _part_status(self, ctx: Context, part: StatusPart) -> list[str]:
        """The lines of `part`'s status: at least one. A mistake in it (it raised, or returned
        anything but its lines) is one `DOWN` line saying what it was."""
        try:
            with demo_code(f"status of {part.name}"):
                status = part.status(ctx)
            return status_lines(status, part.name)
        except BoardUnreachable:
            return [DOWN_UNREACHABLE]
        except StepFailed as error:
            return [f"DOWN ({error})"]

    # --- logs --------------------------------------------------------------------------------

    def logs(self) -> int:
        text = self.host.environ.get("DEMO_LOG_LINES", str(DEFAULT_LOG_LINES))
        if not (text.isascii() and text.isdigit() and int(text) > 0):
            raise UsageError(f"DEMO_LOG_LINES={text} is not a number of lines")
        lines = int(text)
        if self.args.part == LOGS_KEYWORD:
            self.host.out.write(tail(self.state / "logs" / "setup.log", lines, "setup"))
            return 0
        record = load_up(self.up_file) or load_up(self.last_up_file)
        recorded = {} if record is None else {part.name: part for part in record.parts}
        names = list(dict.fromkeys([*(part.name for part in self.demo.parts), *recorded]))
        name = self.args.part or names[0]
        if name not in names:
            raise UsageError(f"no such log: {name} ({', '.join([*names, LOGS_KEYWORD])})")
        if name in recorded:
            placed = self._placed(self._recorded(record), recorded[name], record.instance)
            self.host.out.write(placed.log(lines))
        else:
            self.host.out.write(self._log_before_up(name, lines))
        return 0

    def _log_before_up(self, name: str, lines: int) -> str:
        """The log of the part `name` that no up record has: on this host, where a host part
        and a board part whose board sees the checkout write it."""
        part = next(part for part in self.demo.parts if part.name == name)
        if isinstance(part.run, Container):
            raise Failed(f"no {name} log: the demo is not up")
        if part.where == HOST:
            folder = self.state / HOST_PART_STATE
        else:
            folder = Path(Layout.nfs(str(self.host.checkout)).state_dir)
        return tail(folder / "logs" / f"{name}.log", lines, name)

    # --- selftest ----------------------------------------------------------------------------

    def selftest(self) -> int:
        """Up, then the demo's checks and the library's check of every part over the window;
        the results as a table and in `.demo/selftest.json`, which also says why when selftest
        failed before (up failed, Ctrl-C). The demo stays up."""
        refuse_a_given_demo_folder(self.host)
        duration = DEFAULT_DURATION_S if self.args.duration is None else self.args.duration
        with checkout_lock(self.state):
            report = Report(self.state / "selftest.json", duration, started=time.time())
            try:
                return self._selftest(report)
            except KeyboardInterrupt:
                self._failed(report, "interrupted")
                raise
            except Exception as error:
                self._failed(report, one_line(error, kind=False))
                raise

    def _selftest_resolved(self) -> Resolved:
        """The setup and boards selftest acts on. While the demo is up and neither `--setup` nor
        `--board` is given: those `up` used, the setup read again from setups.toml by its name
        when the file still has it, else as recorded. Otherwise as `up` resolves them, and `up`
        refuses a setup or board other than the running one."""
        record = load_up(self.up_file)
        if not self._follows(record):
            return self._resolve()
        setup = record.setup
        if setup is not None:
            setups = load_setups(self.host.checkout / SETUPS_FILE, self.demo.roles)
            if setups is not None and setup.name in setups.setups:
                setup = setups.setups[setup.name]
        return Resolved(setup, {role: board.board for role, board in record.boards.items()})

    def _failed(self, report: Report, error: str) -> None:
        """Write `report` of a selftest that ended before its results; a failure to write it is
        said, after the error that ended selftest."""
        try:
            report.failed(error)
        except OSError as failure:
            self.host.warn(f"could not write {report.path}: {failure}")

    def _selftest(self, report: Report) -> int:
        try:
            resolved = self._selftest_resolved()
            report.setup = None if resolved.setup is None else resolved.setup.name
            ctx, record = self._up(resolved)
        except Exception as error:
            code = exit_code(error)
            if code is None:
                raise
            message = f"{error}; selftest checked nothing"
            if isinstance(error, UsageError):  # said as up says it: with the --help hint
                raise UsageError(message) from error
            raise ExitError(message, code) from error
        self.host.say(f"selftest: measuring for {report.duration_s:g} s")
        parts = [PartCheck(self._placed(ctx, part, record.instance)) for part in record.parts]
        window = open_window(ctx, report.duration_s)
        results = run_checks(self.demo.selftest, ctx, window)
        results += [part.result() for part in parts]
        for line in table(results):
            self.host.say(line)
        passed = all(result.ok for result in results)
        self.host.say(f"selftest: {'PASS' if passed else 'FAIL'}")
        report.results(window, results)
        if any(part.silent for part in parts):
            return EXIT_UNREACHABLE
        return EXIT_OK if passed else EXIT_FAILED


@dataclass(frozen=True, kw_only=True)
class _Plan:
    """What an up decided before it changed anything (`_Session._plan`)."""

    record: UpRecord | None  # the record it found
    settings: dict[str, str]  # what it runs with
    envs: dict[str, dict[str, str]]  # by part: the demo's, the part's own and the library's
    fingerprints: dict[str, str]  # by part
    pushed: dict[str, str | None]  # by role with a board part: the checkout's copy fingerprint
    running: dict[str, bool]  # by recorded part
    unchanged: frozenset[str]  # the parts that run as recorded, by name
    kept: frozenset[str]  # those that keep running: every part they are after keeps running too
