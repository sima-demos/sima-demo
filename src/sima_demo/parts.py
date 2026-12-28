"""A demo's parts: what `up` starts, where it runs, how it is known to be ready, found and stopped.

A part runs on the host (`HOST`) or on a role's board and is one of: `PythonApp`, the demo's board
app (`<python> -u -m <module>`, as `Demo(name, app)` has it); `Command`, any long-running shell
text; `Container`, a Docker container on the host. Every process of a part carries the up's mark
(`DEMO_INSTANCE`) and the part's name (`DEMO_PART`) in its environment, which its children
inherit: that, not a pid file, is how `part_pids` finds it and `stop_part` stops it.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import shlex
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Protocol

from sima_demo.boards import BoardError, check_address, describe
from sima_demo.context import HOST_STATE, demo_code
from sima_demo.names import PART_NAME
from sima_demo.remote import Completed, shell_python
from sima_demo.safety import (
    ON_THE_BOARD,
    ON_THIS_HOST,
    ROOT_MISSING,
    Place,
    UnsafeDelete,
    board_folder_command,
    board_rotate_file_command,
    no_symlink,
)
from sima_demo.state import APP_PART, HOST, StateError, check_instance
from sima_demo.steps import StepFailed
from sima_demo.steps._files import checkout_file

if TYPE_CHECKING:
    from sima_demo.context import Context

Mount = tuple[str, str, bool]  # a container's mount: host path, container path, read-only

__all__ = [
    "HOST",
    "Command",
    "Container",
    "Http",
    "LogLines",
    "Node",
    "Page",
    "PageHealth",
    "Part",
    "PythonApp",
    "ReadyCheck",
    "Shell",
    "Stop",
    "check_command",
    "check_env",
    "check_image",
    "check_mounts",
    "detached_command",
    "environ_search_command",
    "kill_targets",
    "library_env",
    "marked_search_command",
    "page_port",
    "parse_environ_search",
    "parse_part_pids",
    "part_fingerprint",
    "part_log",
    "part_pids",
    "part_state_dir",
    "part_timeout",
    "part_variables",
    "rendered_checks",
    "rendered_ready",
    "rendered_started",
    "rendered_shell",
    "start_command",
    "started_checks",
    "stop_part",
    "stop_processes",
]

# What Docker takes as a network, an ipc mode, a user and an image, narrower than Docker's own:
# no space, comma, colon (where the syntax has none) or leading '-', which Docker would read as
# an option.
DOCKER_NETWORK = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")
DOCKER_IPC = re.compile(r"[a-z]+(:[A-Za-z0-9][A-Za-z0-9_.-]*)?")
DOCKER_USER = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]*(:[A-Za-z0-9_][A-Za-z0-9_.-]*)?")
DOCKER_IMAGE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:/@+-]*")
HOST_USER = "host"  # Container.user: run as the host user's uid:gid
LOGS_KEYWORD = "setup"  # `logs setup` shows the setup log, so no part has this name
ENV_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
# What `part_variables` gives every start itself: its mark, where it writes, the page's port.
MARKS = ("DEMO_INSTANCE", "DEMO_PART", "DEMO_PORT", "DEMO_STATE_DIR", "PYTHONPATH")
# What the library gives every part of a run (`library_env`): the setup and the addresses.
HOST_ADDRESS_ENV = "DEMO_HOST_ADDRESS"  # this host's address as the part's board reaches it
LIBRARY_ENV = ("DEMO_SETUP", HOST_ADDRESS_ENV)
LIBRARY_ENV_PREFIXES = ("DEMO_BOARD_", "DEMO_HOST_")  # DEMO_BOARD_<ROLE>_ADDRESS and kin
# The mark of a long board command (`Context.run_long`): `DEMO_LONG=<demo>:<name>:<hash>`, the
# hash that of its state folder (sima_demo.long_commands).
LONG_MARK = "DEMO_LONG"
# What the demo's env and a part's cannot set.
RESERVED_ENV = (*MARKS, *LIBRARY_ENV, LONG_MARK)
SIGNAL = re.compile(r"[A-Z][A-Z0-9]*")
HOST_PART_STATE = "host"  # in the checkout's .demo: what the host's parts write, their logs
POLL_S = 1  # how often stop_part looks whether the part is gone
KILL_WAIT_S = 1  # how long stop_part gives KILL before it says what is left
# Each line of a Command's output, prefixed with the epoch second it was read at (bash's printf).
# The logger ignores INT and TERM: a part stopped with them still has its last words logged.
STAMP_LINES = (
    "{ trap '' INT TERM; while IFS= read -r line || [ -n \"$line\" ]; "
    "do printf '%(%s)T %s\\n' -1 \"$line\"; done; }"
)


def _number(value: object, what: str, *, positive: bool = False) -> None:
    """`value` is a finite number, not below 0 (above 0 when `positive`)."""
    if (
        isinstance(value, bool)
        or not isinstance(value, int | float)
        or not math.isfinite(value)
        or value < 0
        or (positive and value == 0)
    ):
        raise ValueError(f"{what} is a number {'above' if positive else 'not below'} 0: {value!r}")


def _port(port: object, what: str) -> None:
    if isinstance(port, bool) or not isinstance(port, int) or not 0 < port < 65536:
        raise ValueError(f"{what} is a port from 1 to 65535, not {port!r}")


def _address(host: object, what: str) -> str:
    """`host` checked as a host name or address (`check_address`): ValueError naming `what`."""
    try:
        return check_address(host, what)
    except (BoardError, TypeError) as error:
        raise ValueError(f"{what} is a host name or address, not {host!r}") from error


def _url_path(path: object, what: str) -> None:
    if not (isinstance(path, str) and path.startswith("/")) or any(c.isspace() for c in path):
        raise ValueError(f"{what} is a URL path starting with '/', not {path!r}")


def _regex(pattern: object, what: str) -> re.Pattern[str]:
    try:
        return re.compile(pattern)
    except (re.error, TypeError) as error:
        raise ValueError(f"{what} {pattern!r} is not a regex: {error}") from None


def _tuple(owner: object, name: str) -> None:
    """Make the frozen dataclass `owner`'s sequence field `name` a tuple."""
    value = getattr(owner, name)
    if isinstance(value, str | bytes) or not isinstance(value, Sequence):
        raise ValueError(f"{name} is a list, not {value!r}")
    object.__setattr__(owner, name, tuple(value))


# --- what runs ------------------------------------------------------------------------------------


@dataclass(frozen=True)
class PythonApp:
    """The demo's board app: `<python> -u -m <module>` in the checkout's `board` folder, with the
    board-side base on PYTHONPATH."""

    module: str

    def __post_init__(self) -> None:
        if not (
            isinstance(self.module, str) and self.module.isascii() and self.module.isidentifier()
        ):
            raise ValueError(f"the app {self.module!r} is not a Python module name")


@dataclass(frozen=True)
class Command:
    """A long-running bash text (it may `source` files first), or a function of the context that
    gives it; `env` gives the variables it gets beyond the demo's."""

    shell: str | Callable[[Context], str]
    env: Callable[[Context], Mapping[str, str]] | None = None

    def __post_init__(self) -> None:
        if not (callable(self.shell) or (isinstance(self.shell, str) and self.shell.strip())):
            raise ValueError(f"a Command's shell is a bash text, not {self.shell!r}")


@dataclass(frozen=True)
class Container:
    """A Docker container on the host. `mounts` are (host path, container path, read-only);
    `user="host"` runs it as the host user's `uid:gid`."""

    image: str | Callable[[Context], str]
    command: Sequence[str] | Callable[[Context], Sequence[str]]
    mounts: Sequence[Mount] | Callable[[Context], Sequence[Mount]] = ()
    env: Callable[[Context], Mapping[str, str]] | None = None
    network: str = "host"
    ipc: str | None = None
    user: str | None = None

    def __post_init__(self) -> None:
        if not (callable(self.image) or (isinstance(self.image, str) and self.image)):
            raise ValueError(f"a Container's image is a name, not {self.image!r}")
        if isinstance(self.command, str | bytes):
            raise ValueError(
                f"a Container's command is a list of arguments, not the text {self.command!r}"
            )
        if isinstance(self.image, str):
            check_image(self.image)
        if not callable(self.command):
            check_command(self.command)
        if not callable(self.mounts):
            check_mounts(self.mounts)
        if not isinstance(self.network, str):
            raise ValueError(
                f"a Container's network is a Docker network name, not {self.network!r}"
            )
        for value, pattern, what in (
            (self.network, DOCKER_NETWORK, "network"),
            (self.ipc, DOCKER_IPC, "ipc mode"),
            (None if self.user == HOST_USER else self.user, DOCKER_USER, "user"),
        ):
            if value is not None and not (isinstance(value, str) and pattern.fullmatch(value)):
                raise ValueError(f"a Container's {what} is not a plain Docker name: {value!r}")


def _argument(value: object, what: str) -> str:
    """`value` as one argv element: text without a NUL, which no program's argument can hold."""
    if not isinstance(value, str) or "\0" in value:
        raise ValueError(f"{what} is text without a NUL character, not {value!r}")
    return value


def check_image(image: object) -> str:
    """`image`, when Docker takes it as a name and no option."""
    if not (isinstance(image, str) and DOCKER_IMAGE.fullmatch(image)):
        raise ValueError(f"a Container's image is a plain image name, not {image!r}")
    return image


def check_command(command: object) -> tuple[str, ...]:
    """The container's command as a tuple of arguments (a list, not a text)."""
    if isinstance(command, str | bytes) or not isinstance(command, Sequence):
        raise ValueError(f"a Container's command is a list of arguments, not {command!r}")
    return tuple(_argument(argument, "a Container's command argument") for argument in command)


def check_mounts(mounts: object) -> tuple[Mount, ...]:
    """`mounts` as tuples (host path, container path, read-only): both paths absolute, without
    control characters and without ':' (where `-v` splits)."""
    if isinstance(mounts, str | bytes) or not isinstance(mounts, Sequence):
        raise ValueError(f"a Container's mounts are a list, not {mounts!r}")
    checked = []
    for mount in mounts:
        if not (isinstance(mount, tuple | list) and len(mount) == 3 and isinstance(mount[2], bool)):
            raise ValueError(f"a mount is (host path, container path, read-only), not {mount!r}")
        for path in mount[:2]:
            if not (
                isinstance(path, str)
                and path.startswith("/")
                and ":" not in path
                and not any(ord(char) < 32 or ord(char) == 127 for char in path)
            ):
                raise ValueError(
                    f"a mount's path is absolute, without ':' or control characters: {path!r}"
                )
        checked.append((mount[0], mount[1], mount[2]))
    return tuple(checked)


# --- when it is ready -----------------------------------------------------------------------------


@dataclass(frozen=True)
class PageHealth:
    """The page's `/api/health` says the part `up` started (its DEMO_INSTANCE) is ready; only for
    the page's part."""


LOCALHOST = "localhost"  # Http's host: the part's own machine


@dataclass(frozen=True)
class Http:
    """A GET of `path` on `host`:`port` answers with one of the `ok` statuses. `localhost`, the
    default host, is the part's own machine: this host for a host part, its board's address for
    a board part. `port` and `host` may be functions of the context (`rendered_ready`)."""

    port: int | Callable[[Context], int]
    path: str = "/"
    ok: tuple[int, ...] = (200,)
    host: str | Callable[[Context], str] = LOCALHOST

    def __post_init__(self) -> None:
        if not callable(self.port):
            _port(self.port, "Http's port")
        if not callable(self.host):
            _address(self.host, "Http's host")
        _url_path(self.path, "Http's path")
        _tuple(self, "ok")
        if not self.ok or not all(isinstance(code, int) for code in self.ok):
            raise ValueError(f"Http's ok is a list of HTTP statuses, not {self.ok!r}")


@dataclass(frozen=True)
class Node:
    """One process a `LogLines` part watches: `process` matches its command line (a regex), `ready`
    the log line that says it is ready (a regex on the line's text after the epoch prefix)."""

    name: str
    process: str
    ready: str
    process_re: re.Pattern[str] = field(init=False, repr=False, compare=False)
    ready_re: re.Pattern[str] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if not (isinstance(self.name, str) and self.name):
            raise ValueError(f"a node's name is text, not {self.name!r}")
        object.__setattr__(
            self, "process_re", _regex(self.process, f"the node {self.name}'s process")
        )
        object.__setattr__(self, "ready_re", _regex(self.ready, f"the node {self.name}'s ready"))


@dataclass(frozen=True)
class LogLines:
    """Ready when every node's ready line is in the part's log after its last start line, and all
    stay so with the same processes for `hold_s`; more than `deaths` process deaths within
    `window_s` is a crash loop. `started` (its group: the pid) and `died` match the supervisor's
    lines (defaults: ROS 2 launch's). `nodes` may be a function of the context that gives them
    (`rendered_ready`)."""

    nodes: tuple[Node, ...] | Callable[[Context], Sequence[Node]]
    hold_s: float = 3
    deaths: int = 2
    window_s: float = 60
    started: str = r"process started with pid \[(\d+)\]"
    died: str = r"process has died"
    started_re: re.Pattern[str] = field(init=False, repr=False, compare=False)
    died_re: re.Pattern[str] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if not callable(self.nodes):
            _tuple(self, "nodes")
            if not self.nodes or not all(isinstance(node, Node) for node in self.nodes):
                raise ValueError(f"LogLines watches one Node or more, not {self.nodes!r}")
        _number(self.hold_s, "LogLines' hold_s")
        if isinstance(self.deaths, bool) or not isinstance(self.deaths, int) or self.deaths < 0:
            raise ValueError(f"LogLines' deaths is a whole number, not {self.deaths!r}")
        _number(self.window_s, "LogLines' window_s", positive=True)
        started = _regex(self.started, "LogLines' started")
        if started.groups != 1:
            raise ValueError(
                f"LogLines' started {self.started!r} has {started.groups} groups; "
                "it needs exactly one, the pid"
            )
        object.__setattr__(self, "started_re", started)
        object.__setattr__(self, "died_re", _regex(self.died, "LogLines' died"))


@dataclass(frozen=True)
class ReadyCheck:
    """The demo's own check: `fn(ctx)` returns None when the part is ready, else what is
    missing."""

    fn: Callable[[Context], str | None]

    def __post_init__(self) -> None:
        if not callable(self.fn):
            raise ValueError(f"ReadyCheck's fn is a function, not {self.fn!r}")


Ready = PageHealth | Http | LogLines | ReadyCheck


# --- how it stops, the part, the page -------------------------------------------------------------


@dataclass(frozen=True)
class Stop:
    """The signals that stop a part, each sent to its process groups and followed by its wait in
    seconds; KILL always follows."""

    signals: tuple[tuple[str, float], ...] = (("TERM", 30),)

    def __post_init__(self) -> None:
        _tuple(self, "signals")
        for entry in self.signals:
            if not (isinstance(entry, tuple | list) and len(entry) == 2):
                raise ValueError(f"a Stop signal is (name, wait in seconds), not {entry!r}")
            name, wait = entry
            if not (isinstance(name, str) and SIGNAL.fullmatch(name)) or name.startswith("SIG"):
                raise ValueError(f"{name!r} is not a signal's name (INT, TERM, without SIG)")
            _number(wait, f"the wait after {name}")
        object.__setattr__(self, "signals", tuple(tuple(entry) for entry in self.signals))


@dataclass(frozen=True)
class Part:
    """One thing `up` starts, in the demo's order: its `name`, `where` it runs (`HOST` or a role),
    what it `run`s, when it is `ready` (all of them, within `timeout_s`, a number of seconds or a
    function of the context giving it) and how it `stop`s. `settings` names the settings in its
    fingerprint: None, every setting. `started` are the checks that say it has started (what
    parts that run `after` it wait for); None means its `ready` ones. `after` names earlier
    parts that must have started before this one starts; when one of them starts again, this
    one is stopped first and started after it, so it never runs beside their start. Neither is
    in the fingerprint."""

    name: str
    where: str
    run: PythonApp | Command | Container
    ready: tuple[Ready, ...] = ()
    timeout_s: float | Callable[[Context], float] = 120
    stop: Stop = field(default_factory=Stop)
    max_restarts: int = 0
    settings: tuple[str, ...] | None = None
    started: tuple[Ready, ...] | None = None
    after: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not (isinstance(self.name, str) and PART_NAME.fullmatch(self.name)) or (
            self.name == LOGS_KEYWORD
        ):
            raise ValueError(
                f"{self.name!r} is not a part name (a-z, 0-9, '_' and '-', not {LOGS_KEYWORD})"
            )
        if not isinstance(self.where, str):
            raise ValueError(f"the part {self.name} runs on a role or HOST, not {self.where!r}")
        if not isinstance(self.run, PythonApp | Command | Container):
            raise ValueError(
                f"the part {self.name} runs a PythonApp, Command or Container, not {self.run!r}"
            )
        _tuple(self, "ready")
        for check in self.ready:
            if not isinstance(check, Ready):
                raise ValueError(
                    f"the part {self.name}'s readiness is PageHealth, Http, LogLines or "
                    f"ReadyCheck, not {check!r}"
                )
        if self.started is not None:
            _tuple(self, "started")
            for check in self.started:
                if not isinstance(check, Ready):
                    raise ValueError(
                        f"the part {self.name}'s started checks are PageHealth, Http, LogLines "
                        f"or ReadyCheck, not {check!r}"
                    )
        if isinstance(self.after, str | bytes) or not (
            isinstance(self.after, Sequence) and all(isinstance(name, str) for name in self.after)
        ):
            raise ValueError(f"the part {self.name}'s after is a tuple of part names")
        object.__setattr__(self, "after", tuple(self.after))
        if not callable(self.timeout_s):
            _number(self.timeout_s, f"the part {self.name}'s timeout_s", positive=True)
        if self.settings is not None:
            _tuple(self, "settings")
            if not all(isinstance(name, str) for name in self.settings):
                raise ValueError(
                    f"the part {self.name}'s settings are setting names, not {self.settings!r}"
                )
        if not isinstance(self.stop, Stop):
            raise ValueError(f"the part {self.name}'s stop is a Stop, not {self.stop!r}")
        if (
            isinstance(self.max_restarts, bool)
            or not isinstance(self.max_restarts, int)
            or self.max_restarts < 0
        ):
            raise ValueError(f"the part {self.name}'s max_restarts is a whole number not below 0")


@dataclass(frozen=True)
class Page:
    """The demo's page: served by the part `part` on `port` (a number, or a function of the
    context giving it: `page_port`), at `path`; over HTTPS checked against `cert` (a path in the
    checkout) when the demo has a certificate of its own. `host` is the host name or address the
    page is reached at, as `status` and `up` print it, for a page bound to another address than
    the part's own machine (a function of the context: `0.0.0.0` is reached at
    `ctx.host_address`); None keeps `localhost` for a host part and the board's address for a
    board part."""

    part: str
    port: int | Callable[[Context], int]
    cert: str | None = None
    path: str = "/"
    host: str | Callable[[Context], str] | None = None

    def __post_init__(self) -> None:
        if not callable(self.port):
            _port(self.port, "the page's port")
        if self.host is not None and not callable(self.host):
            _address(self.host, "the page's host")
        _url_path(self.path, "the page's path")
        if self.cert is not None:
            object.__setattr__(self, "cert", checkout_file(self.cert, "page certificate"))


# --- what a function of the context gives --------------------------------------------------------


def part_timeout(ctx: Context, part: Part) -> float:
    """How long `up` waits for `part` to be ready, in `ctx` (the part's role's context; a host
    part's is the demo's first role's): its `timeout_s`, called with `ctx` when it is a function
    (once per context, `Context.evaluated`). What it gives is checked as a value is: StepFailed."""
    timeout = ctx.evaluated(part.timeout_s, f"part {part.name}'s timeout_s")
    try:
        _number(timeout, f"the part {part.name}'s timeout_s", positive=True)
    except ValueError as error:
        raise StepFailed(str(error)) from error
    return timeout


def started_checks(part: Part) -> tuple[Ready, ...]:
    """The checks that say `part` has started: its `started`, else its `ready`."""
    return part.ready if part.started is None else part.started


def rendered_ready(ctx: Context, part: Part) -> tuple[Ready, ...]:
    """`part`'s readiness in `ctx` (see `rendered_checks`)."""
    return rendered_checks(ctx, part, part.ready)


def rendered_started(ctx: Context, part: Part) -> tuple[Ready, ...]:
    """`part`'s started checks in `ctx` (see `rendered_checks`)."""
    return rendered_checks(ctx, part, started_checks(part))


def rendered_checks(ctx: Context, part: Part, checks: tuple[Ready, ...]) -> tuple[Ready, ...]:
    """`checks` of `part` in `ctx` (as for `part_timeout`): an `Http`'s port and host and a
    `LogLines`' nodes that are functions of the context are called with `ctx` (once per
    context). What they give is checked as values are: StepFailed naming the part."""
    rendered: list[Ready] = []
    for check in checks:
        if isinstance(check, Http):
            values = {
                "port": ctx.evaluated(check.port, f"part {part.name}'s Http port"),
                "host": ctx.evaluated(check.host, f"part {part.name}'s Http host"),
            }
        elif isinstance(check, LogLines):
            values = {"nodes": ctx.evaluated(check.nodes, f"part {part.name}'s LogLines nodes")}
        else:
            rendered.append(check)
            continue
        try:
            rendered.append(replace(check, **values))
        except ValueError as error:
            raise StepFailed(f"the part {part.name}'s readiness: {error}") from error
    return tuple(rendered)


def page_port(ctx: Context) -> int:
    """The port of the demo's page: its `port`, called when it is a function with the context
    of the page's part (its role's; `ctx` itself for a host part), once per context. What it
    gives is checked as a value is: StepFailed."""
    page = ctx.demo.page
    part = next(part for part in ctx.demo.parts if part.name == page.part)
    where = ctx if part.where == HOST else ctx.for_role(part.where)
    port = where.evaluated(page.port, "page's port")
    try:
        _port(port, "the page's port")
    except ValueError as error:
        raise StepFailed(str(error)) from error
    return port


def page_host(ctx: Context) -> str | None:
    """The host the demo's page is reached at: its `host`, called when it is a function with the
    context of the page's part (as for `page_port`), once per context; None when the page names
    none. What it gives is checked as a value is: StepFailed."""
    page = ctx.demo.page
    if page.host is None:
        return None
    part = next(part for part in ctx.demo.parts if part.name == page.part)
    where = ctx if part.where == HOST else ctx.for_role(part.where)
    host = where.evaluated(page.host, "page's host")
    try:
        return _address(host, "the page's host")
    except ValueError as error:
        raise StepFailed(f"{error}: fix it in the demo") from error


# --- starting, finding and stopping a part's processes --------------------------------------------


class Shell(Protocol):
    """Where a part's processes are: a board (`Remote`) or the host."""

    def run(self, cmd: str, *, check: bool = True, input: bytes | None = None) -> Completed: ...


def part_state_dir(ctx: Context, part: Part) -> str:
    """Where `part` writes (DEMO_STATE_DIR) and keeps its log: its role's state folder on the
    board, or the checkout's `.demo/host` for a host part."""
    if part.where == HOST:
        return str(ctx.checkout / HOST_STATE / HOST_PART_STATE)
    return ctx.for_role(part.where).state_dir


def part_log(ctx: Context, part: Part) -> str:
    """The log of `part` (`logs/app.log` for the app, as before parts)."""
    return f"{part_state_dir(ctx, part)}/logs/{part.name}.log"


def check_env(
    env: Mapping[str, str],
    owner: str,
    *,
    reserved: Sequence[str] = RESERVED_ENV,
    prefixes: tuple[str, ...] = LIBRARY_ENV_PREFIXES,
) -> dict[str, str]:
    """`env` as text to text, when each name is a variable name that is not `reserved` and
    starts with none of `prefixes` (by default what the library gives: the demo's env and a
    part's cannot set them); else ValueError naming `owner` ("the demo's env") and the name,
    never a value."""
    checked = {}
    for name, value in env.items():
        if (
            not (isinstance(name, str) and ENV_NAME.fullmatch(name))
            or name in reserved
            or name.startswith(prefixes)
        ):
            raise ValueError(f"{owner} cannot set {name!r}")
        checked[name] = str(value)
    return checked


def library_env(ctx: Context) -> dict[str, str]:
    """What the library gives every part beyond the demo's env, from `ctx` (the part's role's
    context; a host part's is the demo's first role's): the setup's name (empty without one),
    this host's address as that board reaches it and each role's board address for data
    (`DEMO_BOARD_<ROLE>_ADDRESS`). The host's address may ask the board; one it cannot tell is
    empty here, since few parts need it (`ctx.host_address` itself raises for a step or `env`
    that does), and `up` says so once."""
    try:
        host_address = ctx.host_address
    except BoardError:
        host_address = ""
    return {
        "DEMO_SETUP": "" if ctx.setup is None else ctx.setup.name,
        HOST_ADDRESS_ENV: host_address,
        **{
            f"DEMO_BOARD_{role.upper()}_ADDRESS": board.data_address
            for role, board in ctx.boards.items()
        },
    }


def part_variables(
    ctx: Context, part: Part, instance: str, env: Mapping[str, str]
) -> dict[str, str]:
    """Every variable a start of `part` gets: its mark (`instance`) and name, `env` (the demo's,
    the part's own and `library_env`), the page's port on the page's part and its state folder.
    A name in `env` that the start sets itself raises ValueError."""
    env = check_env(env, f"the part {part.name}'s env", reserved=MARKS, prefixes=())
    return {
        "DEMO_INSTANCE": check_instance(instance),
        "DEMO_PART": part.name,
        **env,
        **({"DEMO_PORT": str(page_port(ctx))} if _serves_page(ctx, part) else {}),
        "DEMO_STATE_DIR": part_state_dir(ctx, part),
    }


def rendered_shell(ctx: Context, part: Part) -> str:
    """The bash text of the Command part `part`, its function called with `ctx` when it is one."""
    if not isinstance(part.run, Command):
        raise ValueError(f"the part {part.name} is no Command")
    shell = part.run.shell
    if callable(shell):
        with demo_code(f"part {part.name}'s shell"):
            shell = shell(ctx)
        if not isinstance(shell, str):
            raise StepFailed(
                f"the demo's part {part.name}'s shell gave a {type(shell).__name__}, not a bash "
                "text"
            )
    return shell


def start_command(
    ctx: Context, part: Part, instance: str, env: Mapping[str, str], *, started: str
) -> str:
    """The shell text (for the board's login shell, or the host's) that starts `part` detached
    in a session of its own, with `part_variables` (`env` is the demo's, the part's own and the
    library's). A PythonApp runs in the checkout's `board` folder, its log getting a header line
    with `started` (the up's start) and the board; a Command runs in its state folder, its log
    lines carrying the epoch second they were written at. Its log's folder is made first, only
    through real folders (`_logs_folder_command`), then its log starts anew: the log of the
    start before moves to `<log>.1`, replacing an older one (`_rotate_log_command`).

    The part starts with `detached_command`."""
    if isinstance(part.run, Container):
        raise ValueError(f"the part {part.name} is a container, which Docker starts")
    q = shlex.quote
    variables = part_variables(ctx, part, instance, env)
    state = variables["DEMO_STATE_DIR"]
    assignments = [f"{name}={q(value)}" for name, value in variables.items()]
    log = part_log(ctx, part)
    start = [
        f"{_logs_folder_command(ctx, part)} || exit 1",
        f"{_rotate_log_command(ctx, part)} || exit 1",
    ]
    if isinstance(part.run, PythonApp):
        board = ctx.for_role(part.where)
        header = f"--- {started}: ./demo.py up on {describe(board.board)}"
        start += [
            f"cd {q(board.board_dir + '/board')} || exit 1",
            f"{no_symlink(log)} || exit 1",  # `>>` would append through it
            f"printf '\\n%s\\n' {q(header)} >> {q(log)}",
        ]
        assignments.append(f'PYTHONPATH={q(board.base_dir)}"${{PYTHONPATH:+:$PYTHONPATH}}"')
        text = f"exec {shell_python(board.python)} -u -m {part.run.module}"
    else:
        start.append(f"cd {q(state)} || exit 1")
        text = f"bash -c {q(rendered_shell(ctx, part))} 2>&1 | {STAMP_LINES}"
    start.append(detached_command(assignments, text, log))
    return "; ".join(start)


@dataclass(frozen=True)
class _LogsRoot:
    """Where the folder of a part's log lies: below `root` (the root of deletes there), with
    `home` the home folder of the user that runs its start; what to do about a root the checks
    refuse (`instead`) or one that is missing, and where its refusals say they run (`place`)."""

    root: str
    home: str
    instead: str
    missing: str
    place: Place


def _logs_root(ctx: Context, part: Part) -> _LogsRoot:
    """Where the folder of `part`'s log lies: below its board's layout root (the root of board
    deletes), or for a host part below the checkout's `.demo` (the host's root of deletes, which
    up made), its refusals then saying "on this host"."""
    if part.where == HOST:
        return _LogsRoot(
            str(ctx.checkout / HOST_STATE),
            ctx.host.home,
            "move the checkout into a folder of its own",
            "run ./demo.py up again (it makes it)",
            ON_THIS_HOST,
        )
    board = ctx.for_role(part.where)
    instead = (
        "move the checkout into a folder of its own"
        if board.mode == "nfs"
        else "choose another folder for this board in the boards file"
    )
    return _LogsRoot(board.layout.root, board.remote.home(), instead, ROOT_MISSING, ON_THE_BOARD)


def _logs_folder_command(ctx: Context, part: Part) -> str:
    """The shell text that makes the folder of `part`'s log (`board_folder_command`), only
    through folders that resolve to exactly themselves, below its root (`_logs_root`). A root
    the checks refuse (too close to `/`, the home folder or above it) raises StepFailed saying
    what to do."""
    logs, where = f"{part_state_dir(ctx, part)}/logs", _logs_root(ctx, part)
    try:
        return board_folder_command(
            logs, where.root, home=where.home, missing=where.missing, place=where.place
        )
    except UnsafeDelete as error:
        raise StepFailed(
            f"cannot make the log folder {logs} of the part {part.name}: its root {where.root} "
            f"is too close to / or is the home folder {where.home} or a folder above it: "
            f"{where.instead}"
        ) from error


def _rotate_log_command(ctx: Context, part: Part) -> str:
    """The shell text that starts `part`'s log anew (`board_rotate_file_command`): the log moves
    to `<log>.1`, replacing an older one, once its folder (which `_logs_folder_command` made)
    resolves to exactly itself; a log that is a symlink or a folder is refused. A log the
    checks refuse raises StepFailed."""
    log, where = part_log(ctx, part), _logs_root(ctx, part)
    try:
        return board_rotate_file_command(log, where.root, home=where.home, place=where.place)
    except UnsafeDelete as error:
        raise StepFailed(f"cannot start the log {log} of the part {part.name} anew: {error}") from (
            error
        )


def detached_command(assignments: Sequence[str], text: str, log: str) -> str:
    """The shell text that runs the bash text `text` detached, in a session of its own, with the
    variables `assignments` (shell words `NAME=value`, quoted already) in its environment, which
    its children inherit; its output and errors are appended to `log`, its standard input is
    /dev/null. It returns once the process runs. A `log` that is a symlink is refused first:
    `>>` would append to what it points to.

    `setsid -f` forks it off; an `&` job would not do: a non-interactive shell starts it with
    SIGINT and SIGQUIT ignored, which no exec undoes, so INT could not stop it."""
    return (
        f"{no_symlink(log)} && env {' '.join(assignments)} setsid -f nohup bash -c "
        f"{shlex.quote(text)} >> {shlex.quote(log)} 2>&1 < /dev/null"
    )


def _serves_page(ctx: Context, part: Part) -> bool:
    return ctx.demo.page is not None and ctx.demo.page.part == part.name


def _computed(ctx: Context, part: Part) -> list[object]:
    """What functions of the context decide of `part` beyond what it runs, as rendered for `ctx`:
    an `Http`'s port and host when either is a function, a `LogLines`' nodes (name, process,
    ready) when they are, and the page's port (its `DEMO_PORT`) when it is one and `part`
    serves the page. Empty when none is a function, as every part of sima-demo 0.3 is."""
    computed: list[object] = []
    for given, check in zip(part.ready, rendered_ready(ctx, part), strict=True):
        if isinstance(given, Http) and (callable(given.port) or callable(given.host)):
            computed.append({"http": [check.port, check.host]})
        elif isinstance(given, LogLines) and callable(given.nodes):
            computed.append(
                {"nodes": [[node.name, node.process, node.ready] for node in check.nodes]}
            )
    if _serves_page(ctx, part) and callable(ctx.demo.page.port):
        computed.append({"page_port": page_port(ctx)})
    return computed


def part_fingerprint(ctx: Context, part: Part, env: Mapping[str, str], pushed: str | None) -> str:
    """What `up` compares to keep `part` running: a sha256 of where it runs, what it runs as
    rendered for `ctx` (the part's role's context; a host part's is the first role's), `env`
    (the demo's, the part's own and `library_env`), the settings it names (every setting when
    it names none), `pushed` (the copied checkout's fingerprint on its board, None when nothing
    was copied), for a container the id of the image it runs (a tag can move), and what
    functions of the context decide of its readiness and page port (`_computed`): a part is
    restarted when they give something else, also from a setting it does not name. A part
    without such functions has the fingerprint sima-demo 0.3.1 gave it: an upgrade restarts
    nothing."""
    run = part.run
    if isinstance(run, PythonApp):
        what = {"module": run.module, "python": ctx.for_role(part.where).python}
    elif isinstance(run, Command):
        what = {"shell": rendered_shell(ctx, part)}
    else:
        from sima_demo.host_parts import image_id, rendered_container  # it imports this module

        image, command, mounts = rendered_container(ctx, part)
        what = {
            "image": image,
            "image_id": image_id(ctx, part, image),
            "command": list(command),
            "mounts": [list(mount) for mount in mounts],
            "network": run.network,
            "ipc": run.ipc,
            "user": run.user,
        }
    names = ctx.settings if part.settings is None else part.settings
    text = json.dumps(
        {
            "kind": type(run).__name__,
            "where": part.where,
            **what,
            "env": dict(env),
            "settings": {name: ctx.settings[name] for name in names},
            "pushed": pushed,
            **({"computed": computed} if (computed := _computed(ctx, part)) else {}),
        },
        sort_keys=True,
    )
    return hashlib.sha256(text.encode()).hexdigest()


# What `environ_search_command` prints: a process's environment file and one entry of it.
_FOUND = re.compile(r"/proc/(\d+)/environ:([A-Z_]+)=(.*)")


def environ_search_command(*entries: str, pids: str = "[0-9]*") -> str:
    """The shell text that prints each environment entry of every process that is, whole, one of
    `entries` (grep's basic regexes, `NAME=value`), as `/proc/<pid>/environ:<entry>`, one a
    line (what `parse_environ_search` reads). `pids` is the shell text of the processes in
    `/proc/<pids>/environ`: every process by default, or one (`"$pid"`, a number)."""
    patterns = " ".join(f"-e {shlex.quote(entry)}" for entry in entries)
    return f"grep -Hzx {patterns} /proc/{pids}/environ 2>/dev/null | tr '\\0' '\\n'"


def parse_environ_search(found: str, names: Sequence[str], what: str) -> list[tuple[int, str, str]]:
    """The (pid, name, value) of each line of `environ_search_command`'s output `found`, whose
    names must be among `names`; else StateError naming `what` (the search)."""
    entries = []
    for line in found.splitlines():
        if not ((match := _FOUND.fullmatch(line)) and match[2] in names):
            raise StateError(
                f"{what} answered with something else than process environments: "
                f"{found.strip()[:200]!r}"
            )
        entries.append((int(match[1]), match[2], match[3]))
    return entries


def marked_search_command(instance: str) -> str:
    """The shell text that lists the environment marks of every process `up` marked with
    `instance` (what `parse_part_pids` reads)."""
    return environ_search_command(
        f"DEMO_INSTANCE={check_instance(instance)}", "DEMO_PART=[a-z0-9_-]*"
    )


def parse_part_pids(found: str, part: str) -> list[int]:
    """The processes of `part` in the output of `marked_search_command`. The app that
    sima-demo v0.2 started has no DEMO_PART, so for the part `app` a process with the mark and
    no part counts too."""
    if not PART_NAME.fullmatch(part):
        raise ValueError(f"{part!r} is not a part name")
    marked: set[int] = set()
    parts: dict[int, set[str]] = {}
    what = f"the search for the {part} part's processes"
    for pid, name, value in parse_environ_search(found, ("DEMO_INSTANCE", "DEMO_PART"), what):
        if name == "DEMO_INSTANCE":
            marked.add(pid)
        else:
            parts.setdefault(pid, set()).add(value)
    return sorted(
        pid
        for pid in marked
        if part in parts.get(pid, ()) or (part == APP_PART and pid not in parts)
    )


def part_pids(shell: Shell, instance: str, part: str) -> list[int]:
    """The processes of `part` that `up` marked with `instance`: both are in their environment.
    The app that sima-demo v0.2 started has no DEMO_PART, so for the part `app` a process with the
    mark and no part counts too. Raises BoardUnreachable when the board does not answer."""
    if not PART_NAME.fullmatch(part):
        raise ValueError(f"{part!r} is not a part name")
    return parse_part_pids(shell.run(marked_search_command(instance)).stdout, part)


# A process's id and what /proc/<pid>/stat has after its name: state, parent, process group.
_STAT = re.compile(r"(\d+) \S+ \d+ (\d+)(?: .*)?")


def kill_targets(pids: Sequence[int], stats: str) -> list[str]:
    """What `kill` gets for the processes `pids`, from their `stats` (`<pid> <stat after the
    name>` lines): each one's process group (`-<pgid>`), once; the process alone when its group
    is 0 or 1, which `kill` would read as every process. A process without a stat line is gone."""
    groups = {}
    for line in stats.splitlines():
        if (match := _STAT.fullmatch(line)) and int(match[1]) in pids:
            groups[int(match[1])] = int(match[2])
    targets: list[str] = []
    for pid in pids:
        if pid not in groups or pid <= 1:
            continue
        target = f"-{groups[pid]}" if groups[pid] > 1 else str(pid)
        if target not in targets:
            targets.append(target)
    return targets


def _signal(shell: Shell, signal: str, pids: Sequence[int]) -> None:
    """Send `signal` to the process groups of `pids`. `kill -SIG -<pgid>`, not `kill -SIG --
    -<pgid>`: dash's kill (a board's login shell may be dash) refuses `--`."""
    numbers = " ".join(str(pid) for pid in pids)
    stats = shell.run(
        f"for pid in {numbers}; do stat=$(cat /proc/$pid/stat 2>/dev/null) && "
        f'printf \'%s %s\\n\' "$pid" "${{stat##*) }}"; done',
        check=False,
    ).stdout
    if targets := kill_targets(pids, stats):
        shell.run(f"kill -{signal} {' '.join(targets)}", check=False)


def stop_part(
    shell: Shell,
    part: Part,
    instance: str,
    *,
    clock: Callable[[], float],
    sleep: Callable[[float], None],
    escalating: Callable[[str, float], None] | None = None,
) -> list[int]:
    """Stop `part`'s processes: each signal of `part.stop` to their process groups, then up to
    its wait for them to end, then KILL. Returns the processes left (none when it stopped).
    `escalating(signal, waited_s)` is told before each signal after the first, while processes
    are left."""
    return stop_processes(
        part.stop,
        lambda: part_pids(shell, instance, part.name),
        lambda signal, pids: _signal(shell, signal, pids),
        clock=clock,
        sleep=sleep,
        escalating=escalating,
    )


def stop_processes[T](
    stop: Stop,
    left: Callable[[], list[T]],
    send: Callable[[str, list[T]], None],
    *,
    clock: Callable[[], float],
    sleep: Callable[[float], None],
    escalating: Callable[[str, float], None] | None = None,
) -> list[T]:
    """Stop what `left()` finds (it is gone when that is empty): `send(signal, found)` each
    signal of `stop`, then up to its wait for it to end, looking every `POLL_S`, then KILL.
    Returns what is left (empty when it stopped). `escalating(signal, waited_s)` is told before
    each signal after the first, while something is left."""
    found = left()
    waited = 0.0
    for index, (signal, wait) in enumerate([*stop.signals, ("KILL", KILL_WAIT_S)]):
        if not found:
            return []
        if index and escalating is not None:
            escalating(signal, waited)
        waited += wait
        send(signal, found)
        deadline = clock() + wait
        while True:
            sleep(min(POLL_S, max(0.0, deadline - clock())))
            found = left()
            if not found:
                return []
            if clock() >= deadline:
                break
    return found
