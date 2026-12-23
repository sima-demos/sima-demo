"""What a step and a verb work with: the board, where the demo lives on it, the host's tools.

`Host` is what the library takes from the machine it runs on (commands, time, the page's health,
output); tests replace parts of it. `Layout` is where the app runs on the board and where the
board writes, for the checkout's two modes. `Context` puts these together for one role's board,
with the other roles' at hand.
"""

from __future__ import annotations

import importlib.util
import os
import posixpath
import re
import shlex
import shutil
import stat
import sys
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from functools import cached_property, partial
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, BinaryIO, TextIO

from sima_demo.boards import (
    Board,
    BoardError,
    check_address,
    container_host_ip,
    paired_board,
    same_address,
    url_host,
)
from sima_demo.remote import (
    BOARD_BASE,
    BOARD_CHECKOUT,
    BOARD_STATE,
    COPY_EXCLUDES,
    BoardUnreachable,
    CheckoutMode,
    CommandFailed,
    Completed,
    Remote,
    Runner,
    Transfer,
    board_folder,
    check_board_folder,
    check_python,
    choose_transfer,
    probe_checkout,
    run_process,
)
from sima_demo.safety import (
    UnsafeDelete,
    board_delete_command,
    check_delete_path,
    check_delete_root,
    choose_delete_root,
    guarded_delete,
)
from sima_demo.settings import LocalConfig
from sima_demo.state import (
    HOST,
    BoardRecord,
    Failing,
    Fetch,
    Health,
    Starting,
    StateError,
    health,
    http_status,
    open_own,
    stop_by_hand,
    urlopen_fetch,
)
from sima_demo.steps import StepFailed

if TYPE_CHECKING:
    from sima_demo.demo import Demo
    from sima_demo.parts import Shell
    from sima_demo.setups import Setup
    from sima_demo.steps.downloads import Pinned

HOST_STATE = ".demo"  # in the checkout: the lock, the up record, logs, downloads and tools
# In the checkout's .demo: the app's own folder in nfs mode (DEMO_STATE_DIR, with its logs), the
# only one there the board writes to. Run as root, up gives it to the board user; the library
# then makes, writes and deletes nothing in it.
APP_STATE = "app"
# In the checkout's .demo: the board-side base, as the app finds it in nfs mode and as up copies it
# to the board folder's `lib` in copy mode.
NFS_BASE = "board-lib"
# The board-side base as installed with this library; never imported on the host.
BASE_PACKAGE = Path(importlib.util.find_spec("sima_demo_board").submodule_search_locations[0])
# The board user's ids, which a host running as root gives what the board reads and writes.
BOARD_IDS = "id -u && id -g"
NO_ID = 2**32 - 1  # (uid_t)-1, which chown reads as "leave as it is"; ids are below it
ID_DIGITS = len(str(NO_ID))  # an answer longer than this is no id (and not read as a number)


# A DevKit's NVMe drive, when it has one; the board's data (models, voices, venvs) goes there.
NVME = "/media/nvme"
# Whether a filesystem is mounted at NVME on the board (the mount table's second field).
NVME_PROBE = f"grep -qs '^[^ ]* {NVME} ' /proc/self/mounts"

# What every host tool of a fix runs with, so none stops to ask: sima-cli asks whether to update
# when it is outdated.
NO_PROMPTS = {"SIMA_CLI_CHECK_FOR_UPDATE": "0"}


def remove_path(path: str) -> None:
    """The host's remover for `guarded_delete`, which hands it only a checked path that is no
    symlink: a folder with everything in it, or a file."""
    if os.path.isdir(path):
        shutil.rmtree(path)
    else:
        os.unlink(path)


@contextmanager
def demo_code(what: str, passing: tuple[type[Exception], ...] = ()) -> Iterator[None]:
    """Run the demo's own code (its `python` or `env` function) in the block: an exception of
    the library's own passes with its message, any other raises StepFailed naming `what`, so a
    mistake in a demo.py is one line, not a traceback. `passing` names more exceptions that
    pass: for demo code in a step's place (`steps.wrapped`), what a step's check or fix may
    raise."""
    try:
        yield
    except (BoardError, BoardUnreachable, CommandFailed, StepFailed, *passing):
        raise
    except Exception as error:
        raise StepFailed(f"the demo's {what}: {type(error).__name__}: {error}") from error


def change_owner(path: str, uid: int, gid: int) -> None:
    """The host's chown for `give_to_board`, which hands it only a checked path inside the
    checkout: the path itself, never a symlink's target."""
    os.chown(path, uid, gid, follow_symlinks=False)


def _script_folder() -> Path:
    return Path(sys.argv[0]).resolve().parent


@dataclass
class Host:
    """What the library uses of the machine it runs on. The checkout is the folder of the
    running script (`demo.py`) unless given."""

    environ: Mapping[str, str] = field(default_factory=lambda: os.environ)
    runner: Runner = run_process
    fetch: Fetch = urlopen_fetch
    http_status: Callable[[str], int | None] = http_status  # a GET's status, None: no answer
    clock: Callable[[], float] = time.monotonic
    sleep: Callable[[float], None] = time.sleep
    remover: Callable[[str], None] = remove_path
    euid: Callable[[], int] = os.geteuid  # 0 (root) by default in the Neat SDK container
    egid: Callable[[], int] = os.getegid
    chown: Callable[[str, int, int], None] = change_owner
    checkout: Path = field(default_factory=_script_folder)
    stdout: TextIO | None = None  # None: sys.stdout at the time of writing
    stderr: TextIO | None = None

    @property
    def out(self) -> TextIO:
        return self.stdout or sys.stdout

    @property
    def err(self) -> TextIO:
        return self.stderr or sys.stderr

    @property
    def home(self) -> str:
        return self.environ.get("HOME") or str(Path.home())

    @property
    def pairing_file(self) -> Path:
        """The SDK's pairing file: `$DEVKIT_SYNC_RC`, else `~/.devkit-sync.rc`."""
        return Path(self.environ.get("DEVKIT_SYNC_RC") or Path(self.home) / ".devkit-sync.rc")

    def say(self, text: str) -> None:
        print(text, file=self.out, flush=True)

    def warn(self, text: str) -> None:
        print(text, file=self.err, flush=True)


def refuse_a_given_demo_folder(host: Host) -> None:
    """Run as root: fail (StateError) when someone else than root and the checkout's owner owns
    the checkout's `.demo` or `.demo/logs`, as sima-demo v0.2.4 gave them to the board user in
    nfs mode; root's own files belong in a folder of root's. As any other user nothing happens."""
    if host.euid() != 0:
        return
    state = host.checkout / HOST_STATE
    owners = (0, os.stat(host.checkout).st_uid)
    for path in (state, state / "logs"):
        try:
            owner = os.lstat(path).st_uid
        except FileNotFoundError:
            continue
        if owner not in owners:
            raise StateError(
                f"{path} belongs to user {owner}: this .demo was given away by sima-demo v0.2.4: "
                "./demo.py down, then remove .demo"
            )


@dataclass(frozen=True)
class Layout:
    """Where the demo lives on the board.

    nfs: the board sees the checkout at the host's path; the app runs from it and the board writes
    to the checkout's `.demo/app` (an up before v0.2.5 recorded `.demo` itself). copy: the demo's
    board folder holds the copy (`checkout`), what the board writes (`state`) and the board-side
    base (`lib`); it is the root of board deletes. none: the demo's board folder holds `state`
    only, nothing of the checkout and no base: `base_dir` names `lib` there as in copy, but `up`
    never places the base and no part reads it (a demo without its checkout on the board has no
    PythonApp).
    """

    mode: CheckoutMode
    board_dir: str | None  # the checkout as the board sees it (None: none); the app runs from it
    state_dir: str  # where the board writes; the app's log is `<state_dir>/logs/app.log`
    base_dir: str  # the board-side base, on the app's PYTHONPATH
    root: str  # the root of deletes on the board

    @classmethod
    def nfs(cls, checkout: str) -> Layout:
        state = posixpath.join(checkout, HOST_STATE)
        app = posixpath.join(state, APP_STATE)
        return cls("nfs", checkout, app, posixpath.join(state, NFS_BASE), state)

    @classmethod
    def copy(cls, folder: str) -> Layout:
        return cls(
            "copy",
            posixpath.join(folder, BOARD_CHECKOUT),
            posixpath.join(folder, BOARD_STATE),
            posixpath.join(folder, BOARD_BASE),
            folder,
        )

    @classmethod
    def none(cls, folder: str) -> Layout:
        return cls(
            "none",
            None,
            posixpath.join(folder, BOARD_STATE),
            posixpath.join(folder, BOARD_BASE),
            folder,
        )

    @classmethod
    def of_record(cls, record: BoardRecord, *, boards: int) -> Layout:
        """The layout `up` used on a board, as its record of a demo on `boards` boards says; a
        record that fits none of the modes is damaged."""
        if record.mode == "none":
            layout = cls.none(posixpath.dirname(record.state_dir))
        elif record.mode == "nfs":
            layout = cls.nfs(record.board_dir)
            if record.state_dir == layout.root:  # the app's folder of an up before v0.2.5
                layout = replace(layout, state_dir=layout.root)
        else:
            layout = cls.copy(posixpath.dirname(record.board_dir))
        if (layout.board_dir, layout.state_dir) != (record.board_dir, record.state_dir):
            raise StateError(
                f"the up record's folders ({record.board_dir}, {record.state_dir}) do not fit "
                f"its {record.mode} checkout: remove .demo/up.json and {stop_by_hand(boards)}"
            )
        return layout


class Context:
    """One role of one demo (`role`, by default the demo's first) on its board: what steps and
    verbs need. `boards` has every role's board, `for_role` the context of another role (the same
    host, settings and setup), `setup` the setup of the run (None without one).

    Without a layout for its role, the first use of `mode`, `board_dir`, `state_dir` or
    `base_dir` asks the board whether it sees the checkout; `down`, `status` and `logs` pass the
    ones `up` recorded.
    """

    def __init__(
        self,
        demo: Demo,
        host: Host,
        boards: Mapping[str, Board],
        settings: Mapping[str, str],
        *,
        role: str | None = None,
        setup: Setup | None = None,
        layouts: Mapping[str, Layout] | None = None,
        local: LocalConfig | None = None,
        install_key: bool = False,
    ):
        self.demo = demo
        self.host = host
        self.boards = dict(boards)
        self.role = demo.roles[0] if role is None else role
        if self.role not in self.boards:
            raise ValueError(f"no board for the role {self.role} (boards: {', '.join(boards)})")
        self.board = self.boards[self.role]
        self.settings = dict(settings)
        self.setup = setup
        # --install-key-with-default-login: the pairing step may log in once with the factory login
        self.install_key = install_key
        # demo.local.toml, for the demo's own tables (empty where the verb does not read it)
        self.local = local or LocalConfig(None, {}, {})
        self.remote = Remote(self.board, host.runner)
        self._layouts = dict(layouts or {})
        if self.role in self._layouts:
            self.layout = self._layouts[self.role]
        self._roles = {self.role: self}  # every role's context, shared with them
        self._asking_board_folders = False  # the demo's board_folders runs (board_roots)
        # What `evaluated` got from each function of the demo: id -> (the function, its value).
        # The function is kept so that its id names no other while this context lives.
        self._evaluated: dict[int, tuple[object, object]] = {}

    def for_role(self, role: str) -> Context:
        """The context of `role`: the same host, settings, setup and recorded layouts, made on
        first use and the same one after, from any role's context."""
        if role not in self._roles:
            other = Context(
                self.demo,
                self.host,
                self.boards,
                self.settings,
                role=role,
                setup=self.setup,
                layouts=self._layouts,
                local=self.local,
                install_key=self.install_key,
            )
            other._roles = self._roles
            self._roles[role] = other
        return self._roles[role]

    @property
    def checkout(self) -> Path:
        return self.host.checkout

    @cached_property
    def host_shell(self) -> Shell:
        """This host as the `Shell` of a part that runs on it (`HOST`)."""
        from sima_demo.host_parts import HostShell  # host_parts needs parts, which needs this

        return HostShell(self.host)

    def step_stamp(self, name: str) -> str | None:
        """The stamp (a sha256 in hex) that the demo's step `name` last wrote on this role's
        board, None when the board has none. ValueError for a name no step of the demo has."""
        from sima_demo.steps.trees import step_stamp  # trees imports this module

        names = [step.name for step in self.demo.steps]
        if name not in names:
            raise ValueError(f"the demo has no step {name!r} (steps: {', '.join(names)})")
        return step_stamp(self, name).read()

    @cached_property
    def layout(self) -> Layout:
        """The demo's layout on this role's board: without its checkout there (`checkout=False`)
        its board folder alone; else as the probe finds it (nfs) or for a copy."""
        if not self.demo.checkout:
            return Layout.none(self._board_folder)
        apps = self.demo.board_apps
        if probe_checkout(self.remote, self.checkout, apps[0] if apps else None) == "nfs":
            return Layout.nfs(str(self.checkout))
        return Layout.copy(self._board_folder)

    @property
    def _board_folder(self) -> str:
        return board_folder(self.board, self.demo.name, home=self.remote.home())

    @property
    def mode(self) -> CheckoutMode:
        return self.layout.mode

    @property
    def board_dir(self) -> str | None:
        """The checkout as the board sees it; None when it is not on the board."""
        return self.layout.board_dir

    @property
    def state_dir(self) -> str:
        return self.layout.state_dir

    @property
    def base_dir(self) -> str:
        return self.layout.base_dir

    @cached_property
    def python(self) -> str:
        """The board's Python the app runs with: the demo's `python`, called with this context
        when it is a function (evaluated once per context); a result that is no path on the
        board raises StepFailed."""
        python = self.demo.python
        if callable(python):
            with demo_code("python"):
                python = python(self)
        try:
            return check_python(python)
        except ValueError as error:
            raise StepFailed(f"the demo's python: {error}") from error

    def evaluated[T](self, value: T | Callable[[Context], T], what: str) -> T:
        """`value`, or, when it is a function of the context, what it gives for this context:
        called once per context (a later call gives the same), under `demo_code(what)`, so a
        mistake in it is one line naming `what` ("part web's Http port")."""
        if not callable(value):
            return value
        key = id(value)
        if key not in self._evaluated:
            with demo_code(what):
                self._evaluated[key] = (value, value(self))
        return self._evaluated[key][1]

    @property
    def host_state(self) -> Path:
        """The checkout's `.demo` on the host."""
        return self.checkout / HOST_STATE

    @property
    def _page_origin(self) -> str:
        """The page's scheme, host and port (`parts.page_port`): on the board of its part's role,
        or on this host (`localhost`) for a host part; `https://` when the demo has a
        certificate of its own."""
        from sima_demo.parts import page_port  # parts needs this module

        return self._origin(self._part_machine(), page_port(self))

    def _part_machine(self) -> str:
        """Where the page's part runs: `localhost` for a host part, else its board's address."""
        page = self.demo.page
        part = next(part for part in self.demo.parts if part.name == page.part)
        return "localhost" if part.where == HOST else self.for_role(part.where).board.address

    def _origin(self, where: str, port: int) -> str:
        scheme = "https" if self.demo.page.cert is not None else "http"
        return f"{scheme}://{url_host(where)}:{port}"

    @property
    def page_url(self) -> str | None:
        """The demo's page as a person reaches it (its path when that is not `/`; the page's
        `host` when it names one); None for a demo without one. The checks of `up` and `status`
        use `_page_origin`, the part's own machine."""
        from sima_demo.parts import page_host, page_port  # parts needs this module

        if self.demo.page is None:
            return None
        path = self.demo.page.path
        host = page_host(self)
        origin = self._page_origin if host is None else self._origin(host, page_port(self))
        return origin + ("" if path == "/" else path)

    @property
    def _page_fetch(self) -> Fetch:
        """The host's fetch for the page: against exactly the page's certificate (as `cafile`)
        when it has one of its own."""
        if self.demo.page.cert is None:
            return self.host.fetch
        return partial(self.host.fetch, cafile=str(self.checkout / self.demo.page.cert))

    def page_health(self, instance: str) -> Health | Failing | Starting:
        """What the page's health (`<origin>/api/health`, `state.health`) says to the part
        `instance` started; a page with a certificate of its own is checked against exactly that
        certificate (the host's fetch gets it as `cafile`), and one that does not show it raises
        PageCertificateError."""
        return health(self._page_origin, instance, self._page_fetch)

    def fetch_page(self, path: str) -> str:
        """The body of the page's `path` (`/api/health`) whatever its status, for a demo with a
        page, asked as `up` and `status` ask the page's health: at its part's own machine, and
        against exactly its certificate when it has one of its own (a page that does not show it
        raises PageCertificateError). OSError or http.client.HTTPException when it does not
        answer."""
        return self._page_fetch(self._page_origin + path)

    @cached_property
    def host_address(self) -> str:
        """This host's address as the board reaches it, for what the app on the board asks the
        host for (Insight's offer URL `https://<url_host(host_address)>:9900/...`, an RTSP
        source `rtsp://<url_host(host_address)>:8554/src<n>`). An IPv6 address comes without
        brackets: `url_host` puts it in a URL.

        The setup's `host_address` when it sets one; else, on the board the SDK is paired with,
        the pairing's CONTAINER_HOST_IP; on any other, or without it, the address the board sees
        this host's ssh connection come from (the first field of its `$SSH_CLIENT`). Asked once
        per context; a value that is no host name, IPv4 or IPv6 address (`check_address`)
        raises BoardError.
        """
        if self.setup is not None and self.setup.host_address is not None:
            return self.setup.host_address
        paired = paired_board(self.host.pairing_file, self.host.environ)
        board = self.board
        if paired is not None and (
            any(same_address(paired.host, host) for host in (board.host, board.address))
            and (paired.user, paired.port) == (board.user, board.port)
        ):
            address = container_host_ip(self.host.pairing_file, self.host.environ)
            if address is not None:
                return address
        seen = self.remote.run('printf %s "${SSH_CLIENT%% *}"').stdout.strip()
        where = f"the board {board.ssh_target}'s $SSH_CLIENT (where this host's ssh comes from)"
        if not seen:
            raise BoardError(f"{where} is empty: pass the host's address to the app yourself")
        return check_address(seen, where)

    @cached_property
    def board_data_dir(self) -> str:
        """Where the demo keeps big data on the board (models, voices, a venv): the NVMe drive
        (`/media/nvme`) when a filesystem is mounted there, else the board user's home (a DevKit
        with its eMMC only). Asked once per context; a home folder that is `/` or that the
        library cannot use raises BoardError."""
        if self.remote.run(NVME_PROBE, check=False).returncode == 0:
            return NVME
        home = self.remote.home()  # absolute and normalised
        if home == "/":
            raise BoardError(
                f"the board {self.board.ssh_target} reports the home folder /, which is no place "
                "for the demo's data"
            )
        return home

    def say(self, text: str) -> None:
        self.host.say(text)

    def log_path(self, part: str) -> Path:
        """The host's log of `part` (e.g. setup), which `./demo.py logs <part>` shows."""
        return self.host_state / "logs" / f"{part}.log"

    def log_setup(self, text: str) -> None:
        """Append `text` as a line to setup.log."""
        log = self.log_path("setup")
        log.parent.mkdir(parents=True, exist_ok=True)
        with open_own(log, os.O_APPEND) as file:
            file.write(text.rstrip("\n") + "\n")

    def run_logged(
        self,
        argv: Sequence[str],
        *,
        cwd: Path | None = None,
        env: Mapping[str, str] | None = None,
        input: bytes | None = None,
        check: bool = True,
        log_stdout: bool = True,
        progress: str | None = None,
        stdout: BinaryIO | None = None,
    ) -> Completed:
        """Run a host tool for a fix, its command line and output appended to setup.log.

        `env` adds to the host's environment; `input` (where a secret goes) is never logged, nor
        is the standard output with `log_stdout` False. No tool waits for a prompt: its standard
        input is /dev/null unless `input` is given, and sima-cli is told not to check for updates
        (`NO_PROMPTS`; `env` can override it). A failure raises StepFailed naming the
        tool, unless `check` is False.

        `progress` (a regex) shows a long tool's progress: each output line (of either stream)
        it matches (`re.search`) is also said, indented, as it comes. A `progress` that is not a
        regex is a ValueError, before the tool runs. setup.log still gets the output once the
        tool has ended.

        `stdout` (a binary file) gets the tool's standard output as it comes, instead of the
        returned result and setup.log: for output too big to hold (a `docker save`).
        """
        try:
            pattern = None if progress is None else re.compile(progress)
        except (re.error, TypeError) as error:
            raise ValueError(f"run_logged's progress {progress!r} is not a regex") from error
        environment = {**self.host.environ, **NO_PROMPTS, **(env or {})}
        streaming: dict[str, object] = {} if stdout is None else {"stdout": stdout}
        if pattern is not None:

            def said(line: str) -> None:
                if pattern.search(line):
                    self.say(f"    {line.rstrip()}")

            streaming["on_line"] = said
        result = self.host.runner(list(argv), input=input, cwd=cwd, env=environment, **streaming)
        where = f" (in {cwd})" if cwd is not None else ""
        status = f"exit status {result.returncode}"
        stdout = result.stdout if log_stdout else ""
        self.log_setup(f"$ {shlex.join(argv)}{where}\n{stdout}{result.stderr}[{status}]")
        if check and result.returncode != 0:
            lines = [line for line in result.stderr.splitlines() if line.strip()]
            why = f": {lines[-1].strip()}" if lines else ""
            raise StepFailed(f"{argv[0]} failed with {status}{why}")
        return result

    @cached_property
    def _board_ids(self) -> tuple[int, int]:
        """The board user's user and group id, asked once per context; an answer that is not
        two ids (numbers below `NO_ID`) raises BoardError."""
        answer = self.remote.run(BOARD_IDS).stdout.split()
        if len(answer) != 2 or not all(
            word.isascii() and word.isdigit() and len(word) <= ID_DIGITS and int(word) < NO_ID
            for word in answer
        ):
            raise BoardError(
                f"the board {self.board.ssh_target} answered {BOARD_IDS!r} with "
                f"{' '.join(answer)[:100]!r}, not its user's and group's ids"
            )
        return int(answer[0]), int(answer[1])

    def give_to_board(self, *paths: Path | str) -> None:
        """Give files in the checkout (absolute, or relative to it) to the board user, when this
        host runs as root and the board sees the checkout (nfs).

        The Neat SDK container runs ./demo.py as root, and the host exports the checkout to the
        board without squashing root, so what root makes there is root's on the board too: the
        board user's app cannot read a file only its owner may read (a key, 0600). A demo's own
        step calls this for such files it makes (a key and certificate for its page). As any
        other user, or in copy mode, nothing changes and the board is not asked.

        Each path must exist, be a file and lie strictly inside the checkout once resolved, and
        outside its `.demo`, which stays root's (up gives the app's folder there itself); else
        StepFailed, whoever runs this. Never a folder: in one the board user owns, it could swap
        what root writes there later. A symlink inside the checkout gives its target. Every
        path is checked before any changes owner.
        """
        root = Path(os.path.realpath(self.checkout))
        checked = []
        for path in paths:
            resolved = Path(os.path.realpath(self.checkout / path, strict=True))
            if resolved == root or not resolved.is_relative_to(root):
                raise StepFailed(
                    f"give_to_board gives only what lies inside the checkout ({root}), not "
                    f"{path} ({resolved})"
                )
            if resolved.is_relative_to(root / HOST_STATE) or not resolved.is_file():
                raise StepFailed(
                    f"give_to_board gives only files outside the checkout's {HOST_STATE}, not "
                    f"{path} ({resolved})"
                )
            checked.append(resolved)
        if self.host.euid() != 0 or self.mode != "nfs":
            return
        uid, gid = self._board_ids
        for path in checked:
            self.host.chown(str(path), uid, gid)

    @property
    def app_folder(self) -> Path:
        """The app's own folder in the checkout's `.demo` (its `state_dir` in nfs mode)."""
        return self.host_state / APP_STATE

    def give_app_folder_to_board(self) -> None:
        """In nfs mode, run as root: give the app's folder and its `logs` to the board user, so
        the app can write its log and state there (up calls it before every start).

        Only while the folder is root's: root makes it inside its own `.demo` when it is not
        there, adds `logs` and gives `logs` first, the folder last, never following a symlink. A
        folder the board user owns already is left alone (the board's start makes `logs` in it);
        one another user owns (another board's) is refused, since root changes no owner in
        someone else's folder. Each must be a folder exactly where it should be (no symlink,
        resolved). As any other user, or in copy mode, nothing happens and nothing is checked:
        the board's start makes them.
        """
        if self.host.euid() != 0 or self.mode != "nfs":
            return
        root = Path(os.path.realpath(self.checkout))

        def in_place(path: Path) -> Path:
            expected = root / path.relative_to(self.checkout)
            if not stat.S_ISDIR(os.lstat(path).st_mode) or Path(os.path.realpath(path)) != expected:
                raise StepFailed(f"{path} is not a folder of its own (a symlink, or no folder)")
            return path

        folder, logs = self.app_folder, self.app_folder / "logs"
        uid, gid = self._board_ids
        in_place(self.host_state)
        if not os.path.lexists(folder):
            folder.mkdir(mode=0o755)
        owner = os.lstat(in_place(folder)).st_uid
        if owner == uid:
            return  # given by an earlier up
        if owner != 0:
            raise StepFailed(
                f"the app's folder {folder} belongs to user {owner}, not to the board's user "
                f"{uid}: ./demo.py down, then remove {folder}"
            )
        logs.mkdir(mode=0o755, exist_ok=True)
        for path in (logs, folder):  # the folder last, while it is still root's
            self.host.chown(str(in_place(path)), uid, gid)

    @property
    def host_roots(self) -> tuple[Path, ...]:
        """Where the host may delete: the checkout's `.demo` and each of the demo's
        `host_folders` in the checkout. A declared folder must resolve to exactly itself inside
        the checkout: one that a symlink leads elsewhere (out of the checkout, to the checkout
        itself, into the app's folder) raises UnsafeDelete."""
        checkout = Path(os.path.realpath(self.checkout))
        roots = [self.host_state]
        for folder in self.demo.host_folders:
            root = self.checkout / folder
            resolved = Path(os.path.realpath(root))
            if resolved != checkout / folder:  # `folder` is relative, without `..`, never empty
                raise UnsafeDelete(
                    f"refusing to delete under the demo's host folder {folder!r}: it resolves to "
                    f"{resolved}, not to the folder {checkout / folder} inside the checkout"
                )
            roots.append(root)
        return tuple(roots)

    def _host_delete_path(self, path: Path | str) -> tuple[str, str]:
        """`path` normalised and the root it lies in, when the host may delete it: strictly
        inside one of `host_roots` and outside the app's folder, which may belong to the board
        user."""
        home = self.host.home
        roots = [str(root) for root in self.host_roots]
        root = choose_delete_root(str(path), roots, home=home)
        checked = check_delete_path(str(path), root, home=home)
        app = str(self.app_folder)
        if checked == app or checked.startswith(app + "/"):
            raise UnsafeDelete(
                f"refusing to delete {checked!r}: it is in the app's folder, which the library "
                "leaves to the app"
            )
        return checked, root

    def delete_host(self, path: Path | str) -> None:
        """Delete `path` on the host, only strictly inside one of `host_roots` and outside the
        app's folder."""
        checked, root = self._host_delete_path(path)
        guarded_delete(checked, root, self.host.remover, home=self.host.home)

    def delete_host_if_present(self, path: Path | str) -> None:
        """`delete_host(path)` when something is there; a path `delete_host` refuses is refused
        even when nothing is."""
        checked, _ = self._host_delete_path(path)
        if os.path.lexists(checked):
            self.delete_host(checked)

    @cached_property
    def board_roots(self) -> tuple[str, ...]:
        """Where this role's board may delete: the layout's root and each folder the demo's
        `board_folders` gives for this context (asked once per context).

        Each declared folder gets the checks of the demo's own board folder (`check_board_folder`
        with the board user's home: deep enough, neither the home nor above it, not under the
        SDK's mirror) and must neither be nor contain the layout's root, nor (nfs) be, contain
        or lie inside the checkout, which is the host's; else UnsafeDelete. A function that
        gives anything but a list of folders, or that asks for the roots itself (a delete on
        the board), raises StepFailed."""
        home = self.remote.home()
        try:
            root = check_delete_root(self.layout.root, homes=(home,))
        except UnsafeDelete as error:
            raise UnsafeDelete(f"the demo's board folder {self.layout.root!r}: {error}") from error
        checkout = PurePosixPath(posixpath.normpath(self.board_dir)) if self.mode == "nfs" else None
        roots = [root]
        for folder in self._declared_board_folders():
            try:
                checked = check_board_folder(
                    folder, home=home, instead="give the demo's board_folders another folder"
                )
            except BoardError as error:
                raise UnsafeDelete(f"the demo's board_folders: {error}") from error
            declared = PurePosixPath(checked)
            if PurePosixPath(root).is_relative_to(declared):
                why = f"it is or contains {root}, the demo's own folder"
            elif checkout is not None and (
                checkout.is_relative_to(declared) or declared.is_relative_to(checkout)
            ):
                why = f"it is, contains or lies in the checkout {checkout}, which the board sees"
            else:
                roots.append(checked)
                continue
            raise UnsafeDelete(
                f"the demo's board_folders: refusing to delete under {checked!r}: {why}"
            )
        return tuple(dict.fromkeys(roots))

    def _declared_board_folders(self) -> Sequence[str]:
        """What the demo's `board_folders` gives for this context: a list of folders."""
        if self.demo.board_folders is None:
            return ()
        if self._asking_board_folders:
            raise StepFailed(
                "the demo's board_folders cannot delete on the board or ask for ctx.board_roots: "
                "it gives them"
            )
        self._asking_board_folders = True
        try:
            with demo_code("board_folders"):
                given = self.demo.board_folders(self)
        finally:
            self._asking_board_folders = False
        if isinstance(given, str) or not (
            isinstance(given, Sequence) and all(isinstance(folder, str) for folder in given)
        ):
            raise StepFailed(
                f"the demo's board_folders gave {given!r}, not a list of board folders"
            )
        return given

    def delete_board(self, path: str) -> None:
        """Delete `path` on the board, only strictly inside one of `board_roots`."""
        home = self.remote.home()
        root = choose_delete_root(path, self.board_roots, home=home)
        self.remote.run(board_delete_command(path, root, home=home))

    def fetch_to_board(self, files: Sequence[Pinned], folder: str = "downloads") -> dict[str, str]:
        """Have the pinned `files` (`sima_demo.steps.downloads.Pinned`) in `folder` on this
        role's board, each verified; returns each file's name with its path on the board.

        `folder` is relative to the demo's board folder (not one of its own folders, and not
        with a checkout the board sees over nfs), or absolute, strictly inside one of
        `board_roots`; it is made below its root, which must exist. Each file lies in a folder
        of its own sha256, at `<folder>/<sha256>/<name>` (the returned path), so pins of one
        name with different sums never replace each other. A file counts as there when it has
        a sidecar `<name>.sha256` beside it holding its pinned sum and its size; any other is
        replaced: a board with internet downloads it, for an offline board the host downloads
        it into `.demo/board-downloads/<sha256>/<name>` (kept for the next board) and sends it.
        A file with another sum or size, or a download or copy that broke off, fails the fetch with
        StepFailed in one line that names it and says what to do."""
        from sima_demo.steps.downloads import fetch_to_board  # downloads needs this module

        return fetch_to_board(self, files, folder)

    def run_long(
        self,
        name: str,
        script: str,
        *,
        progress: str | None = None,
        poll_s: float = 10,
        unreachable_s: float = 600,
    ) -> None:
        """Run the bash text `script` on this role's board for as long as it takes (a build of
        hours), so that it survives a dropped ssh connection and a Ctrl-C, and wait until a run
        of this script text ended.

        The script text identifies the run: a run of the same text counts as this one, so a
        caller whose inputs can change without the text changing must put a stamp of its inputs
        into the text (a comment will do), or it gets the result of a run of the old inputs.
        Depending on what it finds on the board, it:

        - collects the result of a run of this text that ended while no setup followed it (the
          ssh connection dropped): the end of its log goes to setup.log, its last line matching
          `progress` is printed; it does not run it again;
        - follows a run of this text that still runs (setup run again, or another setup at the
          same time), from the log's end;
        - follows a run of another text that still runs to its end, whatever its status, and
          then starts this one;
        - else starts it: detached (`setsid nohup bash -c`), in the state folder, under a
          wrapper with `DEMO_LONG=<demo>:<name>:<hash of the state folder>` in its environment.
          The check whether a run runs and the start happen together under a lock on the board
          (`<state_dir>/logs/<name>.lock`, held only for that moment), so two setups at once
          start it once. A run runs while its wrapper does; processes it left behind do not
          count.

        Its output goes to `<state_dir>/logs/<name>.log`; beside it are its script text's hash,
        its wrapper's pid and, once it ended, its exit status. Every `poll_s` seconds one ssh
        call looks at it: the log's new lines go to setup.log, and those matching `progress` (a
        regex) are printed. A status other than 0 raises StepFailed with the log's last line,
        as do a run gone without a status and a start that failed. A result is taken once: the
        next call starts the script again. A board that does not answer for longer than
        `unreachable_s` raises StepFailed saying that the command still runs there and that
        `./demo.py setup` follows it again; Ctrl-C says so too and raises KeyboardInterrupt.
        `name` is a-z, 0-9, `_` and `-`, and not one of the demo's parts (whose logs are
        there too). The board needs `flock`."""
        from sima_demo.long_commands import run_long  # it needs parts, which needs this module

        run_long(self, name, script, progress=progress, poll_s=poll_s, unreachable_s=unreachable_s)

    @cached_property
    def _transfer(self) -> Transfer:
        return choose_transfer(self.remote, self.host.runner, self.log_setup)

    def push(self) -> str:
        """Copy the checkout to the board (copy mode); returns the transfer's name."""
        if self.mode != "copy":
            raise ValueError("the checkout is copied only in copy mode")
        self._transfer.push(self.checkout, COPY_EXCLUDES, board_folder=self.layout.root)
        return self._transfer.name

    def place_base(self) -> None:
        """Put the board-side base (`sima_demo_board`, as installed with this library) into
        `base_dir`, replacing what an earlier up put there; up calls it before every start.

        The base is staged in the checkout's `.demo/board-lib`, which is `base_dir` in nfs mode:
        copied into a fresh `board-lib.partial`, which replaces `board-lib` only once it is
        complete. In copy mode up then copies it to the board folder's `lib` the way it copies
        the checkout. The board only reads it: it is not given to the board user. Without the
        checkout on the board (none) no part reads it, and up does not place it.
        A swap stopped part-way leaves `board-lib` or `board-lib.old` whole (see `swap_in`).
        """
        from sima_demo.steps.stamp import swap_in  # stamp needs this module

        staged = self.host_state / NFS_BASE
        partial = staged.with_name(f"{NFS_BASE}.partial")
        self.delete_host_if_present(partial)
        shutil.copytree(
            BASE_PACKAGE,
            partial / BASE_PACKAGE.name,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
        )
        swap_in(self, partial, staged)
        if self.mode == "copy":
            self._transfer.push(staged, (), board_folder=self.layout.root, into=BOARD_BASE)
