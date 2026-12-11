"""The board over ssh: its commands, whether it sees the checkout, and the copy to it.

Everything that runs on the host goes through a `Runner`, the seam tests fake. Board commands are
built from checked parts only: the board's user, host and port as `check_board` accepts them,
quoted paths, and every board path deleted through `safety.board_delete_command`.
"""

from __future__ import annotations

import hashlib
import os
import posixpath
import re
import shlex
import subprocess
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Protocol

from sima_demo.boards import Board, BoardError, check_board
from sima_demo.safety import (
    UnsafeDelete,
    board_delete_command,
    check_delete_root,
    check_home,
)

# ServerAlive*: a board that goes silent mid-command ends the command after about 15 s instead
# of leaving it hanging.
SSH_OPTIONS = (
    "-T",
    "-o",
    "BatchMode=yes",
    "-o",
    "ConnectTimeout=8",
    "-o",
    "ServerAliveInterval=5",
    "-o",
    "ServerAliveCountMax=3",
)
SSH_FAILED = 255  # ssh's exit status when it fails, which a board command can also exit with
# The lines OpenSSH itself prints when it cannot reach the board, log in or keep the connection.
SSH_FAILURE = re.compile(
    r"ssh: |(\S+: )?Permission denied \(|Host key verification failed"
    r"|Connection (timed out|closed|refused|reset)|Connection to \S+ closed"
    r"|(kex|ssh)_exchange_identification: |banner exchange: "
    r"|Timeout, server \S+ not responding|client_loop: |Unable to negotiate with "
)

# What the copy of a demo checkout leaves out: paths inside the checkout, from its top. `.demo`
# is the host's state (lock, up record, logs, tools); the board-side base is placed on its own.
COPY_EXCLUDES = (".git", ".demo", "ui/node_modules", "ui/.angular")

BOARD_FOLDERS = "sima-demo"  # the demos' board folders, in the board user's home
# In a demo's board folder: the copy of the checkout, which every push replaces wholesale, and
# beside it `state`, for what the board writes and keeps (a push never touches it).
BOARD_CHECKOUT = "checkout"
BOARD_STATE = "state"
SDK_RSYNC_MIRROR = "/workspace-rsync"  # the SDK mirrors this with --delete: never a board folder

DEMO_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")

CheckoutMode = Literal["nfs", "copy"]


class BoardUnreachable(Exception):
    """The board does not answer over ssh."""


class CommandFailed(Exception):
    """A command for the board failed; the message says which and ends with its error output."""

    def __init__(self, message: str, returncode: int):
        super().__init__(message)
        self.returncode = returncode


@dataclass(frozen=True)
class Completed:
    returncode: int
    stdout: str
    stderr: str


class Runner(Protocol):
    def __call__(
        self,
        argv: Sequence[str],
        *,
        input: bytes | None = None,
        cwd: Path | None = None,
        env: Mapping[str, str] | None = None,
    ) -> Completed: ...


def _text(output: bytes) -> str:
    return output.decode("utf-8", errors="replace")


def run_process(
    argv: Sequence[str],
    *,
    input: bytes | None = None,
    cwd: Path | None = None,
    env: Mapping[str, str] | None = None,
) -> Completed:
    """The real Runner: `argv` without a shell, stdin from `input` (empty when None), in `cwd`
    with the environment `env` (None: this process's), output captured. A program that is not
    installed exits 127, as in a shell."""
    try:
        done = subprocess.run(
            list(argv),
            input=input or b"",
            capture_output=True,
            check=False,
            cwd=cwd,
            env=None if env is None else dict(env),
        )
    except FileNotFoundError:
        return Completed(127, "", f"{argv[0]}: command not found\n")
    return Completed(done.returncode, _text(done.stdout), _text(done.stderr))


def _tail(stderr: str, lines: int = 3) -> str:
    return "; ".join([line for line in stderr.strip().splitlines() if line.strip()][-lines:])


def _short(command: str, length: int = 60) -> str:
    first = command.strip().splitlines()[0] if command.strip() else ""
    return first if len(first) <= length else first[: length - 3] + "..."


class Remote:
    """Commands on one board over ssh, with today's options."""

    def __init__(self, board: Board, runner: Runner):
        self.board = check_board(board)
        self._runner = runner
        self._home: str | None = None

    @property
    def ssh_command(self) -> list[str]:
        """ssh and its options for this board, without the target (rsync's `-e`)."""
        return ["ssh", *SSH_OPTIONS, "-p", str(self.board.port)]

    @property
    def ssh_argv(self) -> list[str]:
        """ssh up to the target; a command for the board follows as one argument."""
        return [*self.ssh_command, "--", self.board.ssh_target]

    def checked(self, result: Completed, what: str, *, check: bool = True) -> Completed:
        """`result` of a host command that talked to the board: ssh's own failure (exit 255 with
        one of OpenSSH's messages) is an unreachable board, any other failure (when `check`) a
        CommandFailed naming `what`."""
        if result.returncode == SSH_FAILED and any(
            SSH_FAILURE.match(line) for line in result.stderr.splitlines()
        ):
            raise BoardUnreachable(
                f"the board {self.board.ssh_target} does not answer ({_tail(result.stderr)})"
            )
        if check and result.returncode != 0:
            raise CommandFailed(
                f"{what} failed with exit status {result.returncode}: {_tail(result.stderr)}",
                result.returncode,
            )
        return result

    def run(self, cmd: str, *, check: bool = True, input: bytes | None = None) -> Completed:
        """Run `cmd` in the board user's shell; `input` is its stdin (secrets go there)."""
        result = self._runner([*self.ssh_argv, cmd], input=input)
        return self.checked(result, f"`{_short(cmd)}` on {self.board.ssh_target}", check=check)

    def answers(self) -> bool:
        try:
            return self.run("true", check=False).returncode == 0
        except BoardUnreachable:
            return False

    def home(self) -> str:
        """The board user's home folder, read once and checked as the delete checks need it."""
        if self._home is None:
            home = self.run('printf %s "$HOME"').stdout
            try:
                self._home = check_home(home)
            except UnsafeDelete as error:
                raise BoardError(
                    f"the board {self.board.ssh_target} reports a home folder {home!r} that "
                    f"sima-demo cannot use: {error}"
                ) from error
        return self._home


def probe_checkout(remote: Remote, checkout: Path, app: str) -> CheckoutMode:
    """`nfs` when the board sees the checkout's board app at the same path, else `copy`."""
    if not (app.isascii() and app.isidentifier()):
        raise ValueError(f"the app {app!r} is not a Python module name")
    if not checkout.is_absolute():
        raise ValueError(f"the checkout {checkout} is not an absolute path")
    main = shlex.quote(str(checkout / "board" / app / "__main__.py"))
    return "nfs" if remote.run(f"test -f {main}", check=False).returncode == 0 else "copy"


def board_folder(board: Board, demo_name: str, *, home: str) -> str:
    """The demo's folder on the board, the root of every board delete for it.

    The board's `folder` (from the boards file) holds it, else `<home>/sima-demo`, with `home` the
    board user's home as `Remote.home()` reads it. Never under the SDK's rsync mirror.
    """
    if not DEMO_NAME.fullmatch(demo_name):
        raise ValueError(
            f"the demo name {demo_name!r} is not one folder name (letters, digits, '.', '_' "
            "and '-', starting with a letter or digit)"
        )
    try:
        home = check_home(home)
    except UnsafeDelete as error:
        raise BoardError(f"no folder for {demo_name} on {board.ssh_target}: {error}") from error
    holder = board.folder if board.folder is not None else posixpath.join(home, BOARD_FOLDERS)
    return check_board_folder(posixpath.join(holder, demo_name), home=home)


def check_board_folder(folder: str, *, home: str) -> str:
    """`folder` normalised, when it can be a demo's board folder: the board deletes' root."""
    try:
        folder = check_delete_root(folder, homes=[check_home(home)])
    except UnsafeDelete as error:
        raise BoardError(f"{folder!r} cannot be a demo's board folder: {error}") from error
    if folder == SDK_RSYNC_MIRROR or folder.startswith(SDK_RSYNC_MIRROR + "/"):
        raise BoardError(
            f"the board folder {folder} is under {SDK_RSYNC_MIRROR}, which the SDK mirrors with "
            "--delete: choose another folder for this board in the boards file"
        )
    return folder


FINGERPRINT_SKIPS = ("__pycache__",)  # folders Python writes as it runs, wherever they are


def copy_fingerprint(src: Path, excludes: Sequence[str]) -> str:
    """A hash of the files a push of `src` without `excludes` copies: each file's (and symlink's)
    path, type, size and modification time, so it changes when one is added, removed or written.

    Folders' own times are left out, and so are Python's caches (`__pycache__`, `*.pyc`), which
    an app run over NFS writes into the checkout without changing what it is.
    """
    excluded = {_exclude(path) for path in excludes}
    digest = hashlib.sha256()
    for top, folders, files in os.walk(src):
        relative = os.path.relpath(top, src)

        def inside(name: str, relative: str = relative) -> str:
            return name if relative == "." else f"{relative}/{name}"

        folders[:] = sorted(
            name
            for name in folders
            if inside(name) not in excluded and name not in FINGERPRINT_SKIPS
        )
        linked = [name for name in folders if os.path.islink(os.path.join(top, name))]
        kept = [
            name for name in files if inside(name) not in excluded and not name.endswith(".pyc")
        ]
        for name in sorted([*linked, *kept]):
            info = os.lstat(os.path.join(top, name))
            entry = f"{inside(name)}\0{info.st_mode}\0{info.st_size}\0{info.st_mtime_ns}\n"
            digest.update(entry.encode("utf-8", errors="surrogateescape"))
    return digest.hexdigest()


class Transfer(Protocol):
    name: str

    def push(self, src: Path, excludes: Sequence[str], *, board_folder: str) -> None: ...


def _exclude(path: str) -> str:
    parts = path.split("/")
    if not path or path.startswith("/") or {"", ".", ".."} & set(parts):
        raise ValueError(f"the exclude {path!r} is not a path inside the checkout")
    return path


@dataclass(frozen=True)
class _Staging:
    """The board side of a push: `checkout`, its `.partial`, and the commands around the copy."""

    dest: str
    partial: str
    prepare: str
    swap: str


def _staging(board_folder: str, home: str) -> _Staging:
    root = check_board_folder(board_folder, home=home)
    dest = f"{root}/{BOARD_CHECKOUT}"
    partial, old = f"{dest}.partial", f"{dest}.old"
    delete_partial = board_delete_command(partial, root, home=home)
    delete_old = board_delete_command(old, root, home=home)
    q = shlex.quote
    symlinked = q(
        f"sima-demo: the board folder {root} is a symlink or inside one: set its real path as "
        "this board's folder in the boards file"
    )
    prepare = (
        f"mkdir -p -- {q(root)} && "
        f'if [ "$(CDPATH= cd -P {q(root)} 2>/dev/null && pwd -P)" = {q(root)} ]; then true; '
        f"else printf '%s\\n' {symlinked} >&2; false; fi && "
        f"{delete_partial} && mkdir -- {q(partial)}"
    )
    swap = (
        f"{delete_old} && if [ -e {q(dest)} ] || [ -L {q(dest)} ]; then "
        f"mv -- {q(dest)} {q(old)}; fi && mv -- {q(partial)} {q(dest)} && {delete_old}"
    )
    return _Staging(dest=dest, partial=partial, prepare=prepare, swap=swap)


class _StagedTransfer:
    """A copy into `checkout.partial` that replaces `checkout` only once it is complete."""

    name: str

    def __init__(self, remote: Remote, runner: Runner):
        self._remote = remote
        self._runner = runner

    def push(self, src: Path, excludes: Sequence[str], *, board_folder: str) -> None:
        """Copy the host folder `src`, without `excludes`, to `<board_folder>/checkout`.

        `board_folder` is the demo's folder as `board_folder()` returns it. The copy goes into a
        fresh `checkout.partial`; only after it succeeded is the old `checkout` moved aside to
        `checkout.old`, `.partial` moved into its place and `.old` deleted. A failed or
        interrupted copy leaves `checkout` as it was, and the next push starts a new `.partial`.
        Nothing else in `board_folder` is touched.
        """
        if not src.is_absolute():
            raise ValueError(f"the folder to copy, {src}, is not an absolute path")
        excludes = [_exclude(path) for path in excludes]
        staging = _staging(board_folder, self._remote.home())
        self._remote.run(staging.prepare)
        copied = self._runner(self._copy_argv(src, staging, excludes))
        self._remote.checked(copied, f"the copy to {self._remote.board.ssh_target} ({self.name})")
        self._remote.run(staging.swap)

    def _copy_argv(self, src: Path, staging: _Staging, excludes: list[str]) -> list[str]:
        raise NotImplementedError


class RsyncTransfer(_StagedTransfer):
    """rsync into `.partial`, hard-linking files unchanged since the last copy."""

    name = "rsync"

    def _copy_argv(self, src: Path, staging: _Staging, excludes: list[str]) -> list[str]:
        return [
            "rsync",
            "-a",
            "-s",  # paths reach the board as they are, not through its shell
            f"--link-dest={staging.dest}",
            "-e",
            shlex.join(self._remote.ssh_command),
            *[f"--exclude=/{path}" for path in excludes],
            "--",
            f"{src}/",
            f"{self._remote.board.ssh_target}:{staging.partial}/",
        ]


class TarTransfer(_StagedTransfer):
    """A tar stream over ssh into `.partial`, for when one end has no rsync."""

    name = "tar"

    def _copy_argv(self, src: Path, staging: _Staging, excludes: list[str]) -> list[str]:
        create = ["tar", "-c", "-f", "-", "-C", str(src), "--anchored"]
        create += [f"--exclude=./{path}" for path in excludes]
        create += ["--", "."]
        extract = [*self._remote.ssh_argv, f"tar -x -f - -C {shlex.quote(staging.partial)}"]
        return ["bash", "-o", "pipefail", "-c", f"{shlex.join(create)} | {shlex.join(extract)}"]


def choose_transfer(remote: Remote, runner: Runner) -> Transfer:
    """rsync when the host and the board both have it, else tar over ssh."""
    host_has_rsync = runner(["rsync", "--version"]).returncode == 0
    if host_has_rsync and remote.run("command -v rsync", check=False).returncode == 0:
        return RsyncTransfer(remote, runner)
    return TarTransfer(remote, runner)
