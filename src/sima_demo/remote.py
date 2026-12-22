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
import selectors
import shlex
import subprocess
import threading
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import IO, BinaryIO, Literal, Protocol

from sima_demo.boards import Board, BoardError, check_board
from sima_demo.safety import (
    Place,
    UnsafeDelete,
    board_delete_command,
    check_delete_root,
    check_home,
    folder_made,
    real_folder_test,
    refusal,
    swap_command,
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
INSTALL_KEY_FLAG = "--install-key-with-default-login"
# ssh's refusal when the board takes none of this machine's keys: the hint names the flag.
KEY_REFUSED = re.compile(r"Permission denied \([^)]*publickey")
KEY_HINT = (
    f"; this machine's ssh key is not on the board: ./demo.py setup {INSTALL_KEY_FLAG} "
    "installs it with the board's factory login"
)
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

NOT_CHECKED = "not checked: the board does not answer"  # what a Remote that gave up raises

# `Remote.run_script`: the board command that reads the script from ssh's stdin, and the lines
# around the script there. bash parses the brace group whole before it runs any of it, so a
# script cut short on its way runs nothing, and the script's commands get /dev/null as stdin,
# as `Remote.run`'s do, instead of the rest of the script.
SCRIPT_COMMAND = "bash -s"
SCRIPT_START = "{\n"
SCRIPT_END = "\n} < /dev/null\n"

BOARD_FOLDERS = "sima-demo"  # the demos' board folders, in the board user's home
# In a demo's board folder: the copy of the checkout and the board-side base (`lib`), each of
# which a push replaces wholesale, and beside them `state`, for what the board writes and keeps (a
# push never touches it).
BOARD_CHECKOUT = "checkout"
BOARD_BASE = "lib"
BOARD_STATE = "state"
PUSHED_FOLDERS = (BOARD_CHECKOUT, BOARD_BASE)
SDK_RSYNC_MIRROR = "/workspace-rsync"  # the SDK mirrors this with --delete: never a board folder

DEMO_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
PYTHON_PATH = re.compile(r"(~/|/)[A-Za-z0-9._/+-]+")

# How the board has the checkout: it sees it (nfs), up copies it (copy), or not at all (none).
CheckoutMode = Literal["nfs", "copy", "none"]
FolderState = Literal["ready", "missing", "unusable"]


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
    """Runs a host command. Two keywords are passed only by a caller that uses them
    (`Context.run_logged`): `on_line`, for the output's lines as they come (with `progress`): a
    runner that takes it calls it with each line, without its line end, as well as returning the
    output whole; and `stdout`, a binary file the command's standard output is written to as it
    comes (a `docker save`), instead of returning it (its `Completed.stdout` is then "")."""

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
    on_line: Callable[[str], None] | None = None,
    stdout: BinaryIO | None = None,
) -> Completed:
    """The real Runner: `argv` without a shell, stdin from `input` (/dev/null when None, so no
    tool can wait for an answer), in `cwd` with the environment `env` (None: this process's),
    output captured; with `on_line`, each line of either stream (of standard error only, with
    `stdout`) is also passed to it as it comes; with `stdout`, the standard output is written to
    it as it comes, not captured. A program that is not installed exits 127, as in a shell."""
    try:
        if on_line is not None or stdout is not None:
            return _run_streamed(argv, input, cwd, env, on_line, stdout)
        done = subprocess.run(
            list(argv),
            input=input,
            stdin=subprocess.DEVNULL if input is None else None,
            capture_output=True,
            check=False,
            cwd=cwd,
            env=None if env is None else dict(env),
        )
    except FileNotFoundError:
        return Completed(127, "", f"{argv[0]}: command not found\n")
    return Completed(done.returncode, _text(done.stdout), _text(done.stderr))


def _feed(stdin: IO[bytes], data: bytes) -> None:
    """Write `data` to a process's stdin and close it; a process that stopped reading is fine."""
    try:
        stdin.write(data)
    except BrokenPipeError:
        pass
    finally:
        try:
            stdin.close()
        except BrokenPipeError:
            pass


def _run_streamed(
    argv: Sequence[str],
    input: bytes | None,
    cwd: Path | None,
    env: Mapping[str, str] | None,
    on_line: Callable[[str], None] | None,
    sink: BinaryIO | None,
) -> Completed:
    """`run_process` with `on_line` or `stdout` (`sink`): both streams read as they come; the
    standard output written to `sink` when given, else kept; each whole line of what is kept
    passed to `on_line` (a line ends at `\n`; a `\r` before it is dropped), the last one also
    without its line end. An exception from `on_line` or `sink` (Ctrl-C too) kills the
    process."""
    with subprocess.Popen(
        list(argv),
        stdin=subprocess.DEVNULL if input is None else subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        cwd=cwd,
        env=None if env is None else dict(env),
    ) as process:
        try:
            feeder = None
            if input is not None:
                feeder = threading.Thread(target=_feed, args=(process.stdin, input), daemon=True)
                feeder.start()
            output = {process.stdout: bytearray(), process.stderr: bytearray()}
            unended = {process.stdout: b"", process.stderr: b""}
            with selectors.DefaultSelector() as selector:
                for stream in output:
                    selector.register(stream, selectors.EVENT_READ)
                while selector.get_map():
                    for key, _ in selector.select():
                        stream = key.fileobj
                        chunk = os.read(key.fd, 65536)
                        if sink is not None and stream is process.stdout:
                            if chunk:
                                sink.write(chunk)
                            else:
                                selector.unregister(stream)
                            continue
                        if not chunk:
                            selector.unregister(stream)
                            lines = [unended[stream]] if unended[stream] else []
                        else:
                            output[stream] += chunk
                            *lines, unended[stream] = (unended[stream] + chunk).split(b"\n")
                        for line in lines if on_line is not None else ():
                            on_line(_text(line.removesuffix(b"\r")))
            returncode = process.wait()
            if feeder is not None:
                feeder.join()
        except BaseException:
            process.kill()
            raise
    return Completed(returncode, _text(output[process.stdout]), _text(output[process.stderr]))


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
        self._gave_up = False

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
            hint = KEY_HINT if KEY_REFUSED.search(result.stderr) else ""
            raise BoardUnreachable(
                f"the board {self.board.ssh_target} does not answer ({_tail(result.stderr)}){hint}"
            )
        if check and result.returncode != 0:
            raise CommandFailed(
                f"{what} failed with exit status {result.returncode}: {_tail(result.stderr)}",
                result.returncode,
            )
        return result

    def run(self, cmd: str, *, check: bool = True, input: bytes | None = None) -> Completed:
        """Run `cmd` in the board user's shell; `input` is its stdin (secrets go there). `cmd`
        is one argument of the board's shell, which Linux limits to 128 KiB: a text that grows
        with its input goes to `run_script`."""
        return self._ssh(cmd, cmd, input, check)

    def run_script(self, script: str, *, check: bool = True) -> Completed:
        """Run the bash text `script` on the board, far past `run`'s 128 KiB: it travels on ssh's
        stdin to `bash -s`, which parses it whole before it runs any of it (a script cut short on
        its way runs nothing). Its commands get /dev/null as stdin, as `run`'s do. Errors as
        `run`'s. What does bound it is bash's parser, which recurses once per command of a list:
        some 25,000 commands in one (lines or `&&`) exhaust an 8 MB stack."""
        stdin = f"{SCRIPT_START}{script}{SCRIPT_END}".encode()
        return self._ssh(SCRIPT_COMMAND, script, stdin, check)

    def _ssh(self, command: str, what: str, stdin: bytes | None, check: bool) -> Completed:
        """`command` on the board through ssh, with `stdin`; `what` names it in an error."""
        if self._gave_up:
            raise BoardUnreachable(NOT_CHECKED)
        result = self._runner([*self.ssh_argv, command], input=stdin)
        return self.checked(result, f"`{_short(what)}` on {self.board.ssh_target}", check=check)

    def ask_again(self) -> None:
        """Ask the board again after `answers` gave up on it: something was done that lets it
        answer now (`--install-key-with-default-login` installed this machine's key)."""
        self._gave_up = False

    @property
    def gave_up(self) -> bool:
        """Whether `answers` found the board not answering, so this Remote asks it no more."""
        return self._gave_up

    def answers(self) -> bool:
        """Whether the board runs a command. A board that does not answer at all is not asked
        again by this Remote: every later `run` raises BoardUnreachable at once, instead of each
        waiting for ssh's timeout."""
        try:
            return self.run("true", check=False).returncode == 0
        except BoardUnreachable:
            self._gave_up = True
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


def probe_checkout(remote: Remote, checkout: Path, app: str | None) -> Literal["nfs", "copy"]:
    """`nfs` when the board sees the checkout at the same path, else `copy`: its board app
    `app`, or the demo's `demo.py` for a demo without one."""
    if app is not None and not (isinstance(app, str) and app.isascii() and app.isidentifier()):
        raise ValueError(f"the app {app!r} is not a Python module name")
    if not checkout.is_absolute():
        raise ValueError(f"the checkout {checkout} is not an absolute path")
    marker = checkout / "demo.py" if app is None else checkout / "board" / app / "__main__.py"
    main = shlex.quote(str(marker))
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


def check_board_folder(
    folder: str,
    *,
    home: str,
    instead: str = "choose another folder for this board in the boards file",
) -> str:
    """`folder` normalised, when it can be a demo's board folder: a root of board deletes.
    `instead` says what to do about one under the SDK's mirror."""
    try:
        folder = check_delete_root(folder, homes=[check_home(home)])
    except UnsafeDelete as error:
        raise BoardError(f"{folder!r} cannot be a demo's board folder: {error}") from error
    if folder == SDK_RSYNC_MIRROR or folder.startswith(SDK_RSYNC_MIRROR + "/"):
        raise BoardError(
            f"the board folder {folder} is under {SDK_RSYNC_MIRROR}, which the SDK mirrors with "
            f"--delete: {instead}"
        )
    return folder


def check_python(python: str) -> str:
    """`python`, when it is a path to a Python on the board: absolute or `~/`, without `..`."""
    if (
        not isinstance(python, str)
        or not PYTHON_PATH.fullmatch(python)
        or ".." in python.split("/")
    ):
        raise ValueError(f"python {python!r} is not an absolute or ~/ path on the board")
    return python


def shell_python(python: str) -> str:
    """`python` for the board's shell: quoted, with a leading `~/` left for the shell."""
    python = check_python(python)
    if python.startswith("~/"):
        return "~/" + shlex.quote(python[2:])
    return shlex.quote(python)


# What a file in the way of the demo's board folder (or a folder above it) asks.
_BOARD_FOLDER_PLACE = Place(
    "on the board", "remove it, or choose another folder for this board in the boards file"
)


def _make_folder(root: str) -> str:
    """A board command that makes the board folder `root` (an absolute path) and the folders
    above it that are missing, and fails when it is not a real folder (a symlink, or inside
    one). Each missing folder is made only in a parent that resolves to exactly itself, so
    nothing is made through a symlink; a file in the way is refused, saying so. A parent the
    board user cannot search is left to `mkdir`, which says so (and makes nothing in it). The
    folders that are there are checked at once, by the last test of `root` itself. The command
    starts with a no-op naming `root`, so the start of it that an error quotes names the
    folder."""
    symlinked = refusal(
        f"sima-demo: the board folder {root} is a symlink or inside one: set its real path as "
        "this board's folder in the boards file"
    )
    made, parent = [f": make {shlex.quote(root)}"], "/"
    for part in PurePosixPath(root).parts[1:]:
        path = posixpath.join(parent, part)
        q = shlex.quote(path)
        in_real_parent = (
            f"[ -e {q} ] || [ -L {q} ] || {real_folder_test(parent)} || "
            f"[ ! -x {shlex.quote(parent)} ]"
        )
        made += [
            f"{{ {in_real_parent} || {{ {symlinked}; }}; }}",
            folder_made(path, _BOARD_FOLDER_PLACE),
        ]
        parent = path
    return f"{' && '.join(made)} && if {real_folder_test(root)}; then true; else {symlinked}; fi"


def board_folder_state(remote: Remote, folder: str) -> FolderState:
    """Whether the demo's board folder is `ready` (a real folder the board user can write to),
    `missing`, or `unusable` (anything else: a file, a symlink or inside one, not writable).
    Changes nothing."""
    root = check_board_folder(folder, home=remote.home())
    q = shlex.quote(root)
    answer = remote.run(
        f"if [ ! -e {q} ] && [ ! -L {q} ]; then echo missing; "
        f"elif [ -d {q} ] && [ -w {q} ] && {real_folder_test(root)}; then echo ready; "
        "else echo unusable; fi"
    ).stdout.strip()
    return answer if answer in ("ready", "missing") else "unusable"


def make_board_folder(remote: Remote, folder: str) -> None:
    """Make the demo's board folder; fails (CommandFailed) when it is not a real folder."""
    remote.run(_make_folder(check_board_folder(folder, home=remote.home())))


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

    def push(
        self, src: Path, excludes: Sequence[str], *, board_folder: str, into: str = BOARD_CHECKOUT
    ) -> None: ...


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


def _staging(board_folder: str, home: str, into: str) -> _Staging:
    if into not in PUSHED_FOLDERS:
        raise ValueError(f"a push goes into one of {PUSHED_FOLDERS}, not {into!r}")
    root = check_board_folder(board_folder, home=home)
    dest = f"{root}/{into}"
    partial, old = f"{dest}.partial", f"{dest}.old"
    delete_partial = board_delete_command(partial, root, home=home)
    prepare = f"{_make_folder(root)} && {delete_partial} && mkdir -- {shlex.quote(partial)}"
    swap = swap_command(partial, dest, old, root, home=home)
    return _Staging(dest=dest, partial=partial, prepare=prepare, swap=swap)


class _StagedTransfer:
    """A copy into `<into>.partial` that replaces `<into>` only once it is complete."""

    name: str

    def __init__(self, remote: Remote, runner: Runner, log: Callable[[str], None] | None = None):
        self._remote = remote
        self._runner = runner
        self._log = log

    def push(
        self, src: Path, excludes: Sequence[str], *, board_folder: str, into: str = BOARD_CHECKOUT
    ) -> None:
        """Copy the host folder `src`, without `excludes`, to `<board_folder>/<into>` (the
        checkout, or the board-side base).

        `board_folder` is the demo's folder as `board_folder()` returns it. The copy goes into a
        fresh `<into>.partial`; only after it succeeded is the old `<into>` moved aside to
        `<into>.old`, `.partial` moved into its place and `.old` deleted. A failed or interrupted
        copy leaves `<into>` as it was, and the next push starts a new `.partial`. Nothing else
        in `board_folder` is touched.
        """
        if not src.is_absolute():
            raise ValueError(f"the folder to copy, {src}, is not an absolute path")
        excludes = [_exclude(path) for path in excludes]
        staging = _staging(board_folder, self._remote.home(), into)
        self._remote.run(staging.prepare)
        copied = self._runner(self._copy_argv(src, staging, excludes))
        if self._log is not None and copied.stderr.strip():
            self._log(f"{self.name}: {copied.stderr.strip()}")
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
            f"{self._remote.board.rsync_target}:{staging.partial}/",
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


def choose_transfer(
    remote: Remote, runner: Runner, log: Callable[[str], None] | None = None
) -> Transfer:
    """rsync when the host and the board both have it, else tar over ssh. `log` gets what the
    copy says on its standard error (warnings), also when it worked."""
    host_has_rsync = runner(["rsync", "--version"]).returncode == 0
    if host_has_rsync and remote.run("command -v rsync", check=False).returncode == 0:
        return RsyncTransfer(remote, runner, log)
    return TarTransfer(remote, runner, log)
