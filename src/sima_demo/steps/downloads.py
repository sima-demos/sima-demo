"""Pinned downloads on the board: files a board step needs, each pinned by its sha256.

A step asks `ctx.fetch_to_board(files, folder)` and gets each file's path on the board: a file
lies in a folder of its own sha256, `<folder>/<sha256>/<name>`, so two pins of one name with
different sums (two checkouts sharing an absolute folder) never replace each other's file. A file
counts as there when `<folder>/<sha256>/<name>` and its sidecar `<name>.sha256` beside it are
files and the sidecar holds the pinned sum and the file's size as it is now. The sidecar is
removed before a file is replaced and written only once the new one is verified and flushed to
the disk (`sync`, then the sidecar flushed too), so a file cut short (by an interrupted copy, or
by a power cut before the disk had it) has no sidecar or another size, and is fetched again and
verified before the call returns; a file is never hashed again once its sidecar is there.

A board with internet downloads the missing files itself, in one script (curl into
`<name>.part`, checked with `sha256sum`, moved into place). An offline board (`offline = true`
in the boards file) never reaches out: the host downloads them into the checkout's
`.demo/board-downloads/<sha256>/<name>` (verified, and kept for the next board) and sends the
missing ones as one tar stream over ssh into the folder, where each is verified again before its
sidecar is written.

Names (`NAME`) and URLs (`https://` only) are checked when a `Pinned` is made, and go into
board commands only quoted. On the board nothing is removed but the single files
`<folder>/<sha256>/<name>.sha256` and `.part`, with `safety.board_remove_files_command`
(`rm -f`, which removes no folder, once the folder resolved to exactly itself); a file at
`<name>` is replaced with `mv -T`, which never follows a symlink there. Files that v0.3.0 put
flat in `<folder>` stay where they are. On the host, the cache is cleaned only through
`ctx.delete_host`. Offline staging needs GNU tar on the host (for
`--transform`).
"""

from __future__ import annotations

import os
import posixpath
import re
import shlex
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import partial
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING
from urllib.parse import unquote, urlsplit

from sima_demo.context import demo_code
from sima_demo.remote import BOARD_BASE, BOARD_CHECKOUT, BOARD_STATE, Completed
from sima_demo.safety import (
    board_remove_files_command,
    folders_below,
    real_folder,
    refusal,
    root_present,
)
from sima_demo.steps import StepFailed
from sima_demo.steps._files import public_download, sha256_of
from sima_demo.steps.stamp import board_path
from sima_demo.steps.trees import (
    STAMPS,
    TREES,
    root_missing,
    stream_to_board,
)

if TYPE_CHECKING:
    from sima_demo.context import Context

# A downloaded file's name on the board; `~` too (Debian's versions hold one: `1.0-1~deb13u1`):
# a name is always quoted in a command, and never starts with `~`.
NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._+~-]*")
HEX64 = re.compile(r"[0-9a-fA-F]{64}")
SIDECAR = ".sha256"  # beside a file on the board: `<sha256> <size>`, once it is verified
PART = ".part"  # beside a file on the board, and in the host's cache: a download until verified
DOWNLOADS = "downloads"  # the default folder, in the demo's board folder
HOST_CACHE = (
    "board-downloads"  # in the checkout's .demo: the host's verified copies, by sha256/name
)
AGAIN = "run ./demo.py setup again"  # what to do when a fetch broke off
SIZE = "stat -c %s -- "  # GNU stat: a file's size in bytes
# The demo's board folder's own folders, which a download folder there must not be or lie in.
OWN_FOLDERS = (BOARD_CHECKOUT, BOARD_BASE, BOARD_STATE, STAMPS, TREES)
NFS = (
    "fetch_to_board puts relative folders in the demo's folder on the board, and this checkout "
    "reaches the board over nfs: declare Demo(checkout=False), use a copy, or give a folder "
    "in the demo's board_folders"
)


@dataclass(frozen=True)
class Pinned:
    """A file a board step needs: where it is downloaded from (`https://` only), its sha256 (64
    hex digits, kept lower-case), its size in bytes when known (a download is cut off there) and
    its name on the board (default: the URL's last path part, percent-decoded). A name matches
    `NAME` and does not end in `.part` or `.sha256`, which are the library's own files beside
    it."""

    url: str
    sha256: str
    size: int | None = None
    name: str | None = None

    def __post_init__(self):
        if not _is_https(self.url):
            raise ValueError(f"{self.url!r} is not an https:// URL without spaces")
        if not (isinstance(self.sha256, str) and HEX64.fullmatch(self.sha256)):
            raise ValueError(f"the sha256 {self.sha256!r} of {self.url} is not 64 hex digits")
        if self.size is not None and (
            isinstance(self.size, bool) or not isinstance(self.size, int) or self.size < 0
        ):
            raise ValueError(f"the size {self.size!r} of {self.url} is not a number of bytes")
        object.__setattr__(self, "sha256", self.sha256.lower())
        if self.name is None:
            name = unquote(urlsplit(self.url).path.rsplit("/", 1)[-1])
            if not NAME.fullmatch(name):
                raise ValueError(
                    f"the last part of {self.url} ({name!r}) is no file name for the board: "
                    "give it a name"
                )
            object.__setattr__(self, "name", name)
        if not (isinstance(self.name, str) and NAME.fullmatch(self.name)):
            raise ValueError(f"{self.name!r} is not a file name for the board")
        if self.name.endswith((PART, SIDECAR)):
            raise ValueError(f"the name {self.name!r} ends in {PART} or {SIDECAR}, the library's")


Pins = Sequence[Pinned] | Callable[["Context"], Sequence[Pinned]]


def pin_list(files: object, what: str) -> list[Pinned]:
    """`files`, when it is a list of at least one `Pinned`; else ValueError saying that the
    step's `what` (`debs`, `tarballs`) are such a list."""
    if (
        isinstance(files, (str, Pinned))
        or not isinstance(files, Sequence)
        or not files
        or not all(isinstance(file, Pinned) for file in files)
    ):
        raise ValueError(f"the {what} are a list of Pinned files, at least one, not {files!r}")
    return list(files)


def step_pins(name: str, files: Pins, ctx: Context, what: str) -> list[Pinned]:
    """The pins of the step `name`: `files` as given (`pin_list` checked them when the step was
    made), or what its function gives for `ctx`, checked (StepFailed saying `what` they are)."""
    if not callable(files):
        return list(files)
    with demo_code(f"{what} of {name}"):
        given = files(ctx)
    try:
        return pin_list(given, what)
    except ValueError as error:
        raise StepFailed(f"the {what} of {name}: {error}") from error


def _is_https(url: object) -> bool:
    if not isinstance(url, str) or not url.startswith("https://"):
        return False
    if any(char.isspace() or ord(char) < 32 or ord(char) == 127 for char in url):
        return False
    return bool(urlsplit(url).hostname)


def read_pins(path: Path) -> list[Pinned]:
    """The pins in the file `path`: one a line, `url sha256 [size]`, separated by spaces; empty
    lines and everything from a word starting with `#` on are left out. A line it cannot read
    raises ValueError naming the file and line."""
    pins = []
    for number, line in enumerate(Path(path).read_text().splitlines(), 1):
        words = line.split()
        words = words[: next((i for i, word in enumerate(words) if word.startswith("#")), None)]
        if not words:
            continue
        try:
            if len(words) not in (2, 3):
                raise ValueError(f"expected 'url sha256 [size]', not {line.strip()!r}")
            size = None
            if len(words) == 3:
                if not (words[2].isascii() and words[2].isdigit()):
                    raise ValueError(f"the size {words[2]!r} is not a number of bytes")
                size = int(words[2])
            pins.append(Pinned(words[0], words[1], size))
        except ValueError as error:
            raise ValueError(f"{path}:{number}: {error}") from error
    return pins


def _pins(files: Sequence[Pinned]) -> list[Pinned]:
    """`files` without repeats; StepFailed for anything but pins, or two that would share a name
    or a sum (one sum is one file, pinned once under one name)."""
    if isinstance(files, (str, Pinned)) or not isinstance(files, Sequence):
        raise StepFailed(f"fetch_to_board takes a list of Pinned files, not {files!r}")
    pins: dict[str, Pinned] = {}
    sums: dict[str, str] = {}
    for file in files:
        if not isinstance(file, Pinned):
            raise StepFailed(
                f"fetch_to_board takes a list of Pinned files: {file!r} is not a Pinned"
            )
        if pins.get(file.name, file) != file:
            raise StepFailed(f"two pinned files named {file.name!r}: give one a name of its own")
        if sums.setdefault(file.sha256, file.name) != file.name:
            raise StepFailed(
                f"{sums[file.sha256]!r} and {file.name!r} have the same sha256: pin the file once"
            )
        pins[file.name] = file
    return list(pins.values())


def _folder(ctx: Context, folder: str) -> tuple[str, str]:
    """The download folder, absolute and checked, and the board root it lies in: a relative one
    in the demo's board folder, an absolute one strictly inside one of `ctx.board_roots`; in the
    demo's board folder, neither one of its own folders nor in one. StepFailed for a folder
    that is not a path without `..` (or holds a newline, which a checksum line cannot carry),
    UnsafeBoardPath for one outside the roots."""
    if not isinstance(folder, str) or not folder or "\0" in folder or "\n" in folder:
        raise StepFailed(f"the download folder {folder!r} is not a board path")
    if ".." in PurePosixPath(folder).parts:
        raise StepFailed(f"the download folder {folder!r} contains '..'")
    own = ctx.layout.root
    absolute = folder if folder.startswith("/") else posixpath.join(own, folder)
    if posixpath.normpath(absolute) == posixpath.normpath(own):
        raise StepFailed(
            f"the download folder {folder!r} is the demo's board folder {own} itself: give a "
            f"folder inside it (default: {DOWNLOADS})"
        )
    path, root = board_path(ctx, absolute)
    if PurePosixPath(path).is_relative_to(own):
        if ctx.mode == "nfs":
            raise StepFailed(NFS)
        first = PurePosixPath(path).relative_to(own).parts[0]
        if any(first == name or first.startswith(f"{name}.") for name in OWN_FOLDERS):
            raise StepFailed(
                f"the download folder {folder!r} is or lies in {own}/{first}, which the library "
                f"keeps for itself: give another folder (default: {DOWNLOADS})"
            )
    return path, root


class _Files:
    """One pinned file's paths in its sha256's folder in the download folder on the board,
    quoted for a command, and the commands on them. `root` and `home` are the download folder's
    board root and the board user's home, for the removal of single files."""

    def __init__(self, pin: Pinned, folder: str, root: str, home: str):
        self.path = f"{folder}/{pin.sha256}"  # the file's own folder
        path = f"{self.path}/{pin.name}"
        self.folder = shlex.quote(self.path)
        self.name = shlex.quote(pin.name)
        self.file = shlex.quote(path)
        self.part = shlex.quote(f"{path}{PART}")
        self.sidecar = shlex.quote(f"{path}{SIDECAR}")
        self.sha256 = pin.sha256  # 64 hex digits: no quoting needed, in quotes or not
        self._remove = partial(board_remove_files_command, self.path, root=root, home=home)
        self._names = (f"{pin.name}{SIDECAR}", f"{pin.name}{PART}")

    def present(self) -> str:
        """Prints the name when the file and its sidecar are files and the sidecar holds the
        pinned sum and the file's size as it is now."""
        f, s = self.file, self.sidecar
        return (
            f"if [ -f {f} ] && [ ! -L {f} ] && [ -f {s} ] && [ ! -L {s} ] "
            f'&& [ "$(cat -- {s})" = "{self.sha256} $({SIZE}{f})" ]; '
            f"then printf '%s\\n' {self.name}; fi"
        )

    def clear(self) -> str:
        """Removes the sidecar, first, and a `.part` left behind: single files only."""
        return self._remove(self._names)

    def remove_part(self) -> str:
        return self._remove(self._names[1:])

    def install(self, wrong: str) -> str:
        """Verifies the `.part`, moves it in place of the file, flushes it to the disk, then
        writes the sidecar (sum and size) and flushes that and the folder (the move's and the
        sidecar's entries); a `.part` with another sum is removed, and `wrong` said."""
        f, s = self.file, self.sidecar
        return (
            f"{{ if printf '%s  %s\\n' {self.sha256} {self.part} | sha256sum -c --status; "
            f"then mv -f -T -- {self.part} {f} && sync -- {f} && "
            f"printf '%s %s\\n' {self.sha256} \"$({SIZE}{f})\" > {s} && sync -- {s} {self.folder}; "
            f"else {self.remove_part()}; {refusal(wrong)}; fi; }}"
        )


def fetch_to_board(
    ctx: Context, files: Sequence[Pinned], folder: str = DOWNLOADS
) -> dict[str, str]:
    """See `Context.fetch_to_board`."""
    pins = _pins(files)
    if not pins:
        return {}
    path, root = _folder(ctx, folder)
    home = ctx.remote.home()
    on_board = {pin.name: _Files(pin, path, root, home) for pin in pins}
    missing = _missing(ctx, pins, on_board, path, root)
    if missing and ctx.board.offline:
        _stage(ctx, missing, on_board, path)
    elif missing:
        _download_on_board(ctx, missing, on_board, path)
    return {pin.name: f"{on_board[pin.name].path}/{pin.name}" for pin in pins}


def _checked(ctx: Context, result: Completed, what: str, *, logged: bool = False) -> None:
    """StepFailed in one line when a board command or stream failed: the library's own refusal
    as it is (it says what to do), anything else (a tool's error, a stream cut off) as `what`
    that broke off, with what to do. Its error output goes to setup.log (unless `logged`: it is
    there already); a board that does not answer raises BoardUnreachable."""
    if not logged and result.stderr.strip():
        ctx.log_setup(f"{what}:\n{result.stderr.strip()}")
    ctx.remote.checked(result, what, check=False)
    if result.returncode == 0:
        return
    lines = [line.strip() for line in result.stderr.splitlines() if line.strip()]
    last = lines[-1] if lines else f"exit status {result.returncode}"
    if last.startswith("sima-demo: "):
        raise StepFailed(last.removeprefix("sima-demo: "))
    raise StepFailed(f"{what} broke off ({last}): {AGAIN}")


def _missing(
    ctx: Context, pins: list[Pinned], on_board: dict[str, _Files], folder: str, root: str
) -> list[Pinned]:
    """Make the folder and each pin's sha256 folder in it (below the root, which must exist), and
    the pins not there in them."""
    asked = [
        *root_present(root, root_missing(ctx, root)),
        *folders_below(root, folder),
        *(command for pin in pins for command in folders_below(root, on_board[pin.name].path)),
        "{ " + "; ".join(on_board[pin.name].present() for pin in pins) + "; }",
    ]
    result = ctx.remote.run_script(" && ".join(asked), check=False)
    _checked(ctx, result, f"looking for the downloads in {folder} on the board")
    there = set(result.stdout.split())
    return [pin for pin in pins if pin.name not in there]


def _how_many(pins: list[Pinned]) -> str:
    """`N files (S MB)`: S counts the pinned sizes, `at least` when a file has none; no size
    when none has one."""
    count = f"{len(pins)} file{'' if len(pins) == 1 else 's'}"
    sizes = [pin.size for pin in pins if pin.size is not None]
    if not sizes:
        return count
    at_least = "at least " if len(sizes) < len(pins) else ""
    return f"{count} ({at_least}{sum(sizes) // 1_000_000} MB)"


def _download_on_board(
    ctx: Context, missing: list[Pinned], on_board: dict[str, _Files], folder: str
) -> None:
    """The board downloads the missing files, in one script; setup says how many and how big,
    and setup.log gets their names."""
    names = ", ".join(pin.name for pin in missing)
    ctx.say(f"  downloading {_how_many(missing)} into {folder} on the board")
    ctx.log_setup(
        "\n".join(
            [f"downloading into {folder} on the board:"] + [f"  {pin.name}" for pin in missing]
        )
    )
    no_curl = refusal(
        f"sima-demo: curl is not on the board {ctx.board.ssh_target}: install it, or mark the "
        "board offline (offline = true in the boards file) to download on this host"
    )
    script = [real_folder(folder), f"{{ command -v curl >/dev/null 2>&1 || {{ {no_curl}; }}; }}"]
    for pin in missing:
        files = on_board[pin.name]
        curl = ["curl", "-fL", "--retry", "3", "-sS", "-g"]
        curl += ["--max-filesize", str(pin.size)] if pin.size is not None else []
        failed = refusal(
            f"sima-demo: downloading {pin.name} from {pin.url} on the board failed (curl's "
            "error is in ./demo.py logs setup): check the board's internet, or mark it offline "
            "(offline = true in the boards file)"
        )
        wrong = (
            f"sima-demo: {pin.name} from {pin.url} does not have the pinned sha256 {pin.sha256}: "
            "not keeping it; check the pin"
        )
        script += [
            real_folder(files.path),
            files.clear(),
            f"{{ {shlex.join(curl)} -o {files.part} {shlex.quote(pin.url)} "
            f"|| {{ {files.remove_part()}; {failed}; }}; }}",
            files.install(wrong),
        ]
    result = ctx.remote.run_script(" && ".join(script), check=False)
    _checked(ctx, result, f"the downloads of {names} into {folder} on the board")


def _stage(ctx: Context, missing: list[Pinned], on_board: dict[str, _Files], folder: str) -> None:
    """The host downloads the missing files into its cache (each verified) and sends them all
    in one tar stream; the board verifies each again before writing its sidecar. The board's
    commands before and after the stream are scripts, and the files' names go to the host's
    tar on its stdin: none of their texts grows an argument with the number of files."""
    cache = ctx.host_state / HOST_CACHE
    for pin in missing:
        _cached(ctx, pin, cache)
    names = ", ".join(pin.name for pin in missing)
    ctx.say(f"  copying {names} to {folder} on the board")
    what = f"the copy of {names} to the board"
    files = [on_board[pin.name] for pin in missing]
    folders = [real_folder(folder), *(real_folder(file.path) for file in files)]
    cleared = ctx.remote.run_script(
        " && ".join([*folders, *(file.clear() for file in files)]), check=False
    )
    _checked(ctx, cleared, what)
    create = ["tar", "-c", "-f", "-", "-C", str(cache), "--no-wildcards"]
    create += ["--null", "--verbatim-files-from", "--files-from=-", f"--transform=s|$|{PART}|"]
    members = "".join(f"{pin.sha256}/{pin.name}\0" for pin in missing).encode()
    extract = f"{real_folder(folder)} && tar -x -f - -C {shlex.quote(folder)}"
    copied = stream_to_board(
        ctx, create, extract, f"the copy of {names}", check=False, input=members
    )
    _checked(ctx, copied, what, logged=True)
    installed = [
        file.install(
            f"sima-demo: {pin.name} arrived on the board with another sha256 than the pinned "
            f"{pin.sha256}: not keeping it; {AGAIN}"
        )
        for pin, file in zip(missing, files, strict=True)
    ]
    _checked(ctx, ctx.remote.run_script(" && ".join([*folders, *installed]), check=False), what)


def _cached(ctx: Context, pin: Pinned, cache: Path) -> None:
    """`<cache>/<sha256>/<name>`, the pinned file verified: the one there, or downloaded again
    (into a `.part` that becomes it only once verified). A wrong download fails, naming the
    file, and leaves nothing of it. A file at `<cache>/<sha256>` (v0.3.0's cache) makes way for
    the folder."""
    folder = cache / pin.sha256
    cached, part = folder / pin.name, folder / f"{pin.name}{PART}"
    if cached.is_file() and not cached.is_symlink() and _wrong(cached, pin) is None:
        return
    if not folder.is_dir() or folder.is_symlink():
        ctx.delete_host_if_present(folder)
    ctx.delete_host_if_present(cached)
    ctx.delete_host_if_present(part)
    folder.mkdir(parents=True, exist_ok=True)
    ctx.say(f"  downloading {pin.name} on this host (the board is offline)")
    try:
        try:
            public_download(ctx, pin.url, part, max_size=pin.size)
        except StepFailed as error:
            raise StepFailed(
                f"downloading {pin.name} from {pin.url} on this host: {error}"
            ) from error
        if wrong := _wrong(part, pin):
            raise StepFailed(f"{pin.url} gave {pin.name} {wrong}: not keeping it; check the pin")
        os.replace(part, cached)
    finally:
        ctx.delete_host_if_present(part)


def _wrong(path: Path, pin: Pinned) -> str | None:
    """How the file at `path` differs from the pin (its size, else its sum); None: it does not."""
    size = path.stat().st_size
    if pin.size is not None and size != pin.size:
        return f"with {size} bytes, not the pinned {pin.size}"
    if (found := sha256_of(path)) != pin.sha256:
        return f"with sha256 {found}, not the pinned {pin.sha256}"
    return None
