"""The one way the library deletes a computed path: strictly inside a checked root, or not at all.

A demo may have several roots (its folder and the folders it declares); `choose_delete_root`
picks the one a path lies in, against which the path is then checked in full.

On the host, `guarded_delete` checks the path (`check_delete_path`, which also looks for symlinks
on the host), the tree at it (`check_tree`: no folder on another device, no home folder under
another path) and the mount table (`check_mounts`: no mount point at the path or below it) and
hands it to the remover, `shutil.rmtree`. On the board, the command from `board_delete_command`
is run over ssh: the same path checks, then the symlink, home, mount-table and bind-mount checks
again on the board itself, and `rm --one-file-system`. On the host, a file written whole (an
image saved to a file the user named, a stamp) goes through `<file>.partial`, which the write
holds alone (an exclusive `flock`, `_claim_partial`) until it moves or removes it: created new
(`create_host_partial`), or one a cut-off write left, taken over only when no other write holds
it and `check_stale_partial` accepts it. `remove_host_partial` removes it when the write fails:
that one file this write holds, nothing else. `host_file_replacing` is that write as a `with`
block; `write_replacing` (public) writes given bytes or a stream with it. Single
files in a board folder (a download's `.part`, a stale sidecar) go with
`board_remove_files_command`: `rm -f` of named files, once the folder is its own resolved path;
`board_rotate_file_command` uses it to start a part's log anew (the log moves to `<log>.1`).
No other module deletes a path it computed.

Writes on the board stay inside a root the same way: `board_folder_command` makes a folder and
`board_write_file_command` writes a file whole (a partial file moved in place), each only below a
root that exists and through folders that resolve to exactly themselves.
"""

from __future__ import annotations

import fcntl
import os
import posixpath
import re
import shlex
import shutil
import stat
from collections.abc import Callable, Iterable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import BinaryIO

from sima_demo.errors import os_reason

MIN_ROOT_DEPTH = 2  # a root has at least this many folders below `/`: /home/x, never /home
# The mount table of the process that reads it, on the host and on the board.
MOUNTINFO = "/proc/self/mountinfo"
# What the kernel escapes in a mountinfo path, as a backslash and three octal digits.
MOUNTINFO_ESCAPES = {b"040": b" ", b"011": b"\t", b"012": b"\n", b"134": b"\\"}


class UnsafeDelete(Exception):
    """A delete was refused; the message says which path and why."""


class UnsafeBoardPath(UnsafeDelete):
    """A board path a step may not use (a stamp's file): a delete's checks, applied to a path that
    is not deleted."""


def _parts(path: str, what: str) -> list[str]:
    """An absolute path's folders, without empty and `.` parts; `..` is refused, not resolved."""
    if not isinstance(path, str) or not path:
        raise UnsafeDelete(f"refusing to delete: the {what} is empty or not a string ({path!r})")
    if "\0" in path:
        raise UnsafeDelete(f"refusing to delete: the {what} {path!r} contains a NUL byte")
    if not path.startswith("/"):
        raise UnsafeDelete(f"refusing to delete: the {what} {path!r} is not an absolute path")
    parts = [part for part in path.split("/") if part not in ("", ".")]
    if ".." in parts:
        raise UnsafeDelete(f"refusing to delete: the {what} {path!r} contains '..'")
    return parts


def _join(parts: list[str]) -> str:
    return "/" + "/".join(parts)


def _root_parts(root: str, homes: Sequence[str]) -> list[str]:
    """The root's folders, when it is deep enough and is neither one of `homes` nor above one."""
    parts = _parts(root, "root")
    if len(parts) < MIN_ROOT_DEPTH:
        raise UnsafeDelete(
            f"refusing to delete under {root!r}: a root needs at least {MIN_ROOT_DEPTH} "
            "folders below /"
        )
    for home in homes:
        if _parts(home, "home folder")[: len(parts)] == parts:
            raise UnsafeDelete(f"refusing to delete under {root!r}: it is or contains {home!r}")
    return parts


def check_home(home: str) -> str:
    """`home` normalised, when it is a home folder the root checks can compare against."""
    return _join(_parts(home, "home folder"))


def check_delete_root(root: str, *, homes: Sequence[str]) -> str:
    """`root` normalised, when deletes may happen inside it (the checks on strings alone)."""
    if isinstance(homes, str):
        raise TypeError("homes is a sequence of home folders, not one string")
    return _join(_root_parts(root, homes))


def choose_delete_root(path: str, roots: Sequence[str], *, home: str) -> str:
    """The first of `roots` that `path` lies strictly inside, by the checks on strings alone, for
    a delete that then checks `path` against it in full. A path that is no absolute path without
    `..`, any root the root checks refuse (with `home`) and a path strictly inside none of the
    roots raise UnsafeDelete."""
    if isinstance(roots, str):
        raise TypeError("roots is a sequence of roots, not one string")
    parts = _parts(path, "path")
    checked = [(root, _root_parts(root, [home])) for root in roots]  # every root, before any use
    for root, root_parts in checked:
        if len(parts) > len(root_parts) and parts[: len(root_parts)] == root_parts:
            return root
    where = " or ".join(repr(root) for root in roots) or "any root (none given)"
    raise UnsafeDelete(f"refusing to delete {path!r}: not strictly inside {where}")


def _checked_parts(path: str, root: str, home: str) -> tuple[list[str], list[str]]:
    """The folders of `path` and of `root`, when `path` is strictly inside a valid root."""
    root_parts = _root_parts(root, [home])
    parts = _parts(path, "path")
    if len(parts) <= len(root_parts) or parts[: len(root_parts)] != root_parts:
        raise UnsafeDelete(f"refusing to delete {path!r}: not strictly inside {root!r}")
    return parts, root_parts


def check_delete_path(path: str, root: str, *, home: str) -> str:
    """`path` normalised, when it is safe to delete on this machine.

    It must be strictly inside `root`, a root at least two folders below `/` that is neither
    `home` (the home folder of the user who deletes) nor above it. Neither the root nor anything
    from it down to the path may be a symlink here, and the root, resolved, must pass the root
    checks too.
    """
    parts, root_parts = _checked_parts(path, root, home)
    for depth in range(len(root_parts), len(parts) + 1):
        prefix = _join(parts[:depth])
        if os.path.islink(prefix):
            raise UnsafeDelete(f"refusing to delete {path!r}: {prefix!r} is a symlink")
    _root_parts(os.path.realpath(_join(root_parts)), [home, os.path.realpath(home)])
    return _join(parts)


def _home_folders(home: str, lstat: Callable[[str], os.stat_result]) -> set[tuple[int, int]]:
    """The (device, inode) of the resolved `home` and each folder above it but `/`, those that
    exist."""
    folders = set()
    parts = _parts(os.path.realpath(home), "home folder")
    for depth in range(len(parts), 0, -1):
        try:
            info = lstat(_join(parts[:depth]))
        except FileNotFoundError:
            continue
        folders.add((info.st_dev, info.st_ino))
    return folders


def check_tree(
    path: str, *, home: str, lstat: Callable[[str], os.stat_result] | None = None
) -> None:
    """Raise UnsafeDelete when the tree at `path` (read with `os.scandir`, never following a
    symlink) holds a folder on another device than `path` (a mount point, which a delete would
    reach into) or a folder that is `home` or a folder above it but `/` under another path (same
    device and inode: a bind mount). A tree it cannot read through, or a path or home folder it
    cannot look at, is refused too (any OSError but a missing path). Nothing at `path`: nothing
    to check. Only reads; `lstat` (by default `os.lstat`) gives each folder's device and inode."""
    lstat = lstat or os.lstat
    try:
        top = lstat(path)
    except FileNotFoundError:
        return
    except OSError as error:
        raise UnsafeDelete(
            f"refusing to delete {path!r}: it could not be looked at: {os_reason(error)}"
        ) from error
    try:
        protected = _home_folders(home, lstat)
    except OSError as error:
        raise UnsafeDelete(
            f"refusing to delete {path!r}: the home folder {home!r} or a folder above it could "
            f"not be looked at: {os_reason(error)}"
        ) from error
    if (top.st_dev, top.st_ino) in protected:
        raise UnsafeDelete(
            f"refusing to delete {path!r}: it is the home folder or a folder above it"
        )
    if not stat.S_ISDIR(top.st_mode):
        return
    folders = [path]
    while folders:
        folder = folders.pop()
        try:
            with os.scandir(folder) as entries:
                inside = [entry.path for entry in entries if entry.is_dir(follow_symlinks=False)]
            for below in inside:
                info = lstat(below)
                if info.st_dev != top.st_dev:
                    raise UnsafeDelete(
                        f"refusing to delete {path!r}: {below!r} is on another device (a mount "
                        "point)"
                    )
                if (info.st_dev, info.st_ino) in protected:
                    raise UnsafeDelete(
                        f"refusing to delete {path!r}: {below!r} is the home folder or a folder "
                        "above it under another path (a bind mount)"
                    )
                folders.append(below)
        except OSError as error:
            raise UnsafeDelete(
                f"refusing to delete {path!r}: {folder!r} could not be looked through: "
                f"{os_reason(error)}"
            ) from error


def read_mountinfo() -> bytes:
    """This process's mount table (`MOUNTINFO`), as the kernel writes it."""
    with open(MOUNTINFO, "rb") as file:
        return file.read()


def _mount_point(line: bytes) -> str:
    """The mount point of a mountinfo line (its fifth field), with the kernel's escapes decoded.
    Raises ValueError for a line without one or with an escape the kernel does not write."""
    fields = line.split(b" ")
    if len(fields) < 5 or not fields[4]:
        raise ValueError(f"no mount point in {line!r}")
    first, *escaped = fields[4].split(b"\\")
    decoded = [first]
    for piece in escaped:
        if piece[:3] not in MOUNTINFO_ESCAPES:
            raise ValueError(f"an unknown escape in {line!r}")
        decoded += [MOUNTINFO_ESCAPES[piece[:3]], piece[3:]]
    return os.fsdecode(b"".join(decoded))


def check_mounts(path: str, *, read: Callable[[], bytes] | None = None) -> None:
    """Raise UnsafeDelete when the mount table lists a mount point at `path` (resolved) or below
    it, as a whole folder: `/a/b` lies below `/a`, `/ab` does not. This sees every mount, a bind
    mount from the same filesystem too, which no comparison of devices can. A table that cannot
    be read, or holds a line it cannot read, is refused too. `read` (by default `read_mountinfo`,
    looked up at call time) gives the table."""
    target = os.path.realpath(path)
    try:
        # Lines end only at `\n`, which the kernel escapes in a path (`\r` it does not).
        lines = (read or read_mountinfo)().split(b"\n")
        if lines[-1] == b"":
            lines.pop()
        if not lines:
            raise ValueError("it is empty")
        mounts = [_mount_point(line) for line in lines]
    except (OSError, ValueError) as error:
        reason = os_reason(error)
        raise UnsafeDelete(
            f"refusing to delete {path!r}: its mounts could not be read ({MOUNTINFO}: {reason}): "
            "not deleting"
        ) from error
    for mount in mounts:
        if mount == target or mount.startswith(target.rstrip("/") + "/"):
            raise UnsafeDelete(
                f"refusing to delete {path!r}: a mount point lies inside it: not deleting "
                f"({mount!r})"
            )


def guarded_delete(path: str, root: str, remover: Callable[[str], None], *, home: str) -> None:
    """Hand `remover` the normalised `path`, only if `check_delete_path` accepts it, the tree at
    it holds no folder on another device and no home folder under another path (`check_tree`),
    and the mount table lists no mount point at it or below it (`check_mounts`)."""
    checked = check_delete_path(path, root, home=home)
    check_tree(checked, home=home)
    check_mounts(checked)
    remover(checked)


def host_partial(path: str) -> str:
    """The partial file of a write to the host file `path` (a path the user named, outside the
    demo's folders): `<path>.partial` beside it, the file until it is moved in place. Refused
    (UnsafeDelete) when `path` names no file: empty, with a NUL byte, or ending in `/`, `.` or
    `..`."""
    if not isinstance(path, str) or not path or "\0" in path:
        raise UnsafeDelete(f"refusing the file {path!r}: it names no file")
    if posixpath.basename(path) in ("", ".", ".."):
        raise UnsafeDelete(f"refusing the file {path!r}: it names no file")
    return path + PARTIAL


FileId = tuple[int, int]  # a file's device and inode: which file a name held


def create_host_partial(path: str, *, mode: int = 0o644) -> tuple[int, FileId]:
    """Create the partial file of a write to `path` (`host_partial(path)`) for writing: a new,
    empty file with `mode` (less the umask), never one that is there (FileExistsError, also for a
    symlink or a hard link at the name), held by this write alone while its descriptor is open
    (`_claim_partial`). Another write that took the new file over before this one held it is a
    refusal (UnsafeDelete), and the file stays: it is that write's. Returns the descriptor and
    the file's id, which `remove_host_partial` takes."""
    partial = host_partial(path)
    fd = os.open(partial, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, mode)
    return fd, _claim_partial(fd, path, mode)


def remove_host_partial(
    path: str, made: FileId, *, unlink: Callable[[str], None] = os.unlink
) -> None:
    """Remove the partial file of a write to `path` that did not finish (`host_partial(path)`),
    only when the name still holds the regular file this write holds (`made`, the id
    `create_host_partial` or a take-over gave): never another file, never a folder, never what a
    symlink points to, nothing at any other name. Call it while the file's descriptor is still
    open (`holds_host_partial`). `unlink` is the remover (tests stub it)."""
    if holds_host_partial(path, made):
        unlink(host_partial(path))


def holds_host_partial(path: str, made: FileId) -> bool:
    """The partial file's name (`host_partial(path)`) still holds the regular file this write
    holds (`made`). A writer keeps the file's descriptor open until it has moved or removed it,
    so its inode is never freed and given to another file meanwhile."""
    try:
        found = os.lstat(host_partial(path))
    except FileNotFoundError:
        return False
    return stat.S_ISREG(found.st_mode) and (found.st_dev, found.st_ino) == made


def check_stale_partial(found: os.stat_result, path: str) -> None:
    """Raise UnsafeDelete unless `found` (the `lstat` or `fstat` of the partial file of a write
    to `path`, `host_partial(path)`) is a file a cut-off write of this user may have left, which
    a new write may take over: a regular file, with no other hard link, owned by this user."""
    if stat.S_ISLNK(found.st_mode):
        why = "is a symlink"
    elif stat.S_ISDIR(found.st_mode):
        why = "is a folder"
    elif not stat.S_ISREG(found.st_mode):
        why = "is not a regular file"
    elif found.st_nlink != 1:
        why = "has other hard links"
    elif found.st_uid != os.geteuid():
        why = "belongs to another user"
    else:
        return
    raise UnsafeDelete(
        f"refusing to write {path}: its partial file {host_partial(path)} {why}: remove it, then "
        "write again"
    )


@contextmanager
def host_file_replacing(path: str, *, mode: int = 0o644) -> Iterator[BinaryIO]:
    """Write the host file `path` whole: the block writes to the binary file this yields, the
    partial file `host_partial(path)`, held by this write alone until it is moved or removed (an
    exclusive `flock`, `_claim_partial`). It is a new file (`create_host_partial`, with `mode`),
    or the one a cut-off write left, taken over when no other write holds it and
    `check_stale_partial` accepts it, then emptied and given `mode`. A partial file another write
    holds, or that is no lone regular file of this user, is refused and kept (UnsafeDelete).
    When the block ends, the file is flushed to disk and moved over `path`, so a reader sees the
    old file or the new one, never half. When its name no longer holds the file this write holds
    (another program replaced it), it is not moved: UnsafeDelete, and `path` stays as it was.

    When the block or any step after it fails, the partial file is removed if its name still
    holds the file this write holds (`remove_host_partial`, while the descriptor is still open),
    and the error is raised as it was: a failure of that cleanup is added to it as a note."""
    partial = host_partial(path)
    try:
        fd, made = create_host_partial(path, mode=mode)
    except FileExistsError:
        fd, made = _take_over_partial(path, mode)
    # The descriptor stays open until the partial is moved or removed, so its inode stays ours.
    out: BinaryIO | None = None
    try:
        out = open(fd, "wb", closefd=False)
        yield out
        out.close()
        os.fsync(fd)
        if not holds_host_partial(path, made):
            raise UnsafeDelete(
                f"refusing to move {partial} over {path}: it is no longer the partial file this "
                "write made (did another program replace it?): make sure nothing else writes it, "
                "remove it, then write again"
            )
        os.replace(partial, path)
    except BaseException as error:
        _undo_partial(error, out, path, made)
        raise
    finally:
        os.close(fd)


def _take_over_partial(path: str, mode: int) -> tuple[int, FileId]:
    """Open the partial file a cut-off write to `path` left (`host_partial(path)`) to write it
    anew, as `create_host_partial` opens a new one: only when `check_stale_partial` accepts it by
    its name (`lstat`, before it is opened) and `_claim_partial` makes it this write's alone. It
    is opened without following a symlink and without blocking or taking a terminal. Else
    UnsafeDelete, and nothing was written."""
    partial = host_partial(path)
    check_stale_partial(os.lstat(partial), path)
    flags = os.O_WRONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_NOCTTY
    try:
        fd = os.open(partial, flags)
    except OSError as error:
        raise UnsafeDelete(
            f"refusing to write {path}: its partial file {partial} could not be opened "
            f"({os_reason(error)}): remove it, then write again"
        ) from None
    return fd, _claim_partial(fd, path, mode)


def _claim_partial(fd: int, path: str, mode: int) -> FileId:
    """Make the partial file of a write to `path` open at `fd` this write's alone, then empty it
    and give it `mode` less the umask; its id. In this order, each before anything is written:

    - an exclusive, non-blocking `flock` on it, held until `fd` is closed (the kernel lets go of
      it when the process ends, so a killed write leaves none): another write holds it, which
      writes it now, is a refusal;
    - its name still holds the file at `fd`: a write lets go of its lock only after it has moved
      or removed its partial, so a file whose lock came free that way is no longer the partial;
    - `check_stale_partial` accepts it by the descriptor (`fstat`).

    Else UnsafeDelete; `fd` is closed and the file is left as it is."""
    partial = host_partial(path)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise UnsafeDelete(
                f"refusing to write {path}: another write to it is in progress (its partial file "
                f"{partial} is locked): wait for it, or remove {partial} once nothing writes it"
            ) from None
        found = os.fstat(fd)
        held = (found.st_dev, found.st_ino)
        if not holds_host_partial(path, held):
            raise UnsafeDelete(
                f"refusing to write {path}: another write moved or removed its partial file "
                f"{partial} meanwhile: write again"
            )
        check_stale_partial(found, path)
        os.ftruncate(fd, 0)
        os.fchmod(fd, mode & ~_umask())
    except BaseException:
        os.close(fd)
        raise
    return held


def _umask() -> int:
    """This process's umask, read from /proc/self/status without changing it (`os.umask` would,
    for every thread at once); 0o077 when it cannot be read."""
    try:
        with open("/proc/self/status") as status:
            for line in status:
                if line.startswith("Umask:"):
                    return int(line.split()[1], 8)
    except (OSError, ValueError, IndexError):
        pass
    return 0o077


def _undo_partial(error: BaseException, out: BinaryIO | None, path: str, made: FileId) -> None:
    """After a write to `path` failed with `error`: close the partial's file object, if it was
    opened (what it still buffers goes into the partial), and remove the partial if its name
    still holds the file this write holds (`made`). Raises nothing: a failure here becomes a note
    on `error`."""
    closing = [] if out is None else [out.close]
    for undo in (*closing, lambda: remove_host_partial(path, made)):
        try:
            undo()
        except Exception as late:
            error.add_note(f"cleaning up {host_partial(path)} failed too: {os_reason(late)}")


def write_replacing(path: Path, data: bytes | BinaryIO, *, mode: int = 0o644) -> None:
    """Write `data` (bytes, or a binary stream read to its end) to the host file `path` whole,
    through a partial file beside it (`host_file_replacing`: `<path>.partial`, with `mode` less
    the umask, held by this write alone, flushed to disk and moved over `path`). A failed write
    leaves `path` as it was, removes the partial file only if it is still the one this write
    holds, and raises its error as it was. Refused (UnsafeDelete) when `path` or its partial file
    is a symlink. A partial file a cut-off write left is taken over when no other write holds it
    and `check_stale_partial` accepts it (a regular file of this user with no other hard link);
    one that another write to `path` holds, which writes it now, is refused, as is any other
    (UnsafeDelete), and kept."""
    name = os.fspath(path)
    if os.path.islink(name):
        raise UnsafeDelete(
            f"refusing to write {name}: it is a symlink: write to the file it leads to, or "
            "remove the link"
        )
    with host_file_replacing(name, mode=mode) as out:
        if isinstance(data, bytes | bytearray | memoryview):
            out.write(data)
        else:
            shutil.copyfileobj(data, out)


def real_folder_test(folder: str) -> str:
    """A shell test: `folder` resolves to exactly itself (no symlink in or above it). `cd` runs
    with an empty `CDPATH`, so it prints nothing a comparison could trip over."""
    quoted = shlex.quote(folder)
    return f'[ "$(CDPATH= cd -P {quoted} 2>/dev/null && pwd -P)" = {quoted} ]'


def refusal(message: str) -> str:
    """Shell text that writes `message` to stderr and fails."""
    return f"printf '%s\\n' {shlex.quote(message)} >&2; false"


def check_board_path(path: str, root: str, *, home: str) -> str:
    """`path` normalised, when it passes `board_delete_command`'s checks on strings."""
    parts, _ = _checked_parts(path, root, home)
    return _join(parts)


@dataclass(frozen=True)
class Place:
    """Where the shell text that makes and checks folders runs, as its refusals say it: `where`
    ("on the board"), and `in_the_way`, what to do about a file where a folder belongs."""

    where: str
    in_the_way: str


ON_THE_BOARD = Place("on the board", "remove it, or choose another board folder")
# The checkout's `.demo` on the host, where a host part's state folder lies.
ON_THIS_HOST = Place("on this host", "remove it: the checkout's .demo holds sima-demo's files only")


def real_folder(folder: str, place: Place = ON_THE_BOARD) -> str:
    """A command: `folder` resolves to exactly itself, else a refusal that fails."""
    refused = refusal(
        f"sima-demo: {folder} {place.where} is a symlink or inside one: not writing into it; "
        f"make it a real folder {place.where}"
    )
    return f"{{ {real_folder_test(folder)} || {{ {refused}; }}; }}"


def root_present(root: str, missing: str, place: Place = ON_THE_BOARD) -> list[str]:
    """Commands: `root` exists (else a refusal saying `missing`: what to do) and resolves to
    exactly itself. Nothing is made at or above it."""
    absent = refusal(f"sima-demo: {root} does not exist {place.where}: {missing}")
    q = shlex.quote(root)
    return [f"{{ [ -e {q} ] || [ -L {q} ] || {{ {absent}; }}; }}", real_folder(root, place)]


def folder_made(path: str, place: Place = ON_THE_BOARD) -> str:
    """A command that makes the folder `path` when it is missing (its parent must be there).
    Anything else at `path` (a file, a symlink to no folder) ends in a refusal saying
    `place.in_the_way`. A folder another command made at the same moment is no failure; a
    `mkdir` that fails for another reason (no permission, a full disk) runs once more to say
    why."""
    q = shlex.quote(path)
    in_the_way = refusal(f"sima-demo: {path} {place.where} is not a folder: {place.in_the_way}")
    return (
        f"{{ [ -d {q} ] || mkdir -- {q} 2>/dev/null || [ -d {q} ] || "
        f"if [ -e {q} ] || [ -L {q} ]; then {in_the_way}; else mkdir -- {q}; fi; }}"
    )


def folders_below(root: str, folder: str, place: Place = ON_THE_BOARD) -> list[str]:
    """Commands that make each folder below `root` down to `folder` (when `folder` lies below
    it), each checked to resolve to exactly itself before anything is made in it
    (`folder_made`: a file in the way is refused, saying so)."""
    made, path = [], root
    for part in PurePosixPath(folder).relative_to(root).parts:
        path = f"{path}/{part}"
        made += [folder_made(path, place), real_folder(path, place)]
    return made


# Beside a file `board_write_file_command` writes: the file until it is moved in place.
PARTIAL = ".partial"
# What a board root that is not there needs, in the board writers' refusals.
ROOT_MISSING = "run ./demo.py setup, or create the folder"
# `board_write_file_command`'s `printf_value`: a plain word, or one variable in double quotes.
PRINTF_VALUE = re.compile(r'[A-Za-z0-9._-]+|"\$(\$|[A-Za-z_][A-Za-z0-9_]*)"')


def no_symlink(path: str) -> str:
    """A shell command: `path` is no symlink (it may be missing), else a refusal that fails. For
    a file a redirect writes or appends to: `>` and `>>` follow a symlink, out of any root."""
    refused = refusal(f"sima-demo: {path} is a symlink: not writing through it; remove it")
    return f"{{ [ ! -L {shlex.quote(path)} ] || {{ {refused}; }}; }}"


def _below_real_root(
    root: str, folder: str, missing: str = ROOT_MISSING, place: Place = ON_THE_BOARD
) -> list[str]:
    """Commands: `root` exists (else a refusal saying `missing`: what to do) and resolves to
    exactly itself, then each folder below it down to `folder` is made when missing, each
    checked (`folders_below`)."""
    return [*root_present(root, missing, place), *folders_below(root, folder, place)]


def board_folder_command(
    folder: str,
    root: str,
    *,
    home: str,
    missing: str = ROOT_MISSING,
    place: Place = ON_THE_BOARD,
) -> str:
    """A POSIX shell command that makes the folder `folder` on the board, strictly inside `root`
    (the string checks of `check_board_path`, with `home` the board user's home; else
    UnsafeDelete, before any text is made). `root` must exist and resolve to exactly itself
    (else a refusal saying `missing`: what to do): nothing is made at or above it. Each folder
    below it down to `folder` is made when missing and checked to resolve to exactly itself
    before anything is made in it (`folders_below`). Its refusals say where it runs: `place`
    (on this host, for a host part's folder)."""
    folder, root = check_board_path(folder, root, home=home), check_delete_root(root, homes=[home])
    return " && ".join(_below_real_root(root, folder, missing, place))


def board_write_file_command(
    path: str,
    root: str,
    *,
    home: str,
    content_on_stdin: bool = False,
    printf_value: str | None = None,
) -> str:
    """A POSIX shell command that writes the file `path` on the board, strictly inside `root`,
    whole: into `<path>.partial`, then moved over `path` (`mv -f -T`, which also refuses a
    `path` that is a folder). What it writes is the command's stdin (`content_on_stdin`) or one
    line, `printf_value`: a shell word the command prints as it is, a plain word (letters,
    digits, `.`, `_`, `-`) or one variable in double quotes (`"$status"`, `"$$"`).

    Before anything is written, the folder holding `path` exists and resolves to exactly itself:
    `root` must exist and resolve to exactly itself (nothing is made at or above it), and each
    folder below it down to that folder is made when missing, each checked first
    (`folders_below`). Then neither `<path>.partial` nor `path` may be a symlink (a write
    through one could reach outside the root). A stale partial file is removed
    (`board_remove_files_command`: `rm -f`, which never writes to it: it may be a hard link of
    a file elsewhere; a folder there is refused) and the new one is created with noclobber
    (`set -C`, in a subshell), which refuses an existing regular file. A fifo or device made at
    `<path>.partial` between the `rm -f` and the create would be opened: only a concurrent
    writer in the demo's own folder could make one, and it could change the target anyway.
    `path` and `root` get the string checks of `check_board_path` (with `home` the board user's
    home), and `path` must lie in a folder inside `root`, not in `root` itself; they, or both or
    neither way of giving the content, raise UnsafeDelete or ValueError before any text is
    made."""
    if content_on_stdin == (printf_value is not None):
        raise ValueError("give the content either on stdin or as printf_value, exactly one")
    if printf_value is not None and not (
        isinstance(printf_value, str) and PRINTF_VALUE.fullmatch(printf_value)
    ):
        raise ValueError(
            f"printf_value is a plain word or one variable in double quotes, not {printf_value!r}"
        )
    path, root = check_board_path(path, root, home=home), check_delete_root(root, homes=[home])
    folder = posixpath.dirname(path)
    if folder == root:  # its stale partial file goes with board_remove_files_command
        raise UnsafeDelete(
            f"refusing to write {path!r}: a file written on the board lies in a folder inside "
            f"{root!r}, not in it"
        )
    source = "cat" if content_on_stdin else f"printf '%s\\n' {printf_value}"
    target, partial = shlex.quote(path), shlex.quote(f"{path}{PARTIAL}")
    # `>` follows a symlink and truncates what it points to, which may lie outside the root, and
    # truncates a hard link's inode, which a file outside may share: a partial file or a target
    # that is a symlink is refused, a stale partial file is removed (the link, never its data),
    # and the new one is only created, never opened when it is there.
    stale = board_remove_files_command(
        folder, [posixpath.basename(f"{path}{PARTIAL}")], root, home=home
    )
    return " && ".join(
        [
            *_below_real_root(root, folder),
            no_symlink(f"{path}{PARTIAL}"),
            no_symlink(path),
            stale,
            f"( set -C; {source} > {partial} )",
            f"mv -f -T -- {partial} {target}",
        ]
    )


# The board's mount-table check, an awk program (POSIX awk, its items ended by `;`, run with
# LC_ALL=C: bytes) over `MOUNTINFO`. Fields are split at each single space, as the kernel writes
# them: the default FS (`" "`) also splits at tabs, and busybox awk at CR, VT and FF too, which
# the kernel leaves unescaped in a path. It decodes each line's mount point (field 5) as
# `_mount_point` does and prints `mount` when one is the folder in `$sima_demo_target` or lies
# below it, `bad` for a line it cannot read, and `ok` only when it read at least one line and
# found neither. An empty target matches every mount point, so it is refused too.
BOARD_MOUNTS_AWK = " ".join(
    [
        "function decode(s,  out, i, code) {",
        'out = "";',
        r'while ((i = index(s, "\\")) > 0) {',
        "code = substr(s, i + 1, 3); out = out substr(s, 1, i - 1);",
        'if (code == "040") { out = out " " }',
        r'else if (code == "011") { out = out "\t" }',
        r'else if (code == "012") { out = out "\n" }',
        r'else if (code == "134") { out = out "\\" }',
        "else { bad = 1 };",
        "s = substr(s, i + 4)",
        "};",
        "return out s",
        "};",
        'BEGIN { FS = "[ ]"; t = ENVIRON["sima_demo_target"]; n = length(t) };',
        'NF < 5 || $5 == "" { bad = 1; exit };',
        "{ m = decode($5); if (bad) { exit };",
        'if (m == t || substr(m, 1, n + 1) == t "/") { found = 1; exit } };',
        'END { if (bad) { print "bad" } else if (found) { print "mount" }',
        'else if (NR > 0) { print "ok" } }',
    ]
)


def board_delete_command(path: str, root: str, *, home: str) -> str:
    """A POSIX shell command that deletes `path` on the board, only if the board agrees.

    `path` and `root` get the same string checks as in `check_delete_path`, with `home` the board
    user's home folder. On the board the command does nothing if `path` does not exist, and
    deletes it only after all of these succeeded: `path` is not a symlink, its parent folder
    resolves to exactly its own name (no symlink anywhere above it), `$HOME` is an absolute path
    that resolves to a folder below `/`, `root` resolves to one too, and

    - no folder from the resolved `$HOME` up to `/` is the same folder (`-ef`: device and inode)
      as `path` or as `root`: this sees through symlinks and through bind mounts, which no
      comparison of paths can. A shell whose `test` cannot tell (`[ / -ef / ]` fails) deletes
      nothing;
    - the board's mount table (`MOUNTINFO`, read with awk) lists no mount point at `path` or below
      it. In that branch `path` is its own resolved form: it is no symlink and its parent
      resolves to its own name. A table that cannot be read, or an awk that fails, deletes
      nothing;
    - one `find` (GNU: `-xdev`, `-samefile`, `-printf`, `-quit`) over the tree at `path`, on its
      own filesystem, finds none of those folders but `/` (no bind mount of them inside it) and
      `path` and its folders on one device only (no mount point inside it). Not its other files:
      on an overlay filesystem (a board's root) a file reports the device of the layer it lies
      in, a folder the overlay's; a file that is a mount point is in the mount table. A `find`
      or `sort` that fails deletes nothing.
      `rm` then also stays on that filesystem (`--one-file-system`);
    - neither `$HOME` nor its resolved form is `path` or inside it, and neither is `root` (once
      resolved) or inside it.

    `cd` runs with an empty `CDPATH`, so it prints nothing a comparison could trip over. Anything
    else, including a test that errors, ends in a refusal on stderr and a failing exit status.
    """
    parts, root_parts = _checked_parts(path, root, home)
    normalised, root = _join(parts), _join(root_parts)
    target = shlex.quote(normalised)
    quoted_root = shlex.quote(root)

    def refuse(reason: str) -> str:
        return refusal(f"sima-demo: refusing to delete {normalised} on the board: {reason}")

    contains_home = refuse("it is or contains $HOME")
    same_as_home = refuse("it is or contains $HOME (the same folder under another path)")
    root_same = refuse(
        f"its root {root} is $HOME or a folder above it (the same folder under another path)"
    )
    in_root = '"${sima_demo_root%/}"/*'
    home_in_root = refuse(f"its root {root} resolves to $HOME or a folder above it")
    # From the resolved home up to `/`, each folder compared by device and inode with the path
    # and the root; the first match is kept. Each turn shortens `sima_demo_up` or empties it.
    # The walk also gathers find's tests: `-samefile` for each of those folders but `/`, joined
    # with `-o`, as the positional parameters.
    walk = (
        'sima_demo_seen=; sima_demo_up="$sima_demo_home"; set --; '
        'while [ -n "$sima_demo_up" ] && [ -z "$sima_demo_seen" ]; do '
        f'if [ "$sima_demo_up" -ef {target} ]; then sima_demo_seen=path; '
        f'elif [ "$sima_demo_up" -ef {quoted_root} ]; then sima_demo_seen=root; fi; '
        'case "$sima_demo_up" in /) ;; *) if [ "$#" -gt 0 ]; then set -- "$@" -o; fi; '
        'set -- "$@" -samefile "$sima_demo_up";; esac; '
        'case "$sima_demo_up" in /) sima_demo_up=;; '
        '*/?*) sima_demo_up="${sima_demo_up%/*}"; sima_demo_up="${sima_demo_up:-/}";; '
        "*) sima_demo_up=;; esac; done; "
    )
    # Last, one find over the tree at the path, on its own filesystem: `home` when it holds one
    # of those folders (a bind mount of $HOME or above it), else the device of the path and of
    # each folder, which `-xdev` still gives for a mount point itself (not of the other files:
    # an overlay's differ, see above). `sort -u` leaves one line per device, so
    # anything but one device number is a mount inside (a newline is no digit). A find that
    # fails (or lacks -samefile or -printf) adds `failed`; no output at all (no sort) fails too.
    holds_home = refuse("the folder holds $HOME under another path (a bind mount): not deleting")
    mount_inside = refuse("a mount point lies inside it: not deleting")
    find_failed = refuse(
        "it could not be searched for $HOME and mounts (find failed): not deleting"
    )
    find_and_delete = (
        f'sima_demo_found="$({{ find {target} -xdev \\( \\( "$@" \\) -printf \'home\\n\' -quit '
        f"\\) -o \\( -type d -o -samefile {target} \\) -printf '%D\\n' 2>/dev/null "
        f'|| echo failed; }} | sort -u)"; '
        f'case "$sima_demo_found" in "") {find_failed};; *failed*) {find_failed};; '
        f"*home*) {holds_home};; *[!0-9]*) {mount_inside};; "
        f"*) rm -rf --one-file-system -- {target};; esac"
    )
    # Before the find: the mount table, which sees a bind mount from the same filesystem that
    # neither find's device numbers nor `rm --one-file-system` can. Only `ok` goes on; an awk
    # that fails or is missing adds `failed`.
    mounts_unread = refuse(f"its mounts could not be read ({MOUNTINFO}): not deleting")
    delete = (
        f'sima_demo_mounts="$(sima_demo_target={target} LC_ALL=C awk '
        f'{shlex.quote(BOARD_MOUNTS_AWK)} {MOUNTINFO} 2>/dev/null || echo failed)"; '
        f'case "$sima_demo_mounts" in ok) {find_and_delete};; mount) {mount_inside};; '
        f"*) {mounts_unread};; esac"
    )
    return (
        f"if [ ! -e {target} ] && [ ! -L {target} ]; then true; "
        f"elif [ ! -L {target} ] "
        f"&& {real_folder_test(normalised.rsplit('/', 1)[0])} "
        f'&& case "$HOME" in /*) true;; *) false;; esac; then '
        f'sima_demo_home="$(CDPATH= cd -P "$HOME" 2>/dev/null && pwd -P)"; '
        f'sima_demo_root="$(CDPATH= cd -P {quoted_root} 2>/dev/null && pwd -P)"; '
        f'case "$sima_demo_root/" in /?*/) if [ / -ef / ]; then {walk}'
        f'case "$sima_demo_seen" in path) {same_as_home};; root) {root_same};; '
        f'*) case "$HOME/" in {target}/*) {contains_home};; '
        f'*) case "$sima_demo_home/" in {target}/*) {contains_home};; '
        f'/?*/) case "$sima_demo_home/" in {in_root}) {home_in_root};; '
        f'*) case "$HOME/" in {in_root}) {home_in_root};; '
        f"*) {delete};; esac;; esac;; "
        f"*) {refuse('$HOME does not resolve to a folder below /')};; esac;; esac;; esac; "
        f"else {refuse('this shell cannot compare folders (test -ef): not deleting')}; fi;; "
        f"*) {refuse(f'its root {root} does not resolve to a folder below /')};; esac; "
        f"else {refuse('it or a folder above it is a symlink, or $HOME is not absolute')}; fi"
    )


def board_remove_files_command(
    folder: str, names: Iterable[str], root: str, *, home: str, place: Place = ON_THE_BOARD
) -> str:
    """A POSIX shell command that removes the single files `<folder>/<name>` on the board, each
    of `names`, with `rm -f` (which removes no folder, and nothing a symlink points to), only
    once `folder` resolves to exactly itself (no symlink in or above it); else a refusal that
    fails. A file that is not there is no failure; a folder at one of the names is refused,
    naming it, before anything is removed. Its refusals say where it runs: `place`.

    `folder` gets the string checks of `check_board_path` against `root` (strictly inside it,
    with `home` the board user's home), and each name must be one file name: not empty, `.` or
    `..`, without `/` or a NUL byte; at least one is given. Else UnsafeDelete, before any text is
    made. A name may start with `-` (a part's name may): every path `rm` gets is absolute and
    follows `--`, so none reads as an option."""
    checked = check_board_path(folder, root, home=home)
    if isinstance(names, str):
        raise UnsafeDelete(f"refusing to remove files in {checked!r}: no list of names ({names!r})")
    names = list(names)  # a generator is read once, here: what is checked is what is removed
    if not names:
        raise UnsafeDelete(f"refusing to remove files in {checked!r}: no list of names ({names!r})")
    for name in names:
        if not isinstance(name, str) or name in ("", ".", "..") or "/" in name or "\0" in name:
            raise UnsafeDelete(
                f"refusing to remove files in {checked!r}: {name!r} is not one file name"
            )
    paths = [f"{checked}/{name}" for name in names]
    no_folders = " && ".join(_no_folder(path) for path in paths)
    files = " ".join(shlex.quote(path) for path in paths)
    refused = refusal(
        f"sima-demo: refusing to remove files in {checked} {place.where}: it is a symlink or "
        "inside one"
    )
    return (
        f"if {real_folder_test(checked)}; then {no_folders} && rm -f -- {files}; else {refused}; fi"
    )


ROTATED = ".1"  # beside a file `board_rotate_file_command` starts anew: the one before


def board_rotate_file_command(
    path: str, root: str, *, home: str, place: Place = ON_THE_BOARD
) -> str:
    """A POSIX shell command that moves the file `path` to `<path>.1`, replacing an older one, so
    that what writes `path` next starts it anew. `path` must be no symlink (a writer would follow
    it) and no folder, else a refusal that fails before anything moves. `<path>.1` goes first,
    with `board_remove_files_command` (`rm -f`, only once the folder holding them resolves to
    exactly itself; a folder there is refused), then `path`, when it is there, moves with
    `mv -f -T` (a rename within that folder, which never writes through a symlink). Its
    refusals say where it runs: `place`.

    The folder holding `path` gets the string checks of `board_remove_files_command` against
    `root` (strictly inside it, with `home` the board user's home), and the names its name
    checks; else UnsafeDelete, before any text is made."""
    path = check_board_path(path, root, home=home)
    folder, name = posixpath.split(path)
    remove = board_remove_files_command(folder, [f"{name}{ROTATED}"], root, home=home, place=place)
    q = shlex.quote(path)
    rotated = shlex.quote(f"{path}{ROTATED}")
    return " && ".join(
        [
            no_symlink(path),
            _no_folder(path),
            remove,
            f"{{ [ ! -e {q} ] || mv -f -T -- {q} {rotated}; }}",
        ]
    )


def _no_folder(path: str) -> str:
    """A board command: `path` is no folder, else a refusal that fails. A symlink to a folder
    passes: `rm -f` removes the link, never the folder."""
    q = shlex.quote(path)
    refused = refusal(f"sima-demo: {path} is a folder, not a file: remove it")
    return f"{{ [ ! -d {q} ] || [ -L {q} ] || {{ {refused}; }}; }}"


def paths_meet(a: str, b: str) -> bool:
    """`a` and `b` (normalised) are the same path, or one lies inside the other."""
    return a == b or a.startswith(f"{b}/") or b.startswith(f"{a}/")


def swap_command(new: str, out: str, old: str, root: str, *, home: str) -> str:
    """A POSIX shell command that puts the folder `new`, complete, in place of `out` on the
    board: a stale `old` (left by a stopped swap) is deleted first, `out` (when there) moves to
    `old`, `new` moves to `out`, and `old` is deleted, both deletes `board_delete_command`'s.
    Each step runs only after the one before it succeeded, so a swap stopped anywhere leaves
    `out` or `old` whole.

    `new`, `out` and `old` get the string checks of `check_board_path` against `root` (with
    `home` the board user's home), and none of them may be or lie inside another; else
    UnsafeDelete, before any text is made. On the board, nothing moves unless the folders that
    hold them resolve to exactly themselves (no symlink in or above them, which a move would
    follow out of the root), and nothing moves when `out` is a symlink: moved to `old`, it
    would stay there, as the guarded delete refuses a symlink. Run it only once `new` is
    complete: a `new` that is missing leaves `out` at `old`, which the next swap deletes."""
    new, out, old = (check_board_path(path, root, home=home) for path in (new, out, old))
    for first, second in ((new, out), (new, old), (out, old)):
        if paths_meet(first, second):
            raise UnsafeDelete(
                f"refusing to swap {new!r} in for {out!r} (old: {old!r}): {first!r} is or lies "
                f"in {second!r}, or holds it"
            )
    parents = dict.fromkeys(path.rsplit("/", 1)[0] for path in (new, out, old))
    real = " && ".join(real_folder_test(parent) for parent in parents)
    delete_old = board_delete_command(old, root, home=home)
    above = refusal(
        f"sima-demo: refusing to swap {new} in for {out} on the board: a folder above them is "
        "a symlink: nothing moved"
    )
    linked = refusal(
        f"sima-demo: refusing to swap {new} in for {out} on the board: {out} is a symlink: "
        "nothing moved"
    )
    new, out, old = shlex.quote(new), shlex.quote(out), shlex.quote(old)
    return (
        f"if {real}; then if [ -L {out} ]; then {linked}; else {delete_old} && "
        f"if [ -e {out} ]; then mv -- {out} {old}; fi && mv -- {new} {out} && {delete_old}; fi; "
        f"else {above}; fi"
    )
