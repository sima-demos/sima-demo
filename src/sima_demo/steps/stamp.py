"""Stamped outputs: an output records what it was built from.

A step gives the inputs of an output (files, trees, strings); `inputs_hash` turns them into one
value, and a stamp keeps that value in a sidecar file on the host (`HostStamp`) or on the board
(`BoardStamp`). The output is up to date when the stamp equals the inputs' hash. A fix builds the
new output beside the old one (in `<out>.tmp`) and puts it in place with `swap_in` (on the
board: `board_swap_command`), so an interrupted build or swap leaves the old output (or
`<out>.old`) usable.

Two ways to hash inputs, for different inputs. `tree_hash` is for a whole tree (paths, modes,
contents, symlinks by target). `hash_files` is for a chosen set of files (paths relative to a
folder and contents, missing files left out); its entry format `<relative path>\0<sha256>\n` is
frozen, because the hash files of already built checkouts hold values made with it. `inputs_hash`
mixes named inputs of either kind with text.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shlex
import stat
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING

from sima_demo.safety import (
    UnsafeBoardPath,
    UnsafeDelete,
    board_remove_files_command,
    board_write_file_command,
    check_board_path,
    choose_delete_root,
    host_partial,
    swap_command,
    write_replacing,
)

if TYPE_CHECKING:
    from sima_demo.context import Context

CHUNK = 1 << 20
SHA256 = re.compile(r"[0-9a-f]{64}")
Rename = Callable[[Path, Path], None]
OLD = ".old"  # swap_in's suffix for the output it replaces, until that is deleted


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        while chunk := file.read(CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def hash_files(folder: Path, paths: Iterable[Path]) -> str:
    """One hash of the files' paths (inside `folder`) and contents; missing files are left out."""
    digest = hashlib.sha256()
    for path in sorted({path for path in paths if path.is_file()}):
        entry = f"{path.relative_to(folder).as_posix()}\0{sha256_of(path)}\n"
        digest.update(entry.encode("utf-8", errors="surrogateescape"))
    return digest.hexdigest()


def tree_hash(root: Path, *, skip: Sequence[str] = ("__pycache__",)) -> str:
    """One sha256 over the sorted relative paths, the file modes and the contents of the tree at
    `root`. A symlink counts by its target text and is never followed. An entry whose name is in
    `skip` (a folder with everything in it, or a file) is left out."""
    entries: list[str] = []

    def walk(folder: Path, prefix: str) -> None:
        for entry in sorted(os.scandir(folder), key=lambda entry: entry.name):
            if entry.name in skip:
                continue
            relative = f"{prefix}{entry.name}"
            info = entry.stat(follow_symlinks=False)
            if stat.S_ISLNK(info.st_mode):
                entries.append(f"link\0{relative}\0{os.readlink(entry.path)}")
            elif stat.S_ISDIR(info.st_mode):
                entries.append(f"dir\0{relative}")
                walk(Path(entry.path), f"{relative}/")
            else:
                mode = stat.S_IMODE(info.st_mode)
                entries.append(f"file\0{relative}\0{mode:o}\0{sha256_of(Path(entry.path))}")

    walk(root, "")
    digest = hashlib.sha256()
    for entry in entries:
        digest.update(entry.encode("utf-8", errors="surrogateescape") + b"\n")
    return digest.hexdigest()


def inputs_hash(inputs: Mapping[str, str | Path | Sequence[Path]]) -> str:
    """One sha256 over named inputs: a `str` counts as text, a `Path` as a file (its contents), a
    tree (by `tree_hash`) or a symlink (its target text, not followed), a sequence of `Path` as a
    file set (by `hash_files`, relative to the paths' common folder; missing files left out)."""
    described: dict[str, list[str]] = {}
    for name, value in inputs.items():
        if isinstance(value, Path):
            if value.is_symlink():
                described[name] = ["link", os.readlink(value)]
            elif value.is_dir():
                described[name] = ["tree", tree_hash(value)]
            else:
                described[name] = ["file", sha256_of(value)]
        elif isinstance(value, str):
            described[name] = ["text", value]
        else:
            paths = list(value)
            folder = (
                Path(os.path.commonpath([path.parent for path in paths])) if paths else Path("/")
            )
            described[name] = ["files", hash_files(folder, paths)]
    return hashlib.sha256(json.dumps(described, sort_keys=True).encode()).hexdigest()


class HostStamp:
    """The value an output was built from, kept in the file `path` on the host."""

    def __init__(self, path: Path):
        self.path = path

    def read(self) -> str | None:
        """The stamp, None when there is none."""
        return self.path.read_text().strip() if self.path.is_file() else None

    def clear(self, ctx: Context) -> None:
        """Delete the stamp and the partial file a cut-off `write` left, each by
        `ctx.delete_host_if_present` (only inside `ctx.host_roots`, never through a symlink), so
        the next `write` can make its own. A fix calls it before it builds: a failed build builds
        again."""
        for path in (self.path, Path(host_partial(str(self.path)))):
            ctx.delete_host_if_present(path)

    def write(self, value: str) -> None:
        """Replace the stamp (atomically: a reader sees the old or the new), by `write_replacing`:
        never through a symlink at the stamp or at its partial file. A partial file a cut-off
        write left is taken over (`clear` removes one too); one another write holds is refused."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        write_replacing(self.path, (value + "\n").encode())


def board_path(ctx: Context, path: str) -> tuple[str, str]:
    """`path` normalised and the root it lies in, when it lies strictly inside one of the
    context's `board_roots` by `board_delete_command`'s checks on strings; else UnsafeBoardPath."""
    home = ctx.remote.home()
    roots = ctx.board_roots
    try:
        root = choose_delete_root(path, roots, home=home)
        return check_board_path(path, root, home=home), root
    except UnsafeDelete as error:
        raise UnsafeBoardPath(
            f"refusing to use {path!r}: not inside {', '.join(roots)} ({error})"
        ) from error


class BoardStamp:
    """The value an output on the board was built from, kept in the file `path` there. The path
    must lie strictly inside one of the context's `board_roots`, as for a delete, and its
    `write` and `write_command` need it in a folder inside that root (`.stamps`, say), not in
    the root itself (`board_write_file_command`)."""

    def __init__(self, ctx: Context, path: str):
        self.ctx = ctx
        self.path = path

    def read(self) -> str | None:
        """The stamp, None when there is none."""
        path = shlex.quote(board_path(self.ctx, self.path)[0])
        result = self.ctx.remote.run(f"cat -- {path}", check=False)
        return result.stdout.strip() or None if result.returncode == 0 else None

    def write(self, value: str) -> None:
        """Replace the stamp (`board_write_file_command`: a partial file moved over it, its
        folder made below its root when missing); the value goes on stdin."""
        command = self._write(content_on_stdin=True)
        self.ctx.remote.run(command, input=f"{value}\n".encode())

    def write_command(self, value: str) -> str:
        """The board command that replaces the stamp with `value` (a hash: hex digits), for a
        board script that writes it itself."""
        if not SHA256.fullmatch(value):
            raise ValueError(f"a board stamp is a sha256 in hex digits, not {value!r}")
        return self._write(printf_value=value)

    def remove_command(self) -> str:
        """The board command that removes the stamp, for a board script that writes it again
        later: a single file (`board_remove_files_command`: `rm -f`, once its folder resolves to
        exactly itself); nothing when its folder is not there."""
        path, root = board_path(self.ctx, self.path)
        stamp = PurePosixPath(path)
        folder = str(stamp.parent)
        remove = board_remove_files_command(folder, [stamp.name], root, home=self.ctx.remote.home())
        q = shlex.quote(folder)
        return f"{{ {{ [ ! -e {q} ] && [ ! -L {q} ]; }} || {remove}; }}"

    def _write(self, *, content_on_stdin: bool = False, printf_value: str | None = None) -> str:
        """`board_write_file_command` for the stamp, in the root it lies in."""
        path, root = board_path(self.ctx, self.path)
        return board_write_file_command(
            path,
            root,
            home=self.ctx.remote.home(),
            content_on_stdin=content_on_stdin,
            printf_value=printf_value,
        )


def swap_in(ctx: Context, built: Path, out: Path, *, rename: Rename = os.rename) -> None:
    """Put `built` (made beside `out`, on the same filesystem) in place of `out`.

    The old `out` moves to `<out>.old` first and is deleted (`remove_leftover_old`: only inside
    a host root, never a symlink) once `built` is in place, so a swap stopped anywhere leaves
    `out` or `<out>.old` whole. A `<out>.old` left by a stopped swap is deleted first when `out`
    is there, and is the output when it is not. A stop between the two renames leaves only
    `<out>.old`: the next swap, or a manual rename back, restores it. A stop after them leaves
    `<out>.old` beside the new `out`: the step's check reports it (`leftover_old`) and its fix
    removes it (`remove_leftover_old`). `rename` is the test seam for the two renames.

    `<out>.old` must be a path the host may delete (inside `ctx.host_roots`, not a symlink or
    through one), also on a first swap: else UnsafeDelete before anything is moved.

    For a single file the board may be running, use `os.replace` as `cmake_cross` does: it never
    leaves a moment without the file."""
    old = _old(out)
    ctx._host_delete_path(old)  # refused before the first rename, not after it
    out.parent.mkdir(parents=True, exist_ok=True)
    if os.path.lexists(out):
        remove_leftover_old(ctx, out)
        rename(out, old)
    rename(built, out)
    remove_leftover_old(ctx, out)


def _old(out: Path) -> Path:
    """Where `swap_in` keeps the output it replaces: `<out>.old` beside `out`."""
    return out.with_name(f"{out.name}{OLD}")


def leftover_old(ctx: Context, out: Path) -> str | None:
    """What a check of a step that builds `out` with `swap_in` reports when a stopped swap left
    `<out>.old` (a full copy of the old output) beside a current `out`: `a leftover <out>.old
    from an interrupted setup (<size>)`, `<out>` relative to the checkout when it lies in it;
    None when there is none. Only looks (never through a symlink)."""
    old = _old(out)
    if not os.path.lexists(old):
        return None
    shown = old.relative_to(ctx.checkout) if old.is_relative_to(ctx.checkout) else old
    return f"a leftover {shown} from an interrupted setup ({_size(old) // 1_000_000} MB)"


def remove_leftover_old(ctx: Context, out: Path) -> None:
    """Delete the `<out>.old` a stopped `swap_in` left, leaving `out` as it is: by
    `ctx.delete_host_if_present` (only inside `ctx.host_roots`, never a symlink or through one;
    UnsafeDelete otherwise, also when nothing is there)."""
    ctx.delete_host_if_present(_old(out))


def _size(path: Path) -> int:
    """The bytes of the files at `path` (a file, or a folder with everything in it), as `lstat`
    has them: a symlink counts as itself, never followed."""
    if path.is_symlink() or not path.is_dir():
        return path.lstat().st_size
    total = 0
    for folder, _, files in os.walk(path):
        total += sum(os.lstat(os.path.join(folder, name)).st_size for name in files)
    return total


def board_swap_command(ctx: Context, new: str, out: str) -> str:
    """`swap_command` for the context's board: the board command that puts the folder `new`,
    complete, in place of `out`, by way of `<out>.old` (see `swap_command`).

    `new`, `out` and `<out>.old` must lie strictly inside one and the same of the context's
    `board_roots`, and neither `new` nor `out` inside the other; else UnsafeBoardPath, before
    any text is made."""
    new, new_root = board_path(ctx, new)
    out, root = board_path(ctx, out)
    old, old_root = board_path(ctx, f"{out}{OLD}")
    if not new_root == root == old_root:
        raise UnsafeBoardPath(
            f"refusing to swap {new!r} in for {out!r}: they lie in different roots "
            f"({new_root}, {root})"
        )
    try:
        return swap_command(new, out, old, root, home=ctx.remote.home())
    except UnsafeDelete as error:
        raise UnsafeBoardPath(str(error)) from error
