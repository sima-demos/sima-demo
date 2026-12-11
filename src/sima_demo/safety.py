"""The one way the library deletes a computed path: strictly inside a checked root, or not at all.

On the host the remover is `shutil.rmtree`; on the board it runs `board_delete_command` over ssh,
which repeats the symlink checks there. No other module deletes a path it computed.
"""

from __future__ import annotations

import os
import shlex
from collections.abc import Callable

MIN_ROOT_DEPTH = 2  # a root has at least this many folders below `/`: /home/x, never /home


class UnsafeDelete(Exception):
    """A delete was refused; the message says which path and why."""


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


def _is_inside(parts: list[str], root_parts: list[str]) -> bool:
    return len(parts) > len(root_parts) and parts[: len(root_parts)] == root_parts


def _check_root(root: str, homes: list[str]) -> list[str]:
    """The root's folders, when it is deep enough and is neither a home folder nor above one."""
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


def check_delete_path(path: str, root: str, *, home: str) -> str:
    """`path` normalised, when it is safe to delete: strictly inside `root`, no symlink on the way.

    `home` is the home folder on the side that deletes (the host user's or the board user's); a
    root that is it or contains it is refused. Symlinks are checked where the path exists on this
    machine: neither the root nor anything from it down to the path may be one, and the root,
    resolved, must pass the root checks too. A board path does not exist on the host, so the board
    repeats the symlink checks (`board_delete_command`).
    """
    homes = [home]
    root_parts = _check_root(root, homes)
    parts = _parts(path, "path")
    if not _is_inside(parts, root_parts):
        raise UnsafeDelete(f"refusing to delete {path!r}: not strictly inside {root!r}")
    for depth in range(len(root_parts), len(parts) + 1):
        prefix = _join(parts[:depth])
        if os.path.islink(prefix):
            raise UnsafeDelete(f"refusing to delete {path!r}: {prefix!r} is a symlink")
    _check_root(os.path.realpath(_join(root_parts)), [home, os.path.realpath(home)])
    return _join(parts)


def guarded_delete(path: str, root: str, remover: Callable[[str], None], *, home: str) -> None:
    """Hand `remover` the normalised `path`, only if `check_delete_path` accepts it."""
    remover(check_delete_path(path, root, home=home))


def board_delete_command(path: str, root: str) -> str:
    """A POSIX shell command that deletes `path` on the board, if the board agrees it is safe.

    `path` must be one `check_delete_path` returned for `root`. On the board the command does
    nothing if `path` does not exist, and refuses a symlink at `path`, a folder above it that
    resolves anywhere but its own name (a symlink in the root or between it and the path), and a
    `path` that is or contains the board user's `$HOME`.
    """
    root_parts = _parts(root, "root")
    parts = _parts(path, "path")
    if _join(parts) != path or not _is_inside(parts, root_parts):
        raise UnsafeDelete(f"refusing to delete {path!r}: not a checked path inside {root!r}")
    target = shlex.quote(path)
    parent = shlex.quote(_join(parts[:-1]))

    def refuse(reason: str) -> str:
        message = shlex.quote(f"sima-demo: refusing to delete {path} on the board: {reason}")
        return f"printf '%s\\n' {message} >&2; false"

    return (
        f"if [ -L {target} ]; then {refuse('it is a symlink')}; "
        f"elif [ ! -e {target} ]; then true; "
        f'elif [ "$(cd -P {parent} && pwd -P)" != {parent} ]; then '
        f"{refuse('a folder above it is a symlink or cannot be entered')}; "
        f'else case "$HOME/" in {target}/*) {refuse("it is or contains $HOME")};; '
        f"*) rm -rf -- {target};; esac; fi"
    )
