"""The one way the library deletes a computed path: strictly inside a checked root, or not at all.

On the host, `guarded_delete` checks the path (`check_delete_path`, which also looks for symlinks
on the host) and hands it to the remover, `shutil.rmtree`. On the board, the command from
`board_delete_command` is run over ssh: the same path checks, then the symlink and home checks
again on the board itself. No other module deletes a path it computed.
"""

from __future__ import annotations

import os
import shlex
from collections.abc import Callable, Sequence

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


def guarded_delete(path: str, root: str, remover: Callable[[str], None], *, home: str) -> None:
    """Hand `remover` the normalised `path`, only if `check_delete_path` accepts it."""
    remover(check_delete_path(path, root, home=home))


def check_board_path(path: str, root: str, *, home: str) -> str:
    """`path` normalised, when it passes `board_delete_command`'s checks on strings."""
    parts, _ = _checked_parts(path, root, home)
    return _join(parts)


def board_delete_command(path: str, root: str, *, home: str) -> str:
    """A POSIX shell command that deletes `path` on the board, only if the board agrees.

    `path` and `root` get the same string checks as in `check_delete_path`, with `home` the board
    user's home folder. On the board the command does nothing if `path` does not exist, and
    deletes it only after all of these succeeded: `path` is not a symlink, its parent folder
    resolves to exactly its own name (no symlink anywhere above it), `$HOME` is an absolute path
    that resolves, and neither `$HOME` nor its resolved form is `path` or inside it. `cd` runs
    with an empty `CDPATH`, so it prints nothing a comparison could trip over. Anything else,
    including a test that errors, ends in a refusal on stderr and a failing exit status.
    """
    parts, _ = _checked_parts(path, root, home)
    normalised = _join(parts)
    target = shlex.quote(normalised)
    parent = shlex.quote(_join(parts[:-1]))

    def refuse(reason: str) -> str:
        message = shlex.quote(f"sima-demo: refusing to delete {normalised} on the board: {reason}")
        return f"printf '%s\\n' {message} >&2; false"

    contains_home = refuse("it is or contains $HOME")
    return (
        f"if [ ! -e {target} ] && [ ! -L {target} ]; then true; "
        f"elif [ ! -L {target} ] "
        f'&& [ "$(CDPATH= cd -P {parent} 2>/dev/null && pwd -P)" = {parent} ] '
        f'&& case "$HOME" in /*) true;; *) false;; esac; then '
        f'case "$HOME/" in {target}/*) {contains_home};; '
        f'*) case "$(CDPATH= cd -P "$HOME" 2>/dev/null && pwd -P)/" in '
        f"{target}/*) {contains_home};; "
        f"/?*/) rm -rf -- {target};; "
        f"*) {refuse('$HOME does not resolve to a folder below /')};; esac;; esac; "
        f"else {refuse('it or a folder above it is a symlink, or $HOME is not absolute')}; fi"
    )
