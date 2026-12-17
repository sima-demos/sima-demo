"""A ready-made step for files the demo renders on the board (env files, configs): each one as
the demo's function gives it now, written only when it differs, and the files that must not exist
removed.

The step's folder is a board path as `board_tree` takes it: relative, in the demo's board
folder's `trees`, or absolute, strictly inside one of the demo's `board_folders`. A relative one
needs the demo's folder on the board: not with a checkout the board sees over nfs. The check
reads every file's state with one board command (`Remote.run_script`): its sha256, missing, or
something else (a folder, a symlink), each compared on the host with the sha256 of what the demo
renders. The fix writes each missing or outdated file whole with `board_write_file_command` (its
folders made below the root, each checked to resolve to exactly itself) and removes each file
that must not exist with `board_remove_files_command` (`rm -f`, once its folder resolves to
exactly itself). No other path is written or removed, and no path is used before the demo's
paths and the folder passed their checks on strings.
"""

from __future__ import annotations

import hashlib
import posixpath
import shlex
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from sima_demo.context import demo_code
from sima_demo.safety import (
    PARTIAL,
    UnsafeDelete,
    board_remove_files_command,
    board_write_file_command,
    paths_meet,
    real_folder_test,
    refusal,
)
from sima_demo.steps import Problem, Step, StepFailed, in_up_value
from sima_demo.steps._files import SHA256
from sima_demo.steps.trees import (
    NAME,
    NFS,
    BoardFolder,
    _folders_used,
    _normal,
    demo_board_path,
    given_board_path,
)

if TYPE_CHECKING:
    from sima_demo.context import Context

KIND = "board_files"
MISSING = "missing"  # the check's answer for a file that is not there
OTHER = "other"  # for anything there but a regular file: a folder, a symlink, a device

Files = Callable[["Context"], Mapping[str, "str | None"]]


def file_path(path: object) -> str:
    """`path`, when it names a file below the step's folder: relative, each of its parts a file
    name (not empty, `.` or `..`, not starting with `-`, without a NUL byte or a line break),
    and not ending in `.partial`, the name of a write's partial file; else ValueError."""
    parts = path.split("/") if isinstance(path, str) else [""]
    for part in parts:
        if part in ("", ".", "..") or part.startswith("-") or any(c in part for c in "\0\n\r"):
            raise ValueError(
                f"{path!r} is not a file path relative to the step's folder (file names joined "
                "by '/', none empty, '.' or '..' or starting with '-')"
            )
    if path.endswith(PARTIAL):
        raise ValueError(f"{path!r} ends in {PARTIAL}, which the files' writes use")
    return path


def checked_files(given: object) -> dict[str, str | None]:
    """`given`, when it maps at least one file path (`file_path`) to text that UTF-8 can encode
    or to None, and no path is the folder of another; else ValueError."""
    if not isinstance(given, Mapping):
        raise ValueError(
            "the files are a mapping of paths relative to the step's folder to their content "
            f"(or None: it must not exist), not a {type(given).__name__}"
        )
    if not given:
        raise ValueError("no files: give at least one")
    files: dict[str, str | None] = {}
    for path, content in given.items():
        file_path(path)
        if content is not None:
            if not isinstance(content, str):
                raise ValueError(
                    f"the content of {path!r} is text or None, not a {type(content).__name__}"
                )
            try:
                content.encode()
            except UnicodeEncodeError as error:
                raise ValueError(f"the content of {path!r} is no UTF-8 text: {error}") from error
        files[path] = content
    for path in files:
        parts = path.split("/")
        for depth in range(1, len(parts)):
            if (folder := "/".join(parts[:depth])) in files:
                raise ValueError(f"{folder!r} is a file and the folder of {path!r} at once")
    return files


def _sha256(content: str) -> str:
    return hashlib.sha256(content.encode()).hexdigest()


def _state_command(path: str) -> str:
    """A board command that prints the state of the file `path`: its sha256, `OTHER` for a
    symlink or anything but a regular file, `MISSING` when nothing is there. It only reads."""
    q = shlex.quote(path)
    return (
        f"if [ -L {q} ]; then echo {OTHER}; "
        f'elif [ -f {q} ]; then sima_demo_sum="$(sha256sum < {q})" '
        f"&& printf '%s\\n' \"${{sima_demo_sum%% *}}\"; "
        f"elif [ -e {q} ]; then echo {OTHER}; else echo {MISSING}; fi"
    )


def check_script(name: str, folder: str, paths: Sequence[str]) -> str:
    """The check's board script: refuses when `folder`, or a folder between it and one of the
    `paths` (relative to it), is there but does not resolve to exactly itself (a symlink in or
    above it); else prints each path's state (`_state_command`), one line each, in their order.
    It only reads."""
    folders = [folder]
    for path in paths:
        parts = path.split("/")[:-1]
        folders += [posixpath.join(folder, *parts[:depth]) for depth in range(1, len(parts) + 1)]
    real = []
    for below in dict.fromkeys(folders):
        q = shlex.quote(below)
        linked = refusal(
            f"sima-demo: {below} on the board is a symlink or inside one: {KIND} does not read "
            "or write through it; make it a real folder"
        )
        real.append(
            f"{{ {{ [ ! -d {q} ] && [ ! -L {q} ]; }} || {real_folder_test(below)} || "
            f"{{ {linked}; }}; }}"
        )
    states = [_state_command(f"{folder}/{path}") for path in paths]
    return f"# {KIND} {name}\n" + " && ".join([*real, *states])


@dataclass
class Changes:
    """What differs on the board, by path relative to the step's folder: files that are not
    there, files that differ from what the demo renders (or are no regular file), and files
    left over that must not exist."""

    missing: list[str] = field(default_factory=list)
    outdated: list[str] = field(default_factory=list)
    leftover: list[str] = field(default_factory=list)

    def __bool__(self) -> bool:
        return bool(self.missing or self.outdated or self.leftover)

    def describe(self) -> str:
        said = [
            f"{what} {', '.join(paths)}"
            for what, paths in (
                ("missing", self.missing),
                ("outdated", self.outdated),
                ("left over", self.leftover),
            )
            if paths
        ]
        return "; ".join(said) + (" (which must not exist)" if self.leftover else "")


def changes(files: Mapping[str, str | None], states: Mapping[str, str]) -> Changes:
    """What differs between the `files` the demo renders and their `states` on the board."""
    found = Changes()
    for path, content in files.items():
        state = states[path]
        if content is None:
            if state != MISSING:
                found.leftover.append(path)
        elif state == MISSING:
            found.missing.append(path)
        elif state != _sha256(content):
            found.outdated.append(path)
    return found


class _BoardFiles:
    kind = KIND
    fixable = True
    optional = False

    def __init__(
        self, name: str, folder: str, files: Files, readme: str, role: str | None, in_up: str
    ):
        if not (isinstance(name, str) and NAME.fullmatch(name)):
            raise ValueError(f"{name!r} is not a step name (one folder name)")
        if not callable(files):
            raise ValueError(
                f"the files of {name!r} are a function of the context giving a mapping of "
                f"paths to contents, not {files!r}"
            )
        self.name = name
        self.board_path = given_board_path(folder)
        self.files = files
        self.readme = readme
        self.role = role
        self.in_up = in_up_value(name, in_up)

    def _resolved(self, ctx: Context) -> tuple[str, str, dict[str, str | None]]:
        """The folder on the board, the root it lies in and the files the demo renders, each
        checked before the step asks the board anything (the files first, before even its
        home); else StepFailed."""
        with demo_code(f"files of {self.name}"):
            given = self.files(ctx)
        try:
            files = checked_files(given)
        except ValueError as error:
            raise StepFailed(f"the files of {self.name}: {error}") from error
        if ctx.mode == "nfs" and not self.board_path.startswith("/"):
            raise StepFailed(NFS.format(kind=KIND))
        try:
            out, root = demo_board_path(ctx, self.board_path)
        except UnsafeDelete as error:
            raise StepFailed(str(error)) from error
        return out, root, files

    def _changes(self, ctx: Context, out: str, files: dict[str, str | None]) -> Changes:
        """What differs on the board, read with one board command."""
        script = check_script(self.name, out, list(files))
        answer = ctx.remote.run_script(script).stdout.splitlines()
        if len(answer) != len(files) or not all(
            state in (MISSING, OTHER) or SHA256.fullmatch(state) for state in answer
        ):
            raise StepFailed(
                f"the board's answer about the files of {self.name} in {out} could not be "
                f"read: {answer!r}"
            )
        return changes(files, dict(zip(files, answer, strict=True)))

    def check(self, ctx: Context) -> Problem | None:
        out, _, files = self._resolved(ctx)
        found = self._changes(ctx, out, files)
        if not found:
            return None
        state = "outdated" if found.outdated or found.leftover else MISSING
        return Problem(
            f"{out} on the board is not as the demo renders it: {found.describe()}",
            self.readme,
            state=state,
        )

    def fix(self, ctx: Context) -> None:
        out, root, files = self._resolved(ctx)
        found = self._changes(ctx, out, files)
        home = ctx.remote.home()
        writes = [
            (f"{out}/{path}", files[path])
            for path in files
            if path in found.missing or path in found.outdated
        ]
        leftovers: dict[str, list[str]] = {}
        for path in found.leftover:
            folder, name = posixpath.split(f"{out}/{path}")
            leftovers.setdefault(folder, []).append(name)
        # every command made, and so every path checked, before the first one runs
        write_commands = [
            (path, board_write_file_command(path, root, home=home, content_on_stdin=True), content)
            for path, content in writes
        ]
        remove_commands = [
            (folder, names, board_remove_files_command(folder, names, root, home=home))
            for folder, names in leftovers.items()
        ]
        for path, command, content in write_commands:
            ctx.say(f"  writing {path}")
            ctx.remote.run(command, input=content.encode())
        for folder, names, command in remove_commands:
            ctx.say(f"  removing {', '.join(f'{folder}/{name}' for name in names)}")
            ctx.remote.run(command)

    def detail(self, ctx: Context) -> str:
        out, _, files = self._resolved(ctx)
        written = [path for path, content in files.items() if content is not None]
        return f"{out}: {', '.join(written) or 'no files'}"


def board_files(
    name: str,
    folder: str,
    files: Files,
    *,
    readme: str,
    role: str | None = None,
    in_up: str = "fix",
):
    """The files the demo renders are in `folder` on the board, exactly as rendered.

    `files(ctx)` maps paths relative to `folder` (file names joined by `/`: no `..`, no `/` at
    the start) to each file's content, text, or to None for a file that must not exist (one an
    option turned off). `folder` is a board path as `board_tree` takes it: relative to the
    demo's board folder's `trees` (`<ctx.layout.root>/trees/<folder>`, which needs the demo's
    folder on the board: not with a checkout the board sees over nfs), or absolute, strictly
    inside one of the demo's `board_folders`. A folder that meets a board folder step's
    (`board_tree`, `debs_unpacked`, `tarballs_unpacked`, `colcon_build`) is refused when the Demo
    is made (`check_board_files`).

    The step is OK when every file is there with its content and none that must not exist is;
    one board command reads them all, and a problem names each missing, outdated and left-over
    file. The fix writes each missing or outdated file whole, and only those, and removes each
    one left over (`rm -f`: never a folder). A folder of the step that is a symlink, or lies in
    one, is refused on the board. `up` fixes it too unless `in_up="check"`. Its problems point
    to the README section `readme`; `role` is the role whose board it writes on (default: the
    first).
    """
    return _BoardFiles(name, folder, files, readme, role, in_up)


def check_board_files(steps: Sequence[Step], first_role: str) -> None:
    """ValueError naming both steps when a `board_files` step's folder and a board folder
    step's (`board_tree`, `debs_unpacked`, `tarballs_unpacked`, `colcon_build`) for the same
    role's board meet: one's folder is, lies in or holds the other's (or its `.new` or `.old`),
    so a swap would replace the files, or the files would land in a folder a step fills.
    Relative folders are compared with relative ones, absolute with absolute."""
    folders = [step for step in steps if isinstance(step, BoardFolder)]
    for files in (step for step in steps if isinstance(step, _BoardFiles)):
        for other in folders:
            if (files.role or first_role) != (other.role or first_role):
                continue
            if files.board_path.startswith("/") != other.board_path.startswith("/"):
                continue
            mine = _normal(files.board_path)
            if any(paths_meet(mine, used) for used in _folders_used(other.board_path)):
                raise ValueError(
                    f"the {KIND} step {files.name!r} and the {other.kind} step {other.name!r} "
                    f"use the same folders on the board ({files.board_path!r} and "
                    f"{other.board_path!r}, with its .new and .old): give them board paths apart"
                )
