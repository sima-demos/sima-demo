"""A ready-made step for ROS 2: a colcon workspace built on the board when its inputs change.

`colcon_build` builds the packages in a board folder (`src`, usually in a `board_tree`) into a
workspace folder (`ws`) with `colcon build`, in place: colcon writes its `build`, `install` and
`log` there, and keeps what it built before (no `.new`, no swap; the workspace is never
deleted). Both are board paths as `board_tree` takes them, and the workspace is one of the
demo's board folders: it may not meet a board tree's, a sysroot's or another workspace's.

The stamp, `<demo's board folder>/.stamps/<name>.sha256`, is one hash of the stamps of the steps
named in `depends_on` (the board tree of its sources, the workspaces it builds on: board folder
steps of the same board listed before it, which `check_build_dependencies` makes sure of when
the Demo is made), of `extra_stamp(ctx)` (a value of the host's, such as a library version the
build depends on) and of the build command. The check reads every stamp and looks for
`<ws>/install/local_setup.bash` in one ssh call.

The fix runs the build as a long board command (`ctx.run_long`), named after the step. Its text
holds the stamp (and the extra stamp, as a comment line), so other inputs are another run; and
it owns everything from the stamp to the stamp: it removes the old stamp, makes the workspace's
folders (each checked to resolve to exactly itself), refuses missing sources, sources the setup
files and underlays with `.`, runs colcon in the workspace and writes the stamp last, only when
the build succeeded and the stamps it depends on are still those the fix read (checked before
the build and again before the stamp). So a run that a later setup collects or follows is
finished whole. Every path reaches the shell quoted, and package names only after a ROS package
name's rule.
"""

from __future__ import annotations

import re
import shlex
from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING

from sima_demo.context import demo_code
from sima_demo.safety import UnsafeDelete, folders_below, refusal, root_present
from sima_demo.steps import Problem, StepFailed, long_command_name
from sima_demo.steps.board import key_values
from sima_demo.steps.stamp import board_path, inputs_hash
from sima_demo.steps.trees import (
    NAME,
    BoardFolder,
    _inside,
    board_folders,
    demo_board_path,
    given_board_path,
    root_missing,
    step_stamp,
)

if TYPE_CHECKING:
    from sima_demo.context import Context

PACKAGE = re.compile(r"[a-z][a-z0-9_]*")  # a ROS package's name
PROGRESS = "^(Starting >>>|Finished <<<|Failed +<<<|Aborted +<<<) "  # colcon's lines setup prints
SETUP = "install/local_setup.bash"  # in a workspace: what makes its packages usable
STAMP = "stamp:"  # the key of a stamp's line in the check's read: `stamp:<name>=<value>`
INSTALLED = "installed"  # its key for the workspace's install
SOURCE = "source:"  # the key of a sources file that is there: `source:<index>=yes`
NOT_ONE_LINE = "\n\r\0"  # what a comment line of the script cannot hold


def _sequence(value: object, what: str) -> tuple:
    """`value` as given (order and repeats kept), when it is a list and not a string."""
    if isinstance(value, str) or not isinstance(value, Sequence):
        raise ValueError(f"{what}, not {value!r}")
    return tuple(value)


def _list(value: object, what: str) -> tuple:
    """`value` (`_sequence`) without repeats: a set of names or paths, in their order."""
    return tuple(dict.fromkeys(_sequence(value, what)))


def _source(path: object) -> str:
    """`path`, when it is an absolute board path without `..`."""
    if not (isinstance(path, str) and path.startswith("/")):
        raise ValueError(f"a file to source is an absolute board path, not {path!r}")
    return given_board_path(path)


def _cmake_arg(argument: object) -> str:
    """`argument`, when it is one line of text that colcon passes on to CMake: not empty, and
    not starting with `--`, which colcon reads as an option of its own."""
    if (
        not isinstance(argument, str)
        or not argument
        or argument.startswith("--")
        or any(char in argument for char in NOT_ONE_LINE)
    ):
        raise ValueError(
            f"{argument!r} is no CMake argument for colcon (one line of text, not starting with --)"
        )
    return argument


def _named(name: object, what: str, rule: re.Pattern[str]) -> str:
    if not (isinstance(name, str) and rule.fullmatch(name)):
        raise ValueError(f"{name!r} is not {what}")
    return name


def _stamp_file(ctx: Context, name: str) -> str:
    """The board path of the stamp of the step `name`, checked."""
    return board_path(ctx, step_stamp(ctx, name).path)[0]


def _first_line(path: str) -> str:
    """Shell text: the first line of the board file `path`, empty when there is none."""
    return f'"$(head -n 1 -- {shlex.quote(path)} 2>/dev/null)"'


def _some(names: Sequence[str]) -> tuple[str, str, str]:
    """The names joined, and the verb and pronoun that go with them."""
    return ", ".join(names), *(("has", "it") if len(names) == 1 else ("have", "them"))


class _ColconBuild(BoardFolder):
    kind = "colcon_build"

    def __init__(
        self,
        name: str,
        src: str,
        ws: str,
        sources: Sequence[str],
        underlays: Sequence[str],
        depends_on: Sequence[str],
        packages_up_to: Sequence[str],
        workers: int | None,
        cmake_args: Sequence[str],
        extra_stamp: Callable[[Context], str] | None,
        readme: str,
        role: str | None,
        in_up: str,
    ):
        super().__init__(long_command_name(name, "a colcon build"), ws, readme, role, in_up)
        self.long_command = self.name
        self.src = given_board_path(src)
        self.sources = tuple(
            _source(path) for path in _list(sources, "sources is a list of files to source")
        )
        self.underlays = tuple(
            given_board_path(path)
            for path in _list(underlays, "underlays is a list of workspace folders")
        )
        self.depends_on = tuple(
            _named(dependency, "a step's name", NAME)
            for dependency in _list(depends_on, "depends_on is a list of step names")
        )
        if self.name in self.depends_on:
            raise ValueError(f"the step {self.name!r} depends on its own stamp")
        self.packages_up_to = tuple(
            _named(package, "a ROS package name (a-z, then a-z, 0-9, '_')", PACKAGE)
            for package in _list(packages_up_to, "packages_up_to is a list of package names")
        )
        if workers is not None and (
            isinstance(workers, bool) or not isinstance(workers, int) or workers < 1
        ):
            raise ValueError(f"workers is a number of parallel jobs above 0, not {workers!r}")
        self.workers = workers
        self.cmake_args = tuple(
            _cmake_arg(argument)
            for argument in _sequence(cmake_args, "cmake_args is a list of CMake arguments")
        )
        if extra_stamp is not None and not callable(extra_stamp):
            raise ValueError(f"extra_stamp is a function of the context, not {extra_stamp!r}")
        self.extra_stamp = extra_stamp

    def _build(self, ctx: Context) -> tuple[str, str, str, str]:
        """The workspace and the root it lies in, the sources' folder, and the build command:
        into the workspace, the setup files and the underlays sourced, colcon run."""
        out, root = self._out(ctx)
        src = demo_board_path(ctx, self.src)[0]
        underlays = [f"{demo_board_path(ctx, path)[0]}/{SETUP}" for path in self.underlays]
        argv = ["colcon", "build", "--base-paths", src]
        if self.packages_up_to:
            argv += ["--packages-up-to", *self.packages_up_to]
        if self.workers is not None:
            argv += ["--parallel-workers", str(self.workers)]
        if self.cmake_args:
            argv += ["--cmake-args", *self.cmake_args]  # last: colcon gives CMake all after it
        sourced = [f". {shlex.quote(path)}" for path in (*self.sources, *underlays)]
        build = " && ".join([f"cd -- {shlex.quote(out)}", *sourced, shlex.join(argv)])
        return out, root, src, build

    def _extra(self, ctx: Context) -> str | None:
        """`extra_stamp(ctx)`, checked: one line of text."""
        if self.extra_stamp is None:
            return None
        with demo_code(f"extra_stamp of {self.name}"):
            extra = self.extra_stamp(ctx)
        if not isinstance(extra, str) or any(char in extra for char in NOT_ONE_LINE):
            raise StepFailed(f"the extra_stamp of {self.name} is one line of text, not {extra!r}")
        return extra

    def _read(
        self, ctx: Context, names: Sequence[str], out: str | None = None
    ) -> tuple[dict[str, str | None], bool, list[str]]:
        """The stamps of the steps `names` (None for one that is not there) and, with `out`,
        whether its install is there and which of the `sources` files are not: one ssh call."""
        q = shlex.quote
        read = [
            f"printf '{STAMP}%s=%s\\n' {q(name)} {_first_line(_stamp_file(ctx, name))}"
            for name in names
        ]
        if out is not None:
            read.append(f"if [ -f {q(f'{out}/{SETUP}')} ]; then echo {INSTALLED}=yes; fi")
            read += [
                f"if [ -f {q(path)} ]; then echo {SOURCE}{index}=yes; fi"
                for index, path in enumerate(self.sources)
            ]
        found = key_values(ctx.remote.run("; ".join(read)).stdout)
        stamps = {name: found.get(f"{STAMP}{name}") or None for name in names}
        absent = [
            path for index, path in enumerate(self.sources) if f"{SOURCE}{index}" not in found
        ]
        return stamps, found.get(INSTALLED) == "yes", absent if out is not None else []

    def _sources_missing(self, ctx: Context, path: str) -> str:
        """What is wrong with the sources file `path` and what to do: the steps of the demo that
        make it (board folder steps whose folder is the file or holds it), else plain setup."""
        makers = []
        for step in board_folders(ctx.demo.steps):
            if step is not self:
                try:
                    folder = demo_board_path(ctx, step.board_path)[0]
                except UnsafeDelete:
                    continue
                if _inside(path, folder):
                    makers.append(step.name)
        only = f" --only {','.join(makers)}" if makers else ""
        return f"the ROS 2 sources file {path} is not on the board: run ./demo.py setup{only}"

    def _needs(self, ctx: Context, missing: Sequence[str]) -> str:
        """The message of a build that lacks the stamps of `missing`, steps of its `depends_on`."""
        are = "is" if len(missing) == 1 else "are"
        needed = ", ".join(missing)
        return f"{self.name} needs {needed}, which {are} not made: {self._run(ctx, missing)}"

    def _run(self, ctx: Context, missing: Sequence[str]) -> str:
        """What makes `missing` and then this build: the setup of those steps, in the demo's
        order."""
        wanted = {*missing, self.name}
        only = ",".join(step.name for step in ctx.demo.steps if step.name in wanted)
        return f"run ./demo.py setup --only {only}"

    def _value(self, stamps: Mapping[str, str | None], extra: str | None, build: str) -> str:
        inputs = {
            "depends_on": "\n".join(sorted(f"{name}={stamps[name]}" for name in self.depends_on)),
            "build": build,
        }
        if extra is not None:
            inputs["extra_stamp"] = extra
        return inputs_hash(inputs)

    def _unchanged(self, ctx: Context, name: str, value: str | None) -> str:
        """A board command: the stamp of `name` still holds `value`, else a refusal that fails."""
        changed = refusal(
            f"sima-demo: {name} changed while {self.name} was building: run ./demo.py setup again"
        )
        read = _first_line(_stamp_file(ctx, name))
        return f"{{ [ {read} = {shlex.quote(value or '')} ] || {{ {changed}; }}; }}"

    def _missing(self, stamps: Mapping[str, str | None]) -> list[str]:
        return [name for name in self.depends_on if stamps[name] is None]

    def check(self, ctx: Context) -> Problem | None:
        self._refuse_nfs(ctx)
        try:
            out, _, _, build = self._build(ctx)
            extra = self._extra(ctx)
            stamps, installed, absent = self._read(ctx, (self.name, *self.depends_on), out)
        except UnsafeDelete as error:
            raise StepFailed(str(error)) from error
        if absent:
            return Problem(self._sources_missing(ctx, absent[0]), self.readme)
        if missing := self._missing(stamps):
            names, has, _ = _some(missing)
            return Problem(
                f"{out} cannot be built yet: {names}, which it depends on, {has} no stamp on "
                f"the board: {self._run(ctx, missing)}",
                self.readme,
            )
        if not installed:
            return Problem(f"{out} is not built on the board", self.readme)
        if stamps[self.name] != self._value(stamps, extra, build):
            return Problem(
                f"{out} on the board is outdated: its sources, underlays or build changed since "
                "it was built, or the build did not finish",
                self.readme,
                state="outdated",
            )
        return None

    def fix(self, ctx: Context) -> None:
        self._refuse_nfs(ctx)
        out, root, src, build = self._build(ctx)
        extra = self._extra(ctx)
        stamps = self._read(ctx, self.depends_on)[0] if self.depends_on else {}
        if missing := self._missing(stamps):
            raise StepFailed(self._needs(ctx, missing))
        value = self._value(stamps, extra, build)
        stamp = self._stamp(ctx)
        unchanged = [self._unchanged(ctx, name, stamps[name]) for name in self.depends_on]
        absent = refusal(
            f"sima-demo: {src} is not on the board: copy the sources there in a step before "
            f"{self.name}"
        )
        present = [
            f"{{ [ -f {shlex.quote(path)} ] || {{ "
            f"{refusal('sima-demo: ' + self._sources_missing(ctx, path))}; }}; }}"
            for path in self.sources
        ]
        chain = [
            stamp.remove_command(),  # a run stopped anywhere builds again
            *root_present(root, root_missing(ctx, root)),
            *folders_below(root, out),
            f"{{ [ -d {shlex.quote(src)} ] || {{ {absent}; }}; }}",
            *present,
            *unchanged,
            build,
            *unchanged,  # a dependency rebuilt meanwhile: this build is of neither
            stamp.write_command(value),  # last, only when the build succeeded
        ]
        script = [f"# colcon_build {self.name} {value}"]
        if extra is not None:
            script.append(f"# extra_stamp: {extra}")
        script.append(" && ".join(chain))
        ctx.say(f"  building {self.name} in {out}")
        ctx.run_long(self.name, "\n".join(script), progress=PROGRESS)


def colcon_build(
    name: str,
    src: str,
    ws: str,
    *,
    sources: Sequence[str],
    underlays: Sequence[str] = (),
    depends_on: Sequence[str] = (),
    packages_up_to: Sequence[str] = (),
    workers: int | None = None,
    cmake_args: Sequence[str] = (),
    extra_stamp: Callable[[Context], str] | None = None,
    readme: str,
    role: str | None = None,
    in_up: str = "check",
):
    """The ROS 2 packages in the board folder `src` are built with colcon into the workspace
    `ws` on the board, as their inputs are now.

    `src`, `ws` and each of `underlays` are board paths as `board_tree` takes them: relative to
    the demo's board folder's `trees`, or absolute, strictly inside one of the demo's
    `board_folders` (an absolute underlay too: a system workspace, such as ROS itself, goes into
    `sources` as its setup file). The workspace may not meet another board folder step's
    folders (a board tree, a sysroot, another workspace: `check_board_trees`); the demo's folder
    must be on the board (not with a checkout the board sees over nfs). `sources` (required, as
    where ROS 2 is installed differs between boards; may be empty) are absolute paths of setup
    files on the board, such as ROS 2's own `setup.bash`, sourced in their order; then each
    underlay's `<underlay>/install/local_setup.bash` (another workspace, built before).
    `depends_on` names the steps whose stamps (`.stamps/<step>.sha256` in the demo's board
    folder) count as inputs: the board tree (or unpacked tarballs) of the sources and the steps
    that build the underlays. Each must be a board folder step (`board_tree`, `debs_unpacked`,
    `tarballs_unpacked`, `colcon_build`) of the same board listed before this one, and an
    underlay that is another step's board folder needs that step in
    `depends_on`: else the Demo refuses it when it is made (`check_build_dependencies`).

    The step is OK when `<ws>/install/local_setup.bash` is there and its stamp is the hash of
    the stamps of `depends_on` (their order does not count), of `extra_stamp(ctx)` (one line of
    text the host gives, when given) and of the build command. The fix, a long board command named
    `name` (a-z, 0-9, `_`, `-`, not one of the demo's parts), makes the workspace when it is not
    there, sources the files with `.`, runs `colcon build --base-paths <src>`
    (`--packages-up-to <packages_up_to>`, `--parallel-workers <workers>` and, last,
    `--cmake-args <cmake_args>` when given, such as `-DBUILD_TESTING=OFF`) in it and
    writes the stamp when colcon succeeded and the stamps of `depends_on` did not change
    meanwhile; setup prints colcon's `Starting >>>`, `Finished <<<`, `Failed <<<` and
    `Aborted <<<` lines. `up` only checks it unless `in_up="fix"`. Its problems point to the
    README section `readme`; `role` is the role whose board it builds on (default: the first).
    """
    return _ColconBuild(
        name,
        src,
        ws,
        sources,
        underlays,
        depends_on,
        packages_up_to,
        workers,
        cmake_args,
        extra_stamp,
        readme,
        role,
        in_up,
    )
