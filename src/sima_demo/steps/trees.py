"""A ready-made step for a folder on the board: a tree of the checkout or of the host, copied to a
fixed folder on the board, stamped and swapped in.

A relative board path lies in the demo's board folder's `trees`, where it cannot meet the
folder's own `checkout`, `lib`, `state` or `.stamps`, nor a push's `.partial` and `.old`; an
absolute one lies in one of the demo's `board_folders`. The step needs the demo's folder on the
board: with a checkout the board sees over nfs, that folder is the host's `.demo`, and the step
refuses.

The stamp, `<demo's board folder>/.stamps/<name>.sha256` on the board, is one hash of the sources
(`tree_hash`, keyed by subfolder). The copy is a tar stream over ssh per source into
`<board path>.new`, which `board_swap_command` puts in place of the old folder; the stamp is
written last, so a copy stopped anywhere is copied again. The fix makes nothing at or above the
root its board path lies in: the demo's board folder (which the `checkout` step makes) or the
declared folder must exist. Every board command that makes, fills or moves a folder first checks
that the folder (or the one holding it) resolves to exactly itself, so no symlink leads it out of
the roots, and a board path that is a symlink is refused before anything is made. Folders the
copy brings without write permission for their owner (a read-only folder in a source) get it in
`.new`, before the swap, so that the guarded delete can empty them once they are replaced.

All of this but the copy is `BoardFolder`'s, which `debs.debs_unpacked` and
`tarballs.tarballs_unpacked` share (with the long command that fills `.new` on the board);
`ros.colcon_build` shares its board path, its stamp and its place among the board folders.
"""

from __future__ import annotations

import os
import posixpath
import re
import shlex
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING

from sima_demo.context import demo_code
from sima_demo.remote import Completed
from sima_demo.safety import (
    UnsafeBoardPath,
    UnsafeDelete,
    board_delete_command,
    folders_below,
    paths_meet,
    real_folder,
    refusal,
    root_present,
)
from sima_demo.steps import Problem, Step, StepFailed, in_up_value, kind_of
from sima_demo.steps._files import checkout_file
from sima_demo.steps.stamp import (
    BoardStamp,
    board_path,
    board_swap_command,
    inputs_hash,
    tree_hash,
)

if TYPE_CHECKING:
    from sima_demo.context import Context

NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")  # a step name or a subfolder: one folder name
STAMPS = ".stamps"  # in the demo's board folder: the stamps of its board trees
TREES = "trees"  # in the demo's board folder: where relative board paths lie
NEW = ".new"  # beside the board path: the copy, until it is swapped in
SHORT = 12  # the stamp's characters the detail line shows
WHOLE = "."  # the key of a single source, which fills the board path itself
NFS = (
    "{kind} needs the demo's folder on the board, and this checkout reaches the board over "
    "nfs: declare Demo(checkout=False) or use a copy"
)

Sources = str | Mapping[str, str] | Callable[["Context"], Mapping[str, str]]


def _host_folder(path: str) -> str:
    """`path`, when it is a checkout-relative folder or an absolute host path without `..`."""
    if isinstance(path, str) and path.startswith("/"):
        if ".." in PurePosixPath(path).parts or "\0" in path:
            raise ValueError(f"the source {path!r} is not a host folder without '..'")
        return path
    return checkout_file(path, "source folder")


def _sources(sources: str | Mapping[str, str]) -> dict[str, str]:
    """The sources by the subfolder they fill (`WHOLE` for a single one), each checked."""
    if isinstance(sources, str):
        return {WHOLE: _host_folder(sources)}
    if not isinstance(sources, Mapping):
        raise ValueError(
            "the sources are a checkout folder, a mapping of subfolders to host folders, or a "
            f"function of the context giving that mapping, not {sources!r}"
        )
    if not sources:
        raise ValueError("no sources: give at least one subfolder")
    for subfolder in sources:
        if not (isinstance(subfolder, str) and NAME.fullmatch(subfolder)):
            raise ValueError(f"the subfolder {subfolder!r} is not one folder name")
    return {subfolder: _host_folder(path) for subfolder, path in sources.items()}


def given_board_path(path: str) -> str:
    """`path`, when it is a board path as `board_tree` takes it: relative (to the demo's board
    folder's `trees`) or absolute, without `..`."""
    parts = PurePosixPath(path).parts if isinstance(path, str) else ()
    if not parts or ".." in parts or "\0" in path or path in ("/", "."):
        raise ValueError(f"{path!r} is not a board path without '..'")
    return path


def root_missing(ctx: Context, root: str) -> str:
    """What to do when the board root `root` does not exist: the demo's own folder is made by
    setup, a declared one by its owner."""
    return "run ./demo.py setup" if root == ctx.layout.root else "create it, or mount the drive"


def stream_to_board(
    ctx: Context,
    create: Sequence[str],
    board: str,
    what: str,
    *,
    check: bool = True,
    input: bytes | None = None,
) -> Completed:
    """Run the host's `create` (a tar that writes its stream to stdout, reading `input` as its
    stdin) piped over ssh into the board command `board`. A board that does not answer raises
    BoardUnreachable; with `check`, a failure of either side raises CommandFailed naming
    `what`."""
    extract = [*ctx.remote.ssh_argv, board]
    pipeline = f"{shlex.join(create)} | {shlex.join(extract)}"
    copied = ctx.run_logged(["bash", "-o", "pipefail", "-c", pipeline], input=input, check=False)
    return ctx.remote.checked(copied, f"{what} to {ctx.board.ssh_target}", check=check)


def _skip(skip: Sequence[str]) -> tuple[str, ...]:
    if isinstance(skip, str) or not isinstance(skip, Sequence):
        raise ValueError(f"skip is a list of names, not {skip!r}")
    for name in skip:
        if not isinstance(name, str) or name in ("", ".", "..") or "/" in name:
            raise ValueError(f"skip holds names of files or folders, not {name!r}")
    return tuple(skip)


def demo_board_path(ctx: Context, path: str) -> tuple[str, str]:
    """The board path `path` (`given_board_path`), absolute and checked, and the root it lies
    in: a relative one in the demo's board folder's `trees`, an absolute one strictly inside one
    of the demo's `board_folders` (not in its board folder); else UnsafeBoardPath."""
    own = ctx.layout.root
    if not path.startswith("/"):
        return board_path(ctx, posixpath.join(own, TREES, path))
    out, root = board_path(ctx, path)
    if PurePosixPath(out).is_relative_to(own):
        raise UnsafeBoardPath(
            f"refusing to use {path!r}: an absolute board path lies in one of the demo's "
            f"board_folders, not in its board folder {own} (give it relative to {own}/{TREES})"
        )
    return out, root


def step_stamp(ctx: Context, name: str) -> BoardStamp:
    """The stamp of the step `name` on the board: `<demo's board folder>/.stamps/<name>.sha256`."""
    return BoardStamp(ctx, f"{ctx.layout.root}/{STAMPS}/{name}.sha256")


@dataclass(frozen=True)
class Target:
    """Where a board folder's fix works: the folder (`out`), the board root it lies in, the
    folder it fills first (`new`) and the board command that swaps that in (`swap`)."""

    out: str
    root: str
    new: str
    swap: str


class BoardFolder:
    """What the steps that fill one folder on the board share (`board_tree`, `debs_unpacked`,
    `tarballs_unpacked`): the folder's board path, where it lies, its stamp, the check of both,
    the making of `<board path>.new` and the fix's end (swap it in, write the stamp), or the
    long command that does all of it on the board (`_fill_script`). `colcon_build`, which
    builds in its folder, uses the board path, the stamp and the nfs refusal only. A subclass
    names its function in `kind`, for messages."""

    kind: str
    fixable = True
    optional = False
    depends_on: tuple[str, ...] = ()  # the steps whose stamps it is built from (colcon_build)
    underlays: tuple[str, ...] = ()  # board paths of the board folders it builds on

    def __init__(self, name: str, board_path: str, readme: str, role: str | None, in_up: str):
        if not (isinstance(name, str) and NAME.fullmatch(name)):
            raise ValueError(f"{name!r} is not a step name (one folder name)")
        self.name = name
        self.board_path = given_board_path(board_path)
        self.readme = readme
        self.role = role
        self.in_up = in_up_value(name, in_up)

    def _refuse_nfs(self, ctx: Context) -> None:
        """StepFailed when the demo's folder is not on the board (the checkout over nfs)."""
        if ctx.mode == "nfs":
            raise StepFailed(NFS.format(kind=self.kind))

    def _out(self, ctx: Context) -> tuple[str, str]:
        """The board path, absolute and checked, and the root it lies in (`demo_board_path`)."""
        return demo_board_path(ctx, self.board_path)

    def _stamp(self, ctx: Context) -> BoardStamp:
        return step_stamp(ctx, self.name)

    def _compare(self, ctx: Context, wanted: str, outdated: str) -> Problem | None:
        """None when the folder is on the board and its stamp is `wanted`; else the problem,
        `outdated` saying why a folder with another stamp is."""
        try:
            (out, _), stamp = self._out(ctx), self._stamp(ctx)
            recorded = stamp.read()
        except UnsafeDelete as error:
            raise StepFailed(str(error)) from error
        if ctx.remote.run(f"test -d {shlex.quote(out)}", check=False).returncode != 0:
            return Problem(f"{out} is not on the board", self.readme)
        if recorded != wanted:
            return Problem(
                f"{out} on the board is outdated: {outdated}", self.readme, state="outdated"
            )
        return None

    def _target(self, ctx: Context) -> Target:
        """Where the fix works, every path checked before anything runs."""
        out, root = self._out(ctx)
        new = f"{out}{NEW}"
        return Target(out, root, new, board_swap_command(ctx, new, out))

    @staticmethod
    def _writable(target: Target) -> str:
        """The board command that gives the folders in `.new` write permission for their owner,
        so that the guarded delete can empty them once they are replaced."""
        writable = f"find {shlex.quote(target.new)} -type d ! -perm -u+w -exec chmod u+w {{}} +"
        return f"{real_folder(target.new)} && {writable}"

    def _finish(self, ctx: Context, target: Target, value: str) -> None:
        """The end of a fix that filled `.new`: make its folders writable, swap it in and write
        the stamp `value`. The fix deleted the stamp before it touched `.new`, so a fix stopped
        anywhere runs again."""
        ctx.remote.run(self._writable(target))
        ctx.remote.run(target.swap)
        self._stamp(ctx).write(value)

    def _fill_script(
        self, ctx: Context, target: Target, value: str, fill: str, fresh: Sequence[str] = ()
    ) -> str:
        """The long command of a step whose board command `fill` fills `.new` on the board
        (`debs_unpacked`, `tarballs_unpacked`), which owns everything from the stamp to the
        stamp: it removes the stamp (so a run stopped anywhere runs again), deletes what an
        earlier run left in `.new` (the guarded board delete), makes it and the `fresh`
        folders in it (below the root, which must exist, every folder checked), runs `fill`,
        swaps `.new` in and writes the stamp `value` last. So a run collected or followed by a
        later setup is finished whole, its stamp stays, and two runs never swap in each
        other's `.new`. The stamp in its first line makes other inputs another run."""
        new, root = target.new, target.root
        begin = [
            self._stamp(ctx).remove_command(),
            board_delete_command(new, root, home=ctx.remote.home()),
            self._make_folders(root, root_missing(ctx, root), target.out, [new, *fresh]),
            real_folder(new),
        ]
        finish = [self._writable(target), target.swap, self._stamp(ctx).write_command(value)]
        return (
            f"# {self.kind} {self.name} {value}\n"
            f"{' && '.join(begin)} && {fill}\n"
            f"{' && '.join(finish)}"
        )

    def _make_folders(self, root: str, missing: str, out: str, fresh: list[str]) -> str:
        """A board command that makes nothing at or above `root`, which must exist (else it
        fails, saying `missing`: what to do) and resolve to exactly itself; then refuses an
        `out` that is a symlink, which no swap may replace; then makes each folder below the
        root down to `out`'s parent, each checked to resolve to exactly itself before anything
        is made in it, and the `fresh` folders (`.new` and its subfolders), which must not
        exist yet."""
        linked = refusal(
            f"sima-demo: {out} on the board is a symlink, which {self.kind} does not replace: "
            "remove it"
        )
        made = [
            *root_present(root, missing),
            f"{{ [ ! -L {shlex.quote(out)} ] || {{ {linked}; }}; }}",
            *folders_below(root, posixpath.dirname(out)),
        ]
        made += [f"mkdir -- {shlex.quote(path)}" for path in dict.fromkeys(fresh)]
        return " && ".join(made)

    def detail(self, ctx: Context) -> str:
        return f"{self._out(ctx)[0]} at {(self._stamp(ctx).read() or '')[:SHORT]}"


class _BoardTree(BoardFolder):
    kind = "board_tree"

    def __init__(
        self,
        name: str,
        sources: Sources,
        board_path: str,
        readme: str,
        role: str | None,
        skip: Sequence[str],
        in_up: str,
    ):
        super().__init__(name, board_path, readme, role, in_up)
        self.sources = sources if callable(sources) else _sources(sources)
        self.skip = _skip(skip)

    def _host_sources(self, ctx: Context) -> dict[str, tuple[str, Path]]:
        """Each subfolder's source as given and as a host path."""
        sources = self.sources
        if callable(sources):
            with demo_code(f"sources of {self.name}"):
                given = sources(ctx)
            try:
                sources = _sources(given)
            except ValueError as error:
                raise StepFailed(f"the sources of {self.name}: {error}") from error
        resolved = {
            subfolder: (path, Path(path) if path.startswith("/") else ctx.checkout / path)
            for subfolder, path in sources.items()
        }
        home = Path(os.path.realpath(ctx.host.home))
        for given, path in resolved.values():
            if home.is_relative_to(os.path.realpath(path)):
                raise StepFailed(
                    f"the source folder {given} of {self.name} is / or the home folder {home} "
                    "(or a folder above it): give a folder inside it"
                )
        return resolved

    def _missing(self, sources: dict[str, tuple[str, Path]]) -> str | None:
        missing = [given for given, path in sources.values() if not path.is_dir()]
        if not missing:
            return None
        return "; ".join(
            f"the source folder {given} of {self.name} is missing on this host" for given in missing
        )

    def _hash(self, sources: dict[str, tuple[str, Path]]) -> str:
        return inputs_hash(
            {subfolder: tree_hash(path, skip=self.skip) for subfolder, (_, path) in sources.items()}
        )

    def check(self, ctx: Context) -> Problem | None:
        self._refuse_nfs(ctx)
        sources = self._host_sources(ctx)
        if missing := self._missing(sources):
            return Problem(missing, self.readme)
        return self._compare(
            ctx,
            self._hash(sources),
            "its sources changed since it was copied, or the copy did not finish",
        )

    def fix(self, ctx: Context) -> None:
        self._refuse_nfs(ctx)
        sources = self._host_sources(ctx)
        if missing := self._missing(sources):
            raise StepFailed(missing)
        target = self._target(ctx)
        built = self._hash(sources)
        ctx.say(f"  copying {self.name} to {target.out}")
        ctx.delete_board(self._stamp(ctx).path)  # a fix stopped from here on copies again
        ctx.delete_board(target.new)  # what a stopped fix left
        new = target.new
        into = {key: new if key == WHOLE else f"{new}/{key}" for key in sources}
        missing = root_missing(ctx, target.root)
        ctx.remote.run(self._make_folders(target.root, missing, target.out, [new, *into.values()]))
        for subfolder, (given, path) in sources.items():
            self._stream(ctx, given, path, into[subfolder])
        self._finish(ctx, target, built)

    def _stream(self, ctx: Context, given: str, source: Path, into: str) -> None:
        """Copy the host folder `source` (without the skipped names) into the board folder
        `into` (once it resolves to exactly itself) as a tar stream over ssh. The board's tar
        keeps its defaults, which extract no member by an absolute name or with `..` in it."""
        create = ["tar", "-c", "-f", "-", "-C", str(source), "--no-wildcards"]
        create += [f"--exclude={name}" for name in self.skip]  # unanchored: at any depth
        create += ["--", "."]
        extract = f"{real_folder(into)} && tar -x -f - -C {shlex.quote(into)}"
        stream_to_board(ctx, create, extract, f"the copy of {given}")


def board_tree(
    name: str,
    sources: Sources,
    board_path: str,
    *,
    readme: str,
    role: str | None = None,
    skip: Sequence[str] = ("__pycache__",),
    in_up: str = "fix",
):
    """The host's folders `sources` are on the board at `board_path`, as they are now.

    `sources` is a folder of the checkout (relative to it), which fills `board_path`; or a
    mapping of subfolders of `board_path` (one folder name each) to folders of the checkout or
    absolute host paths; or a function of the context giving that mapping. Neither `/` nor the
    host's home folder (nor one above it) is a source. `board_path` is relative to the demo's
    board folder's `trees` (`<ctx.layout.root>/trees/<board_path>`), or absolute, strictly inside
    one of the demo's `board_folders`. Files and folders named in `skip` are neither hashed nor
    copied, at any depth. The demo's folder must be on the board: not with a checkout the board
    sees over nfs. Two board trees of one board whose board paths (or their `.new` and `.old`)
    meet are refused when the Demo is made (`check_board_trees`).

    The step is OK when the folder is on the board and its stamp equals the hash of the sources
    as they are now; the fix copies them all and swaps the copy in (the old folder deleted with
    the guarded delete). `up` fixes it too unless `in_up` is `"check"` or `"present"` (a tree
    whose copy takes long).
    Its problems point to the README section `readme`; `role` is the role whose board it fills
    (default: the first).
    """
    return _BoardTree(name, sources, board_path, readme, role, skip, in_up)


def _normal(path: str) -> str:
    """The board path normalised, absolute or relative as given."""
    normal = posixpath.normpath(path).lstrip("/")
    return f"/{normal}" if path.startswith("/") else normal


def _inside(path: str, folder: str) -> bool:
    """Whether the board path is the folder or lies in it (by path parts, so `ws2` is not in
    `ws`; an absolute and a relative path are never inside one another)."""
    return PurePosixPath(_normal(path)).is_relative_to(PurePosixPath(_normal(folder)))


def _folders_used(path: str) -> list[str]:
    """The board path, normalised, with the `.new` and `.old` beside it that a fix uses."""
    normal = _normal(path)
    return [normal, f"{normal}{NEW}", f"{normal}.old"]


def board_folders(steps: Sequence[Step]) -> list[BoardFolder]:
    """The board folder steps among `steps`, a wrapped one as its inner step (`kind_of`)."""
    return [kind for kind in map(kind_of, steps) if isinstance(kind, BoardFolder)]


def check_board_trees(steps: Sequence[Step], first_role: str) -> None:
    """ValueError naming both steps when two board folder steps (`board_tree`,
    `debs_unpacked`, `tarballs_unpacked`, `colcon_build`) for the same role's board would use
    the same folders: one's board path (or its `.new` or `.old`) is, lies in or holds the
    other's. Relative board paths are compared with relative ones (all in the demo's `trees`),
    absolute with absolute (never in the demo's folder)."""
    trees = board_folders(steps)
    for index, first in enumerate(trees):
        for second in trees[index + 1 :]:
            if (first.role or first_role) != (second.role or first_role):
                continue
            if first.board_path.startswith("/") != second.board_path.startswith("/"):
                continue
            used = [_folders_used(step.board_path) for step in (first, second)]
            if any(paths_meet(a, b) for a in used[0] for b in used[1]):
                kinds = " and ".join(dict.fromkeys((first.kind, second.kind)))
                raise ValueError(
                    f"the {kinds} steps {first.name!r} and {second.name!r} use the same "
                    f"folders on the board ({first.board_path!r} and {second.board_path!r}, "
                    "with their .new and .old): give them board paths apart"
                )


def check_build_dependencies(steps: Sequence[Step], first_role: str) -> None:
    """ValueError naming the step when a board folder step's `depends_on` (`colcon_build`)
    names a step that is no board folder step (`board_tree`, `debs_unpacked`,
    `tarballs_unpacked`, `colcon_build`), one of another role's board, or one listed after it;
    or when one of its `underlays` is, or lies in, the board folder of a step of its board that
    `depends_on` does not name (its stamp would not count)."""
    folders = board_folders(steps)
    named = {known.name: (where, known) for where, known in enumerate(folders)}
    for index, step in enumerate(folders):
        role = step.role or first_role
        kind = f"the {step.kind} step {step.name!r}"
        for dependency in step.depends_on:
            where, known = named.get(dependency, (None, None))
            if known is None:
                raise ValueError(
                    f"{kind} depends on {dependency!r}, which is no board_tree, debs_unpacked, "
                    "tarballs_unpacked or colcon_build step of the demo: name the step that "
                    "makes its stamp"
                )
            if (known.role or first_role) != role:
                raise ValueError(
                    f"{kind} depends on {dependency!r}, which works on the board of the role "
                    f"{known.role or first_role!r}, not {role!r}: name a step of the same board"
                )
            if where > index:
                raise ValueError(
                    f"{kind} depends on {dependency!r}, which comes after it: list "
                    f"{dependency!r} before {step.name!r}"
                )
        for underlay in step.underlays:
            for other in folders:
                if (
                    other is not step
                    and (other.role or first_role) == role
                    and _inside(underlay, other.board_path)
                    and other.name not in step.depends_on
                ):
                    raise ValueError(
                        f"{kind} builds on {underlay!r}, the board folder of the step "
                        f"{other.name!r}, which its depends_on does not name: add {other.name!r}"
                    )
