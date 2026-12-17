"""A ready-made step for pinned source tarballs (a GitHub archive of a commit, say) unpacked into
folders of one board folder, which a `colcon_build` can then build.

The tarballs (a list of `Pinned`, or a function of the context giving one) reach the demo's
download folder on the board through `ctx.fetch_to_board` (an offline board gets them from the
host). Each one fills its own folder of `into`, `folder_of(pin)`: one folder name, or several
(`group/name`), checked, and no two meeting. Its long board command, named after the step, owns
`<into>.new` and the stamp as `debs_unpacked`'s does (`BoardFolder._fill_script`): it makes
`.new` afresh with each tarball's folder, and the board's `_sysroot.py` (`--tarballs`) unpacks
each tarball into its folder through tarfile and the same filter, which writes nothing out of
that folder, the first `strip` parts of each member's name dropped (a GitHub archive's top
folder, `<repository>-<commit>/`, with the default 1); then `.new` is swapped in and the stamp
written last.

The stamp is one hash of each tarball's sha256 with its folder (their order does not count) and
of `strip`; not of the script, so a change of the library's unpacking alone does not unpack the
sources again (nor rebuild what is built from them).
"""

from __future__ import annotations

import itertools
import posixpath
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING

from sima_demo.context import demo_code
from sima_demo.steps import Problem, StepFailed, long_command_name
from sima_demo.steps.debs import UNPACK_PROGRESS, unpack_command
from sima_demo.steps.downloads import Pinned, Pins, pin_list, step_pins
from sima_demo.steps.stamp import inputs_hash
from sima_demo.steps.trees import NAME, BoardFolder, Target

if TYPE_CHECKING:
    from sima_demo.context import Context

Layout = list[tuple[Pinned, str]]  # each pin with its folder in `into`


def name_stem(pin: Pinned) -> str:
    """The default folder of a tarball: its name up to `.tar` (`<commit>` for `<commit>.tar.gz`)."""
    return pin.name.split(".tar")[0]


def _folder(folder: object, pin: Pinned) -> str:
    """`folder`, when it is one folder name or several joined by `/` (no `.` or `..`)."""
    if not (isinstance(folder, str) and all(NAME.fullmatch(part) for part in folder.split("/"))):
        raise ValueError(
            f"folder_of gives {folder!r} for {pin.name}, which is no folder in into (folder "
            "names joined by /, without . or ..)"
        )
    return folder


def _layout(pins: Sequence[Pinned], folder_of: Callable[[Pinned], str]) -> Layout:
    """Each pin with its folder, checked: ValueError when a folder is no relative folder, or two
    meet (one is, or lies in, the other)."""
    layout = [(pin, _folder(folder_of(pin), pin)) for pin in pins]
    for (first, one), (second, other) in itertools.combinations(layout, 2):
        if f"{one}/".startswith(f"{other}/") or f"{other}/".startswith(f"{one}/"):
            raise ValueError(
                f"the tarballs {first.name} and {second.name} go to the folders {one!r} and "
                f"{other!r}, which meet: give each its own folder"
            )
    return layout


def _parents(folder: str) -> list[str]:
    """`folder` and the folders above it in `into`, the outermost first (`a`, `a/b`)."""
    parts = folder.split("/")
    return ["/".join(parts[: count + 1]) for count in range(len(parts))]


class _TarballsUnpacked(BoardFolder):
    kind = "tarballs_unpacked"

    def __init__(
        self,
        name: str,
        pins: Pins,
        into: str,
        folder_of: Callable[[Pinned], str],
        strip: int,
        readme: str,
        role: str | None,
        in_up: str,
    ):
        super().__init__(long_command_name(name, "source tarballs"), into, readme, role, in_up)
        self.long_command = self.name
        if not callable(folder_of):
            raise ValueError(f"folder_of is a function of a Pinned, not {folder_of!r}")
        self.folder_of = folder_of
        if isinstance(strip, bool) or not isinstance(strip, int) or strip < 0:
            raise ValueError(f"strip is a number of leading folders, 0 or more, not {strip!r}")
        self.strip = strip
        if callable(pins):
            self.pins = pins
        else:
            self.pins = pin_list(pins, "tarballs")
            _layout(self.pins, folder_of)  # the mistake shows when the Demo is made

    def _layout(self, ctx: Context) -> Layout:
        """The pins for `ctx`, each with its folder, checked; a mistake in the demo's `folder_of`
        is one line naming it (StepFailed)."""
        pins = step_pins(self.name, self.pins, ctx, "tarballs")

        def folder_of(pin: Pinned) -> str:
            with demo_code(f"folder_of of {self.name}"):
                return self.folder_of(pin)

        try:
            return _layout(pins, folder_of)
        except ValueError as error:
            raise StepFailed(f"the tarballs of {self.name}: {error}") from error

    def _value(self, layout: Layout) -> str:
        """The stamp: each pin's sha256 with its folder, sorted, and `strip`."""
        lines = sorted(f"{pin.sha256} {folder}" for pin, folder in layout)
        return inputs_hash({"tarballs": "\n".join(lines), "strip": str(self.strip)})

    def check(self, ctx: Context) -> Problem | None:
        self._refuse_nfs(ctx)
        return self._compare(
            ctx,
            self._value(self._layout(ctx)),
            "its tarballs changed since they were unpacked, or the unpacking did not finish",
        )

    def fix(self, ctx: Context) -> None:
        self._refuse_nfs(ctx)
        layout = self._layout(ctx)
        target = self._target(ctx)
        paths = ctx.fetch_to_board([pin for pin, _ in layout])  # before the old stamp goes
        value = self._value(layout)
        ctx.say(f"  unpacking {len(layout)} tarballs into {target.out}")
        script = self._script(ctx, target, layout, paths, value)
        ctx.run_long(self.name, script, progress=UNPACK_PROGRESS)

    def _script(
        self, ctx: Context, target: Target, layout: Layout, paths: dict[str, str], value: str
    ) -> str:
        """The long command (`BoardFolder._fill_script`): `.new` is made with each tarball's
        folder, and `_sysroot.py --tarballs` fills them."""
        folders = [
            posixpath.join(target.new, parent)
            for _, folder in layout
            for parent in _parents(folder)
        ]
        pairs = [part for pin, folder in layout for part in (folder, paths[pin.name])]
        fill = unpack_command(["--tarballs", str(self.strip), target.new, *pairs])
        return self._fill_script(ctx, target, value, fill, folders)


def tarballs_unpacked(
    name: str,
    pins: Pins,
    into: str,
    *,
    folder_of: Callable[[Pinned], str] = name_stem,
    strip: int = 1,
    readme: str,
    role: str | None = None,
    in_up: str = "check",
):
    """The pinned tarballs `pins` (a list of `Pinned`, or a function of the context giving one)
    are unpacked on the board, each into its own folder `<into>/<folder_of(pin)>`, the first
    `strip` parts of each member's name dropped.

    `into` is a board path as `board_tree` takes it: relative to the demo's board folder's
    `trees`, or absolute, strictly inside one of the demo's `board_folders`; it may not meet
    another board folder step's folders, and the demo's folder must be on the board (not with a
    checkout the board sees over nfs). `folder_of` gives a tarball's folder in `into`: one
    folder name or several joined by `/` (default: the file's name up to `.tar`, the commit of a
    GitHub archive `<commit>.tar.gz`); no two tarballs' folders may meet. With the default
    `strip=1`, a GitHub archive's top folder (`<repository>-<commit>/`) is dropped, so its files
    lie in the folder itself; a member with no part left is left out.

    The step is OK when the folder is there and its stamp is the hash of each tarball's sha256
    with its folder (their order does not count) and of `strip`. The fix fetches the tarballs
    (`ctx.fetch_to_board`) and, as a long board command named `name` (a-z, 0-9, `_`, `-`, not
    one of the demo's parts), makes `<into>.new` afresh with the tarballs' folders and unpacks
    each one (with tarfile, in the board's `python3`, as `debs_unpacked` does) into its folder;
    then it swaps that in for the old folder (deleted with the guarded delete) and writes the
    stamp. A tarball that would write out of its folder (through a symlink, a hard link, its
    names or a path too long to resolve), or at a path that is a symlink already, is refused;
    absolute symlinks are made relative to the same path in its folder, setuid and setgid bits
    and device files left out. A `colcon_build` names the step in `depends_on`, so the build
    runs again when the sources change.

    `up` only checks it unless `in_up="fix"`. Its problems point to the README section
    `readme`; `role` is the role whose board it fills (default: the first)."""
    return _TarballsUnpacked(name, pins, into, folder_of, strip, readme, role, in_up)
