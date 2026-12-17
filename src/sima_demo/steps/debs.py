"""Ready-made steps for Debian packages on the board: installed with apt and held, or unpacked
into a folder without sudo (a sysroot).

Both take pinned `.deb` files (a list of `Pinned`, or a function of the context giving one),
which `ctx.fetch_to_board` puts into the demo's download folder on the board (an offline board
gets them from the host), and run their long board command with `ctx.run_long`, named after the
step: its log is `<state folder>/logs/<name>.log` on the board. Package names reach the shell
only after `deb_name`'s rule, and every path quoted.

`debs_installed` installs the files with `sudo -n apt-get install` and holds the packages named
in `hold` (`apt-mark hold`). The board user needs sudo without a password for it; without, the
fix fails with the commands to run on the board by hand.

`debs_unpacked` unpacks the files into a folder (`into`, resolved like `board_tree`'s board path)
without sudo. Its long command owns `<into>.new` and the stamp: it removes the stamp, deletes
what an earlier run left in `.new` (the guarded board delete), makes it, and runs `_sysroot.py`
with the board's `python3`, which unpacks the files into it (through tarfile and a filter that
writes nothing out of it), makes absolute symlinks relative and rewrites the absolute variables
of its pkg-config files to `<into>` (and, with its options, points links and CMake files at the
board's own files); then it swaps `.new` in (`board_swap_command`) and writes the stamp last:
one hash of the files' sorted sha256s, of the script and of its options. So a run the next
setup collects or follows (`ctx.run_long`) is finished whole.
"""

from __future__ import annotations

import hashlib
import posixpath
import shlex
from collections.abc import Callable, Mapping, Sequence
from importlib import resources
from typing import TYPE_CHECKING

from sima_demo.context import demo_code
from sima_demo.safety import board_delete_command, real_folder
from sima_demo.steps import Problem, StepFailed, in_up_value, long_command_name
from sima_demo.steps.board import deb_name, deb_version, deb_versions_command, key_values
from sima_demo.steps.downloads import Pinned
from sima_demo.steps.stamp import inputs_hash
from sima_demo.steps.trees import BoardFolder, Target, root_missing

if TYPE_CHECKING:
    from sima_demo.context import Context

Debs = Sequence[Pinned] | Callable[["Context"], Sequence[Pinned]]
INSTALL = (
    "DEBIAN_FRONTEND=noninteractive",  # sudo sets it for apt-get: no questions
    "apt-get",
    "install",
    "-y",
    "--allow-downgrades",
    "--allow-change-held-packages",
    "-o",
    "Dpkg::Options::=--force-confdef",  # changed config files: the default, else the old one
    "-o",
    "Dpkg::Options::=--force-confold",
    "-o",
    "DPkg::Lock::Timeout=300",  # wait for a lock another apt (an update service) holds
)
ARCHIVE_UPDATE = ("apt-get", "update")
ARCHIVE_INSTALL = (
    "apt-get",
    "install",
    "-y",
    "--no-install-recommends",
    "-o",
    "DPkg::Lock::Timeout=300",
)
INSTALL_PROGRESS = "^(Unpacking|Setting up) "  # apt's lines setup prints
UNPACK_PROGRESS = "^unpacking "  # _sysroot.py's lines setup prints
HELD = "held "  # the check's lines for the packages apt-mark holds
SYSROOT = resources.files("sima_demo.steps").joinpath("_sysroot.py").read_text()
END = "SIMA_DEMO_SYSROOT"  # the here-document's end, which no line of the script is
if END in SYSROOT.splitlines():
    raise RuntimeError(f"_sysroot.py holds the line {END}, which ends its here-document")
SYSROOT_SHA256 = hashlib.sha256(SYSROOT.encode()).hexdigest()


def _debs(debs: object) -> list[Pinned]:
    if (
        isinstance(debs, (str, Pinned))
        or not isinstance(debs, Sequence)
        or not debs
        or not all(isinstance(deb, Pinned) for deb in debs)
    ):
        raise ValueError(f"the debs are a list of Pinned files, at least one, not {debs!r}")
    return list(debs)


def _pins(name: str, debs: Debs, ctx: Context) -> list[Pinned]:
    """The step's pins: as given, or what its function gives for `ctx`, checked."""
    if not callable(debs):
        return list(debs)
    with demo_code(f"debs of {name}"):
        given = debs(ctx)
    try:
        return _debs(given)
    except ValueError as error:
        raise StepFailed(f"the debs of {name}: {error}") from error


def _sums(pins: Sequence[Pinned]) -> str:
    """The pins' sha256s, sorted, one a line."""
    return "\n".join(sorted({pin.sha256 for pin in pins}))


class _DebsInstalled:
    fixable = True
    optional = False

    def __init__(
        self,
        name: str,
        debs: Debs,
        packages: Mapping[str, str],
        hold: Sequence[str],
        archive: Sequence[str],
        readme: str,
        role: str | None,
        in_up: str,
    ):
        self.name = self.long_command = long_command_name(name, "Debian packages")
        self.in_up = in_up_value(name, in_up)
        self.debs = debs if callable(debs) else _debs(debs)
        if not isinstance(packages, Mapping) or not packages:
            raise ValueError(
                f"packages maps the installed packages to their versions: {packages!r}"
            )
        self.packages = {deb_name(key): deb_version(value) for key, value in packages.items()}
        if isinstance(hold, str) or not isinstance(hold, Sequence):
            raise ValueError(f"hold is a list of package names, not {hold!r}")
        self.hold = tuple(dict.fromkeys(deb_name(package) for package in hold))
        if unchecked := [package for package in self.hold if package not in self.packages]:
            raise ValueError(
                f"hold names {', '.join(unchecked)}, which packages does not: hold only packages "
                "whose version the step checks"
            )
        if isinstance(archive, str) or not isinstance(archive, Sequence):
            raise ValueError(f"archive is a list of package names, not {archive!r}")
        self.archive = tuple(dict.fromkeys(deb_name(package) for package in archive))
        if both := [package for package in self.archive if package in self.packages]:
            raise ValueError(
                f"archive names {', '.join(both)}, which packages has: a package is pinned "
                "to a version or taken from the archive in any version, not both"
            )
        self.readme = readme
        self.role = role

    def _archive_missing(self, ctx: Context) -> list[str]:
        """The archive packages not installed (`dpkg-query` status `ii` or `hi`)."""
        if not self.archive:
            return []
        out = ctx.remote.run(deb_versions_command(self.archive), check=False).stdout
        versions = key_values(out)
        return [package for package in self.archive if f"deb:{package}" not in versions]

    def check(self, ctx: Context) -> Problem | None:
        command = deb_versions_command([*self.packages, *self.archive])
        if self.hold:
            command += f"; apt-mark showhold 2>/dev/null | awk '{{print \"{HELD}\" $0}}'"
        out = ctx.remote.run(command, check=False).stdout
        versions = key_values(out)
        held = {
            line.removeprefix(HELD).split(":")[0]  # a foreign architecture's `name:arch`
            for line in out.splitlines()
            if line.startswith(HELD)
        }
        found = []
        for package, wanted in self.packages.items():
            have = versions.get(f"deb:{package}")
            if have != wanted:
                found.append(f"{package} {have or 'not installed'}, wanted {wanted}")
        found += [
            f"{package} not installed"
            for package in self.archive
            if f"deb:{package}" not in versions
        ]
        found += [f"{package} not held" for package in self.hold if package not in held]
        if not found:
            return None
        some = any(f"deb:{package}" in versions for package in [*self.packages, *self.archive])
        return Problem("; ".join(found), self.readme, state="outdated" if some else "missing")

    def fix(self, ctx: Context) -> None:
        missing = self._archive_missing(ctx)
        if missing and ctx.board.offline:
            raise StepFailed(
                f"{', '.join(missing)} are not installed and the board {ctx.board.ssh_target} "
                f"is offline: install them by hand ({self.readme})"
            )
        pins = _pins(self.name, self.debs, ctx)
        paths = list(ctx.fetch_to_board(pins).values())
        commands = [shlex.join([*INSTALL, *paths])]
        if self.hold:
            commands.append(shlex.join(["apt-mark", "hold", *self.hold]))
        if missing:
            commands += [shlex.join(ARCHIVE_UPDATE), shlex.join([*ARCHIVE_INSTALL, *missing])]
        packages = ", ".join([*self.packages, *missing])
        if ctx.remote.run("sudo -n true", check=False).returncode != 0:
            by_hand = " && ".join(f"sudo {command}" for command in commands)
            raise StepFailed(
                f"the board user cannot use sudo without a password, which installing "
                f"{packages} needs: run on the board {by_hand}, then ./demo.py setup again"
            )
        ctx.say(f"  installing {packages} on the board")
        # The sums in the text: other files under the same names are another run.
        inputs = {"debs": _sums(pins)} | ({"archive": " ".join(missing)} if missing else {})
        script = [
            f"# debs_installed {self.name} {inputs_hash(inputs)}",
            " && ".join(f"sudo -n {command}" for command in commands),
        ]
        ctx.run_long(self.name, "\n".join(script), progress=INSTALL_PROGRESS)


def debs_installed(
    name: str,
    debs: Debs,
    *,
    packages: Mapping[str, str],
    hold: Sequence[str] = (),
    archive: Sequence[str] = (),
    readme: str,
    role: str | None = None,
    in_up: str = "check",
):
    """The pinned `.deb` files `debs` (a list of `Pinned`, or a function of the context giving
    one) are installed on the board with apt, and the packages in `hold` held.

    The step is OK when `dpkg-query` finds each package of `packages` installed (held or not) in
    exactly its version, and `apt-mark showhold` lists each one of `hold` (which `packages` must
    name). The fix fetches the files (`ctx.fetch_to_board`) and runs, as a long board command
    named `name` (a-z, 0-9, `_`, `-`, not one of the demo's parts), `sudo -n
    DEBIAN_FRONTEND=noninteractive apt-get install -y --allow-downgrades
    --allow-change-held-packages -o Dpkg::Options::=--force-confdef -o
    Dpkg::Options::=--force-confold <the files>` and `sudo -n apt-mark hold <hold>`; apt takes
    what the files depend on from the board's package sources, and may change other held
    packages too. The apt install of the files waits up to 300 s for a dpkg lock (`-o
    DPkg::Lock::Timeout=300`).

    `archive` names packages (Debian package names, not in `packages`) installed from the board's
    configured Debian archive in any version: each must be installed (`dpkg-query` status `ii` or
    `hi`), else the check says it is missing. The fix, for those missing only, adds `sudo -n
    apt-get update` and `sudo -n apt-get install -y --no-install-recommends -o
    DPkg::Lock::Timeout=300 <the names>` after the files. An offline board (`offline = true`)
    with archive packages missing fails with the names to install by hand.

    When the board user cannot use
    sudo without a password, it fails with the commands to run on the board by hand instead.
    `up` only checks it unless `in_up="fix"` (it needs sudo and may take long). Its problems
    point to the README section `readme`; `role` is the role whose board it installs on
    (default: the first)."""
    return _DebsInstalled(name, debs, packages, hold, archive, readme, role, in_up)


def _board_libs(folder: object) -> str | None:
    """`board_libs` checked: None, or an absolute, normalized board folder other than `/`."""
    if folder is None:
        return None
    if not (
        isinstance(folder, str)
        and folder.startswith("/")
        and folder != "/"
        and posixpath.normpath(folder) == folder
    ):
        raise ValueError(
            f"board_libs is an absolute folder on the board below / (such as "
            f"/usr/lib/aarch64-linux-gnu), without . or .. parts, not {folder!r}"
        )
    return folder


class _DebsUnpacked(BoardFolder):
    kind = "debs_unpacked"

    def __init__(
        self,
        name: str,
        debs: Debs,
        into: str,
        layout: tuple[bool, bool, str | None],
        readme: str,
        role: str | None,
        in_up: str,
    ):
        super().__init__(long_command_name(name, "Debian packages"), into, readme, role, in_up)
        self.long_command = self.name
        self.debs = debs if callable(debs) else _debs(debs)
        board_links, cmake_paths, board_libs = layout
        self.options: list[str] = []  # _sysroot.py's, in its order
        self.options += ["--board-links"] if board_links else []
        self.options += ["--cmake-paths"] if cmake_paths else []
        self.options += ["--board-libs", board_libs] if board_libs is not None else []

    def _value(self, pins: Sequence[Pinned]) -> str:
        """The stamp: the pins' sorted sha256s, the script that unpacks them and its options
        (none without, so a folder unpacked before the options existed keeps its stamp)."""
        inputs = {"debs": _sums(pins), "_sysroot.py": SYSROOT_SHA256}
        return inputs_hash(inputs | ({"options": shlex.join(self.options)} if self.options else {}))

    def check(self, ctx: Context) -> Problem | None:
        self._refuse_nfs(ctx)
        return self._compare(
            ctx,
            self._value(_pins(self.name, self.debs, ctx)),
            "its packages changed since they were unpacked, or the unpacking did not finish",
        )

    def fix(self, ctx: Context) -> None:
        self._refuse_nfs(ctx)
        pins = _pins(self.name, self.debs, ctx)
        target = self._target(ctx)
        paths = list(ctx.fetch_to_board(pins).values())  # before the old folder's stamp goes
        value = self._value(pins)
        ctx.say(f"  unpacking {len(paths)} packages into {target.out}")
        ctx.run_long(self.name, self._script(ctx, target, paths, value), progress=UNPACK_PROGRESS)

    def _script(self, ctx: Context, target: Target, paths: list[str], value: str) -> str:
        """The long command, which owns everything from the stamp to the stamp: it removes the
        stamp (so a run stopped anywhere runs again), deletes what an earlier run left in
        `.new`, makes it (below the root, which must exist, every folder checked), fills it,
        swaps it in and writes the stamp last. So a run collected or followed by a later setup
        is finished whole, its stamp stays, and two runs never swap in each other's `.new`. The
        stamp in its text makes other files under the same names, or another script, another
        run."""
        new, root = target.new, target.root
        fresh = [
            self._stamp(ctx).remove_command(),
            board_delete_command(new, root, home=ctx.remote.home()),
            self._make_folders(root, root_missing(ctx, root), target.out, [new]),
            real_folder(new),
        ]
        finish = [self._writable(target), target.swap, self._stamp(ctx).write_command(value)]
        arguments = shlex.join([*self.options, new, target.out, *paths])
        return (
            f"# debs_unpacked {self.name} {value}\n"
            f"{' && '.join(fresh)} && python3 - {arguments} <<'{END}' || exit 1\n"
            f"{SYSROOT}{END}\n"
            f"{' && '.join(finish)}"
        )


def debs_unpacked(
    name: str,
    debs: Debs,
    into: str,
    *,
    readme: str,
    board_links: bool = False,
    cmake_paths: bool = False,
    board_libs: str | None = None,
    role: str | None = None,
    in_up: str = "check",
):
    """The pinned `.deb` files `debs` (a list of `Pinned`, or a function of the context giving
    one) are unpacked into the board folder `into`, without sudo: a sysroot to build against.

    `into` is a board path as `board_tree` takes it: relative to the demo's board folder's
    `trees`, or absolute, strictly inside one of the demo's `board_folders`; it may not meet a
    board tree's folders, and the demo's folder must be on the board (not with a checkout the
    board sees over nfs). The step is OK when the folder is there and its stamp is the hash of
    the files' sorted sha256s (their order does not count) and of the unpacking script. The fix
    fetches the files (`ctx.fetch_to_board`) and, as a long board command named `name` (a-z,
    0-9, `_`, `-`, not one of the demo's parts), makes `<into>.new` afresh and unpacks them into
    it in their order (`dpkg-deb --fsys-tarfile` into Python's tarfile, on the board), every
    absolute symlink made relative to the same path in the folder, the absolute variables of
    its pkg-config files (`libdir=/usr/lib`) rewritten to lie in `into`; then it swaps that in
    for the old folder (deleted with the guarded delete) and writes the stamp. A package that
    would write out of the folder (through a symlink, a hard link or its names) is refused.

    Three options lay the folder out for building on the board itself, against the board's
    installed packages and these; each works in `.new`, before the swap, and each one's value
    is part of the stamp, so changing it unpacks the folder again:
    - `board_links`: a symlink whose target the folder lacks (not even as a link) but the
      board's `/` has is pointed at the board's file (a -dev package's `libfoo.so ->
      libfoo.so.1`, whose runtime package the board has installed); else it stays;
    - `cmake_paths`: in the folder's CMake files (`*.cmake`), an absolute `/usr` path the folder
      has (`set(FOO_ROOT "/usr")`, an imported library) is rewritten to lie in `into`; a path
      only the board has, or a relative one, stays;
    - `board_libs`: a board folder (absolute, such as `/usr/lib/aarch64-linux-gnu`): each file
      there (its subfolders too, its `cmake/` not) the folder lacks at the same path is linked
      into it there (configs that look for their files next to themselves).
    The links they make point at the board's files or into the folder, never elsewhere.

    `up` only checks it unless `in_up="fix"`. Its problems point to the README section
    `readme`; `role` is the role whose board it fills (default: the first)."""
    for option, value in (("board_links", board_links), ("cmake_paths", cmake_paths)):
        if not isinstance(value, bool):
            raise ValueError(f"{option} is True or False, not {value!r}")
    layout = (board_links, cmake_paths, _board_libs(board_libs))
    return _DebsUnpacked(name, debs, into, layout, readme, role, in_up)
