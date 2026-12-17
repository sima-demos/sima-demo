"""Unpack Debian packages into a folder without root (a sysroot), or source tarballs into folders
of one. sima-demo's `debs_unpacked` and `tarballs_unpacked` steps send this script to the board
and run it there with the board's own Python, one whose `os.path.realpath` takes
`strict=os.path.ALLOW_MISSING` (3.12.11, 3.13.4 or later), as tarfile's own filters need to be
safe:

    python3 - [--board-links] [--cmake-paths] [--board-libs <folder>] <tree> <final> <deb>...
    python3 - --tarballs <strip> <tree> <folder> <tarball> [<folder> <tarball>]...

It fills `<tree>` (a folder that resolves to exactly itself, not `/`; `<final>.new` in practice)
with the files of each `<deb>` in turn: `dpkg-deb --fsys-tarfile` streams them into Python's
tarfile, whose every member passes `_Filter` first. Then it rewrites the absolute variables of
the tree's pkg-config files to lie in `<final>`, the folder the tree is swapped to. With
`--tarballs`, it unpacks each `<tarball>` (any compression tarfile reads) into `<tree>/<folder>`
(relative, without `.` or `..` parts, made before and a real folder), the first `<strip>` parts
of each member's normalized name dropped (a member with no part left, such as the archive's top
folder, is left out), through the same filter, against that folder. Standard library only.

Three options lay the tree out for building on the board itself, next to the board's installed
packages (the board's `/`, a `root` parameter of `unpack` for tests):
- `--board-links`: a symlink whose target the tree lacks (not even as a link) but the board has
  is pointed at the board's file (a -dev package's `libfoo.so -> libfoo.so.1`, whose runtime
  package the board has installed);
- `--cmake-paths`: in the tree's CMake files (`*.cmake`), an absolute `/usr` path the tree has
  is rewritten to lie in `<final>` (a config's `/usr` prefix, its imported libraries);
- `--board-libs <folder>` (absolute, `/usr/lib/aarch64-linux-gnu`): each file and symlink in the
  board's `<folder>` (its subfolders too, its `cmake/` not) the tree lacks at the same path is
  linked into the tree there (configs that look for their files next to themselves).

It never writes outside the tree (for a tarball: its folder), nor through a symlink that leads
out of it: each member is checked against the tree as it is at that moment (the members before
it unpacked), every symlink on its way resolved (a path that cannot be resolved, too long or a
loop, is refused), so a link a package makes and then writes through is caught too; and
nothing but a folder is written at a path that is a symlink already. An absolute symlink is made
relative, to the same path in the tree; a relative one that leads out of the tree is made as it
is, and nothing is ever written through it. A hard link must lead to a regular file in the tree.
Device files and pipes are left out; setuid and setgid bits are dropped. Like tar, the
extraction replaces an entry at a member's own path; nothing else is removed. A pkg-config or
CMake file is rewritten only when it is a regular file in the tree, by renaming a new file over
it. The options replace only symlinks, and make links and folders only where nothing is, each in
a folder of the tree that resolves to exactly itself; they never write on the board's side, and
every link they make resolves into the tree or the board's root.
"""

from __future__ import annotations

import os
import posixpath
import re
import stat
import subprocess
import sys
import tarfile
from collections.abc import Callable

# An absolute pkg-config variable: `prefix=/usr`, `libdir = /usr/lib/aarch64-linux-gnu`.
ABSOLUTE_VARIABLE = re.compile(rb"^([ \t]*[A-Za-z_][A-Za-z0-9_.]*[ \t]*=[ \t]*)/", re.MULTILINE)
# An absolute `/usr` path in a CMake file: not part of a longer path or a variable's value
# (`${prefix}/usr`), and ending where CMake's quoting, lists or arguments end it.
CMAKE_USR_PATH = re.compile(rb'(?<![\w/.$}-])/usr(?:/[^\s";)]*)?(?![^\s";)])')
PARTIAL = ".sima-demo-partial"  # in a rewritten file's folder: its new file or link, until renamed
BOARD = "/"  # the board's root, whose files the options link to
CHUNK = 1 << 16


class Refused(Exception):
    """The script will not go on; the message says why and what to do."""


def _reason(error: OSError) -> str:
    """Why an OS call failed: its `strerror`, else its text, else its class name (this script
    stands alone on the board, so it cannot use `sima_demo.errors.os_reason`)."""
    return error.strerror or str(error) or type(error).__name__


def _inside(tree: str, path: str) -> bool:
    return path == tree or path.startswith(tree.rstrip("/") + "/")


def _real_tree(tree: str) -> bool:
    """Whether `tree` is a folder the script may write in: absolute, not `/`, a folder that
    resolves to exactly itself (no symlink in it or at it, no `.` or `..`). The one check of
    the tree that everything writing in it makes (through `check_tree` or `_replaceable`)."""
    return (
        tree.startswith("/")
        and tree != "/"
        and os.path.isdir(tree)
        and not os.path.islink(tree)
        and os.path.realpath(tree) == tree
    )


def _replaceable(tree: str, path: str) -> bool:
    """Whether the script may make or replace the entry `path`: the tree a real folder
    (`_real_tree`), the path absolute, strictly below it, its own name (not `.` or `..`) in a
    folder of the tree that resolves to exactly itself (no symlink on the way, no `..`)."""
    folder, name = os.path.split(path)
    return (
        _real_tree(tree)
        and path.startswith("/")
        and name not in ("", ".", "..")
        and _inside(tree, folder)
        and os.path.realpath(folder) == folder
    )


def _link(tree: str, path: str, target: str) -> None:
    """A symlink to `target` at `path`, where nothing is: never over an entry."""
    if not _replaceable(tree, path):
        raise Refused(f"refusing to make a link at {path}, out of the tree {tree}")
    os.symlink(target, path)


def _relink(tree: str, path: str, target: str) -> None:
    """The symlink at `path` pointed at `target`: a new link renamed over it, which renaming
    never follows. Only a symlink is replaced, never a file or a folder."""
    if not (_replaceable(tree, path) and os.path.islink(path)):
        raise Refused(f"refusing to replace {path}, no symlink in the tree {tree}")
    temporary = os.path.join(os.path.dirname(path), PARTIAL)
    os.symlink(target, temporary)  # fails where one is: never one that is there
    os.replace(temporary, path)


def _resolved(top: str, path: str) -> str | None:
    """The absolute path `path` under the folder `top` (the tree, or the board's root) with
    every symlink on it resolved, missing parts allowed; None when that lies out of `top` or
    cannot be resolved (too long, a loop)."""
    try:
        real = os.path.realpath(top.rstrip("/") + path, strict=os.path.ALLOW_MISSING)
    except OSError:
        return None
    return real if _inside(top, real) else None


def _entry(top: str, path: str) -> str | None:
    """Where the absolute path `path` lies under the folder `top`: its folder resolved
    (`_resolved`), joined with its last part, which is not followed (a path ending in `.` or
    `..` is resolved whole). None when its folder resolves out of `top` or cannot be resolved."""
    path = path.rstrip("/") or "/"
    folder, name = posixpath.split(path)
    if name in ("", ".", ".."):
        return _resolved(top, path)
    real = _resolved(top, folder)
    return None if real is None else os.path.join(real, name)


def _resolves_in(top: str, path: str) -> bool:
    """Whether `path` exists and resolves to a path under `top`."""
    try:
        real = os.path.realpath(path, strict=True)
    except OSError:
        return False
    return _inside(top, real)


class _Filter:
    """tarfile's extraction filter for one archive (a package, a tarball): `data_filter`'s
    checks, made against the tree as it is when the member comes, except that absolute symlinks
    are made relative instead of refused and relative ones may lead out; the member's mode is
    kept (without setuid and setgid), ownership is not, and device files are left out. With
    `strip`, the first `strip` parts of each member's normalized name (and of a hard link's
    target) are dropped first, and a member with no part left is left out."""

    def __init__(self, tree: str, archive: str, strip: int = 0):
        self.tree = tree
        self.archive = os.path.basename(archive)
        self.strip = strip

    def _refused(self, name: str, why: str) -> Refused:
        return Refused(f"refusing to unpack {self.archive}, whose {name} {why}: check the archive")

    def _stripped(self, name: str) -> str | None:
        """The normalized relative `name` without its first `strip` parts; None when no part is
        left (the root itself, `.`, has none)."""
        if not self.strip:
            return name
        parts = [] if name == "." else name.split("/")
        return "/".join(parts[self.strip :]) or None

    def _in_tree(self, name: str, path: str, why: str) -> str:
        """`path` with every symlink on it resolved, missing parts allowed; Refused (saying
        `why`) when that lies out of the tree, or when it cannot be resolved (too long, a loop),
        which a non-strict `realpath` would give up on and leave as text."""
        try:
            real = os.path.realpath(path, strict=os.path.ALLOW_MISSING)
        except OSError as error:
            why = f"cannot be resolved in the tree ({_reason(error)})"
            raise self._refused(name, why) from error
        if not _inside(self.tree, real):
            raise self._refused(name, why)
        return real

    def __call__(self, member: tarfile.TarInfo, dest: str) -> tarfile.TarInfo | None:
        name = posixpath.normpath(member.name.lstrip("/"))
        if name == ".." or name.startswith("../"):
            raise self._refused(member.name, "lies outside the archive's root")
        name = self._stripped(name)
        if name is None:
            return None  # a folder the strip drops
        if member.isdev():  # character and block devices, pipes
            print(f"leaving out {name} of {self.archive}: a device file", flush=True)
            return None
        # Where it is written: through every symlink the tree has now.
        path = os.path.join(self.tree, name)
        self._in_tree(name, path, f"would be written through a symlink out of {self.tree}")
        if (member.issym() or member.islnk()) and name == ".":
            raise self._refused(name, "is a link in place of the tree itself")
        if not member.isdir() and os.path.islink(path):
            if member.issym() or member.islnk():
                raise self._refused(name, "would replace the link already at its path")
            raise self._refused(name, "would write through the link already at its path")
        # The nearest folder on its way that is there (the member's own path, for a folder)
        # must be a folder, not a link to nothing or a file, which tarfile cannot make into one.
        there = path if member.isdir() else os.path.dirname(path)
        while not os.path.lexists(there):
            there = os.path.dirname(there)
        if not os.path.isdir(there):
            below = os.path.relpath(there, self.tree)
            raise self._refused(
                name, f"lies at or below {below}, which is no folder (a link to nothing, or a file)"
            )
        changes = {"name": name, "uid": None, "gid": None, "uname": None, "gname": None}
        if member.issym() and member.linkname.startswith("/"):
            # The same path in the tree, relative to the folder the link is made in.
            inside = posixpath.normpath("/" + member.linkname.lstrip("/"))  # `..` stops at /
            folder = self._in_tree(name, os.path.dirname(path), "lies out of the tree")
            changes["linkname"] = posixpath.relpath(self.tree + inside.rstrip("/"), folder)
        elif member.islnk():
            linkname = posixpath.normpath(member.linkname.lstrip("/"))
            out = f"is a hard link to {member.linkname}, out of the tree"
            if linkname == ".." or linkname.startswith("../"):
                raise self._refused(name, out)
            linkname = self._stripped(linkname)
            if linkname is None:
                raise self._refused(name, f"is a hard link to {member.linkname}, which is stripped")
            target = os.path.join(self.tree, linkname)
            real = self._in_tree(name, target, out)
            if not os.path.isfile(real):
                raise self._refused(name, f"is a hard link to {member.linkname}, no file in it")
            changes["linkname"] = os.path.relpath(real, self.tree)  # no symlink on the way
        if member.mode is not None and not member.issym():
            mode = member.mode & ~(stat.S_ISUID | stat.S_ISGID)
            if member.isdir():
                mode |= stat.S_IRWXU  # later members and packages write into it
            changes["mode"] = mode
        return member.replace(**changes, deep=False)


def unpack(
    tree: str,
    final: str,
    debs: list[str],
    *,
    board_links: bool = False,
    cmake_paths: bool = False,
    board_libs: str | None = None,
    root: str = BOARD,
) -> None:
    """Unpack `debs` into `tree`, in their order, and rewrite its pkg-config files for `final`;
    with the options, lay it out for building next to the board's root `root` (the module's
    docstring says how)."""
    check_python()
    check_tree(tree)
    if board_libs is not None and not (board_libs.startswith("/") and board_libs != "/"):
        raise Refused(
            f"--board-libs {board_libs} is no absolute folder below /: give the board's library "
            "folder (/usr/lib/aarch64-linux-gnu, say)"
        )
    if board_links or board_libs is not None:
        check_root(root)
    for deb in debs:
        print(f"unpacking {os.path.basename(deb)}", flush=True)
        _extract(tree, deb)
    if board_links:
        print(f"pointed {link_to_board(tree, root)} links at the board's files", flush=True)
    print(f"rewrote {rewrite_pkgconfig(tree, final)} pkg-config files", flush=True)
    if cmake_paths:
        print(f"rewrote {rewrite_cmake(tree, final)} CMake files", flush=True)
    if board_libs is not None:
        count = link_board_libs(tree, root, board_libs)
        print(f"linked {count} of the board's files in {board_libs} into the tree", flush=True)


def unpack_tarballs(tree: str, tarballs: list[tuple[str, str]], strip: int) -> None:
    """Unpack each `(folder, tarball)` into `<tree>/<folder>`, in their order: `folder` is
    relative, without `.` or `..` parts, and already a real folder; the first `strip` parts of
    each member's name are dropped (`_Filter`)."""
    check_python()
    check_tree(tree)
    for folder, tarball in tarballs:
        if folder.startswith("/") or any(part in ("", ".", "..") for part in folder.split("/")):
            raise Refused(f"the folder {folder} is not relative, or has . or .. parts")
        into = os.path.join(tree, folder)
        check_tree(into)
        print(f"unpacking {os.path.basename(tarball)}", flush=True)
        with tarfile.open(tarball, "r:*") as archive:
            archive.errorlevel = 2  # an error tarfile would only log fails the tarball too
            archive.extractall(into, filter=_Filter(into, tarball, strip))


def check_python() -> None:
    """Refused unless this Python's `os.path.realpath` takes `strict=os.path.ALLOW_MISSING`."""
    if not hasattr(os.path, "ALLOW_MISSING"):
        raise Refused(
            f"python3 {sys.version.split()[0]} has no os.path.ALLOW_MISSING, which a safe "
            "unpacking needs: use Python 3.12.11, 3.13.4 or later on the board"
        )


def check_tree(tree: str) -> None:
    """Refused unless `tree` is a real folder (`_real_tree`): absolute, not `/`, no symlink in
    it. Each function that writes in the tree calls it first."""
    if not _real_tree(tree):
        raise Refused(f"{tree} is not a real folder (absolute, not /, no symlink in it)")


def check_root(root: str) -> None:
    """Refused unless the board's root `root` is a real folder: absolute, no symlink in it."""
    if not (root.startswith("/") and os.path.isdir(root) and os.path.realpath(root) == root):
        raise Refused(f"the board's root {root} is not a real folder (absolute, no symlink in it)")


def _extract(tree: str, deb: str) -> None:
    """Stream the package's files from `dpkg-deb --fsys-tarfile` into the tree."""
    check_tree(tree)
    listing = subprocess.Popen(["dpkg-deb", "--fsys-tarfile", deb], stdout=subprocess.PIPE)
    try:
        with tarfile.open(fileobj=listing.stdout, mode="r|") as archive:
            archive.errorlevel = 2  # an error tarfile would only log fails the package too
            archive.extractall(tree, filter=_Filter(tree, deb))
        while listing.stdout.read(CHUNK):  # what follows the archive's end
            pass
    except BaseException:
        listing.stdout.close()  # dpkg-deb stops; its status says nothing more than the error
        listing.wait()
        raise
    listing.stdout.close()
    if listing.wait() != 0:
        raise Refused(f"dpkg-deb could not read {deb} (its error is above)")


def _rewrite_files(tree: str, suffix: str, rewrite: Callable[[bytes], bytes]) -> int:
    """Give each regular file in `tree` whose name ends in `suffix` the text `rewrite` makes of
    its text, where that differs, by renaming a new file with its mode over it. Returns how
    many files it rewrote."""
    check_tree(tree)
    count = 0
    for folder, _, files in os.walk(tree):  # follows no symlink
        for name in files:
            if not name.endswith(suffix):
                continue
            path = os.path.join(folder, name)
            info = os.lstat(path)
            if os.path.islink(path) or not stat.S_ISREG(info.st_mode):
                continue
            descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
            with os.fdopen(descriptor, "rb") as file:
                text = file.read()
            rewritten = rewrite(text)
            if rewritten == text:
                continue
            temporary = os.path.join(folder, PARTIAL)  # O_EXCL: never one that is there
            flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
            descriptor = os.open(temporary, flags, stat.S_IMODE(info.st_mode))
            with os.fdopen(descriptor, "wb") as file:
                file.write(rewritten)
                os.fchmod(file.fileno(), stat.S_IMODE(info.st_mode))
            os.replace(temporary, path)  # renames over the old file, which it never follows
            count += 1
    return count


def rewrite_pkgconfig(tree: str, final: str) -> int:
    """Rewrite each absolute variable (`name=/...`) of the pkg-config files (`*.pc`) in `tree`
    that are regular files to lie in `final`. Returns how many files it rewrote."""
    replacement = final.rstrip("/").encode() + b"/"
    return _rewrite_files(
        tree, ".pc", lambda text: ABSOLUTE_VARIABLE.sub(lambda match: match[1] + replacement, text)
    )


def rewrite_cmake(tree: str, final: str) -> int:
    """Rewrite each absolute `/usr` path in the CMake files (`*.cmake`) in `tree` that are
    regular files to lie in `final`, where the tree has that path (its last part followed, a
    link to the board's file too); a path only the board has stays. Returns how many files it
    rewrote."""
    prefix = final.rstrip("/").encode()

    def in_tree(match: re.Match[bytes]) -> bytes:
        entry = _entry(tree, os.fsdecode(match[0]))
        return prefix + match[0] if entry is not None and os.path.exists(entry) else match[0]

    return _rewrite_files(tree, ".cmake", lambda text: CMAKE_USR_PATH.sub(in_tree, text))


def _links(tree: str) -> list[str]:
    """The symlinks in `tree`, found without following any."""
    return [
        os.path.join(folder, name)
        for folder, folders, files in os.walk(tree)  # follows no symlink
        for name in folders + files
        if os.path.islink(os.path.join(folder, name))
    ]


def link_to_board(tree: str, root: str) -> int:
    """Point each symlink in `tree` whose target the tree lacks (not even as a link) at that
    path under the board's root `root`, where the board has it (it resolves under `root`).
    Returns how many links it pointed there."""
    check_tree(tree)
    count = 0
    for link in _links(tree):
        target = os.readlink(link)
        here = posixpath.normpath("/" + os.path.relpath(os.path.dirname(link), tree))
        path = posixpath.join(here, target)  # as on the board: an absolute target as it is
        entry = _entry(tree, path)
        if entry is not None and os.path.lexists(entry):
            continue  # the tree has it
        board = _entry(root, path)
        if board is None or not _resolves_in(root, board):
            continue  # nor the board: left as it is
        _relink(tree, link, board)
        count += 1
    return count


def link_board_libs(tree: str, root: str, folder: str) -> int:
    """Link each file and symlink in the board's `folder` (below `root`; its subfolders too, not
    its `cmake/`) that resolves under `root` into the tree at the same path, where the tree has
    nothing and that path's folder resolves in the tree. Returns how many it linked; Refused
    when that folder and the tree meet (it would walk what it links into)."""
    check_tree(tree)
    board = _resolved(root, folder)
    if board is None or not os.path.isdir(board):
        return 0  # the board has no such folder
    if _inside(board, tree) or _inside(tree, board):
        raise Refused(
            f"--board-libs {folder} is {board}, which meets the tree {tree}: give board_libs a "
            "board folder that neither holds the tree nor lies in it"
        )
    count = 0
    for here, folders, files in os.walk(board):  # follows no symlink
        below = os.path.relpath(here, board)
        if below == ".":
            folders[:] = [name for name in folders if name != "cmake"]
        places = [name for name in folders if os.path.islink(os.path.join(here, name))]
        places += files
        if not places:
            continue
        inside = _resolved(tree, posixpath.normpath(posixpath.join(folder, below)))
        if inside is None:
            continue  # through a link out of the tree
        made = False
        for name in places:
            source, path = os.path.join(here, name), os.path.join(inside, name)
            if os.path.lexists(path) or not _resolves_in(root, source):
                continue
            if not made:
                try:
                    os.makedirs(inside, exist_ok=True)
                except (FileExistsError, NotADirectoryError):
                    break  # a file of the tree's where the folder would be
                made = True
            _link(tree, path, source)
            count += 1
    return count


USAGE = (
    "sima-demo: usage: python3 - [--board-links] [--cmake-paths] [--board-libs <folder>] "
    "<tree> <final> <deb>..., or python3 - --tarballs <strip> <tree> <folder> <tarball> "
    "[<folder> <tarball>]..."
)


def _command(arguments: list[str], root: str) -> Callable[[], None] | None:
    """What the command line asks for, ready to run; None when it cannot be read."""
    arguments = list(arguments)
    if arguments[:1] == ["--tarballs"]:
        strip, rest = arguments[1:2], arguments[2:]
        if not (strip and strip[0].isascii() and strip[0].isdigit()):
            return None
        if len(rest) < 3 or len(rest) % 2 != 1:
            return None
        pairs = list(zip(rest[1::2], rest[2::2], strict=True))
        return lambda: unpack_tarballs(rest[0], pairs, int(strip[0]))
    options: dict = {}
    while arguments and arguments[0].startswith("--"):
        option = arguments.pop(0)
        if option in ("--board-links", "--cmake-paths"):
            options[option[2:].replace("-", "_")] = True
        elif option == "--board-libs" and arguments:
            options["board_libs"] = arguments.pop(0)
        else:
            return None
    if len(arguments) < 3:
        return None
    return lambda: unpack(arguments[0], arguments[1], arguments[2:], **options, root=root)


def main(arguments: list[str], root: str = BOARD) -> int:
    """The script's command line; `root` is the board's root (a folder in tests)."""
    command = _command(arguments, root)
    if command is None:
        print(USAGE, file=sys.stderr)
        return 2
    try:
        command()
    except (Refused, OSError, tarfile.TarError) as error:
        print(f"sima-demo: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
