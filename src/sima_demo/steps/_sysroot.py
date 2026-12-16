"""Unpack Debian packages into a folder without root: a sysroot. sima-demo's `debs_unpacked` step
sends this script to the board and runs it there with the board's own Python, one whose
`os.path.realpath` takes `strict=os.path.ALLOW_MISSING` (3.12.11, 3.13.4 or later), as tarfile's
own filters need to be safe:

    python3 - <tree> <final> <deb>...

It fills `<tree>` (a folder that resolves to exactly itself, `<final>.new` in practice) with the
files of each `<deb>` in turn: `dpkg-deb --fsys-tarfile` streams them into Python's tarfile,
whose every member passes `_Filter` first. Then it rewrites the absolute variables of the tree's
pkg-config files to lie in `<final>`, the folder the tree is swapped to. Standard library only.

It never writes outside the tree, nor through a symlink that leads out of it: each member is
checked against the tree as it is at that moment (the members before it unpacked), every symlink
on its way resolved (a path that cannot be resolved, too long or a loop, is refused), so a link
a package makes and then writes through is caught too; and nothing but a folder is written at a
path that is a symlink already. An absolute symlink is made relative, to the same path in the
tree; a relative one that leads out of the tree is made as it is, and nothing is ever written
through it. A hard link must lead to a regular file in the tree. Device files and pipes are left
out; setuid and setgid bits are dropped. Like tar, the extraction replaces an entry at a
member's own path; nothing else is removed. A pkg-config file is rewritten only when it is a
regular file in the tree, by renaming a new file over it.
"""

from __future__ import annotations

import os
import posixpath
import re
import stat
import subprocess
import sys
import tarfile

# An absolute pkg-config variable: `prefix=/usr`, `libdir = /usr/lib/aarch64-linux-gnu`.
ABSOLUTE_VARIABLE = re.compile(rb"^([ \t]*[A-Za-z_][A-Za-z0-9_.]*[ \t]*=[ \t]*)/", re.MULTILINE)
PARTIAL = ".sima-demo-partial"  # in a pkg-config file's folder: its new text, until renamed
CHUNK = 1 << 16


class Refused(Exception):
    """The script will not go on; the message says why and what to do."""


def _reason(error: OSError) -> str:
    """Why an OS call failed: its `strerror`, else its text, else its class name (this script
    stands alone on the board, so it cannot use `sima_demo.errors.os_reason`)."""
    return error.strerror or str(error) or type(error).__name__


def _inside(tree: str, path: str) -> bool:
    return path == tree or path.startswith(tree + "/")


class _Filter:
    """tarfile's extraction filter for one package: `data_filter`'s checks, made against the tree
    as it is when the member comes, except that absolute symlinks are made relative instead of
    refused and relative ones may lead out; the member's mode is kept (without setuid and
    setgid), ownership is not, and device files are left out."""

    def __init__(self, tree: str, deb: str):
        self.tree = tree
        self.deb = os.path.basename(deb)

    def _refused(self, name: str, why: str) -> Refused:
        return Refused(f"refusing to unpack {self.deb}, whose {name} {why}: check the package")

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
            raise self._refused(member.name, "lies outside the package's root")
        if member.isdev():  # character and block devices, pipes
            print(f"leaving out {name} of {self.deb}: a device file", flush=True)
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
            target = os.path.join(self.tree, linkname)
            out = f"is a hard link to {member.linkname}, out of the tree"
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


def unpack(tree: str, final: str, debs: list[str]) -> None:
    """Unpack `debs` into `tree`, in their order, and rewrite its pkg-config files for `final`."""
    if not hasattr(os.path, "ALLOW_MISSING"):
        raise Refused(
            f"python3 {sys.version.split()[0]} has no os.path.ALLOW_MISSING, which a safe "
            "unpacking needs: use Python 3.12.11, 3.13.4 or later on the board"
        )
    if not (
        tree.startswith("/")
        and os.path.isdir(tree)
        and not os.path.islink(tree)
        and os.path.realpath(tree) == tree
    ):
        raise Refused(f"{tree} is not a real folder (absolute, no symlink in it)")
    for deb in debs:
        print(f"unpacking {os.path.basename(deb)}", flush=True)
        _extract(tree, deb)
    print(f"rewrote {rewrite_pkgconfig(tree, final)} pkg-config files", flush=True)


def _extract(tree: str, deb: str) -> None:
    """Stream the package's files from `dpkg-deb --fsys-tarfile` into the tree."""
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


def rewrite_pkgconfig(tree: str, final: str) -> int:
    """Rewrite each absolute variable (`name=/...`) of the pkg-config files (`*.pc`) in `tree`
    that are regular files to lie in `final`. Returns how many files it rewrote."""
    count = 0
    replacement = final.rstrip("/").encode() + b"/"
    for folder, _, files in os.walk(tree):  # follows no symlink
        for name in files:
            if not name.endswith(".pc"):
                continue
            path = os.path.join(folder, name)
            info = os.lstat(path)
            if os.path.islink(path) or not stat.S_ISREG(info.st_mode):
                continue
            descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
            with os.fdopen(descriptor, "rb") as file:
                text = file.read()
            rewritten = ABSOLUTE_VARIABLE.sub(lambda match: match[1] + replacement, text)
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


def main(arguments: list[str]) -> int:
    if len(arguments) < 3:
        print("sima-demo: usage: python3 - <tree> <final> <deb>...", file=sys.stderr)
        return 2
    try:
        unpack(arguments[0], arguments[1], arguments[2:])
    except (Refused, OSError, tarfile.TarError) as error:
        print(f"sima-demo: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
