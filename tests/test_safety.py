"""The guarded delete. No test here deletes anything: refusals run on plain strings or against a
stub remover that only records its calls, and the symlink cases call `check_delete_path` alone."""

import fcntl
import io
import os
import re
import shlex
import shutil
import stat
import subprocess
import sys
import tempfile
from collections.abc import Callable, Sequence
from pathlib import Path

import pytest

from sima_demo import safety
from sima_demo.errors import os_reason
from sima_demo.safety import (
    BOARD_MOUNTS_AWK,
    MOUNTINFO,
    ON_THIS_HOST,
    UnsafeDelete,
    board_delete_command,
    board_folder_command,
    board_remove_files_command,
    board_rotate_file_command,
    board_write_file_command,
    check_board_path,
    check_delete_path,
    check_delete_root,
    check_home,
    check_mounts,
    check_stale_partial,
    check_tree,
    choose_delete_root,
    create_host_partial,
    folders_below,
    guarded_delete,
    host_file_replacing,
    host_partial,
    remove_host_partial,
    swap_command,
    write_replacing,
)

HOME = "/nonexistent-sima-demo-test/home/ann"
ROOT = "/nonexistent-sima-demo-test/checkout/.demo"
BOARD_HOME = "/home/sima"
BOARD_ROOT = "/home/sima/sima-demo/hand-pose"


class Recorder:
    """A remover that only records the paths it was given."""

    def __init__(self):
        self.calls: list[str] = []

    def __call__(self, path: str) -> None:
        self.calls.append(path)


REFUSED_PATHS = [
    "",
    None,
    "/",
    "//",
    "~",
    "~/x",
    "$HOME",
    ".",
    "..",
    "./x",
    "a/b",
    ".demo/a",
    ROOT,
    ROOT + "/",
    ROOT + "/.",
    ROOT + "//./",
    ROOT + "/..",
    ROOT + "/../x",
    ROOT + "/a/../../x",
    ROOT + "/a/..",
    ROOT + "-other/a",
    "/nonexistent-sima-demo-test/checkout",
    "/nonexistent-sima-demo-test/elsewhere/a",
    HOME,
    "/home",
    ROOT + "/a\0b",
]

REFUSED_ROOTS = [
    "",
    None,
    "/",
    "//",
    "/.",
    "/./",
    "~",
    "~/x",
    "$HOME",
    "$HOME/x",
    ".",
    "..",
    "relative/root",
    "/srv",
    "/srv/",
    "/home",
    HOME,
    HOME + "/",
    HOME + "/.",
    "/nonexistent-sima-demo-test/home",  # contains the home folder
    "/nonexistent-sima-demo-test/home/ann/../x",
    "/nonexistent-sima-demo-test/x\0",
]


@pytest.mark.parametrize("path", REFUSED_PATHS)
def test_refused_paths(path):
    with pytest.raises(UnsafeDelete, match="refusing to delete"):
        check_delete_path(path, ROOT, home=HOME)


@pytest.mark.parametrize("root", REFUSED_ROOTS)
def test_refused_roots(root):
    with pytest.raises(UnsafeDelete, match="refusing to delete"):
        check_delete_path(f"{root}/a/b", root, home=HOME)


@pytest.mark.parametrize("home", ["", None, "~", "relative/home"])
def test_a_home_that_is_not_an_absolute_path_refuses_everything(home):
    with pytest.raises(UnsafeDelete, match="home folder"):
        check_delete_path(ROOT + "/a", ROOT, home=home)


def test_home_of_slash_still_allows_a_deep_root():
    assert check_delete_path(ROOT + "/a", ROOT, home="/") == ROOT + "/a"


@pytest.mark.parametrize(
    ("path", "expected"),
    [
        (ROOT + "/a/b", ROOT + "/a/b"),
        (ROOT + "/a", ROOT + "/a"),
        (ROOT + "/a/b/", ROOT + "/a/b"),
        (ROOT + "//a/./b", ROOT + "/a/b"),
        (ROOT + "/~", ROOT + "/~"),
        (ROOT + "/a b/it's", ROOT + "/a b/it's"),
    ],
)
def test_accepted_paths_come_back_normalised(path, expected):
    assert check_delete_path(path, ROOT, home=HOME) == expected


def test_root_is_compared_normalised():
    assert check_delete_path(ROOT + "/a", ROOT + "//./", home=HOME) == ROOT + "/a"


def test_check_delete_root_takes_homes_as_a_sequence_not_a_string():
    with pytest.raises(TypeError, match="not one string"):
        check_delete_root(ROOT, homes=HOME)


def test_check_delete_root():
    assert check_delete_root("/data//demos/", homes=()) == "/data/demos"
    assert check_delete_root(BOARD_ROOT, homes=[BOARD_HOME]) == BOARD_ROOT
    for root in REFUSED_ROOTS:
        with pytest.raises(UnsafeDelete):
            check_delete_root(root, homes=[HOME])


def test_the_message_names_the_path_and_the_reason():
    with pytest.raises(UnsafeDelete, match=r"'/elsewhere/a'.*not strictly inside"):
        check_delete_path("/elsewhere/a", ROOT, home=HOME)


@pytest.mark.parametrize("path", REFUSED_PATHS)
def test_guarded_delete_never_calls_the_remover_for_a_refused_path(path):
    remover = Recorder()
    with pytest.raises(UnsafeDelete):
        guarded_delete(path, ROOT, remover, home=HOME)
    assert remover.calls == []


@pytest.mark.parametrize("root", REFUSED_ROOTS)
def test_guarded_delete_never_calls_the_remover_for_a_refused_root(root):
    remover = Recorder()
    with pytest.raises(UnsafeDelete):
        guarded_delete(f"{root}/a/b", root, remover, home=HOME)
    assert remover.calls == []


def test_guarded_delete_passes_the_normalised_path_once():
    remover = Recorder()
    guarded_delete(ROOT + "//a/./b/", ROOT, remover, home=HOME)
    assert remover.calls == [ROOT + "/a/b"]


# Several roots: which one a delete goes through, on strings alone.

DECLARED_ROOT = "/media/nvme/stack"  # a folder a demo declares beside its board folder


def test_choose_delete_root_gives_the_root_the_path_is_strictly_inside():
    roots = [BOARD_ROOT, DECLARED_ROOT]
    assert choose_delete_root(BOARD_ROOT + "/lib", roots, home=BOARD_HOME) == BOARD_ROOT
    assert choose_delete_root(DECLARED_ROOT + "//build/", roots, home=BOARD_HOME) == DECLARED_ROOT


def test_board_delete_outside_every_root_is_refused():
    roots = [BOARD_ROOT, DECLARED_ROOT]
    for path in (
        BOARD_ROOT,
        DECLARED_ROOT,
        "/media/nvme",
        "/media/nvme/stack-other/x",
        "/home/sima/sima-demo/other/x",
        BOARD_HOME,
    ):
        with pytest.raises(UnsafeDelete) as refused:
            choose_delete_root(path, roots, home=BOARD_HOME)
        assert str(refused.value) == (
            f"refusing to delete {path!r}: not strictly inside {BOARD_ROOT!r} or {DECLARED_ROOT!r}"
        )


@pytest.mark.parametrize("path", REFUSED_PATHS)
def test_choose_delete_root_refuses_what_check_delete_path_refuses(path):
    with pytest.raises(UnsafeDelete, match="refusing to delete"):
        choose_delete_root(path, [ROOT, DECLARED_ROOT], home=HOME)


@pytest.mark.parametrize("root", REFUSED_ROOTS)
def test_choose_delete_root_refuses_a_refused_root_among_them(root):
    with pytest.raises(UnsafeDelete, match="refusing to delete"):
        choose_delete_root(f"{DECLARED_ROOT}/a", [root, DECLARED_ROOT], home=HOME)
    with pytest.raises(UnsafeDelete, match="refusing to delete"):
        choose_delete_root(f"{DECLARED_ROOT}/a", [DECLARED_ROOT, root], home=HOME)


def test_choose_delete_root_takes_roots_as_a_sequence_not_a_string():
    with pytest.raises(TypeError, match="not one string"):
        choose_delete_root(ROOT + "/a", ROOT, home=HOME)
    with pytest.raises(UnsafeDelete, match="none given"):
        choose_delete_root(ROOT + "/a", [], home=HOME)


# Symlinks: real objects in a fresh tmp_path, checked with check_delete_path only (no remover).


@pytest.fixture
def tree(tmp_path):
    """root/ with a real folder, a symlinked folder, a symlinked file and a dangling symlink."""
    root = tmp_path / "checkout" / ".demo"
    (root / "real" / "sub").mkdir(parents=True)
    elsewhere = tmp_path / "elsewhere"
    (elsewhere / "sub").mkdir(parents=True)
    (elsewhere / "file").write_text("keep")
    (root / "linked-dir").symlink_to(elsewhere, target_is_directory=True)
    (root / "linked-file").symlink_to(elsewhere / "file")
    (root / "dangling").symlink_to(tmp_path / "missing")
    return root


@pytest.mark.parametrize("name", ["linked-dir", "linked-dir/", "linked-file", "dangling"])
def test_a_symlink_target_is_refused(tree, tmp_path, name):
    with pytest.raises(UnsafeDelete, match="is a symlink"):
        check_delete_path(f"{tree}/{name}", str(tree), home=str(tmp_path / "home"))


def test_a_path_below_a_symlinked_folder_is_refused(tree, tmp_path):
    with pytest.raises(UnsafeDelete, match="linked-dir' is a symlink"):
        check_delete_path(f"{tree}/linked-dir/sub", str(tree), home=str(tmp_path / "home"))


def test_a_symlinked_root_is_refused(tree, tmp_path):
    linked_root = tmp_path / "linked-root"
    linked_root.symlink_to(tree, target_is_directory=True)
    with pytest.raises(UnsafeDelete, match="linked-root' is a symlink"):
        check_delete_path(f"{linked_root}/real", str(linked_root), home=str(tmp_path / "home"))


def test_a_root_that_resolves_to_the_home_folder_is_refused(tmp_path):
    home = tmp_path / "users" / "ann"
    (home / "x").mkdir(parents=True)
    (tmp_path / "alias").symlink_to(tmp_path / "users", target_is_directory=True)
    root = tmp_path / "alias" / "ann"  # not itself a symlink, but resolves to the home folder
    with pytest.raises(UnsafeDelete, match="is or contains"):
        check_delete_path(f"{root}/x", str(root), home=str(home))


def test_a_home_given_through_a_symlink_still_protects_the_real_home(tmp_path):
    real_home = tmp_path / "var" / "home" / "ann"
    (real_home / "x").mkdir(parents=True)
    (tmp_path / "home").symlink_to(tmp_path / "var" / "home", target_is_directory=True)
    with pytest.raises(UnsafeDelete, match="is or contains"):
        check_delete_path(f"{real_home}/x", str(real_home), home=str(tmp_path / "home" / "ann"))


def test_a_real_folder_inside_the_tree_is_accepted(tree, tmp_path):
    path = f"{tree}/real/sub"
    assert check_delete_path(path, str(tree), home=str(tmp_path / "home")) == path


# The board-side command: tested as a string, and run only with its `rm` replaced by a stub.

BOARD_PATH = BOARD_ROOT + "/app"


def test_board_delete_command_is_exactly_this():
    p, d = BOARD_PATH, BOARD_ROOT

    def refuse(reason):
        message = shlex.quote(f"sima-demo: refusing to delete {p} on the board: {reason}")
        return f"printf '%s\\n' {message} >&2; false"

    in_root = '"${sima_demo_root%/}"/*'
    home_in_root = refuse(f"its root {d} resolves to $HOME or a folder above it")
    another = "(the same folder under another path)"
    walk = (
        'sima_demo_seen=; sima_demo_up="$sima_demo_home"; set --; '
        'while [ -n "$sima_demo_up" ] && [ -z "$sima_demo_seen" ]; do '
        f'if [ "$sima_demo_up" -ef {p} ]; then sima_demo_seen=path; '
        f'elif [ "$sima_demo_up" -ef {d} ]; then sima_demo_seen=root; fi; '
        'case "$sima_demo_up" in /) ;; *) if [ "$#" -gt 0 ]; then set -- "$@" -o; fi; '
        'set -- "$@" -samefile "$sima_demo_up";; esac; '
        'case "$sima_demo_up" in /) sima_demo_up=;; '
        '*/?*) sima_demo_up="${sima_demo_up%/*}"; sima_demo_up="${sima_demo_up:-/}";; '
        "*) sima_demo_up=;; esac; done; "
    )
    failed = refuse("it could not be searched for $HOME and mounts (find failed): not deleting")
    holds_home = refuse("the folder holds $HOME under another path (a bind mount): not deleting")
    mount_inside = refuse("a mount point lies inside it: not deleting")
    find_and_delete = (
        f'sima_demo_found="$({{ find {p} -xdev \\( \\( "$@" \\) -printf \'home\\n\' -quit '
        f"\\) -o \\( -type d -o -samefile {p} \\) -printf '%D\\n' 2>/dev/null || echo failed; "
        f'}} | sort -u)"; '
        f'case "$sima_demo_found" in "") {failed};; *failed*) {failed};; '
        f"*home*) {holds_home};; *[!0-9]*) {mount_inside};; "
        f"*) rm -rf --one-file-system -- {p};; esac"
    )
    delete = (
        f'sima_demo_mounts="$(sima_demo_target={p} LC_ALL=C awk {shlex.quote(BOARD_MOUNTS_AWK)} '
        '/proc/self/mountinfo 2>/dev/null || echo failed)"; '
        f'case "$sima_demo_mounts" in ok) {find_and_delete};; mount) {mount_inside};; '
        f"*) {refuse('its mounts could not be read (/proc/self/mountinfo): not deleting')};; esac"
    )
    assert board_delete_command(p, d, home=BOARD_HOME) == (
        f"if [ ! -e {p} ] && [ ! -L {p} ]; then true; "
        f'elif [ ! -L {p} ] && [ "$(CDPATH= cd -P {d} 2>/dev/null && pwd -P)" = {d} ] '
        f'&& case "$HOME" in /*) true;; *) false;; esac; then '
        f'sima_demo_home="$(CDPATH= cd -P "$HOME" 2>/dev/null && pwd -P)"; '
        f'sima_demo_root="$(CDPATH= cd -P {d} 2>/dev/null && pwd -P)"; '
        f'case "$sima_demo_root/" in /?*/) if [ / -ef / ]; then {walk}'
        f'case "$sima_demo_seen" in path) {refuse(f"it is or contains $HOME {another}")};; '
        f"root) {refuse(f'its root {d} is $HOME or a folder above it {another}')};; "
        f'*) case "$HOME/" in {p}/*) {refuse("it is or contains $HOME")};; '
        f'*) case "$sima_demo_home/" in {p}/*) {refuse("it is or contains $HOME")};; '
        f'/?*/) case "$sima_demo_home/" in {in_root}) {home_in_root};; '
        f'*) case "$HOME/" in {in_root}) {home_in_root};; '
        f"*) {delete};; esac;; esac;; "
        f"*) {refuse('$HOME does not resolve to a folder below /')};; esac;; esac;; esac; "
        f"else {refuse('this shell cannot compare folders (test -ef): not deleting')}; fi;; "
        f"*) {refuse(f'its root {d} does not resolve to a folder below /')};; esac; "
        f"else {refuse('it or a folder above it is a symlink, or $HOME is not absolute')}; fi"
    )


def test_swap_command_is_exactly_this():
    out, new, old = (f"{BOARD_ROOT}/my maps{suffix}" for suffix in ("", ".new", ".old"))
    delete_old = board_delete_command(old, BOARD_ROOT, home=BOARD_HOME)
    q = shlex.quote
    above = q(
        f"sima-demo: refusing to swap {new} in for {out} on the board: a folder above them is a "
        "symlink: nothing moved"
    )
    linked = q(
        f"sima-demo: refusing to swap {new} in for {out} on the board: {out} is a symlink: "
        "nothing moved"
    )
    assert swap_command(new, out, old, BOARD_ROOT, home=BOARD_HOME) == (
        f'if [ "$(CDPATH= cd -P {BOARD_ROOT} 2>/dev/null && pwd -P)" = {BOARD_ROOT} ]; then '
        f"if [ -L {q(out)} ]; then printf '%s\\n' {linked} >&2; false; "
        f"else {delete_old} && if [ -e {q(out)} ]; then mv -- {q(out)} {q(old)}; fi "
        f"&& mv -- {q(new)} {q(out)} && {delete_old}; fi; "
        f"else printf '%s\\n' {above} >&2; false; fi"
    )


def test_swap_command_checks_each_folder_that_holds_one_of_them():
    command = swap_command(
        f"{BOARD_ROOT}/a/new",
        f"{BOARD_ROOT}/b/out",
        f"{BOARD_ROOT}/b/out.old",
        BOARD_ROOT,
        home=BOARD_HOME,
    )
    head = command[: command.index("; then ")]
    assert f"cd -P {BOARD_ROOT}/a " in head and f"cd -P {BOARD_ROOT}/b " in head


@pytest.mark.parametrize(
    ("new", "out", "old"),
    [
        ("x/new", "x/out", "/etc/out.old"),  # outside the root
        ("x/new", "", "x/out.old"),
        ("x/new", "x/../out", "x/out.old"),
        ("x/out", "x/out", "x/out.old"),  # the same folder
        ("x/out/new", "x/out", "x/out.old"),  # new inside out
        ("x/new", "x/new/out", "x/new/out.old"),  # out inside new
        ("x/out.old", "x/out", "x/out.old"),  # new is the old
        ("x/new", "x/out", "x/out"),  # old is out
    ],
)
def test_swap_command_refuses_on_strings(new, out, old):
    def where(path):
        return path if path.startswith("/") or not path else f"{BOARD_ROOT}/{path}"

    with pytest.raises(UnsafeDelete, match="refusing to"):
        swap_command(where(new), where(out), where(old), BOARD_ROOT, home=BOARD_HOME)


def test_board_delete_command_reaches_rm_only_after_every_check_succeeded():
    command = board_delete_command(BOARD_PATH, BOARD_ROOT, home=BOARD_HOME)
    assert command.count("rm ") == 1
    before_rm = command[: command.index("rm -rf")]
    # rm sits in the branch of the one positive `elif ... && ...; then`, never after an `else`:
    # a test that errors (exit status 2) makes its condition false and leads to a refusal. (The
    # awk program, one quoted word, has `else`s of its own.)
    program = shlex.quote(BOARD_MOUNTS_AWK)
    assert before_rm.count(program) == 1
    assert "else" not in before_rm.replace(program, "AWK").replace("elif", "")
    checks = before_rm[before_rm.index("elif ") : before_rm.index("; then sima_demo_home=")]
    assert checks.count("&&") == 3  # two join the three tests, one is inside $(cd ... && pwd)
    assert f"[ ! -L {BOARD_PATH} ]" in checks
    assert f'"$(CDPATH= cd -P {BOARD_ROOT} 2>/dev/null && pwd -P)" = {BOARD_ROOT}' in checks
    assert 'case "$HOME" in /*) true;; *) false;; esac' in checks  # only an absolute $HOME
    # Every cd runs without CDPATH, which could make it print the folder into the comparison.
    assert command.count("cd -P") == command.count("CDPATH= cd -P") == 3
    # The root must resolve; then every folder from the resolved $HOME up is compared by device
    # and inode with the path and the root; then $HOME, given and resolved, is compared with the
    # path and with the resolved root, all before rm; an unresolvable $HOME is refused.
    order = [
        'case "$sima_demo_root/" in /?*/)',
        "if [ / -ef / ]; then",
        f'if [ "$sima_demo_up" -ef {BOARD_PATH} ]',
        f'elif [ "$sima_demo_up" -ef {BOARD_ROOT} ]',
        'case "$sima_demo_seen" in path)',
        'case "$HOME/" in /home/sima/sima-demo/hand-pose/app/*)',
        'case "$sima_demo_home/" in /home/sima/sima-demo/hand-pose/app/*)',
        'case "$sima_demo_home/" in "${sima_demo_root%/}"/*)',
        'case "$HOME/" in "${sima_demo_root%/}"/*)',
    ]
    assert [before_rm.index(text) for text in order] == sorted(
        before_rm.index(text) for text in order
    )
    assert command.index("rm -rf") < command.index("$HOME does not resolve")
    assert command.count("; false") == 16
    # Then the mount table, and only its `ok` goes on to the find; last, find searches the tree
    # for the home under another path and for a second device.
    mounts = before_rm.index(f"sima_demo_target={BOARD_PATH} LC_ALL=C awk ")
    assert before_rm.index('case "$HOME/" in "${sima_demo_root%/}"/*)') < mounts
    assert (
        mounts
        < before_rm.index('case "$sima_demo_mounts" in ok) ')
        < before_rm.index(f'"$({{ find {BOARD_PATH} -xdev')
    )
    after_rm = command[command.index("rm -rf") :]
    assert after_rm.index("mount) ") < after_rm.index("could not be read")  # refusals, after
    # rm only when find and sort gave exactly one device number: the last case, after the
    # refusals of no output, a failure, the home and anything else (two devices).
    found = before_rm[before_rm.index('case "$sima_demo_found" in') :]
    assert [found.index(case) for case in ('"")', "*failed*)", "*home*)", "*[!0-9]*)")] == sorted(
        found.index(case) for case in ('"")', "*failed*)", "*home*)", "*[!0-9]*)")
    )
    assert before_rm.endswith(";; *) ")
    assert command.index("rm -rf") < command.index(f"its root {BOARD_ROOT} does not resolve")


GNU_FIND = "/usr/bin/find"  # the board's find is GNU findutils
AWK = "/usr/bin/awk"
BUSYBOX = "/usr/bin/busybox"
SHELLS = {"dash": ("/bin/sh",), "bash": ("/bin/bash",), "busybox": (BUSYBOX, "sh")}
# A mount table whose only mount is `/`, as the board's would be with nothing mounted near a path.
ROOT_MOUNT = "22 1 179:2 / / rw,relatime shared:1 - ext4 /dev/root rw\n"


def mountinfo_line(mount_point: str, number: int = 40) -> str:
    """A mountinfo line for `mount_point`, escaped as the kernel escapes it (backslash first)."""
    for char, escape in (("\\", "\\134"), (" ", "\\040"), ("\t", "\\011"), ("\n", "\\012")):
        mount_point = mount_point.replace(char, escape)
    return f"{number} 22 179:2 /data {mount_point} rw,relatime shared:2 - ext4 /dev/sda1 rw\n"


def run_with_stubbed_rm(
    tmp_path: Path,
    command: str,
    home: str,
    folder: Path,
    *,
    shell: tuple[str, ...] = SHELLS["dash"],
    prelude: str = "",
    find: str | None = GNU_FIND,
    sort: bool = True,
    awk: str | None = AWK,
    mountinfo: str | None = ROOT_MOUNT,
) -> tuple[list[str], str]:
    """Run a board delete command in `shell` (after the shell text `prelude`) with its one
    `rm -rf --one-file-system --` replaced by a function that only records its arguments, and a
    PATH that holds nothing but an `rm` that records too and `find`: the real one (it only
    reads: the command gives it no -delete or -exec), a stub script given as text, or none
    (None), `sort` unless `sort` is False, and `awk`: the real one, a stub script, or none (in
    busybox sh as functions, since its own applets come before PATH). The command reads
    `mountinfo` (text; None: no such file) in place of the board's mount table. No file can be
    deleted. `home` and `folder` must lie in the test's `tmp_path`. Returns the recorded calls
    and what the command wrote to stderr."""
    returncode, calls, stderr = run_board_command(
        tmp_path,
        command,
        home,
        folder,
        deletes=1,
        shell=shell,
        prelude=prelude,
        find=find,
        sort=sort,
        awk=awk,
        mountinfo=mountinfo,
    )
    assert (returncode == 0) == bool(calls), (returncode, stderr)
    return calls, stderr


def in_test_temp(path: str | Path, tmp_path: Path) -> Path:
    """`path` resolved, when it is the test's `tmp_path` or lies in it, and `tmp_path` lies in
    pytest's temporary folders; else UnsafeDelete. What a harness acts on is checked with it
    before anything runs."""
    temp = Path(os.path.realpath(tempfile.gettempdir()))
    top = Path(os.path.realpath(tmp_path))
    if top == temp or not top.is_relative_to(temp):
        raise UnsafeDelete(f"{tmp_path} is not a test's tmp_path in {temp}")
    resolved = Path(os.path.realpath(path))
    if not resolved.is_relative_to(top):
        raise UnsafeDelete(f"{path} does not lie in the test's tmp_path {top}")
    return resolved


def run_board_command(
    tmp_path: Path,
    command: str,
    home: str,
    folder: Path,
    *,
    deletes: int,
    tools: Sequence[str] = (),
    shell: tuple[str, ...] = SHELLS["dash"],
    prelude: str = "",
    find: str | None = GNU_FIND,
    sort: bool = True,
    awk: str | None = AWK,
    mountinfo: str | None = ROOT_MOUNT,
    stdin: str = "",
) -> tuple[int, list[str], str]:
    """`run_with_stubbed_rm` for a board command that holds `deletes` board delete commands (0
    or more), each `rm` of theirs replaced by the recording function, with the host's real
    `tools` (`mv`, `mkdir`, `chmod`: they act only on the files the test made in `folder`) on
    PATH too, and `stdin` as its input. `home` and `folder` must lie in the test's `tmp_path`.
    Returns the exit status, the recorded calls and what the command wrote to stderr."""
    in_test_temp(home, tmp_path)
    in_test_temp(folder, tmp_path)
    deleting = "rm -rf --one-file-system -- "
    assert command.count(deleting) == deletes
    # find may run nothing but the fix's chmod of folders it cannot write to
    assert "-delete" not in command
    assert command.count("-exec") == command.count("-exec chmod u+w {} +")
    reading = f" {MOUNTINFO} 2>/dev/null"  # what awk reads (the refusal names it too)
    assert command.count(reading) == deletes
    own = Path(tempfile.mkdtemp(dir=folder))  # the run's record, stubs and table, fresh each run
    record = own / "rm-calls"
    stub_bin = own / "stub-bin"
    stub_bin.mkdir()
    (stub_bin / "rm").write_text(
        f'#!/bin/sh\nprintf "PATH rm %s\\n" "$*" >> {shlex.quote(str(record))}\n'
    )
    (stub_bin / "rm").chmod(0o755)
    if sort:
        (stub_bin / "sort").symlink_to("/usr/bin/sort")
    for tool in tools:
        assert tool not in ("rm", "find", "awk", "sort"), tool
        (stub_bin / tool).symlink_to(shutil.which(tool))
    for name, tool, real in (("find", find, GNU_FIND), ("awk", awk, AWK)):
        if tool == real:
            (stub_bin / name).symlink_to(real)
        elif tool is not None:
            (stub_bin / name).write_text(tool)
            (stub_bin / name).chmod(0o755)
    if shell[0] == BUSYBOX:
        # busybox sh runs its own applets before anything on PATH; functions come before those.
        # `rm` too: a bare `rm` in the command reaches the recording stub, never busybox's own.
        prelude += "".join(
            f'{name}() {{ {shlex.quote(str(stub_bin / name))} "$@"; }}; '
            if (stub_bin / name).exists()
            else f"{name}() {{ return 127; }}; "
            for name in ("rm", "find", "awk", "sort")
        )
    table = own / "mountinfo"
    if mountinfo is not None:
        table.write_text(mountinfo)
    stubbed = command.replace(deleting, "stub_rm ")
    stubbed = stubbed.replace(reading, f" {shlex.quote(str(table))} 2>/dev/null")
    assert "rm -rf" not in stubbed
    script = (
        f'{prelude}stub_rm() {{ printf "%s\\n" "$*" >> {shlex.quote(str(record))}; }}; {stubbed}'
    )
    done = subprocess.run(
        [*shell, "-c", script],
        env={"HOME": home, "PATH": str(stub_bin)},
        input=stdin,
        capture_output=True,
        text=True,
        check=False,
    )
    # one call a line: split at `\n` only, untranslated, as a path may hold CR, VT or FF
    calls = record.read_bytes().decode().split("\n")[:-1] if record.exists() else []
    return done.returncode, calls, done.stderr


@pytest.mark.parametrize(
    ("home", "folder", "tmp"),
    [
        ("/home/sima", "{tmp}", "{tmp}"),  # a home outside the test's tmp_path
        ("{tmp}/home", "/", "{tmp}"),  # a folder outside it
        ("{tmp}/home", "{tmp}/..", "{tmp}"),
        ("{tmp}/home/..", "{tmp}", "{tmp}/home"),  # resolves above that tmp_path
        ("/home/sima", "/home", "/"),  # a tmp_path that is no test's
    ],
)
def test_run_board_command_acts_only_in_the_tests_tmp_path(tmp_path: Path, home, folder, tmp):
    def at(text: str) -> str:
        return text.format(tmp=tmp_path)

    marker = tmp_path / "ran"
    with pytest.raises(UnsafeDelete):  # before anything runs: the command would make `marker`
        run_board_command(Path(at(tmp)), f"touch {marker}", at(home), Path(at(folder)), deletes=0)
    assert not marker.exists()


@pytest.fixture
def symlinked_home(tmp_path: Path) -> Path:
    """A board's folders in tmp_path: the home's real folder `var/home/sima` with a `.ssh` and a
    demo folder, and `home` a symlink to `var/home`, so `$HOME` is `<tmp>/home/sima`."""
    top = Path(os.path.realpath(tmp_path)) / "board"
    real = top / "var" / "home" / "sima"
    for folder in (real / ".ssh", real / "sima-demo" / "x" / "app"):
        folder.mkdir(parents=True)
    (real / ".ssh" / "authorized_keys").write_text("key\n")
    (top / "home").symlink_to(top / "var" / "home")
    return top


@pytest.mark.parametrize("root", ["var/home", "var/home/sima"])
def test_a_root_that_resolves_to_the_home_or_above_it_deletes_nothing_on_the_board(
    tmp_path: Path, symlinked_home: Path, root: str
):
    top = symlinked_home
    home, target = f"{top}/home/sima", f"{top}/var/home/sima/.ssh"
    command = board_delete_command(target, f"{top}/{root}", home=home)  # passes on strings
    calls, stderr = run_with_stubbed_rm(tmp_path, command, home, top)
    assert calls == []
    assert (
        f"its root {top}/{root} is $HOME or a folder above it (the same folder under another "
        "path)" in stderr
    )  # found by the walk up from the resolved home, which a bind mount cannot hide from
    assert (top / "var" / "home" / "sima" / ".ssh" / "authorized_keys").is_file()


@pytest.mark.parametrize("target", ["var/home", "var/home/sima"])
def test_a_path_that_is_the_home_or_above_it_under_another_name_deletes_nothing(
    tmp_path: Path, symlinked_home: Path, target: str
):
    top = symlinked_home
    home = f"{top}/home/sima"  # the strings never show that the path holds it
    command = board_delete_command(f"{top}/{target}", f"{top}/var", home=home)
    calls, stderr = run_with_stubbed_rm(tmp_path, command, home, top)
    assert calls == []
    assert "it is or contains $HOME (the same folder under another path)" in stderr
    assert (top / "var" / "home" / "sima" / ".ssh" / "authorized_keys").is_file()


def test_a_root_below_the_resolved_home_reaches_the_stubbed_rm(
    tmp_path: Path, symlinked_home: Path
):
    top = symlinked_home
    home, root = f"{top}/home/sima", f"{top}/var/home/sima/sima-demo/x"
    calls, stderr = run_with_stubbed_rm(
        tmp_path, board_delete_command(f"{root}/app", root, home=home), home, top
    )
    assert calls == [f"{root}/app"] and stderr == ""  # the stub saw it; nothing was deleted
    assert (top / "var" / "home" / "sima" / "sima-demo" / "x" / "app").is_dir()


@pytest.fixture
def bound_home(tmp_path: Path) -> tuple[Path, str]:
    """A board whose home is bound from a folder inside the demo's tree, emulated without a
    mount: `$HOME` is the real folder `home/sima`, but the shell sees it (`pwd -P` there) as
    `alias/sima`, a hard link of `media/nvme/homes/sima` (a file: folders cannot be linked), so
    no path and no `-ef` from `$HOME` up shows that `media/nvme/homes` holds it; only an inode
    does. Returns the board's top folder and the prelude that shadows `pwd`."""
    top = Path(os.path.realpath(tmp_path)) / "board"
    for folder in (top / "home" / "sima", top / "media" / "nvme" / "homes", top / "alias"):
        folder.mkdir(parents=True)
    (top / "media" / "nvme" / "homes" / "sima").write_text("the home's source\n")
    os.link(top / "media" / "nvme" / "homes" / "sima", top / "alias" / "sima")
    home, alias = shlex.quote(f"{top}/home/sima"), shlex.quote(f"{top}/alias/sima")
    prelude = (
        f'pwd() {{ if [ "$PWD" = {home} ]; then printf "%s\\n" {alias}; '
        'else command pwd "$@"; fi; }; '
    )
    return top, prelude


def test_a_folder_that_holds_the_home_under_another_path_deletes_nothing(
    tmp_path: Path,
    bound_home: tuple[Path, str],
):
    top, prelude = bound_home
    home, target = f"{top}/home/sima", f"{top}/media/nvme/homes"
    command = board_delete_command(target, f"{top}/media/nvme", home=home)  # passes on strings
    calls, stderr = run_with_stubbed_rm(tmp_path, command, home, top, prelude=prelude)
    assert calls == []
    assert "the folder holds $HOME under another path (a bind mount): not deleting" in stderr
    assert (top / "media" / "nvme" / "homes" / "sima").is_file()
    other = f"{top}/media/nvme/other"
    (top / "media" / "nvme" / "other").mkdir()
    calls, _ = run_with_stubbed_rm(
        tmp_path,
        board_delete_command(other, f"{top}/media/nvme", home=home),
        home,
        top,
        prelude=prelude,
    )
    assert calls == [other]  # a tree without the home reaches the stubbed rm


@pytest.mark.parametrize(
    "find",
    [
        "#!/bin/sh\nexit 1\n",  # find fails
        "#!/bin/sh\necho \"find: unknown predicate '-samefile'\" >&2\nexit 1\n",
        "#!/bin/sh\nexit 2\n",
        None,  # no find at all (exit 127)
    ],
)
def test_a_find_that_fails_deletes_nothing(tmp_path: Path, symlinked_home: Path, find: str | None):
    top = symlinked_home
    home, root = f"{top}/home/sima", f"{top}/var/home/sima/sima-demo/x"
    command = board_delete_command(f"{root}/app", root, home=home)
    calls, stderr = run_with_stubbed_rm(tmp_path, command, home, top, find=find)
    assert calls == []
    assert "it could not be searched for $HOME and mounts (find failed): not deleting" in stderr


def test_no_sort_deletes_nothing(tmp_path: Path, symlinked_home: Path):
    top = symlinked_home
    home, root = f"{top}/home/sima", f"{top}/var/home/sima/sima-demo/x"
    command = board_delete_command(f"{root}/app", root, home=home)
    calls, stderr = run_with_stubbed_rm(tmp_path, command, home, top, sort=False)
    assert calls == []
    assert "it could not be searched for $HOME and mounts (find failed): not deleting" in stderr


@pytest.mark.parametrize(
    "devices",
    ["2049\\n2050\\n", "2049\\n2049\\n66\\n", "66\\n2049\\n"],
)
def test_a_mount_point_inside_the_path_deletes_nothing_on_the_board(
    tmp_path: Path, symlinked_home: Path, devices: str
):
    top = symlinked_home
    home, root = f"{top}/home/sima", f"{top}/var/home/sima/sima-demo/x"
    command = board_delete_command(f"{root}/app", root, home=home)
    # a find that reports what -xdev -printf %D gives with a mount point below the path
    calls, stderr = run_with_stubbed_rm(
        tmp_path, command, home, top, find=f"#!/bin/sh\nprintf '{devices}'\n"
    )
    assert calls == []
    assert "a mount point lies inside it: not deleting" in stderr
    calls, _ = run_with_stubbed_rm(
        tmp_path, command, home, top, find="#!/bin/sh\nprintf '2049\\n2049\\n'\n"
    )
    assert calls == [f"{root}/app"]  # one device, however many entries: the stubbed rm


# GNU find as on a board whose tree spans devices: the real find runs, with the device format
# (`%D`) read as the entry's type and path (`%y %p`), which awk maps back to a device by entry: a
# folder reports 25 (an overlay's), a folder named in `mounts` 27 (a mount point), any other file
# 26 (the layer it lies in, as on an overlay root). Lines of find's other output (`home`) pass.
DEVICES_AWK = (
    'BEGIN { n = split(mounts, list, ":"); for (i = 1; i <= n; i++) mount[list[i]] = 1 } '
    'substr($0, 2, 1) != " " { print; next } '
    "{ type = substr($0, 1, 1); path = substr($0, 3) } "
    'type == "d" { print ((path in mount) ? 27 : 25); next } '
    "{ print 26 }"
)


def devices_find(*mounts: Path) -> str:
    """A `find` stub script: the real find, its devices mapped as `DEVICES_AWK` says, with the
    folders `mounts` on another device."""
    joined = ":".join(str(mount) for mount in mounts)
    assert "\n" not in joined
    return (
        "#!/bin/sh\n"
        """for a; do shift; [ "$a" = '%D\\n' ] && a='%y %p\\n'; set -- "$@" "$a"; done\n"""
        f'{GNU_FIND} "$@" | {AWK} -v mounts={shlex.quote(joined)} {shlex.quote(DEVICES_AWK)}\n'
    )


@pytest.fixture
def app_tree(symlinked_home: Path) -> tuple[Path, str, Path]:
    """A demo's folder `app` on the board, with files at depth 1 and 3 and folders at depth 1
    and 3 (`app/sub`, `app/sub/deep/end`). Returns the board's top folder, its home and the
    demo's root."""
    top = symlinked_home
    root = Path(f"{top}/var/home/sima/sima-demo/x")
    (root / "app" / "sub" / "deep" / "end").mkdir(parents=True)
    (root / "app" / "file").write_text("a file\n")
    (root / "app" / "sub" / "deep" / "other").write_text("another\n")
    return top, f"{top}/home/sima", root


@pytest.mark.parametrize("mount", ["app/sub", "app/sub/deep/end"])
def test_a_folder_on_another_device_inside_the_path_deletes_nothing(
    tmp_path: Path, app_tree: tuple[Path, str, Path], mount: str
):
    """The real find expression sees a mount point at depth 1 and at depth 3, which the mount
    table (only `/`) does not list."""
    top, home, root = app_tree
    command = board_delete_command(f"{root}/app", str(root), home=home)
    find = devices_find(root / mount)
    calls, stderr = run_with_stubbed_rm(tmp_path, command, home, top, find=find)
    assert calls == []
    assert "a mount point lies inside it: not deleting" in stderr


@pytest.mark.parametrize("name", ["app", "app/file", "app/sub/deep/other"])
def test_files_that_report_other_devices_reach_the_stubbed_rm(
    tmp_path: Path, app_tree: tuple[Path, str, Path], name: str
):
    """Only the path and its folders count: a folder holding files of other devices (an
    overlay's layers), and a file itself, found by `-samefile` (without it a file path would
    give no device at all and be refused as a failed find)."""
    top, home, root = app_tree
    target = f"{root}/{name}"
    command = board_delete_command(target, str(root), home=home)
    calls, stderr = run_with_stubbed_rm(tmp_path, command, home, top, find=devices_find())
    assert (calls, stderr) == ([target], "")
    assert (root / "app" / "file").is_file()  # the stub only recorded it


# The board's mount table: the command reads a fake one in place of /proc/self/mountinfo, so it
# sees mounts that are not there; nothing is mounted. Each case runs in dash, bash and busybox sh.


def run_in_board_folder(
    tmp_path: Path, top: Path, name: str, mount_points: list[str], shell: str, **stubs
) -> tuple[list[str], str, str]:
    """Delete `<root>/<name>` (made as a folder) in `top`'s board folder, with `mount_points`
    (relative to the root, or absolute) added to the fake mount table. Returns the recorded rm
    calls, stderr and the path."""
    home, root = f"{top}/home/sima", f"{top}/var/home/sima/sima-demo/x"
    target = f"{root}/{name}"
    Path(target).mkdir(exist_ok=True)
    table = ROOT_MOUNT + "".join(
        mountinfo_line(point if point.startswith("/") else f"{root}/{point}")
        for point in mount_points
    )
    command = board_delete_command(target, root, home=home)
    stubs.setdefault("mountinfo", table)
    calls, stderr = run_with_stubbed_rm(tmp_path, command, home, top, shell=SHELLS[shell], **stubs)
    return calls, stderr, target


MOUNT_INSIDE = "a mount point lies inside it: not deleting"
MOUNTS_UNREAD = "its mounts could not be read (/proc/self/mountinfo): not deleting"


@pytest.mark.parametrize("shell", SHELLS)
@pytest.mark.parametrize(
    ("name", "mount_points"),
    [
        ("app", ["app"]),  # at the path
        ("app", ["app/data"]),  # below it
        ("app", ["elsewhere", "app/data/deeper"]),
        ("my app", ["my app/cache"]),  # `\040` in the table
        ("my app", ["my app"]),
        ("a\\040b", ["a\\040b/c"]),  # a backslash in the name: `\134040` in the table
        ("t\tn\nx", ["t\tn\nx/c"]),  # `\011` and `\012`
    ],
)
def test_a_mount_point_at_or_below_the_path_deletes_nothing_on_the_board(
    tmp_path: Path, symlinked_home: Path, shell: str, name: str, mount_points: list[str]
):
    calls, stderr, _ = run_in_board_folder(tmp_path, symlinked_home, name, mount_points, shell)
    assert calls == []
    assert MOUNT_INSIDE in stderr


@pytest.mark.parametrize("shell", SHELLS)
@pytest.mark.parametrize(
    ("name", "mount_points"),
    [
        ("app", []),
        ("app", ["app-data", "apps", "ap"]),  # a shared prefix is no folder below it
        ("app", ["", "/", "../y"]),  # the root, `/` and another demo's folder: above or beside
        ("my app", ["my", "my app2", "my\tapp"]),
        ("a\\040b", ["a b/c"]),  # `\040` decoded is a space, not the name's backslash
    ],
)
def test_mounts_beside_or_above_the_path_reach_the_stubbed_rm(
    tmp_path: Path, symlinked_home: Path, shell: str, name: str, mount_points: list[str]
):
    points = [point.rstrip("/") or "/" for point in mount_points]
    calls, stderr, target = run_in_board_folder(tmp_path, symlinked_home, name, points, shell)
    assert calls == [target] and stderr == ""  # the stub saw it; nothing was deleted


# The kernel leaves CR, VT and FF unescaped in a mount point; busybox awk's default field
# separator splits at them, so the program splits at single spaces only. Both awks, every shell.
AWKS = {"mawk": AWK, "busybox-awk": f'#!/bin/sh\nexec {BUSYBOX} awk "$@"\n'}


@pytest.mark.parametrize("shell", SHELLS)
@pytest.mark.parametrize("awk", AWKS)
@pytest.mark.parametrize("name", ["a\rb", "a\vb", "a\fb"])
def test_a_mount_below_a_path_with_a_raw_control_character_deletes_nothing(
    tmp_path: Path, symlinked_home: Path, shell: str, awk: str, name: str
):
    top = symlinked_home
    calls, stderr, _ = run_in_board_folder(tmp_path, top, name, [f"{name}/c"], shell, awk=AWKS[awk])
    assert calls == []
    assert MOUNT_INSIDE in stderr
    calls, stderr, target = run_in_board_folder(
        tmp_path, top, name, [f"{name}c"], shell, awk=AWKS[awk]
    )
    assert calls == [target] and stderr == ""  # beside it: the stubbed rm


@pytest.mark.parametrize("shell", SHELLS)
@pytest.mark.parametrize(
    "stubs",
    [
        {"mountinfo": None},  # no table to read
        {"mountinfo": ""},
        {"mountinfo": ROOT_MOUNT + "garbage\n"},  # a line without a mount point
        {"mountinfo": ROOT_MOUNT + mountinfo_line("/x").replace("/x", "/x\\999")},
        {"awk": None},  # no awk at all
        {"awk": "#!/bin/sh\nexit 2\n"},
        {"awk": "#!/bin/sh\necho ok; exit 1\n"},  # says ok, but fails
    ],
)
def test_a_mount_table_that_cannot_be_read_deletes_nothing(
    tmp_path: Path, symlinked_home: Path, shell: str, stubs: dict
):
    calls, stderr, _ = run_in_board_folder(tmp_path, symlinked_home, "app", [], shell, **stubs)
    assert calls == []
    assert MOUNTS_UNREAD in stderr


# bash lets a function shadow `[` and `test` (dash does not): a shell without `-ef`.
NO_EF = "".join(
    f'{name}() {{ case "$2" in -ef) return 2;; esac; builtin {name} "$@"; }}; '
    for name in ("[", "test")
)


def test_a_shell_that_cannot_compare_folders_deletes_nothing(tmp_path: Path, symlinked_home: Path):
    top = symlinked_home
    home, root = f"{top}/home/sima", f"{top}/var/home/sima/sima-demo/x"
    command = board_delete_command(f"{root}/app", root, home=home)
    calls, stderr = run_with_stubbed_rm(
        tmp_path, command, home, top, shell=SHELLS["bash"], prelude=NO_EF
    )
    assert calls == []
    assert "this shell cannot compare folders (test -ef): not deleting" in stderr
    calls, _ = run_with_stubbed_rm(tmp_path, command, home, top, shell=SHELLS["bash"])
    assert calls == [f"{root}/app"]  # the same bash with its own `[` reaches the stubbed rm


def test_board_delete_command_quotes_every_path():
    path = BOARD_ROOT + "/it's a $(dir)"
    command = board_delete_command(path, BOARD_ROOT, home=BOARD_HOME)
    quoted = shlex.quote(path)
    assert f"[ ! -L {quoted} ]" in command
    assert f"rm -rf --one-file-system -- {quoted};;" in command
    assert f'case "$HOME/" in {quoted}/*)' in command
    assert f'"$({{ find {quoted} -xdev' in command
    assert f"sima_demo_target={quoted} LC_ALL=C awk " in command
    assert "rm -rf --one-file-system -- " + path not in command
    # shlex reads no quotes nested in "$(...)", which the shell does: the first test alone.
    tokens = shlex.split(command[: command.index("; then true;")])
    assert tokens[tokens.index("-L") + 1] == path


def test_board_delete_command_normalises_the_path():
    command = board_delete_command(BOARD_ROOT + "//app/./", BOARD_ROOT + "/", home=BOARD_HOME)
    assert command == board_delete_command(BOARD_PATH, BOARD_ROOT, home=BOARD_HOME)


@pytest.mark.parametrize(
    ("path", "root", "home"),
    [
        ("/usr", "/", BOARD_HOME),
        ("/etc/x", "/etc", BOARD_HOME),
        ("/home/sima/x", "/home/sima", BOARD_HOME),  # the board home as root
        ("/home/sima/x", "/home/sima/", BOARD_HOME),
        ("/home/sima/sima-demo/x", "/home", BOARD_HOME),
        ("/data/users/sima/x", "/data/users", "/data/users/sima"),  # a root above the home
        (BOARD_ROOT, BOARD_ROOT, BOARD_HOME),
        (BOARD_ROOT + "/", BOARD_ROOT, BOARD_HOME),
        (BOARD_ROOT + "/../app", BOARD_ROOT, BOARD_HOME),
        ("/elsewhere/app", BOARD_ROOT, BOARD_HOME),
        ("app", BOARD_ROOT, BOARD_HOME),
        ("", BOARD_ROOT, BOARD_HOME),
        (BOARD_PATH, BOARD_ROOT, ""),
        (BOARD_PATH, BOARD_ROOT, "~"),
    ],
)
def test_board_delete_command_refuses(path, root, home):
    with pytest.raises(UnsafeDelete, match="refusing to delete"):
        board_delete_command(path, root, home=home)


@pytest.mark.parametrize("path", REFUSED_PATHS)
def test_board_delete_command_refuses_what_check_delete_path_refuses(path):
    with pytest.raises(UnsafeDelete):
        board_delete_command(path, ROOT, home=HOME)


@pytest.mark.parametrize("root", REFUSED_ROOTS)
def test_board_delete_command_refuses_the_roots_check_delete_path_refuses(root):
    with pytest.raises(UnsafeDelete):
        board_delete_command(f"{root}/a/b", root, home=HOME)


def test_check_home_normalises_an_absolute_home():
    assert check_home("/home//sima/./") == "/home/sima"
    assert check_home("/") == "/"


@pytest.mark.parametrize("home", ["", "sima", "~", "/home/../root", "/home/sima\0", None])
def test_check_home_refuses_what_the_root_checks_could_not_compare(home):
    with pytest.raises(UnsafeDelete, match="home folder"):
        check_home(home)


def test_check_board_path_normalises_what_board_delete_command_accepts():
    assert check_board_path(f"{BOARD_ROOT}//a/./b/", BOARD_ROOT, home=BOARD_HOME) == (
        f"{BOARD_ROOT}/a/b"
    )


@pytest.mark.parametrize(
    ("path", "root"),
    [
        (BOARD_ROOT, BOARD_ROOT),
        ("/elsewhere/x", BOARD_ROOT),
        (f"{BOARD_ROOT}/../x", BOARD_ROOT),
        ("", BOARD_ROOT),
        (f"{BOARD_HOME}/x", BOARD_HOME),
    ],
)
def test_check_board_path_refuses_what_board_delete_command_refuses(path, root):
    with pytest.raises(UnsafeDelete):
        check_board_path(path, root, home=BOARD_HOME)
    with pytest.raises(UnsafeDelete):
        board_delete_command(path, root, home=BOARD_HOME)


# The host's tree check: real folders in tmp_path, read only; another device or the home under
# another path comes from a stubbed lstat, nothing is mounted.


def lstat_with(changes: dict[str, tuple[int, int]]):
    """os.lstat, but with the (device, inode) of the paths in `changes` replaced."""
    real = os.lstat

    def lstat(path, *args, **kwargs):
        result = real(path, *args, **kwargs)
        if os.fspath(path) not in changes:
            return result
        fields = list(result)
        fields[2], fields[1] = changes[os.fspath(path)]  # st_dev, st_ino
        return os.stat_result(fields)

    return lstat


@pytest.fixture
def host_tree(tmp_path: Path) -> tuple[Path, Path, Path]:
    """A delete root with a tree to delete (`a/b/c` and a file), and a home beside it."""
    top = Path(os.path.realpath(tmp_path))
    root, home = top / "checkout" / ".demo", top / "home" / "ann"
    (root / "a" / "b" / "c").mkdir(parents=True)
    (root / "a" / "b" / "file").write_text("x")
    home.mkdir(parents=True)
    return root, root / "a", home


def test_check_tree_accepts_a_plain_tree_and_nothing(host_tree):
    root, tree, home = host_tree
    check_tree(str(tree), home=str(home))
    check_tree(str(root / "absent"), home=str(home))
    check_tree(str(tree / "b" / "file"), home=str(home))


def test_a_mount_point_in_the_tree_is_refused(host_tree, monkeypatch: pytest.MonkeyPatch):
    root, tree, home = host_tree
    mounted = str(tree / "b" / "c")
    lstat = lstat_with({mounted: (os.lstat(mounted).st_dev + 1, os.lstat(mounted).st_ino)})
    with pytest.raises(UnsafeDelete, match=f"{mounted!r} is on another device \\(a mount point\\)"):
        check_tree(str(tree), home=str(home), lstat=lstat)
    monkeypatch.setattr(os, "lstat", lstat)
    remover = Recorder()
    with pytest.raises(UnsafeDelete, match="a mount point"):
        guarded_delete(str(tree), str(root), remover, home=str(home))
    assert remover.calls == []


@pytest.mark.parametrize("which", ["home", "parent"])
def test_the_home_under_another_path_in_the_tree_is_refused(
    host_tree, monkeypatch: pytest.MonkeyPatch, which: str
):
    root, tree, home = host_tree
    protected = os.lstat(home if which == "home" else home.parent)
    bound = str(tree / "b")  # a bind mount of the home (or its parent) here
    lstat = lstat_with({bound: (protected.st_dev, protected.st_ino)})
    with pytest.raises(UnsafeDelete, match=f"{bound!r} is the home folder .*\\(a bind mount\\)"):
        check_tree(str(tree), home=str(home), lstat=lstat)
    monkeypatch.setattr(os, "lstat", lstat)
    remover = Recorder()
    with pytest.raises(UnsafeDelete, match="a bind mount"):
        guarded_delete(str(tree), str(root), remover, home=str(home))
    assert remover.calls == []


def test_check_tree_refuses_a_tree_that_holds_the_real_home(tmp_path: Path):
    top = Path(os.path.realpath(tmp_path))
    home = top / "x" / "home" / "ann"
    home.mkdir(parents=True)
    for path in (top / "x", top / "x" / "home"):
        with pytest.raises(UnsafeDelete, match="the home folder or a folder above it"):
            check_tree(str(path), home=str(home))
    with pytest.raises(UnsafeDelete, match="it is the home folder"):
        check_tree(str(home), home=str(home))


def test_check_tree_follows_no_symlink(host_tree):
    root, tree, home = host_tree
    (tree / "b" / "to-home").symlink_to(home)
    (tree / "b" / "to-top").symlink_to("/")
    check_tree(str(tree), home=str(home))  # a link is deleted as a link, never followed


def lstat_refusing(refused: str):
    """os.lstat, but PermissionError for `refused`."""
    real = os.lstat

    def lstat(path, *args, **kwargs):
        if os.fspath(path) == refused:
            raise PermissionError(13, "Permission denied", os.fspath(path))
        return real(path, *args, **kwargs)

    return lstat


@pytest.mark.parametrize(
    ("error", "reason"),
    [
        (OSError(), "OSError"),
        (OSError(2, "No such file"), "No such file"),
        (OSError("odd"), "odd"),
        (ValueError("x"), "x"),
    ],
)
def test_os_reason_never_gives_none_or_nothing(error: BaseException, reason: str):
    assert os_reason(error) == reason


def test_a_path_that_cannot_be_looked_at_for_no_reason_the_os_gives_is_refused_by_name(
    host_tree,
):
    root, tree, home = host_tree

    def lstat(path, *args, **kwargs):
        raise OSError()

    with pytest.raises(UnsafeDelete, match="could not be looked at: OSError"):
        check_tree(str(tree), home=str(home), lstat=lstat)


@pytest.mark.parametrize("which", ["path", "home", "home's parent"])
def test_a_path_or_home_that_cannot_be_looked_at_is_refused(
    host_tree, monkeypatch: pytest.MonkeyPatch, which: str
):
    root, tree, home = host_tree
    refused = {"path": tree, "home": home, "home's parent": home.parent}[which]
    lstat = lstat_refusing(str(refused))
    with pytest.raises(UnsafeDelete, match="could not be looked at: Permission denied"):
        check_tree(str(tree), home=str(home), lstat=lstat)
    monkeypatch.setattr(os, "lstat", lstat)
    remover = Recorder()
    with pytest.raises(UnsafeDelete, match="could not be looked at"):
        guarded_delete(str(tree), str(root), remover, home=str(home))
    assert remover.calls == []


def test_a_tree_that_cannot_be_read_through_is_refused(host_tree):
    root, tree, home = host_tree
    closed = tree / "b" / "c"
    closed.chmod(0)
    try:
        if os.access(closed, os.R_OK):
            pytest.skip("this user reads any folder (root)")
        with pytest.raises(UnsafeDelete, match="could not be looked through"):
            check_tree(str(tree), home=str(home))
    finally:
        closed.chmod(0o755)


# The host's mount table: a stubbed reader, nothing mounted.


def table_of(*mount_points: str) -> Callable[[], bytes]:
    """A reader of a mount table with `/` and `mount_points` mounted."""
    data = (ROOT_MOUNT + "".join(mountinfo_line(point) for point in mount_points)).encode()
    return lambda: data


@pytest.mark.parametrize(
    ("name", "below"),
    [
        ("app", ""),
        ("app", "/data"),
        ("app", "/data/deeper"),
        ("my app", "/cache"),
        ("my app", ""),
        ("a\\040b", "/c"),
        ("t\tn\nx", "/c"),
        ("a\rb", "/c"),
        ("a\vb\fc", ""),
    ],
)
def test_check_mounts_refuses_a_mount_point_at_or_below_the_path(
    tmp_path: Path, name: str, below: str
):
    path = f"{os.path.realpath(tmp_path)}/{name}"
    with pytest.raises(UnsafeDelete, match=f"{MOUNT_INSIDE} \\(.*\\)$"):
        check_mounts(path, read=table_of("/elsewhere", path + below))


@pytest.mark.parametrize(
    ("name", "mount_points"),
    [
        ("app", []),
        ("app", ["{top}/app-data", "{top}/apps", "{top}/ap", "{top}", "/"]),
        ("my app", ["{top}/my", "{top}/my app2", "{top}/my\tapp"]),
        ("a\\040b", ["{top}/a b/c"]),
        ("a\rb", ["{top}/a\rbc", "{top}/a"]),
    ],
)
def test_check_mounts_accepts_mounts_beside_or_above_the_path(
    tmp_path: Path, name: str, mount_points: list[str]
):
    top = os.path.realpath(tmp_path)
    check_mounts(f"{top}/{name}", read=table_of(*(p.format(top=top) for p in mount_points)))


def test_check_mounts_compares_the_resolved_path(tmp_path: Path):
    top = Path(os.path.realpath(tmp_path))
    (top / "real" / "x").mkdir(parents=True)
    (top / "link").symlink_to(top / "real")
    with pytest.raises(UnsafeDelete, match=MOUNT_INSIDE):
        check_mounts(str(top / "link" / "x"), read=table_of(f"{top}/real/x/y"))


def unreadable() -> bytes:
    raise PermissionError(13, "Permission denied")


@pytest.mark.parametrize(
    "read",
    [
        unreadable,
        lambda: b"",
        lambda: (ROOT_MOUNT + "garbage\n").encode(),
        lambda: (ROOT_MOUNT + mountinfo_line("/x").replace("/x", "/x\\999")).encode(),
    ],
)
def test_a_mount_table_that_cannot_be_read_is_refused(host_tree, read):
    root, tree, home = host_tree
    with pytest.raises(UnsafeDelete, match="its mounts could not be read .*: not deleting"):
        check_mounts(str(tree), read=read)


@pytest.mark.parametrize("read", ["mount", unreadable])
def test_guarded_delete_reads_the_mount_table_before_the_remover(
    host_tree, monkeypatch: pytest.MonkeyPatch, read
):
    root, tree, home = host_tree
    if read == "mount":
        read = table_of(f"{tree}/b")
    monkeypatch.setattr(safety, "read_mountinfo", read)
    remover = Recorder()
    with pytest.raises(UnsafeDelete, match="not deleting"):
        guarded_delete(str(tree), str(root), remover, home=str(home))
    assert remover.calls == []
    monkeypatch.setattr(safety, "read_mountinfo", table_of(f"{tree}-data"))
    guarded_delete(str(tree), str(root), remover, home=str(home))
    assert remover.calls == [str(tree)]  # the recorder deletes nothing


@pytest.mark.skipif(not os.path.exists(MOUNTINFO), reason="no /proc/self/mountinfo here")
def test_check_mounts_reads_this_machines_table(host_tree):
    root, tree, home = host_tree
    check_mounts(str(tree))  # nothing is mounted in tmp_path
    with pytest.raises(UnsafeDelete, match=MOUNT_INSIDE):
        check_mounts("/proc")  # a mount point itself (read only: nothing is deleted)


# --- single files on the board ----------------------------------------------------------------

BOARD_FOLDER = f"{BOARD_ROOT}/downloads"


def test_board_remove_files_command_removes_named_files_once_the_folder_is_real():
    command = board_remove_files_command(
        BOARD_FOLDER, ["a.deb.sha256", "a b.part"], BOARD_ROOT, home=BOARD_HOME
    )
    real = f'[ "$(CDPATH= cd -P {BOARD_FOLDER} 2>/dev/null && pwd -P)" = {BOARD_FOLDER} ]'
    assert command.startswith(f"if {real}; then ")
    no_folders = (
        f"then {{ [ ! -d {BOARD_FOLDER}/a.deb.sha256 ] || [ -L {BOARD_FOLDER}/a.deb.sha256 ] || "
        f"{{ printf '%s\\n' 'sima-demo: {BOARD_FOLDER}/a.deb.sha256 is a folder, not a file: "
        "remove it' >&2; false; }; } && "
        f"{{ [ ! -d '{BOARD_FOLDER}/a b.part' ] || [ -L '{BOARD_FOLDER}/a b.part' ] || "
        f"{{ printf '%s\\n' 'sima-demo: {BOARD_FOLDER}/a b.part is a folder, not a file: "
        "remove it' >&2; false; }; } && "
    )
    assert no_folders in command  # every name checked, before anything is removed
    assert f"&& rm -f -- {BOARD_FOLDER}/a.deb.sha256 '{BOARD_FOLDER}/a b.part'; else " in command
    assert command.endswith(" is a symlink or inside one' >&2; false; fi")
    assert command.count("rm ") == 1 and "rm -r" not in command


@pytest.mark.parametrize(
    "folder",
    [
        BOARD_ROOT,  # the root itself
        "/home/sima/sima-demo",  # above it
        "/home/sima/other/downloads",  # beside it
        "sima-demo/hand-pose/downloads",  # relative
        f"{BOARD_ROOT}/x/../downloads",
        f"{BOARD_ROOT}/down\0loads",
    ],
)
def test_board_remove_files_command_refuses_a_folder_not_strictly_inside_the_root(folder: str):
    with pytest.raises(UnsafeDelete):
        board_remove_files_command(folder, ["a.part"], BOARD_ROOT, home=BOARD_HOME)


@pytest.mark.parametrize(
    "names",
    [[], "a.part", [""], ["."], [".."], ["a/b"], ["../a"], ["a\0b"], ["a.part", 3]],
)
def test_board_remove_files_command_refuses_anything_but_file_names(names):
    with pytest.raises(UnsafeDelete):
        board_remove_files_command(BOARD_FOLDER, names, BOARD_ROOT, home=BOARD_HOME)


def test_board_remove_files_command_takes_a_name_starting_with_a_dash_as_a_file():
    """`-rf` is a file name too: its path is absolute and follows `--`, so rm reads no option."""
    command = board_remove_files_command(
        BOARD_FOLDER, ["-rf", "-web.log.1"], BOARD_ROOT, home=BOARD_HOME
    )
    assert command.count("rm ") == 1
    assert f"&& rm -f -- {BOARD_FOLDER}/-rf {BOARD_FOLDER}/-web.log.1; else " in command


def test_board_remove_files_command_reads_names_once():
    """A generator is read once: an empty one is refused, a full one gives all its names."""
    with pytest.raises(UnsafeDelete):
        board_remove_files_command(BOARD_FOLDER, iter([]), BOARD_ROOT, home=BOARD_HOME)
    with pytest.raises(UnsafeDelete):
        board_remove_files_command(BOARD_FOLDER, iter(["a", ".."]), BOARD_ROOT, home=BOARD_HOME)
    names = (name for name in ["a.sha256", "a.part"])
    command = board_remove_files_command(BOARD_FOLDER, names, BOARD_ROOT, home=BOARD_HOME)
    assert f"rm -f -- {BOARD_FOLDER}/a.sha256 {BOARD_FOLDER}/a.part;" in command


@pytest.mark.parametrize("shell", SHELLS)
@pytest.mark.parametrize("linked", [False, True])
def test_board_remove_files_command_run_in_tmp_path(tmp_path: Path, linked: bool, shell: str):
    """Run with `rm` recorded, not run, in every shell (busybox sh's own `rm` too): a folder that
    is its own resolved path gets the `rm`, one under a symlink a refusal and no `rm`."""
    top = Path(os.path.realpath(tmp_path)) / "board"
    home, folder = top / "home" / "sima", top / "home" / "sima" / "sima-demo" / "d" / "downloads"
    folder.mkdir(parents=True)
    given = folder
    if linked:
        (top / "link").symlink_to(folder.parent)
        given = top / "link" / "downloads"
    root = given.parent
    command = board_remove_files_command(str(given), ["a.part"], str(root), home=str(home))
    status, calls, stderr = run_board_command(
        tmp_path, command, str(home), tmp_path, deletes=0, shell=SHELLS[shell]
    )
    if linked:
        assert (status, calls) == (1, [])
        assert f"refusing to remove files in {given} on the board: it is a symlink" in stderr
    else:
        assert (status, calls, stderr) == (0, [f"PATH rm -f -- {folder}/a.part"], "")


# --- a file started anew: moved to `<file>.1` ---------------------------------------------------

BOARD_LOGS = f"{BOARD_ROOT}/state/logs"


@pytest.mark.parametrize(
    "path",
    [
        "",
        "/",
        BOARD_ROOT,  # the root itself
        f"{BOARD_ROOT}/web.log",  # a file in the root itself, whose folder is the root
        "/home/sima/other/logs/web.log",  # beside the root
        f"{BOARD_ROOT}/state/../logs/web.log",
        f"{BOARD_ROOT}/state/logs/..",
        "state/logs/web.log",  # relative
        f"{BOARD_LOGS}/we\0b.log",
    ],
)
def test_board_rotate_file_command_refuses_a_path_not_strictly_inside_the_root(path: str):
    with pytest.raises(UnsafeDelete):
        board_rotate_file_command(path, BOARD_ROOT, home=BOARD_HOME)


def test_board_rotate_file_command_refuses_a_root_at_or_above_home():
    for root in ("/home", BOARD_HOME, "/"):
        with pytest.raises(UnsafeDelete):
            board_rotate_file_command(f"{BOARD_HOME}/logs/web.log", root, home=BOARD_HOME)


def test_board_rotate_file_command_removes_the_older_file_with_the_guarded_rm():
    command = board_rotate_file_command(f"{BOARD_LOGS}/web.log", BOARD_ROOT, home=BOARD_HOME)
    remove = board_remove_files_command(BOARD_LOGS, ["web.log.1"], BOARD_ROOT, home=BOARD_HOME)
    log, rotated = f"{BOARD_LOGS}/web.log", f"{BOARD_LOGS}/web.log.1"
    assert command.index(f"[ ! -L {log} ]") < command.index(remove)  # refused before any rm
    assert command.endswith(f"{remove} && {{ [ ! -e {log} ] || mv -f -T -- {log} {rotated}; }}")
    assert command.count("rm ") == 1 and "rm -r" not in command


def rotation_world(tmp_path: Path, linked: bool = False) -> tuple[Path, Path, Path, Path]:
    """A board in tmp_path: its home, the demo's root below it and the logs folder there (or,
    when `linked`, the path of a logs folder through a symlink to a real one beside the root)."""
    top = Path(os.path.realpath(tmp_path)) / "board"
    home = top / "home" / "sima"
    root = home / "sima-demo" / "d"
    logs = root / "state" / "logs"
    logs.mkdir(parents=True)
    if linked:
        elsewhere = top / "elsewhere"
        elsewhere.mkdir()
        logs.rmdir()  # the test's own empty folder, made just above
        logs.symlink_to(elsewhere)
    return top, home, root, logs


def run_rotation(
    tmp_path: Path, command: str, home: Path, shell: str
) -> tuple[int, list[str], list[str], str]:
    """Run a rotation with `rm` and `mv` recorded, not run: the status, the `rm` calls, the `mv`
    calls and stderr."""
    moves = Path(tempfile.mkdtemp(dir=tmp_path)) / "mv-calls"
    prelude = f'mv() {{ printf "mv %s\\n" "$*" >> {shlex.quote(str(moves))}; }}; '
    status, calls, stderr = run_board_command(
        tmp_path, command, str(home), tmp_path, deletes=0, shell=SHELLS[shell], prelude=prelude
    )
    moved = moves.read_text().splitlines() if moves.exists() else []
    return status, calls, moved, stderr


@pytest.mark.parametrize("shell", SHELLS)
@pytest.mark.parametrize("there", ["both", "log", "none"])
def test_board_rotate_file_command_run_in_tmp_path(tmp_path: Path, shell: str, there: str):
    """With `rm` and `mv` recorded, not run: the older file is removed (`rm -f`, also when it
    is not there), then the file moves, when it is there."""
    top, home, root, logs = rotation_world(tmp_path)
    log = logs / "web.log"
    if there in ("both", "log"):
        log.write_text("1 the run before\n")
    if there == "both":
        (logs / "web.log.1").write_text("1 the run before that\n")
    command = board_rotate_file_command(str(log), str(root), home=str(home))
    status, calls, moved, stderr = run_rotation(tmp_path, command, home, shell)
    assert (status, calls, stderr) == (0, [f"PATH rm -f -- {log}.1"], "")
    assert moved == ([] if there == "none" else [f"mv -f -T -- {log} {log}.1"])


@pytest.mark.parametrize("shell", SHELLS)
def test_board_rotate_file_command_of_a_name_starting_with_a_dash(tmp_path: Path, shell: str):
    """A part named `-web` (a part name may start with `-`): its older log is removed and its
    log moved by absolute paths after `--` (both recorded, not run), so neither reads as an
    option."""
    top, home, root, logs = rotation_world(tmp_path)
    log = logs / "-web.log"
    log.write_text("1 the run before\n")
    (logs / "-web.log.1").write_text("1 the run before that\n")
    command = board_rotate_file_command(str(log), str(root), home=str(home))
    status, calls, moved, stderr = run_rotation(tmp_path, command, home, shell)
    assert (status, calls, stderr) == (0, [f"PATH rm -f -- {log}.1"], "")
    assert moved == [f"mv -f -T -- {log} {log}.1"]


@pytest.mark.parametrize("shell", SHELLS)
@pytest.mark.parametrize(
    ("case", "says"),
    [
        ("log is a symlink", "web.log is a symlink: not writing through it"),
        ("log is a folder", "web.log is a folder, not a file"),
        ("older is a folder", "web.log.1 is a folder, not a file"),
        ("logs folder is a symlink", "it is a symlink or inside one"),
    ],
)
def test_board_rotate_file_command_refuses_and_moves_nothing(
    tmp_path: Path, shell: str, case: str, says: str
):
    """Each refusal comes before any `rm` or `mv` (both recorded, not run); what the symlinks
    point to stays as it was."""
    top, home, root, logs = rotation_world(tmp_path, linked=case == "logs folder is a symlink")
    outside = top / "outside"
    outside.mkdir()
    (outside / "victim").write_text("keep me\n")
    log = logs / "web.log"
    if case == "log is a symlink":
        log.symlink_to(outside / "victim")
    elif case == "log is a folder":
        log.mkdir()
    elif case == "older is a folder":
        log.write_text("1 the run before\n")
        (logs / "web.log.1").mkdir()
    else:
        log.write_text("1 a log beside the root\n")
    command = board_rotate_file_command(str(log), str(root), home=str(home))
    status, calls, moved, stderr = run_rotation(tmp_path, command, home, shell)
    assert (status, calls, moved) == (1, [], [])
    assert says in stderr
    assert (outside / "victim").read_text() == "keep me\n"


def test_board_rotate_file_command_says_where_it_runs():
    command = board_rotate_file_command(
        f"{BOARD_LOGS}/web.log", BOARD_ROOT, home=BOARD_HOME, place=ON_THIS_HOST
    )
    assert "on this host: it is a symlink or inside one" in command
    assert "on the board" not in command


# --- board writes: a file written whole, a folder made, only below a real root ------------------

STAMPS = f"{BOARD_ROOT}/.stamps"
STAMP = f"{STAMPS}/maps.sha256"
VALUE = "a" * 64


def test_board_write_file_command_is_exactly_this():
    def real(folder: str) -> str:
        return (
            f'{{ [ "$(CDPATH= cd -P {folder} 2>/dev/null && pwd -P)" = {folder} ] || '
            f"{{ printf '%s\\n' 'sima-demo: {folder} on the board is a symlink or inside one: not "
            "writing into it; make it a real folder on the board' >&2; false; }; }"
        )

    root = (
        f"{{ [ -e {BOARD_ROOT} ] || [ -L {BOARD_ROOT} ] || {{ printf '%s\\n' 'sima-demo: "
        f"{BOARD_ROOT} does not exist on the board: run ./demo.py setup, or create the folder' "
        f">&2; false; }}; }} && {real(BOARD_ROOT)}"
    )

    def no_link(path: str) -> str:
        return (
            f"{{ [ ! -L {path} ] || {{ printf '%s\\n' 'sima-demo: {path} is a symlink: not "
            "writing through it; remove it' >&2; false; }; }"
        )

    in_the_way = (
        f"printf '%s\\n' 'sima-demo: {STAMPS} on the board is not a folder: remove it, or choose "
        "another board folder' >&2; false"
    )
    stamps = (
        f"{{ [ -d {STAMPS} ] || mkdir -- {STAMPS} 2>/dev/null || [ -d {STAMPS} ] || "
        f"if [ -e {STAMPS} ] || [ -L {STAMPS} ]; then {in_the_way}; else mkdir -- {STAMPS}; fi; }} "
        f"&& {real(STAMPS)}"
    )
    links = f"{no_link(f'{STAMP}.partial')} && {no_link(STAMP)}"
    stale = (
        f'if [ "$(CDPATH= cd -P {STAMPS} 2>/dev/null && pwd -P)" = {STAMPS} ]; then '
        f"{{ [ ! -d {STAMP}.partial ] || [ -L {STAMP}.partial ] || {{ printf '%s\\n' "
        f"'sima-demo: {STAMP}.partial is a folder, not a file: remove it' >&2; false; }}; }} && "
        f"rm -f -- {STAMP}.partial; else printf '%s\\n' 'sima-demo: refusing to remove files in "
        f"{STAMPS} on the board: it is a symlink or inside one' >&2; false; fi"
    )
    move = f"mv -f -T -- {STAMP}.partial {STAMP}"
    assert board_write_file_command(STAMP, BOARD_ROOT, home=BOARD_HOME, printf_value=VALUE) == (
        f"{root} && {stamps} && {links} && {stale} && "
        f"( set -C; printf '%s\\n' {VALUE} > {STAMP}.partial ) && {move}"
    )
    assert board_write_file_command(
        STAMP, BOARD_ROOT + "/", home=BOARD_HOME, content_on_stdin=True
    ) == (
        f"{root} && {stamps} && {links} && {stale} && ( set -C; cat > {STAMP}.partial ) && {move}"
    )
    assert board_folder_command(f"{STAMPS}//", BOARD_ROOT, home=BOARD_HOME) == f"{root} && {stamps}"
    assert board_folder_command(STAMPS, BOARD_ROOT, home=BOARD_HOME, missing="do X") == (
        f"{root.replace('run ./demo.py setup, or create the folder', 'do X')} && {stamps}"
    )


@pytest.mark.parametrize(
    ("path", "root", "home"),
    [
        (BOARD_ROOT, BOARD_ROOT, BOARD_HOME),  # the root itself
        (BOARD_ROOT + "/../x/y", BOARD_ROOT, BOARD_HOME),
        ("/elsewhere/x/y", BOARD_ROOT, BOARD_HOME),
        ("relative/x/y", BOARD_ROOT, BOARD_HOME),
        ("", BOARD_ROOT, BOARD_HOME),
        ("/home/sima/x/y", "/home/sima", BOARD_HOME),  # the home as root
        ("/home/x/y", "/", BOARD_HOME),
        (STAMP, BOARD_ROOT, ""),
    ],
)
def test_board_writes_refuse_on_strings(path, root, home):
    with pytest.raises(UnsafeDelete):
        board_write_file_command(path, root, home=home, printf_value=VALUE)
    with pytest.raises(UnsafeDelete):
        board_folder_command(path, root, home=home)


def test_a_board_write_of_a_file_right_in_the_root_is_refused():
    """Its stale partial file could not go through board_remove_files_command, which removes
    files only in a folder strictly inside the root."""
    with pytest.raises(UnsafeDelete, match="lies in a folder inside"):
        board_write_file_command(f"{BOARD_ROOT}/x", BOARD_ROOT, home=BOARD_HOME, printf_value="1")


@pytest.mark.parametrize(
    "content",
    [
        {},
        {"content_on_stdin": True, "printf_value": VALUE},
        {"printf_value": ""},
        {"printf_value": "$(touch x)"},
        {"printf_value": "a b"},
        {"printf_value": "'a'"},
        {"printf_value": '"$x"y'},
        {"printf_value": '"${x}"'},
        {"printf_value": "$x"},
        {"printf_value": None},
    ],
)
def test_board_write_file_command_takes_one_plain_way_of_content(content):
    with pytest.raises(ValueError, match="content|printf_value"):
        board_write_file_command(STAMP, BOARD_ROOT, home=BOARD_HOME, **content)


@pytest.fixture
def board_root(tmp_path: Path) -> tuple[Path, Path, Path]:
    """A board in tmp_path: its home, the demo's folder (the root) in it with a folder `s`, and
    a folder outside it."""
    top = Path(os.path.realpath(tmp_path)) / "board"
    home, outside = top / "home" / "sima", top / "outside"
    for folder in (home / "sima-demo" / "d" / "s", outside):
        folder.mkdir(parents=True)
    return home, home / "sima-demo" / "d", outside


TOOLS = ("mkdir", "mv", "cat")


def run_write(tmp_path: Path, home: Path, command: str, shell: str = "dash", stdin: str = ""):
    """Run a board write in tmp_path with `rm` recorded: the stale partial file it removes stays
    (the stub only records the `rm -f`), so the write must never open it."""
    return run_board_command(
        tmp_path,
        command,
        str(home),
        tmp_path,
        deletes=0,
        tools=TOOLS,
        shell=SHELLS[shell],
        stdin=stdin,
    )


@pytest.mark.parametrize("shell", SHELLS)
@pytest.mark.parametrize("on_stdin", [False, True])
def test_a_board_write_makes_its_folders_below_the_root_and_writes_whole(
    tmp_path: Path, board_root: tuple[Path, Path, Path], shell: str, on_stdin: bool
):
    home, root, _ = board_root
    path = root / ".stamps" / "deep" / "maps.sha256"
    content = {"content_on_stdin": True} if on_stdin else {"printf_value": VALUE}
    command = board_write_file_command(str(path), str(root), home=str(home), **content)
    status, calls, stderr = run_write(
        tmp_path, home, command, shell, stdin=f"{VALUE}\n" if on_stdin else ""
    )
    assert (status, calls, stderr) == (0, [f"PATH rm -f -- {path}.partial"], "")
    assert path.read_text() == f"{VALUE}\n"
    assert os.listdir(path.parent) == ["maps.sha256"]  # no partial file left


@pytest.mark.parametrize("shell", SHELLS)
def test_a_board_write_makes_nothing_without_its_root(
    tmp_path: Path, board_root: tuple[Path, Path, Path], shell: str
):
    home, root, _ = board_root
    (root / "s").rmdir()  # the test's own empty folders, made by the fixture
    root.rmdir()
    for command in (
        board_write_file_command(f"{root}/.stamps/x", str(root), home=str(home), printf_value="1"),
        board_folder_command(f"{root}/state/logs", str(root), home=str(home)),
    ):
        status, calls, stderr = run_write(tmp_path, home, command, shell)
        assert (status, calls) == (1, [])
        assert f"sima-demo: {root} does not exist on the board: run ./demo.py setup" in stderr
        assert os.listdir(root.parent) == []  # the demo's folder itself is not made


@pytest.mark.parametrize("shell", SHELLS)
@pytest.mark.parametrize("linked", ["root", "below"])
def test_a_board_write_through_a_symlink_writes_nothing(
    tmp_path: Path, board_root: tuple[Path, Path, Path], shell: str, linked: str
):
    home, root, outside = board_root
    if linked == "root":
        (root / "s").rmdir()
        root.rmdir()
        root.symlink_to(outside)
        refused = root
    else:
        (root / ".stamps").symlink_to(outside)
        refused = root / ".stamps"
    command = board_write_file_command(
        f"{root}/.stamps/x", str(root), home=str(home), printf_value="1"
    )
    status, calls, stderr = run_write(tmp_path, home, command, shell)
    assert (status, calls) == (1, [])
    assert f"sima-demo: {refused} on the board is a symlink or inside one" in stderr
    assert os.listdir(outside) == []


@pytest.mark.parametrize("shell", SHELLS)
@pytest.mark.parametrize("linked", ["partial", "dangling partial", "target"])
def test_a_board_write_through_a_symlinked_file_changes_nothing_outside(
    tmp_path: Path, board_root: tuple[Path, Path, Path], shell: str, linked: str
):
    """`>` would follow a symlink and truncate what it points to, outside the root."""
    home, root, outside = board_root
    folder = root / "s"
    victim = outside / "victim"
    victim.write_text("keep me\n")
    path = folder / "x"
    if linked == "partial":
        (folder / "x.partial").symlink_to(victim)
    elif linked == "dangling partial":
        (folder / "x.partial").symlink_to(outside / "made")
    else:
        path.symlink_to(victim)
    refused = folder / "x.partial" if "partial" in linked else path
    command = board_write_file_command(str(path), str(root), home=str(home), printf_value="1")
    status, calls, stderr = run_write(tmp_path, home, command, shell)
    assert (status, calls) == (1, [])  # refused before anything is removed or written
    assert f"sima-demo: {refused} is a symlink: not writing through it" in stderr
    assert sorted(os.listdir(outside)) == ["victim"] and victim.read_text() == "keep me\n"
    assert os.listdir(folder) == (["x"] if linked == "target" else ["x.partial"])  # nothing new
    assert all(entry.is_symlink() for entry in folder.iterdir())  # the links stay as they were


@pytest.mark.parametrize("shell", SHELLS)
@pytest.mark.parametrize("stale", ["hard link", "regular"])
def test_a_stale_partial_file_is_removed_never_written_into(
    tmp_path: Path, board_root: tuple[Path, Path, Path], shell: str, stale: str
):
    """A stale partial file goes with `rm -f` (here only recorded, so it stays), and the new one
    is created with noclobber: a hard link of a file outside the root is never truncated."""
    home, root, outside = board_root
    folder = root / "s"
    victim = outside / "victim"
    victim.write_text("keep me\n")
    partial = folder / "x.partial"
    if stale == "hard link":
        os.link(victim, partial)
    else:
        partial.write_text("half a stamp\n")
    command = board_write_file_command(f"{folder}/x", str(root), home=str(home), printf_value="1")
    status, calls, _ = run_write(tmp_path, home, command, shell)
    assert status != 0 and calls == [f"PATH rm -f -- {partial}"]
    assert victim.read_text() == "keep me\n" and sorted(os.listdir(outside)) == ["victim"]
    assert partial.read_text() == ("keep me\n" if stale == "hard link" else "half a stamp\n")
    assert os.listdir(folder) == ["x.partial"]  # no target either


def test_a_board_write_over_a_folder_moves_nothing_into_it(
    tmp_path: Path, board_root: tuple[Path, Path, Path]
):
    home, root, _ = board_root
    (root / "s" / "x").mkdir()
    command = board_write_file_command(f"{root}/s/x", str(root), home=str(home), printf_value="1")
    status, calls, _ = run_write(tmp_path, home, command)
    assert status != 0 and calls == [f"PATH rm -f -- {root}/s/x.partial"]
    assert os.listdir(root / "s" / "x") == []


def test_a_folder_made_by_another_command_at_the_same_moment_is_no_failure(
    tmp_path: Path, board_root: tuple[Path, Path, Path]
):
    """Two setups make the same logs folder at once: this one's mkdir finds it made."""
    home, root, _ = board_root
    racing = 'mkdir() { command mkdir "$@"; return 1; }; '  # it is there, mkdir fails
    command = board_folder_command(f"{root}/state/logs", str(root), home=str(home))
    status, calls, stderr = run_board_command(
        tmp_path, command, str(home), tmp_path, deletes=0, tools=TOOLS, prelude=racing
    )
    assert (status, calls, stderr) == (0, [], "")
    assert (root / "state" / "logs").is_dir()


ANOTHER_FOLDER = "choose another board folder"  # what a file in the way of a board folder asks


@pytest.mark.parametrize("shell", SHELLS)
def test_folders_below_makes_missing_folders(
    tmp_path: Path, board_root: tuple[Path, Path, Path], shell: str
):
    home, root, _ = board_root
    command = " && ".join(folders_below(str(root), f"{root}/a/b/c"))
    status, calls, stderr = run_board_command(
        tmp_path, command, str(home), tmp_path, deletes=0, tools=("mkdir",), shell=SHELLS[shell]
    )
    assert (status, calls, stderr) == (0, [], "")
    assert (root / "a" / "b" / "c").is_dir()


@pytest.mark.parametrize("shell", SHELLS)
@pytest.mark.parametrize("in_the_way", ["file", "dangling symlink"])
def test_folders_below_refuses_a_file_in_the_way(
    tmp_path: Path, board_root: tuple[Path, Path, Path], shell: str, in_the_way: str
):
    home, root, outside = board_root
    if in_the_way == "file":
        (root / "a").write_text("a file\n")
    else:
        (root / "a").symlink_to(outside / "missing")
    command = " && ".join(folders_below(str(root), f"{root}/a/b"))
    status, calls, stderr = run_board_command(
        tmp_path, command, str(home), tmp_path, deletes=0, tools=("mkdir",), shell=SHELLS[shell]
    )
    assert status != 0 and calls == []
    assert stderr.splitlines()[-1] == (
        f"sima-demo: {root}/a on the board is not a folder: remove it, or {ANOTHER_FOLDER}"
    )
    assert "mkdir:" not in stderr
    assert sorted(os.listdir(root)) == ["a", "s"] and os.listdir(outside) == []


@pytest.mark.skipif(os.geteuid() == 0, reason="root may make folders in a read-only folder")
def test_folders_below_says_why_mkdir_failed(tmp_path: Path, board_root: tuple[Path, Path, Path]):
    """A folder that cannot be made for another reason than something in the way gets mkdir's
    own message, not the refusal of a file in the way."""
    home, root, _ = board_root
    locked = root / "locked"
    locked.mkdir(mode=0o555)
    try:
        command = " && ".join(folders_below(str(root), f"{locked}/x"))
        status, calls, stderr = run_board_command(
            tmp_path, command, str(home), tmp_path, deletes=0, tools=("mkdir",)
        )
    finally:
        locked.chmod(0o755)  # the test's own folder, so pytest can clean up
    assert status != 0 and calls == []
    assert "mkdir:" in stderr and "Permission denied" in stderr
    assert "not a folder" not in stderr


@pytest.mark.parametrize("shell", SHELLS)
def test_remove_files_refuses_a_folder(
    tmp_path: Path, board_root: tuple[Path, Path, Path], shell: str
):
    """Run with `rm` recorded, not run: a folder at one of the names is refused before anything
    is removed, the files before it in the list too."""
    home, root, _ = board_root
    folder = root / "x"
    (folder / "f.partial").mkdir(parents=True)
    (folder / "f.partial" / "keep").write_text("keep me\n")
    (folder / "a.part").write_text("a file\n")
    command = board_remove_files_command(
        str(folder), ["a.part", "f.partial"], str(root), home=str(home)
    )
    status, calls, stderr = run_board_command(
        tmp_path, command, str(home), tmp_path, deletes=0, shell=SHELLS[shell]
    )
    assert status != 0 and calls == []
    assert stderr.splitlines()[-1] == (
        f"sima-demo: {folder}/f.partial is a folder, not a file: remove it"
    )
    assert (folder / "f.partial" / "keep").read_text() == "keep me\n"


@pytest.mark.parametrize("shell", SHELLS)
def test_remove_files_removes_a_symlink_to_a_folder(
    tmp_path: Path, board_root: tuple[Path, Path, Path], shell: str
):
    """`rm -f` removes the link itself, never the folder it points to: no refusal. Run with
    `rm` recorded, not run."""
    home, root, outside = board_root
    folder = root / "x"
    folder.mkdir()
    (folder / "f.partial").symlink_to(outside)
    command = board_remove_files_command(str(folder), ["f.partial"], str(root), home=str(home))
    status, calls, stderr = run_board_command(
        tmp_path, command, str(home), tmp_path, deletes=0, shell=SHELLS[shell]
    )
    assert (status, calls, stderr) == (0, [f"PATH rm -f -- {folder}/f.partial"], "")


# --- the partial file of a host write to a file the user named ------------------------------------


@pytest.mark.parametrize(
    "path", ["", None, "/", "//", ".", "..", "a/", "a/.", "a/..", "/x/..", "a\0b"]
)
def test_a_path_that_names_no_file_has_no_partial_and_nothing_is_removed(path):
    unlink = Recorder()
    with pytest.raises(UnsafeDelete, match="names no file"):
        host_partial(path)
    with pytest.raises(UnsafeDelete, match="names no file"):
        create_host_partial(path)
    with pytest.raises(UnsafeDelete, match="names no file"):
        remove_host_partial(path, (0, 0), unlink=unlink)
    assert unlink.calls == []


def test_the_partial_lies_beside_the_file():
    assert host_partial("/data/web.tar.gz") == "/data/web.tar.gz.partial"
    assert host_partial("web.tar.gz") == "web.tar.gz.partial"


def _create(path: Path) -> tuple[int, int]:
    fd, made = create_host_partial(str(path))
    os.close(fd)
    return made


def test_only_the_partial_this_write_created_is_removed(tmp_path):
    target = tmp_path / "web.tar.gz"
    target.write_text("the file")
    (tmp_path / "other.partial").write_text("keep")
    made = _create(target)
    remove_host_partial(str(target), made)
    assert sorted(path.name for path in tmp_path.iterdir()) == ["other.partial", "web.tar.gz"]
    remove_host_partial(str(target), made)  # nothing there: nothing happens
    remove_host_partial(str(tmp_path / "missing" / "web.tar.gz"), made)


def test_a_partial_that_is_there_is_never_created_over(tmp_path):
    """A file, a hard link to another file, a symlink and a folder at the partial's name: the
    create refuses each, and nothing is written to the file behind it."""
    precious = tmp_path / "precious"
    precious.write_text("keep")
    (tmp_path / "file.partial").write_text("an earlier save's")
    os.link(precious, tmp_path / "hard.partial")
    (tmp_path / "soft.partial").symlink_to(precious)
    (tmp_path / "folder.partial").mkdir()
    for name in ("file", "hard", "soft", "folder"):
        with pytest.raises(FileExistsError):
            create_host_partial(str(tmp_path / name))
    assert precious.read_text() == "keep"
    assert (tmp_path / "file.partial").read_text() == "an earlier save's"


def test_a_partial_this_write_did_not_create_is_left(tmp_path):
    """Another file at the name (the made one replaced), a symlink and a folder: never removed."""
    target = tmp_path / "a"
    made = _create(target)
    (tmp_path / "a.partial").rename(tmp_path / "moved")  # kept, so its inode is not reused
    (tmp_path / "a.partial").write_text("someone else's")
    kept = tmp_path / "kept"
    kept.write_text("keep")
    (tmp_path / "b.partial").symlink_to(kept)
    (tmp_path / "c.partial").mkdir()
    unlink = Recorder()
    for name in ("a", "b", "c"):
        remove_host_partial(str(tmp_path / name), made, unlink=unlink)
    assert unlink.calls == []
    assert kept.read_text() == "keep" and (tmp_path / "a.partial").exists()


# --- write_replacing: a host file written whole, through a partial of its own ---------------------


def test_check_stale_partial_accepts_only_a_lone_regular_file_of_this_user(tmp_path):
    """On `lstat` results of real files: nothing here opens, writes or truncates anything."""
    sentinel = _elsewhere(tmp_path)
    (tmp_path / "work").mkdir()
    work = tmp_path / "work"
    (work / "lone.partial").write_text("a cut-off write's")
    check_stale_partial(os.lstat(work / "lone.partial"), str(work / "lone"))
    (work / "link.partial").symlink_to(sentinel)
    (work / "folder.partial").mkdir()
    os.link(sentinel, work / "hard.partial")
    os.mkfifo(work / "fifo.partial")
    for name, why in [
        ("link", "is a symlink"),
        ("folder", "is a folder"),
        ("hard", "has other hard links"),
        ("fifo", "is not a regular file"),
    ]:
        partial = re.escape(str(work / f"{name}.partial"))
        with pytest.raises(UnsafeDelete, match=f"its partial file {partial} {why}: remove it"):
            check_stale_partial(os.lstat(work / f"{name}.partial"), str(work / name))
    lone = os.lstat(work / "lone.partial")
    foreign = os.stat_result((*lone[:4], os.geteuid() + 1, *lone[5:]))
    with pytest.raises(UnsafeDelete, match="belongs to another user"):
        check_stale_partial(foreign, str(work / "lone"))
    assert sentinel.read_text() == "keep"


def test_write_replacing_new_and_replace(tmp_path):
    target = tmp_path / "out.bin"
    write_replacing(target, b"first")
    assert target.read_bytes() == b"first"
    assert stat.S_IMODE(target.stat().st_mode) == 0o644 & ~_umask()
    write_replacing(target, io.BytesIO(b"second, from a stream"), mode=0o600)
    assert target.read_bytes() == b"second, from a stream"
    assert stat.S_IMODE(target.stat().st_mode) == 0o600
    assert [path.name for path in tmp_path.iterdir()] == ["out.bin"]


def _umask() -> int:
    mask = os.umask(0)
    os.umask(mask)
    return mask


def _elsewhere(tmp_path: Path) -> Path:
    """A sentinel file in a folder of its own, for a symlink to point at."""
    (tmp_path / "elsewhere").mkdir()
    sentinel = tmp_path / "elsewhere" / "sentinel"
    sentinel.write_text("keep")
    return sentinel


def test_write_replacing_refuses_symlinked_partial(tmp_path):
    sentinel = _elsewhere(tmp_path)
    (tmp_path / "work").mkdir()
    target = tmp_path / "work" / "out.bin"
    target.write_bytes(b"before")
    partial = tmp_path / "work" / "out.bin.partial"
    partial.symlink_to(sentinel)
    with pytest.raises(UnsafeDelete, match=rf"{re.escape(str(partial))} is a symlink"):
        write_replacing(target, b"new")
    assert sentinel.read_text() == "keep"
    assert partial.is_symlink() and os.readlink(partial) == str(sentinel)
    assert target.read_bytes() == b"before"


def test_write_replacing_refuses_symlink_target(tmp_path):
    sentinel = _elsewhere(tmp_path)
    (tmp_path / "work").mkdir()
    target = tmp_path / "work" / "out.bin"
    target.symlink_to(sentinel)
    with pytest.raises(UnsafeDelete, match=rf"{re.escape(str(target))}: it is a symlink"):
        write_replacing(target, b"new")
    assert sentinel.read_text() == "keep"
    assert target.is_symlink()
    assert sorted(path.name for path in (tmp_path / "work").iterdir()) == ["out.bin"]


def test_write_replacing_takes_over_a_stale_partial(tmp_path):
    """A partial file a cut-off write left (a killed process): a lone regular file of this user,
    emptied, written anew with `mode` and moved over the file."""
    target = tmp_path / "out.bin"
    partial = tmp_path / "out.bin.partial"
    partial.write_text("an earlier write's, longer than the new content")
    partial.chmod(0o600)
    write_replacing(target, b"new", mode=0o755)
    assert target.read_bytes() == b"new"
    assert stat.S_IMODE(target.stat().st_mode) == 0o755 & ~_umask()
    assert [path.name for path in tmp_path.iterdir()] == ["out.bin"]


def _in_progress(target: Path) -> str:
    partial = f"{target}.partial"
    return re.escape(
        f"refusing to write {target}: another write to it is in progress (its partial file "
        f"{partial} is locked): wait for it, or remove {partial} once nothing writes it"
    )


def test_a_second_write_of_the_same_file_is_refused_and_the_first_one_finishes(tmp_path):
    """Two writes of one file at once (two open file descriptions, as two processes have): the
    second finds the first one's partial locked and is refused before it empties or writes it;
    the first one's result is whole."""
    target = tmp_path / "out.bin"
    partial = tmp_path / "out.bin.partial"
    target.write_bytes(b"before")
    with host_file_replacing(str(target)) as first:
        first.write(b"the first write's")
        first.flush()
        with pytest.raises(UnsafeDelete, match=_in_progress(target)):
            write_replacing(target, b"second")
        assert partial.read_bytes() == b"the first write's"
        assert target.read_bytes() == b"before"
    assert target.read_bytes() == b"the first write's"
    assert [path.name for path in tmp_path.iterdir()] == ["out.bin"]


WRITE_IN_A_PROCESS = (
    "import sys; from pathlib import Path; from sima_demo.safety import write_replacing; "
    "write_replacing(Path(sys.argv[1]), b'second')"
)


def test_a_write_in_another_process_is_refused_while_one_is_in_progress(tmp_path):
    target = tmp_path / "out.bin"
    partial = tmp_path / "out.bin.partial"
    with host_file_replacing(str(target)) as first:
        first.write(b"the first write's")
        first.flush()
        second = subprocess.run(
            [sys.executable, "-c", WRITE_IN_A_PROCESS, str(target)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert second.returncode == 1
        assert re.search(_in_progress(target), second.stderr), second.stderr
        assert partial.read_bytes() == b"the first write's"
    assert target.read_bytes() == b"the first write's"
    assert [path.name for path in tmp_path.iterdir()] == ["out.bin"]


def test_a_killed_write_leaves_its_partial_free_to_take_over(tmp_path):
    """A write whose process was killed holds no lock any more (the kernel let go of it): the
    next write takes its partial over."""
    target = tmp_path / "out.bin"
    killed = (
        "import os, sys; from sima_demo.safety import create_host_partial; "
        "fd, _ = create_host_partial(sys.argv[1]); os.write(fd, b'cut off, longer than new'); "
        "os.kill(os.getpid(), 9)"
    )
    cut = subprocess.run([sys.executable, "-c", killed, str(target)], check=False)
    assert cut.returncode == -9
    assert (tmp_path / "out.bin.partial").read_bytes() == b"cut off, longer than new"
    write_replacing(target, b"new")
    assert target.read_bytes() == b"new"
    assert [path.name for path in tmp_path.iterdir()] == ["out.bin"]


def test_a_new_partial_another_write_holds_first_is_refused_and_left(tmp_path, monkeypatch):
    """Another write takes the new partial over between its creation and this write's lock: this
    write no longer holds it alone, so it is refused and leaves the file (it is the other's)."""
    target = tmp_path / "out.bin"
    partial = tmp_path / "out.bin.partial"
    target.write_bytes(b"before")
    real_flock, other = fcntl.flock, []

    def another_write_first(fd: int, operation: int) -> None:
        if not other:
            other.append(os.open(partial, os.O_WRONLY))
            real_flock(other[0], fcntl.LOCK_EX | fcntl.LOCK_NB)
        real_flock(fd, operation)

    monkeypatch.setattr(fcntl, "flock", another_write_first)
    try:
        with pytest.raises(UnsafeDelete, match=_in_progress(target)):
            write_replacing(target, b"new")
        assert partial.exists() and target.read_bytes() == b"before"
    finally:
        os.close(other[0])


def test_a_partial_whose_lock_came_free_by_its_move_is_not_written(tmp_path):
    """A write that opened the partial while another write held it gets the lock once that one
    has moved it over the file: the name no longer holds that file, so it is refused, and the
    finished file is neither emptied nor written."""
    target = tmp_path / "out.bin"
    with host_file_replacing(str(target)) as first:
        first.write(b"the first write's")
        late = os.open(f"{target}.partial", os.O_WRONLY)
    with pytest.raises(UnsafeDelete, match="another write moved or removed its partial file"):
        safety._claim_partial(late, str(target), 0o644)
    assert target.read_bytes() == b"the first write's"


def test_write_replacing_refuses_a_hardlinked_partial(tmp_path):
    other = tmp_path / "other"
    other.write_text("keep")
    target = tmp_path / "out.bin"
    target.write_bytes(b"before")
    partial = tmp_path / "out.bin.partial"
    os.link(other, partial)
    with pytest.raises(UnsafeDelete, match=rf"{re.escape(str(partial))} has other hard links"):
        write_replacing(target, b"new")
    assert other.read_text() == "keep" and partial.read_text() == "keep"
    assert target.read_bytes() == b"before"


def test_write_replacing_refuses_a_folder_at_the_partials_name(tmp_path):
    target = tmp_path / "out.bin"
    partial = tmp_path / "out.bin.partial"
    partial.mkdir()
    (partial / "inside").write_text("keep")
    with pytest.raises(UnsafeDelete, match=rf"{re.escape(str(partial))} is a folder"):
        write_replacing(target, b"new")
    assert (partial / "inside").read_text() == "keep"
    assert not target.exists()


class _Failing(io.RawIOBase):
    """A stream that gives some bytes, then raises (a disk that failed, a cut connection); `then`
    runs just before it raises."""

    def __init__(self, then: Callable[[], None] = lambda: None):
        self.given, self.then = False, then

    def readable(self) -> bool:
        return True

    def readinto(self, buffer) -> int:
        if not self.given:
            self.given = True
            buffer[:4] = b"half"
            return 4
        self.then()
        raise OSError(5, "Input/output error")


def test_write_replacing_failure_leaves_no_partial(tmp_path):
    target = tmp_path / "out.bin"
    target.write_bytes(b"before")
    with pytest.raises(OSError, match="Input/output error") as raised:
        write_replacing(target, _Failing())
    assert raised.value.errno == 5  # the stream's own error, not one from the cleanup
    assert target.read_bytes() == b"before"
    assert [path.name for path in tmp_path.iterdir()] == ["out.bin"]


def test_write_replacing_cleanup_failure_does_not_mask_the_error(tmp_path, monkeypatch):
    """The remover is a stub that fails: the stream's error comes through, the cleanup's failure
    rides along as a note."""

    def failing_remove(path, made, **options):
        raise PermissionError(13, "Permission denied")

    monkeypatch.setattr("sima_demo.safety.remove_host_partial", failing_remove)
    with pytest.raises(OSError, match="Input/output error") as raised:
        write_replacing(tmp_path / "out.bin", _Failing())
    assert raised.value.errno == 5
    assert raised.value.__notes__ == [
        f"cleaning up {tmp_path / 'out.bin.partial'} failed too: Permission denied"
    ]


def test_write_replacing_leaves_foreign_partial(tmp_path):
    """Another program moves the write's partial away and puts its own at the name: on a failure
    that one is not removed and the stream's error comes through; at the end it is not moved over
    the file either."""
    target = tmp_path / "out.bin"
    target.write_bytes(b"before")
    partial = tmp_path / "out.bin.partial"

    def swap() -> None:
        partial.rename(tmp_path / "moved")  # kept, so its inode is not given to another file
        partial.write_text("someone else's")

    with pytest.raises(OSError, match="Input/output error"):
        write_replacing(target, _Failing(then=swap))
    assert partial.read_text() == "someone else's"
    assert target.read_bytes() == b"before"

    class Swapping(io.BytesIO):
        """Swaps the partial once the write has read everything."""

        def read(self, size=-1):
            data = super().read(size)
            if not data and not (tmp_path / "moved").exists():
                swap()
            return data

    (tmp_path / "moved").unlink()
    partial.unlink()
    with pytest.raises(UnsafeDelete, match="no longer the partial file this write made"):
        write_replacing(target, Swapping(b"new"))
    assert partial.read_text() == "someone else's"
    assert target.read_bytes() == b"before"
