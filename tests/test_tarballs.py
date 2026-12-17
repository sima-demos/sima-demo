"""Pinned source tarballs unpacked into folders of a board folder.

The board is a FakeBoard: the step's commands are checked as text, and its long command (which
`ctx.run_long`'s recorder catches) runs here by bash in `tmp_path` through `run_board_command`,
with `rm` recorded: nothing in it deletes. The board's unpacking script (`_sysroot.py`, its
`--tarballs` mode) runs here on trees in `tmp_path`, on tarballs built there.
"""

from __future__ import annotations

import hashlib
import io
import os
import tarfile
from pathlib import Path

import pytest
from test_debs import PROBE, context, fetched, recording, sha, tree_in, untouched
from test_safety import SHELLS, run_board_command

from sima_demo import Command, Demo, Part
from sima_demo.safety import board_delete_command
from sima_demo.steps import Problem, StepFailed
from sima_demo.steps import _sysroot as sysroot
from sima_demo.steps.downloads import Pinned
from sima_demo.steps.ros import colcon_build
from sima_demo.steps.stamp import board_swap_command, inputs_hash
from sima_demo.steps.tarballs import tarballs_unpacked
from sima_demo.steps.trees import board_tree
from sima_demo.testing import FakeBoard, make_context

HOME = "/home/sima"
ROOT = f"{HOME}/sima-demo/d"  # the demo's board folder (no checkout on the board)
OUT, NEW = f"{ROOT}/trees/src", f"{ROOT}/trees/src.new"
STAMP = f"{ROOT}/.stamps/src.sha256"
ORIGIN = "https://github.example.com/org"
MSGS, TOOLCHAIN = "1" * 40, "2" * 40  # the commits the tarballs are of
A = Pinned(f"{ORIGIN}/msgs/archive/{MSGS}.tar.gz", sha("msgs"))
B = Pinned(f"{ORIGIN}/toolchain/archive/{TOOLCHAIN}.tar.gz", sha("toolchain"))
NAMED = {A.name: "msgs", B.name: "toolchain"}


def named(pin: Pinned) -> str:
    return NAMED[pin.name]


def unpacked_step(pins=(A, B), into: str = "src", **options):
    return tarballs_unpacked("src", list(pins), into, readme="Sources", **options)


def at(root: str, pin: Pinned) -> str:
    """Where `fetch_to_board` puts a pin: in a folder of its sha256."""
    return f"{root}/downloads/{pin.sha256}/{pin.name}"


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def stamp_of(layout: dict[Pinned, str], strip: int = 1) -> str:
    """What the stamp of the unpacked folder is: each pin's sum with its folder, and `strip`."""
    lines = sorted(f"{pin.sha256} {folder}" for pin, folder in layout.items())
    return inputs_hash({"tarballs": "\n".join(lines), "strip": str(strip)})


# --- tarballs as GitHub makes them, built in tmp_path ---------------------------------------------


def tarball(path: Path, entries: dict, *, commit: str = MSGS) -> bytes:
    """A gzipped tar at `path` of `entries`, by their member name: a folder (None), a file
    (bytes), a symlink (its target text) or a hard link (`("hard", target)`); with a pax global
    header holding `commit`, as GitHub's archives have. Returns its bytes."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(
        path, "w:gz", format=tarfile.PAX_FORMAT, pax_headers={"comment": commit}
    ) as tar:
        for name, value in entries.items():
            info = tarfile.TarInfo(name)
            if value is None:
                info.type, info.mode = tarfile.DIRTYPE, 0o775
            elif isinstance(value, bytes):
                info.size, info.mode = len(value), 0o664
                tar.addfile(info, io.BytesIO(value))
                continue
            elif isinstance(value, tuple):
                info.type, info.linkname = tarfile.LNKTYPE, value[1]
            else:
                info.type, info.linkname = tarfile.SYMTYPE, value
            tar.addfile(info)
    return path.read_bytes()


def sources(repository: str, commit: str) -> dict:
    """A repository's archive: everything in its top folder `<repository>-<commit>/`."""
    top = f"{repository}-{commit}"
    return {
        f"{top}/": None,
        f"{top}/package.xml": f"<name>{repository}</name>\n".encode(),
        f"{top}/msg/": None,
        f"{top}/msg/Thing.msg": b"int32 x\n",
        f"{top}/README": "package.xml",
    }


def board_run(tmp_path: Path, *, old: bytes | None = None, **options):
    """The step's long command for two tarballs as GitHub makes them, run by bash in tmp_path
    through `run_board_command`: the board folder in tmp_path, its downloads there, the `rm` of
    its three guarded deletes (`.new`, and `.old` twice in the swap) recorded (nothing
    deleted), this host's python3. With `old`, the folder is there already and holds a file of
    it. `options` are the step's. Returns the status, the recorded deletes, stderr, the board's
    demo folder and the pins."""
    home = Path(os.path.realpath(tmp_path)) / "board" / "home" / "sima"
    root = home / "sima-demo" / "d"
    pins = []
    for repository, commit in (("msgs", MSGS), ("toolchain", TOOLCHAIN)):
        data = tarball(tmp_path / "built" / f"{commit}.tar.gz", sources(repository, commit))
        pin = Pinned(f"{ORIGIN}/{repository}/archive/{commit}.tar.gz", sha256(data))
        (root / "downloads" / pin.sha256).mkdir(parents=True)
        Path(at(str(root), pin)).write_bytes(data)
        pins.append(pin)
    if old is not None:
        (root / "trees" / "src").mkdir(parents=True)
        (root / "trees" / "src" / "file").write_bytes(old)
        (root / ".stamps").mkdir()
        (root / ".stamps" / "src.sha256").write_text("0" * 64 + "\n")
    step = tarballs_unpacked("src", pins, "src", readme="Sources", **options)
    fake = FakeBoard(home=str(home))
    fetched(fake, *pins)
    ctx = context(tmp_path, step, fake)
    runs: list[str] = []
    ctx.run_long = lambda name, script, progress=None: runs.append(script)
    step.fix(ctx)
    status, calls, stderr = run_board_command(
        tmp_path,
        runs[0],
        str(home),
        tmp_path,
        deletes=3,
        tools=("mkdir", "mv", "chmod", "python3", "cat"),
        shell=SHELLS["bash"],
    )
    return status, calls, stderr, root, pins


# --- the step on the board ------------------------------------------------------------------------


def test_tarballs_unpacked_layout_and_strip(tmp_path: Path):
    """Each tarball fills its own folder of `into`: the folder `folder_of` names (a nested one
    too), its archive's top folder dropped with `strip=1`, kept with `strip=0`; `.new` is filled,
    swapped in, and the stamp written last."""
    groups = {MSGS: "interfaces/msgs", TOOLCHAIN: "tools/toolchain"}

    def grouped(pin: Pinned) -> str:
        return groups[pin.name.split(".")[0]]

    status, calls, stderr, root, pins = board_run(tmp_path, folder_of=grouped)
    assert (status, calls) == (0, [f"PATH rm -f -- {root}/.stamps/src.sha256.partial"]), stderr
    out = root / "trees" / "src"
    assert sorted(os.listdir(root / "trees")) == ["src"]  # filled, swapped in
    assert sorted(os.listdir(out)) == ["interfaces", "tools"]
    msgs = out / "interfaces" / "msgs"
    assert sorted(os.listdir(msgs)) == ["README", "msg", "package.xml"]
    assert (msgs / "package.xml").read_text() == "<name>msgs</name>\n"
    assert (msgs / "msg" / "Thing.msg").read_bytes() == b"int32 x\n"
    assert os.readlink(msgs / "README") == "package.xml"
    assert (out / "tools" / "toolchain" / "package.xml").read_text() == "<name>toolchain</name>\n"
    layout = {pin: grouped(pin) for pin in pins}
    assert (root / ".stamps" / "src.sha256").read_text() == f"{stamp_of(layout)}\n"

    status, _, stderr, root, pins = board_run(tmp_path / "kept", strip=0)
    assert status == 0, stderr
    out = root / "trees" / "src"
    assert sorted(os.listdir(out)) == [MSGS, TOOLCHAIN]  # the default folder: the name's stem
    assert os.listdir(out / MSGS) == [f"msgs-{MSGS}"]
    assert (out / MSGS / f"msgs-{MSGS}" / "package.xml").read_text() == "<name>msgs</name>\n"
    layout = {pin: pin.name.removesuffix(".tar.gz") for pin in pins}
    assert (root / ".stamps" / "src.sha256").read_text() == f"{stamp_of(layout, 0)}\n"


def test_the_swap_replaces_the_old_folder_then_the_stamp_is_written(tmp_path: Path):
    status, calls, stderr, root, _ = board_run(tmp_path, old=b"old")
    trees, stamp = root / "trees", root / ".stamps" / "src.sha256"
    assert status == 0, stderr
    # the old stamp's removal, the old folder's guarded delete, the writer's stale partial file
    assert calls == [
        f"PATH rm -f -- {stamp}",
        str(trees / "src.old"),
        f"PATH rm -f -- {stamp}.partial",
    ]
    assert sorted(os.listdir(trees / "src")) == [MSGS, TOOLCHAIN]
    assert (trees / "src.old" / "file").read_bytes() == b"old"  # rm only recorded
    assert stamp.read_text() not in ("", "0" * 64 + "\n")  # the new stamp, written last


def test_the_long_command_owns_everything_from_the_stamp_to_the_stamp(tmp_path: Path, monkeypatch):
    """The long command removes the stamp, deletes what an earlier run left in `.new`, makes it
    and each tarball's folder, unpacks, swaps it in and writes the stamp: outside it the fix
    changes nothing, so a run the next setup collects is finished whole."""
    step = unpacked_step(folder_of=named)
    fake = FakeBoard()
    fetched(fake, A, B)
    ctx = context(tmp_path, step, fake)
    runs = recording(monkeypatch, ctx)
    step.fix(ctx)
    ((name, script, progress),) = runs
    assert (name, progress) == ("src", "^unpacking ")
    lines = script.splitlines()
    value = stamp_of({A: "msgs", B: "toolchain"})
    assert lines[0] == f"# tarballs_unpacked src {value}"
    delete = board_delete_command(NEW, ROOT, home=HOME)
    assert f" && {delete} && " in lines[1]
    made = f"mkdir -- {NEW} && mkdir -- {NEW}/msgs && mkdir -- {NEW}/toolchain && "
    assert made in lines[1]
    run = (
        f"python3 - --tarballs 1 {NEW} msgs {at(ROOT, A)} toolchain {at(ROOT, B)} "
        "<<'SIMA_DEMO_SYSROOT' || exit 1"
    )
    assert lines[1].endswith(f" && {run}")
    assert "\n".join(lines[2:-2]) + "\n" == Path(sysroot.__file__).read_text()
    assert lines[-2] == "SIMA_DEMO_SYSROOT"
    swap = board_swap_command(ctx, NEW, OUT)
    assert f" && {swap} && " in lines[-1] and STAMP in lines[-1].rsplit(swap, 1)[1]
    outside = [text for text in fake.remote_commands if not text.startswith(("printf", "cat"))]
    fetch = max(index for index, text in enumerate(outside) if PROBE in text)
    assert outside[fetch + 1 :] == []  # a fix stopped before the run changed nothing


def test_tarballs_stamp_changes_with_pins(tmp_path: Path):
    """The stamp is each pin's sum with its folder (their order does not count) and `strip`."""
    step = unpacked_step(folder_of=named)
    fake = FakeBoard()
    ctx = context(tmp_path, step, fake)
    fake.on(f"cat -- {STAMP}", stdout=f"{stamp_of({A: 'msgs', B: 'toolchain'})}\n")
    assert step.check(ctx) is None
    assert unpacked_step(pins=(B, A), folder_of=named).check(ctx) is None
    outdated = Problem(
        f"{OUT} on the board is outdated: its tarballs changed since they were unpacked, or the "
        "unpacking did not finish",
        "Sources",
        state="outdated",
    )
    other = Pinned(A.url, sha("msgs, another commit"))
    assert unpacked_step(pins=(other, B), folder_of=named).check(ctx) == outdated
    assert unpacked_step(pins=(A,), folder_of=named).check(ctx) == outdated
    assert unpacked_step(folder_of=lambda pin: f"x{named(pin)}").check(ctx) == outdated
    assert unpacked_step(folder_of=named, strip=0).check(ctx) == outdated
    assert step.detail(ctx).startswith(f"{OUT} at ")
    fake.on(f"test -d {OUT}", returncode=1)
    assert step.check(ctx) == Problem(f"{OUT} is not on the board", "Sources")


def test_pins_from_a_function_of_the_context(tmp_path: Path, monkeypatch):
    step = tarballs_unpacked(
        "src", lambda ctx: [A], "src", folder_of=lambda pin: "msgs", readme="Sources"
    )
    fake = FakeBoard()
    fetched(fake, A)
    ctx = context(tmp_path, step, fake)
    runs = recording(monkeypatch, ctx)
    step.fix(ctx)
    assert runs[0][1].splitlines()[0] == f"# tarballs_unpacked src {stamp_of({A: 'msgs'})}"
    for given, message in (
        (lambda ctx: [], "at least one"),
        (lambda ctx: ["https://x"], "list of Pinned"),
        (lambda ctx: [A, B], "'msgs' and 'msgs'"),
    ):
        wrong = tarballs_unpacked(
            "src", given, "src", folder_of=lambda pin: "msgs", readme="Sources"
        )
        with pytest.raises(StepFailed, match=message):
            wrong.check(ctx)


def test_a_mistake_in_folder_of_is_one_line(tmp_path: Path):
    """folder_of of pins a function gives runs at check and fix time, as the demo's code: an
    exception in it is one line naming it, before anything is fetched."""
    folders = {}
    step = tarballs_unpacked(
        "src", lambda ctx: [A], "src", folder_of=lambda pin: folders[pin.name], readme="Sources"
    )
    fake = FakeBoard()
    ctx = context(tmp_path, step, fake)
    for run in (step.check, step.fix):
        with pytest.raises(StepFailed) as failed:
            run(ctx)
        assert str(failed.value) == f"the demo's folder_of of src: KeyError: {A.name!r}"
    assert not [text for text in fake.remote_commands if A.sha256 in text or A.name in text]


def test_the_steps_flags_and_its_place_among_the_board_folders():
    step = unpacked_step(role="car")
    assert (step.name, step.readme, step.fixable, step.optional) == ("src", "Sources", True, False)
    assert (step.in_up, step.role, step.long_command) == ("check", "car", "src")
    assert unpacked_step(in_up="fix").in_up == "fix"
    parts = [Part("stack", "board", Command("run"))]
    with pytest.raises(ValueError, match="'stack' runs a long board command named 'stack'"):
        Demo("d", parts=parts, steps=[tarballs_unpacked("stack", [A], "src", readme="S")])
    tree = board_tree("files", "data", "src/files", readme="Files")
    with pytest.raises(ValueError, match="board_tree and tarballs_unpacked steps 'files' and"):
        Demo("d", parts=parts, steps=[tree, unpacked_step()])
    build = colcon_build("msgs", "src", "msgs_ws", sources=[], depends_on=["src"], readme="Msgs")
    Demo("d", parts=parts, steps=[unpacked_step(), build])  # its stamp counts for the build


def test_a_checkout_the_board_sees_over_nfs_is_refused(tmp_path: Path):
    step = unpacked_step()
    ctx = make_context(Demo("d", "d_app", steps=[step]), tmp_path / "checkout")
    for action in (step.check, step.fix):
        with pytest.raises(StepFailed, match="tarballs_unpacked needs the demo's folder"):
            action(ctx)


@pytest.mark.parametrize(
    "changes",
    [
        {"strip": -1},
        {"strip": True},
        {"strip": "1"},
        {"folder_of": "msgs"},
        {"folder_of": lambda pin: ""},
        {"folder_of": lambda pin: "/abs"},
        {"folder_of": lambda pin: ".."},
        {"folder_of": lambda pin: "."},
        {"folder_of": lambda pin: "a/../b"},
        {"folder_of": lambda pin: "a/"},
        {"folder_of": lambda pin: "a//b"},
        {"folder_of": lambda pin: "a b"},
        {"folder_of": lambda pin: 3},
        {"folder_of": lambda pin: "same"},
        {"folder_of": lambda pin: "a" if pin == A else "a/b"},
        {"pins": []},
        {"pins": [A.url]},
        {"into": ""},
        {"into": "/"},
        {"into": "a/../b"},
        {"in_up": "sometimes"},
    ],
)
def test_what_reaches_the_board_is_checked_when_the_step_is_made(changes):
    with pytest.raises(ValueError):
        unpacked_step(**changes)


# --- the board's unpacking script, in tmp_path ----------------------------------------------------


def folder_in(tmp_path: Path) -> tuple[Path, Path]:
    """The fresh `.new` folder with the tarball's folder `msgs` made, and the folder outside it
    with one file, `secret`, that no tarball may reach."""
    new, _, outside = tree_in(tmp_path)
    (new / "msgs").mkdir()
    return new, outside


TOP = f"msgs-{MSGS}"


@pytest.mark.parametrize(
    "entries, why",
    [
        ({f"{TOP}/../../outside/secret": b"x"}, "lies outside the archive's root"),
        ({"../outside/secret": b"x"}, "lies outside the archive's root"),
        (
            {f"{TOP}/out": "../../../outside", f"{TOP}/out/secret": b"x"},
            "would be written through a symlink out of",
        ),
        ({f"{TOP}/h": ("hard", "../../outside/secret")}, "out of the tree"),
        ({f"{TOP}/h": ("hard", f"{TOP}/../../outside/secret")}, "out of the tree"),
        ({f"{TOP}/h": ("hard", "/outside/secret")}, "no file in it"),
        ({f"{TOP}/h": ("hard", TOP)}, "which is stripped"),
    ],
)
def test_tarball_member_escaping_refused(tmp_path: Path, capsys, entries, why):
    new, outside = folder_in(tmp_path)
    archive = tmp_path / "tarballs" / "bad.tar.gz"
    tarball(archive, {f"{TOP}/": None, f"{TOP}/a": b"a", **entries})
    assert sysroot.main(["--tarballs", "1", str(new), "msgs", str(archive)]) == 1
    error = capsys.readouterr().err
    assert error.startswith("sima-demo: refusing to unpack bad.tar.gz, whose ") and why in error
    assert untouched(outside)


def test_absolute_member_names_and_links_stay_in_the_folder(tmp_path: Path):
    new, outside = folder_in(tmp_path)
    archive = tmp_path / "tarballs" / "abs.tar.gz"
    entries = {f"/{TOP}/": None, f"/{TOP}/etc/": None, f"/{TOP}/etc/passwd": b"x"}
    tarball(archive, {**entries, f"/{TOP}/root": "/", f"/{TOP}/root/etc/hosts": b"y"})
    sysroot.unpack_tarballs(str(new), [("msgs", str(archive))], 1)
    assert (new / "msgs" / "etc" / "passwd").read_bytes() == b"x"
    assert os.readlink(new / "msgs" / "root") == "."  # the folder's own root
    assert (new / "msgs" / "etc" / "hosts").read_bytes() == b"y"
    assert untouched(outside)


@pytest.mark.parametrize("folder", ["/abs", "..", ".", "", "a/../b", "a//b", "a/"])
def test_the_script_refuses_a_folder_out_of_its_tree(tmp_path: Path, capsys, folder):
    new, outside = folder_in(tmp_path)
    archive = tmp_path / "tarballs" / "ok.tar.gz"
    tarball(archive, {f"{TOP}/": None, f"{TOP}/a": b"a"})
    assert sysroot.main(["--tarballs", "1", str(new), folder, str(archive)]) == 1
    assert "is not relative, or has . or .. parts" in capsys.readouterr().err
    assert os.listdir(new) == ["msgs"] and os.listdir(new / "msgs") == []
    assert untouched(outside)


def test_the_script_refuses_a_folder_that_is_a_symlink(tmp_path: Path, capsys):
    new, outside = folder_in(tmp_path)
    (new / "linked").symlink_to(outside)
    archive = tmp_path / "tarballs" / "ok.tar.gz"
    tarball(archive, {f"{TOP}/": None, f"{TOP}/a": b"a"})
    assert sysroot.main(["--tarballs", "1", str(new), "linked", str(archive)]) == 1
    assert "is not a real folder" in capsys.readouterr().err
    assert untouched(outside)


def test_the_script_reads_its_tarball_arguments(tmp_path: Path, capsys):
    new, _ = folder_in(tmp_path)
    for wrong in (
        ["--tarballs"],
        ["--tarballs", "x", str(new), "msgs", "a.tar.gz"],
        ["--tarballs", "-1", str(new), "msgs", "a.tar.gz"],
        ["--tarballs", "1", str(new), "msgs"],
        ["--tarballs", "1", str(new), "msgs", "a.tar.gz", "other"],
    ):
        assert sysroot.main(wrong) == 2
        assert "python3 - --tarballs <strip> <tree>" in capsys.readouterr().err
    assert os.listdir(new) == ["msgs"] and os.listdir(new / "msgs") == []
