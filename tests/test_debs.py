"""Debian packages on the board: installed with apt and held, or unpacked into a folder.

The board is a FakeBoard: its commands are checked as text, or run by bash on this host against
stubbed `dpkg-query` and `apt-mark`. `ctx.run_long` is replaced by a recorder (it has tests of
its own). The board's sysroot script (`_sysroot.py`) runs here on trees in `tmp_path`, with a
stub `dpkg-deb` that lists and extracts plain tar files; nothing in it deletes.
"""

from __future__ import annotations

import hashlib
import io
import os
import re
import shlex
import subprocess
import tarfile
from dataclasses import dataclass
from pathlib import Path

import pytest
from test_safety import SHELLS, run_board_command

from sima_demo import Command, Demo, Part
from sima_demo.boards import Board
from sima_demo.readiness import SECTION
from sima_demo.remote import Completed
from sima_demo.safety import (
    UnsafeBoardPath,
    board_delete_command,
    board_remove_files_command,
    board_write_file_command,
)
from sima_demo.steps import Problem, StepFailed
from sima_demo.steps import _sysroot as sysroot
from sima_demo.steps.debs import debs_installed, debs_unpacked
from sima_demo.steps.downloads import Pinned
from sima_demo.steps.stamp import BoardStamp, board_swap_command, inputs_hash
from sima_demo.steps.trees import board_tree
from sima_demo.testing import Call, FakeBoard, make_context, stub_executables

HOME = "/home/sima"
ROOT = f"{HOME}/sima-demo/d"  # the demo's board folder (no checkout on the board)
DOWNLOADS = f"{ROOT}/downloads"
OUT, NEW = f"{ROOT}/trees/sysroot", f"{ROOT}/trees/sysroot.new"
STAMP = f"{ROOT}/.stamps/sysroot.sha256"
PROBE = '"$(cat -- '  # what only fetch_to_board's look for the files holds
ORIGIN = "https://debs.example.com/pool"


def sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


A = Pinned(f"{ORIGIN}/ros-x_1.0_arm64.deb", sha("ros-x"))
B = Pinned(f"{ORIGIN}/colcon_0.15_all.deb", sha("colcon"))
PACKAGES = {"ros-x": "1.0-1", "colcon": "0.15.2"}


def context(tmp_path: Path, step, fake: FakeBoard, board: Board | None = None, **demo_options):
    demo = Demo(
        "d",
        parts=[Part("stack", "board", Command("run"))],
        steps=[step],
        checkout=False,
        **demo_options,
    )
    return make_context(demo, tmp_path / "checkout", fake=fake, board=board)


def at(pin: Pinned) -> str:
    """Where `fetch_to_board` puts a pin: in a folder of its sha256."""
    return f"{DOWNLOADS}/{pin.sha256}/{pin.name}"


def fetched(fake: FakeBoard, *pins: Pinned) -> None:
    """The board has these pins in its download folder already: fetch_to_board fetches none."""
    fake.on(PROBE, stdout="".join(f"{pin.name}\n" for pin in pins))


def recording(monkeypatch, ctx) -> list[tuple[str, str, str | None]]:
    """`ctx.run_long` replaced by a recorder of `(name, script, progress)`."""
    runs: list[tuple[str, str, str | None]] = []
    monkeypatch.setattr(
        ctx, "run_long", lambda name, script, progress=None: runs.append((name, script, progress))
    )
    return runs


def installed_step(**changes):
    arguments = {"packages": PACKAGES, "hold": ["ros-x"], "readme": "ROS"}
    return debs_installed("ros", [A, B], **{**arguments, **changes})


# --- installed with apt and held ------------------------------------------------------------------


def dpkg_board(tmp_path: Path, versions: dict[str, str], held: list[str]):
    """A FakeBoard rule's `respond` that runs the board's command in bash on this host, against a
    `dpkg-query` that knows `versions` (name to `<status> <version>`) and an `apt-mark showhold`
    that lists `held`."""
    cases = "".join(f"  {name}) printf '%s\\n' '{line}' ;;\n" for name, line in versions.items())
    holds = "".join(f"{name}\\n" for name in held)
    env = stub_executables(
        tmp_path / "stub",
        {
            "dpkg-query": f'#!/bin/sh\ncase "$3" in\n{cases}  *) exit 1 ;;\nesac\n',
            "apt-mark": f'#!/bin/sh\n[ "$1" = showhold ] || exit 2\nprintf "{holds}"\n',
        },
    )

    def respond(call: Call) -> Completed:
        done = subprocess.run(
            ["bash", "-c", call.remote], env=env, capture_output=True, text=True, check=False
        )
        return Completed(done.returncode, done.stdout, done.stderr)

    return respond


def test_installed_ok_when_versions_and_holds_match(tmp_path: Path):
    step = installed_step()
    fake = FakeBoard()
    versions = {"ros-x": "hi 1.0-1", "colcon": "ii 0.15.2"}  # held and installed counts
    fake.on("dpkg-query", respond=dpkg_board(tmp_path, versions, ["ros-x", "other:arm64"]))
    assert step.check(context(tmp_path, step, fake)) is None
    (command,) = [text for text in fake.remote_commands if "dpkg-query" in text]
    assert "apt-mark showhold" in command
    assert (step.name, step.readme, step.fixable, step.role) == ("ros", "ROS", True, None)


@pytest.mark.parametrize(
    ("versions", "held", "message", "state"),
    [
        ({"ros-x": "ii 1.0-1", "colcon": "ii 0.15.2"}, [], "ros-x not held", "outdated"),
        (
            {"ros-x": "hi 0.9", "colcon": "rc 0.15.2"},
            ["ros-x"],
            "ros-x 0.9, wanted 1.0-1; colcon not installed, wanted 0.15.2",
            "outdated",
        ),
        (
            {},
            [],
            "ros-x not installed, wanted 1.0-1; colcon not installed, wanted 0.15.2; "
            "ros-x not held",
            "missing",
        ),
    ],
)
def test_installed_names_every_mismatch(tmp_path: Path, versions, held, message, state):
    step = installed_step()
    fake = FakeBoard()
    fake.on("dpkg-query", respond=dpkg_board(tmp_path, versions, held))
    assert step.check(context(tmp_path, step, fake)) == Problem(message, "ROS", state=state)


APT = (
    "DEBIAN_FRONTEND=noninteractive apt-get install -y --allow-downgrades "
    "--allow-change-held-packages -o Dpkg::Options::=--force-confdef "
    "-o Dpkg::Options::=--force-confold -o DPkg::Lock::Timeout=300"
)
PATHS = f"{at(A)} {at(B)}"
MANUAL = f"sudo {APT} {PATHS} && sudo apt-mark hold ros-x"


def test_install_needs_passwordless_sudo_and_says_what_to_run(tmp_path: Path, monkeypatch):
    step = installed_step()
    fake = FakeBoard()
    fetched(fake, A, B)
    fake.on("sudo -n true", returncode=1, stderr="sudo: a password is required\n")
    ctx = context(tmp_path, step, fake)
    runs = recording(monkeypatch, ctx)
    with pytest.raises(StepFailed) as raised:
        step.fix(ctx)
    assert str(raised.value) == (
        "the board user cannot use sudo without a password, which installing ros-x, colcon "
        f"needs: run on the board {MANUAL}, then ./demo.py setup again"
    )
    assert runs == []
    assert [text for text in fake.remote_commands if PROBE in text]  # fetched first


def test_install_runs_apt_with_the_fetched_paths(tmp_path: Path, monkeypatch):
    step = installed_step()
    fake = FakeBoard()
    fetched(fake, A, B)
    ctx = context(tmp_path, step, fake)
    runs = recording(monkeypatch, ctx)
    step.fix(ctx)
    ((name, script, progress),) = runs
    assert name == "ros"
    assert script.splitlines()[1:] == [f"sudo -n {APT} {PATHS} && sudo -n apt-mark hold ros-x"]
    # the script text names the pinned sums, so other files under the same names run again
    assert script.splitlines()[0] == f"# debs_installed ros {inputs_hash({'debs': sums(A, B)})}"
    assert progress is not None
    commands = fake.remote_commands
    assert commands.index("sudo -n true") > max(
        index for index, text in enumerate(commands) if PROBE in text
    )


def test_pinned_install_has_lock_timeout(tmp_path: Path, monkeypatch):
    step = installed_step()
    fake = FakeBoard()
    fetched(fake, A, B)
    ctx = context(tmp_path, step, fake)
    runs = recording(monkeypatch, ctx)
    step.fix(ctx)
    assert "-o DPkg::Lock::Timeout=300 " in runs[0][1]


UPDATE = "sudo -n apt-get update"
ARCHIVE = (
    "DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends "
    "-o Dpkg::Options::=--force-confdef -o Dpkg::Options::=--force-confold "
    "-o DPkg::Lock::Timeout=300"
)


def archive_step(**changes):
    return installed_step(archive=["python3-colcon-core", "python3-dev"], **changes)


def test_archive_packages_checked_any_version(tmp_path: Path):
    step = archive_step()
    fake = FakeBoard()
    versions = {"ros-x": "ii 1.0-1", "colcon": "ii 0.15.2", "python3-dev": "hi 3.13.5-1"}
    fake.on("dpkg-query", respond=dpkg_board(tmp_path, versions, ["ros-x"]))
    assert step.check(context(tmp_path, step, fake)) == Problem(
        "python3-colcon-core not installed", "ROS", state="outdated"
    )
    both = dict(versions, **{"python3-colcon-core": "ii 9.9"})
    fake = FakeBoard()
    fake.on("dpkg-query", respond=dpkg_board(tmp_path, both, ["ros-x"]))
    assert step.check(context(tmp_path, step, fake)) is None
    nothing = FakeBoard()
    nothing.on("dpkg-query", respond=dpkg_board(tmp_path, {}, []))
    only = debs_installed(
        "ros", [A], packages={"ros-x": "1.0-1"}, archive=["python3-dev"], readme="ROS"
    )
    problem = only.check(context(tmp_path, only, nothing))
    assert problem is not None and problem.state == "missing"


def test_archive_install_commands(tmp_path: Path, monkeypatch):
    step = archive_step()
    fake = FakeBoard()
    fetched(fake, A, B)
    fake.on("dpkg-query", respond=dpkg_board(tmp_path, {"python3-dev": "ii 1"}, []))
    ctx = context(tmp_path, step, fake)
    runs = recording(monkeypatch, ctx)
    step.fix(ctx)
    ((_, script, _),) = runs
    lines = script.splitlines()
    assert lines[1] == (
        f"sudo -n {APT} {PATHS} && sudo -n apt-mark hold ros-x && {UPDATE} "
        f"&& sudo -n {ARCHIVE} python3-colcon-core"
    )  # only what is missing, updated once
    assert script.count("apt-get update") == 1


def test_archive_install_by_hand_when_sudo_needs_a_password(tmp_path: Path):
    step = archive_step()
    fake = FakeBoard()
    fetched(fake, A, B)
    fake.on("dpkg-query", respond=dpkg_board(tmp_path, {}, []))
    fake.on("sudo -n true", returncode=1)
    ctx = context(tmp_path, step, fake)
    with pytest.raises(StepFailed, match="sudo apt-get update && sudo " + re.escape(ARCHIVE)):
        step.fix(ctx)


def test_archive_install_when_nothing_is_missing_runs_no_apt_update(tmp_path: Path, monkeypatch):
    step = archive_step()
    fake = FakeBoard()
    fetched(fake, A, B)
    done = {"python3-dev": "ii 1", "python3-colcon-core": "ii 1"}
    fake.on("dpkg-query", respond=dpkg_board(tmp_path, done, []))
    ctx = context(tmp_path, step, fake)
    runs = recording(monkeypatch, ctx)
    step.fix(ctx)
    assert "apt-get update" not in runs[0][1]
    assert "--no-install-recommends" not in runs[0][1]


def test_archive_offline_refuses(tmp_path: Path, monkeypatch):
    step = archive_step()
    fake = FakeBoard()
    fake.on("dpkg-query", respond=dpkg_board(tmp_path, {}, []))
    board = Board(host="10.0.0.9", offline=True)
    ctx = context(tmp_path, step, fake, board)
    runs = recording(monkeypatch, ctx)
    with pytest.raises(StepFailed) as raised:
        step.fix(ctx)
    assert str(raised.value) == (
        f"python3-colcon-core, python3-dev are not installed and the board {board.ssh_target} "
        "is offline: install them by hand (ROS)"
    )
    assert runs == []


@pytest.mark.parametrize(
    "archive", ["python3-dev", ["Bad"], ["x;rm"], ["-flag"], [""], [3], ["ros-x"]]
)
def test_archive_names_are_checked(archive):
    with pytest.raises(ValueError):
        installed_step(archive=archive)


def test_install_without_holds_holds_nothing(tmp_path: Path, monkeypatch):
    step = installed_step(hold=[])
    fake = FakeBoard()
    fetched(fake, A, B)
    ctx = context(tmp_path, step, fake)
    runs = recording(monkeypatch, ctx)
    step.fix(ctx)
    assert "apt-mark" not in runs[0][1]


@pytest.mark.parametrize(
    "changes",
    [
        {"packages": {"Bad Name": "1"}},
        {"packages": {"x;rm": "1"}},
        {"packages": {"ros-x": "1 2"}},
        {"packages": {"ros-x": "$(id)"}},
        {"packages": {}},
        {"hold": ["colcon", "not-listed"]},
        {"hold": "ros-x"},
    ],
)
def test_installed_checks_what_reaches_the_shell(changes):
    with pytest.raises(ValueError):
        installed_step(**changes)


@pytest.mark.parametrize("debs", [[], "a.deb", [A, "b.deb"], A])
def test_the_debs_are_a_list_of_pins(debs):
    with pytest.raises(ValueError, match="list of Pinned"):
        debs_installed("ros", debs, packages=PACKAGES, readme="ROS")
    with pytest.raises(ValueError, match="list of Pinned"):
        debs_unpacked("sysroot", debs, "sysroot", readme="Sysroot")


def test_debs_from_a_function_of_the_context(tmp_path: Path, monkeypatch):
    step = debs_installed("ros", lambda ctx: [A], packages={"ros-x": "1.0-1"}, readme="ROS")
    fake = FakeBoard()
    fetched(fake, A)
    ctx = context(tmp_path, step, fake)
    runs = recording(monkeypatch, ctx)
    step.fix(ctx)
    assert runs[0][1].endswith(f"--force-confold -o DPkg::Lock::Timeout=300 {at(A)}")
    wrong = debs_installed("ros", lambda ctx: ["x"], packages={"ros-x": "1"}, readme="ROS")
    with pytest.raises(StepFailed, match="the debs of ros: .*list of Pinned"):
        wrong.fix(context(tmp_path, wrong, FakeBoard()))


# --- unpacked into a folder -----------------------------------------------------------------------


def sums(*pins: Pinned) -> str:
    return "\n".join(sorted(pin.sha256 for pin in pins))


def unpacked_step(debs=(A, B), into: str = "sysroot", **options):
    return debs_unpacked("sysroot", list(debs), into, readme="Sysroot", **options)


def stamp_of(*pins: Pinned) -> str:
    """What the stamp of an unpacked folder is: the pins' sorted sums, and the script's sum."""
    script = hashlib.sha256(Path(sysroot.__file__).read_bytes()).hexdigest()
    return inputs_hash({"debs": sums(*pins), "_sysroot.py": script})


def stamp_write(value: str) -> str:
    """The board text that writes the stamp `value`: the library's board writer (test_safety
    pins its text), in the demo's folder."""
    return board_write_file_command(STAMP, ROOT, home=HOME, printf_value=value)


def test_unpacked_stamp_is_the_sorted_sums(tmp_path: Path, monkeypatch):
    step = unpacked_step(debs=(B, A))
    fake = FakeBoard()
    fetched(fake, A, B)
    ctx = context(tmp_path, step, fake)
    runs = recording(monkeypatch, ctx)
    step.fix(ctx)
    stamp = stamp_of(A, B)
    assert runs[0][1].endswith(f" && {stamp_write(stamp)}")
    fake.on(f"cat -- {STAMP}", stdout=f"{stamp}\n")
    assert step.check(ctx) is None
    assert unpacked_step(debs=(A, B)).check(ctx) is None  # the order changes nothing
    assert step.detail(ctx) == f"{OUT} at {stamp[:12]}"
    other = unpacked_step(debs=(A, Pinned(f"{ORIGIN}/colcon_0.15_all.deb", sha("other"))))
    assert other.check(ctx) == Problem(
        f"{OUT} on the board is outdated: its packages changed since they were unpacked, or the "
        "unpacking did not finish",
        "Sysroot",
        state="outdated",
    )
    fake.on(f"test -d {OUT}", returncode=1)
    assert step.check(ctx) == Problem(f"{OUT} is not on the board", "Sysroot")


def test_the_long_command_owns_everything_from_the_stamp_to_the_stamp(tmp_path: Path, monkeypatch):
    """`run_long` may collect a run that ended, or follow one that runs, without running the
    script again; and two setups may run it with other packages one after the other. So the
    script removes the stamp, makes `.new`, fills it, swaps it in and writes the stamp: outside
    it the fix changes nothing, and a collected run's stamp stays."""
    step = unpacked_step()
    fake = FakeBoard()
    fetched(fake, A, B)
    ctx = context(tmp_path, step, fake)
    runs = recording(monkeypatch, ctx)  # collects: runs nothing
    step.fix(ctx)
    ((name, script, progress),) = runs
    assert name == "sysroot" and progress == "^unpacking "
    lines = script.splitlines()
    assert lines[0] == f"# debs_unpacked sysroot {stamp_of(A, B)}"
    delete = board_delete_command(NEW, ROOT, home=HOME)
    run = f"&& python3 - {NEW} {OUT} {PATHS} <<'SIMA_DEMO_SYSROOT' || exit 1"
    stamps = f"{ROOT}/.stamps"
    remove = board_remove_files_command(stamps, ["sysroot.sha256"], ROOT, home=HOME)
    remove = f"{{ {{ [ ! -e {stamps} ] && [ ! -L {stamps} ]; }} || {remove}; }}"
    assert lines[1].startswith(f"{remove} && {delete} && ") and lines[1].endswith(run)
    made = lines[1].index(f"mkdir -- {NEW} && ")
    assert "is a symlink, which debs_unpacked does not replace" in lines[1][:made]
    assert lines[1].index(f'{{ [ "$(CDPATH= cd -P {NEW} ', made) < lines[1].index(run)
    assert "\n".join(lines[2:-2]) + "\n" == Path(sysroot.__file__).read_text()
    assert lines[-2] == "SIMA_DEMO_SYSROOT"
    writable = f"find {NEW} -type d ! -perm -u+w -exec chmod u+w {{}} +"
    swap = board_swap_command(ctx, NEW, OUT)
    finish = lines[-1]
    assert finish.startswith(f'{{ [ "$(CDPATH= cd -P {NEW} ')
    assert finish.index(writable) < finish.index(swap) < finish.index(stamp_write(stamp_of(A, B)))
    assert finish.endswith(f"{writable} && {swap} && {stamp_write(stamp_of(A, B))}")
    outside = [text for text in fake.remote_commands if not text.startswith(("printf", "cat"))]
    fetch = max(index for index, text in enumerate(outside) if PROBE in text)
    assert outside[fetch + 1 :] == []  # a fix stopped before the run changed nothing
    # no stamp written here (a script call has its text on stdin)
    assert not [call for call in fake.calls if call.input is not None and call.script is None]


def test_a_failed_run_swaps_nothing(tmp_path: Path, monkeypatch):
    step = unpacked_step()
    fake = FakeBoard()
    fetched(fake, A, B)
    ctx = context(tmp_path, step, fake)

    def failed(name, script, progress=None):
        raise StepFailed("sysroot failed on the board: sima-demo: refusing to unpack")

    monkeypatch.setattr(ctx, "run_long", failed)
    with pytest.raises(StepFailed, match="refusing to unpack"):
        step.fix(ctx)
    assert not [text for text in fake.remote_commands if "mv " in text or "chmod" in text]
    # no stamp (a script call has its text on stdin)
    assert not [call for call in fake.calls if call.input is not None and call.script is None]


def test_unpacking_400_debs_passes_no_argument_over_the_limit(tmp_path: Path):
    """400 packages: the fetch's look and the long command's check-and-start (the script with
    every path, in its here-document) reach the board on ssh's stdin, so no argument of any
    program comes near Linux's limit on one (128 KiB)."""
    pins = [
        Pinned(
            f"{ORIGIN}/libexample{number:03d}-dev_2.1.13-1+b{number}_arm64.deb", sha(str(number))
        )
        for number in range(400)
    ]
    step = unpacked_step(debs=pins)
    fake = FakeBoard()
    fetched(fake, *pins)

    def look(call: Call) -> Completed:
        """Not running before the start; ended with exit status 0 after it."""
        started = any("flock -w" in earlier.text for earlier in fake.calls)
        files = ["0\n" if started else "", "", ""]  # exit, taken, script
        return Completed(0, "".join(f"{part}\n{SECTION}\n" for part in ["\n", *files, 0]), "")

    fake.on(SECTION, respond=look)
    fake.on("flock -w", stdout="started 0\n")
    ctx = context(tmp_path, step, fake)

    step.fix(ctx)

    (start,) = [call for call in fake.calls if "flock -w" in call.text]
    assert start.script is not None and all(shlex.quote(at(pin)) in start.script for pin in pins)
    assert max(len(argument) for call in fake.calls for argument in call.argv) < 128 * 1024


def test_a_board_stamp_written_by_a_script_is_a_hash():
    stamp = BoardStamp(None, STAMP)
    for value in ("", "x", "a" * 63, "A" * 64, "a" * 64 + "; rm -r ~"):
        with pytest.raises(ValueError, match="sha256"):
            stamp.write_command(value)


def test_the_steps_flags():
    step = unpacked_step(role="car")
    assert (step.name, step.readme, step.fixable) == ("sysroot", "Sysroot", True)
    assert (step.in_up, step.optional, step.role) == ("check", False, "car")
    assert unpacked_step(in_up="fix").in_up == "fix"
    with pytest.raises(ValueError, match="in_up"):
        unpacked_step(in_up="sometimes")


def test_installed_steps_are_only_checked_in_up_unless_they_say_so():
    """Installing needs sudo and may take long: `up` only checks it by default."""
    assert (installed_step().in_up, installed_step(role="car").role) == ("check", "car")
    assert installed_step(in_up="fix").in_up == "fix"
    with pytest.raises(ValueError, match="the step 'ros': in_up is 'fix', 'check' or 'present'"):
        installed_step(in_up="sometimes")


def test_an_absolute_folder_lies_in_a_declared_board_folder(tmp_path: Path, monkeypatch):
    step = unpacked_step(into="/media/nvme/sysroot")
    fake = FakeBoard()
    fetched(fake, A, B)
    ctx = context(tmp_path, step, fake, board_folders=lambda ctx: ["/media/nvme"])
    runs = recording(monkeypatch, ctx)
    step.fix(ctx)
    assert "python3 - /media/nvme/sysroot.new /media/nvme/sysroot " in runs[0][1]
    outside = unpacked_step(into="/opt/sysroot")
    with pytest.raises(UnsafeBoardPath, match="refusing to use '/opt/sysroot'"):
        outside.fix(context(tmp_path, outside, FakeBoard()))


def test_a_checkout_the_board_sees_over_nfs_is_refused(tmp_path: Path):
    step = unpacked_step()
    ctx = make_context(Demo("d", "d_app", steps=[step]), tmp_path / "checkout")
    assert ctx.mode == "nfs"
    message = (
        "debs_unpacked needs the demo's folder on the board, and this checkout reaches the board "
        "over nfs: declare Demo(checkout=False) or use a copy"
    )
    for action in (step.check, step.fix):
        with pytest.raises(StepFailed) as raised:
            action(ctx)
        assert str(raised.value) == message


def test_an_unpacked_folder_and_a_board_tree_on_the_same_folders_are_refused():
    tree = board_tree("maps", "data/maps", "sysroot/maps", readme="Maps")
    with pytest.raises(
        ValueError, match="the board_tree and debs_unpacked steps 'maps' and 'sysroot' use the same"
    ):
        Demo("d", parts=[Part("s", "board", Command("run"))], steps=[tree, unpacked_step()])
    beside = board_tree("maps", "data/maps", "maps", readme="Maps")
    Demo("d", parts=[Part("s", "board", Command("run"))], steps=[beside, unpacked_step()])


@pytest.mark.parametrize("into", ["", "/", ".", "a/../b", "/media/../etc"])
def test_an_unpacked_folder_is_a_board_path_without_dots(into: str):
    with pytest.raises(ValueError, match="board path"):
        unpacked_step(into=into)


# --- the board's sysroot script -------------------------------------------------------------------

DPKG_DEB = '#!/bin/sh\n[ "$1" = --fsys-tarfile ] || exit 2\nexec cat -- "$2"\n'


@pytest.fixture
def dpkg_deb(tmp_path: Path, monkeypatch) -> None:
    """A `dpkg-deb` on PATH whose packages are plain tar files: `--fsys-tarfile` prints them."""
    monkeypatch.setenv("PATH", stub_executables(tmp_path / "stub", {"dpkg-deb": DPKG_DEB})["PATH"])


@dataclass(frozen=True)
class File:
    data: bytes
    mode: int = 0o644


@dataclass(frozen=True)
class Hard:
    """A hard link to `target` (a path in the archive)."""

    target: str


@dataclass(frozen=True)
class Special:
    """A device or a pipe: its tar type."""

    type: bytes


DEVICE, PIPE = Special(tarfile.CHRTYPE), Special(tarfile.FIFOTYPE)


def deb(folder: Path, name: str, entries: dict) -> str:
    """A package (a tar file, for the stub dpkg-deb) of `entries`, by their path in it: a folder
    (None), a file (bytes, or a `File` with its mode), a symlink (its target text), a hard link
    (`Hard`), a device or a pipe."""
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / name
    with tarfile.open(path, "w", format=tarfile.GNU_FORMAT) as tar:
        for member, value in entries.items():
            info = tarfile.TarInfo(member if member.startswith(("/", "../")) else f"./{member}")
            if value is None:
                info.type, info.mode = tarfile.DIRTYPE, 0o755
            elif isinstance(value, (bytes, File)):
                file = value if isinstance(value, File) else File(value)
                info.size, info.mode = len(file.data), file.mode
                tar.addfile(info, io.BytesIO(file.data))
                continue
            elif isinstance(value, Hard):
                info.type, info.linkname = tarfile.LNKTYPE, value.target
            elif isinstance(value, Special):
                info.type, info.devmajor, info.devminor = value.type, 1, 3
            else:
                info.type, info.linkname = tarfile.SYMTYPE, value
            tar.addfile(info)
    return str(path)


def tree_in(tmp_path: Path) -> tuple[Path, str, Path]:
    """The fresh `.new` folder the script fills, the final folder it is swapped to, and a folder
    outside both with one file, `secret`, that no package may reach."""
    top = Path(os.path.realpath(tmp_path)) / "board"
    new = top / "sysroot.new"
    new.mkdir(parents=True)
    (top / "outside").mkdir()
    (top / "outside" / "secret").write_bytes(b"secret")
    return new, str(top / "sysroot"), top / "outside"


def untouched(outside: Path) -> bool:
    secret = outside / "secret"
    return (
        os.listdir(outside) == ["secret"]
        and secret.read_bytes() == b"secret"
        and os.lstat(secret).st_nlink == 1
    )


LIBS = {"usr": None, "usr/lib": None, "usr/bin": None, "usr/lib/libfoo.so.1": b"elf"}


def test_sysroot_script_relinks_absolute_symlinks(tmp_path: Path, dpkg_deb):
    new, final, outside = tree_in(tmp_path)
    first = deb(
        tmp_path / "debs",
        "first.deb",
        {
            **LIBS,
            "usr/lib/libfoo.so": "/usr/lib/libfoo.so.1",
            "usr/bin/cc": "/etc/alternatives/cc",
            "lib": "/usr/lib",
            "root": "/",
            "usr/lib/relative.so": "libfoo.so.1",
            "lib/same.so": b"same",  # written through `lib` in the package that made it
        },
    )
    # A folder member over the link to a folder keeps the link: merged /usr stays merged.
    second = deb(tmp_path / "debs", "second.deb", {"lib": None, "lib/libbar.so": b"bar"})
    sysroot.unpack(str(new), final, [first, second])
    assert os.readlink(new / "usr/lib/libfoo.so") == "libfoo.so.1"
    assert os.readlink(new / "usr/bin/cc") == "../../etc/alternatives/cc"
    assert os.readlink(new / "lib") == "usr/lib"
    assert os.readlink(new / "root") == "."
    assert os.readlink(new / "usr/lib/relative.so") == "libfoo.so.1"
    assert (new / "usr/lib/libfoo.so").read_bytes() == b"elf"
    assert sorted(os.listdir(new / "usr/lib")) == [
        "libbar.so",
        "libfoo.so",
        "libfoo.so.1",
        "relative.so",
        "same.so",
    ]
    assert sorted(os.listdir(new)) == ["lib", "root", "usr"]
    assert untouched(outside)


PC = (
    b"prefix=/usr\nexec_prefix=${prefix}\nlibdir=/usr/lib/aarch64-linux-gnu\n"
    b"includedir=${prefix}/include\nfoo.bar_2=/opt/x\n# prefix=/usr\nName: foo\nCflags: -I/usr\n"
)


def test_sysroot_script_rewrites_pkgconfig_prefix(tmp_path: Path, dpkg_deb):
    new, final, _ = tree_in(tmp_path)
    package = deb(
        tmp_path / "debs",
        "dev.deb",
        {
            "usr": None,
            "usr/lib": None,
            "usr/lib/pkgconfig": None,
            "usr/lib/pkgconfig/foo.pc": File(PC, 0o640),
            "usr/lib/pkgconfig/rel.pc": b"prefix=${pcfiledir}/../..\n",
            "usr/lib/pkgconfig/root.pc": b"prefix=/\n",
            "usr/lib/pkgconfig/spaced.pc": (
                b"prefix = /usr\n\tlibdir\t=\t/usr/lib\n  x = ${prefix}\n"
            ),
            "usr/lib/pkgconfig/link.pc": "/usr/lib/pkgconfig/foo.pc",
            "usr/lib/foo.pc.txt": b"prefix=/usr\n",
        },
    )
    sysroot.unpack(str(new), final, [package])
    pkgconfig = new / "usr/lib/pkgconfig"
    assert (pkgconfig / "foo.pc").read_bytes() == (
        f"prefix={final}/usr\nexec_prefix=${{prefix}}\nlibdir={final}/usr/lib/aarch64-linux-gnu\n"
        f"includedir=${{prefix}}/include\nfoo.bar_2={final}/opt/x\n# prefix=/usr\nName: foo\n"
        "Cflags: -I/usr\n"
    ).encode()
    assert stat_mode(pkgconfig / "foo.pc") == 0o640
    assert (pkgconfig / "rel.pc").read_bytes() == b"prefix=${pcfiledir}/../..\n"
    assert (pkgconfig / "root.pc").read_bytes() == f"prefix={final}/\n".encode()
    assert os.readlink(pkgconfig / "link.pc") == "foo.pc"
    assert (new / "usr/lib/foo.pc.txt").read_bytes() == b"prefix=/usr\n"
    assert (pkgconfig / "spaced.pc").read_bytes() == (
        f"prefix = {final}/usr\n\tlibdir\t=\t{final}/usr/lib\n  x = ${{prefix}}\n".encode()
    )
    assert sorted(os.listdir(pkgconfig)) == ["foo.pc", "link.pc", "rel.pc", "root.pc", "spaced.pc"]


def stat_mode(path: Path) -> int:
    return os.lstat(path).st_mode & 0o7777


def test_sysroot_script_leaves_links_pointing_outside_unchanged(tmp_path: Path, dpkg_deb):
    new, final, outside = tree_in(tmp_path)
    (outside / "evil.pc").write_bytes(b"prefix=/usr\n")
    package = deb(
        tmp_path / "debs",
        "out.deb",
        {
            "usr": None,
            "usr/lib": None,
            "usr/lib/evil.pc": "../../../outside/evil.pc",
            "usr/lib/away": "../../../outside",
        },
    )
    sysroot.unpack(str(new), final, [package])
    assert os.readlink(new / "usr/lib/evil.pc") == "../../../outside/evil.pc"
    assert os.readlink(new / "usr/lib/away") == "../../../outside"
    assert (outside / "evil.pc").read_bytes() == b"prefix=/usr\n"
    assert sorted(os.listdir(outside)) == ["evil.pc", "secret"]


AWAY = {"usr": None, "usr/away": "../../outside"}  # a link out, made as it is


@pytest.mark.parametrize(
    ("packages", "message"),
    [
        # a link one package makes, written through by the same package or a later one
        ([{**AWAY, "usr/away/x": b"x"}], "usr/away/x would be written through a symlink out of"),
        ([AWAY, {"usr/away/x": b"x"}], "usr/away/x would be written through a symlink out of"),
        ([{**AWAY, "usr/away/sub": None}], "usr/away/sub would be written through a symlink"),
        ([{**AWAY, "usr/away/link": "x"}], "usr/away/link would be written through a symlink"),
        ([AWAY, {"usr/away": "elsewhere"}], "usr/away would be written through a symlink"),
        # hard links: to a file out of the tree, directly or through a link
        ([{"usr": None, "usr/h": Hard("../outside/secret")}], "usr/h is a hard link to"),
        ([{**AWAY, "usr/h": Hard("usr/away/secret")}], "usr/h is a hard link to usr/away"),
        ([{"usr": None, "usr/h": Hard("/../outside/secret")}], "usr/h is a hard link to"),
        # names
        ([{"../outside/y": b"y"}], "../outside/y lies outside the archive's root"),
        ([{"usr": None, "usr/../../outside/y": b"y"}], "lies outside the archive's root"),
        ([{".": "/"}], "is a link in place of the tree itself"),
    ],
)
def test_sysroot_script_refuses_to_write_through_a_link_leading_out(
    tmp_path: Path, dpkg_deb, packages, message
):
    new, final, outside = tree_in(tmp_path)
    debs = [deb(tmp_path / "debs", f"p{i}.deb", entries) for i, entries in enumerate(packages)]
    with pytest.raises(sysroot.Refused, match=re.escape(message)):
        sysroot.unpack(str(new), final, debs)
    assert untouched(outside)
    assert "refusing to unpack p" in str(sysroot_refusal(new, final, debs))


@pytest.mark.parametrize("last", ["usr/escape/outside/pwned", "usr/escape/outside/secret"])
def test_sysroot_script_refuses_a_path_too_long_to_resolve(tmp_path: Path, dpkg_deb, last: str):
    """CVE-2025-4517's way out: a non-strict `realpath` gives up on a path longer than PATH_MAX
    and keeps the rest as text, while the kernel follows the short links step by step. 16
    levels of long folder names reached through one-letter links, a link up out of the tree at
    the bottom, and a file written (or overwritten) outside through all of it."""
    new, final, outside = tree_in(tmp_path)
    long_folder, letters, path = "d" * 247, "abcdefghijklmnop", "usr"
    entries: dict = {"usr": None}
    for letter in letters:
        entries[f"{path}/{long_folder}"] = None
        entries[f"{path}/{letter}"] = long_folder
        path = f"{path}/{letter}"
    up = "l" * 254  # from usr/d.../d (16 deep): up 16 to usr, 17 to the tree, 18 to board
    entries[f"{path}/{up}"] = "/".join([".."] * 18)
    entries["usr/escape"] = f"{'/'.join(letters)}/{up}"
    entries[last] = b"pwned"
    package = deb(tmp_path / "debs", "long.deb", entries)
    with pytest.raises(sysroot.Refused, match="usr/a/b/c.* cannot be resolved in the tree"):
        sysroot.unpack(str(new), final, [package])
    assert untouched(outside)


@pytest.mark.parametrize(
    ("packages", "message"),
    [
        (
            [{"usr": None, "usr/real": b"real", "usr/l": "real"}, {"usr/l": b"new"}],
            "usr/l would write through the link already at its path",
        ),
        ([{"usr": None, "usr/l": "real"}, {"usr/l": "other"}], "usr/l would replace the link"),
        (
            [{"usr": None, "usr/real": b"real", "usr/l": "real"}, {"usr/l": Hard("usr/real")}],
            "usr/l would replace the link already at its path",
        ),
        # below a link to nothing in the tree (an absolute one, mapped in): no folder to make
        ([{"usr": None, "usr/abs": "/nothing", "usr/abs/x": b"x"}], "usr/abs/x lies at or below"),
        ([{"usr": None, "usr/abs": "/../../outside"}, {"usr/abs/d/x": b"x"}], "below usr/abs, "),
        ([{"usr": None, "usr/abs": "/nothing", "usr/abs/": None}], "usr/abs lies at or below"),
        (
            [{"usr": None, "usr/f": b"f", "usr/f/x": b"x"}],
            "usr/f/x cannot be resolved in the tree (Not a directory)",
        ),
        ([{"usr": None, "usr/h": Hard("usr/nothing")}], "usr/h is a hard link to usr/nothing, no"),
        (
            [{"usr": None, "usr/d": None, "usr/h": Hard("usr/d")}],
            "usr/h is a hard link to usr/d, no",
        ),
    ],
)
def test_sysroot_script_refuses_to_write_at_a_link_or_hard_link_nothing(
    tmp_path: Path, dpkg_deb, packages, message
):
    new, final, outside = tree_in(tmp_path)
    debs = [deb(tmp_path / "debs", f"p{i}.deb", entries) for i, entries in enumerate(packages)]
    with pytest.raises(sysroot.Refused, match=re.escape(message)):
        sysroot.unpack(str(new), final, debs)
    assert untouched(outside)
    if (new / "usr" / "real").exists():
        assert (new / "usr" / "real").read_bytes() == b"real"


@pytest.mark.parametrize(
    "packages",
    [
        [{"usr": None, "usr/x": None, "usr/x/": "y"}],  # one package
        [{"usr": None, "usr/x": None}, {"usr/x": "y"}],  # across two
    ],
)
def test_an_error_tarfile_would_only_log_fails_the_run(tmp_path: Path, dpkg_deb, capsys, packages):
    """A symlink member at a path that is a folder: tarfile cannot remove the folder, looks for
    the link's target in the archive and raises a non-fatal ExtractError, which it would only
    log at its default errorlevel."""
    new, final, outside = tree_in(tmp_path)
    debs = [deb(tmp_path / "debs", f"p{i}.deb", entries) for i, entries in enumerate(packages)]
    assert sysroot.main([str(new), final, *debs]) == 1
    assert "sima-demo: unable to resolve link inside archive" in capsys.readouterr().err
    assert untouched(outside) and (new / "usr" / "x").is_dir()


def sysroot_refusal(new: Path, final: str, debs: list[str]) -> sysroot.Refused:
    try:
        sysroot.unpack(str(new), final, debs)
    except sysroot.Refused as refused:
        return refused
    raise AssertionError("not refused")


def test_sysroot_script_keeps_modes_without_setuid_and_leaves_devices_out(tmp_path: Path, dpkg_deb):
    new, final, _ = tree_in(tmp_path)
    package = deb(
        tmp_path / "debs",
        "modes.deb",
        {
            "usr": None,
            "usr/bin": None,
            "usr/bin/su": File(b"su", 0o4755),
            "usr/bin/wall": File(b"wall", 0o2755),
            "usr/bin/ro": File(b"ro", 0o444),
            "usr/bin/plain": b"plain",
            "usr/bin/hard": Hard("usr/bin/plain"),
            "dev": None,
            "dev/null": DEVICE,
            "dev/pipe": PIPE,
        },
    )
    sysroot.unpack(str(new), final, [package])
    bin_ = new / "usr" / "bin"
    assert (stat_mode(bin_ / "su"), stat_mode(bin_ / "wall")) == (0o755, 0o755)
    assert stat_mode(bin_ / "ro") == 0o444
    assert os.lstat(bin_ / "hard").st_ino == os.lstat(bin_ / "plain").st_ino
    assert os.listdir(new / "dev") == []


def test_sysroot_script_refuses_a_tree_that_is_not_its_own_real_folder(tmp_path: Path, dpkg_deb):
    new, final, _ = tree_in(tmp_path)
    (new.parent / "linked").symlink_to(new)
    package = deb(tmp_path / "debs", "a.deb", {"usr": None})
    for tree in (str(new.parent / "linked"), "relative/tree", str(new / "missing")):
        with pytest.raises(sysroot.Refused, match="not a real folder"):
            sysroot.unpack(tree, final, [package])
    assert os.listdir(new) == []


# --- laid out for building on the board -----------------------------------------------------------

ARCH = "usr/lib/aarch64-linux-gnu"
CMAKE = (
    'set(FAKE_ROOT "/usr")\n'
    f'set(FAKE_LIBS "/{ARCH}/libfake.so.1;/{ARCH}/libboard.so.1")\n'
    f"set(FAKE_DEV /{ARCH}/libfake.so)\n"
    'set(FAKE_INCLUDE "/usr/include/")\n'
    'set(FAKE_HINT "/usr/include/ni")\n'
    f'set(FAKE_AWAY "/{ARCH}/plugins/secret")\n'
    'get_filename_component(_P "${CMAKE_CURRENT_LIST_DIR}/../../usr" ABSOLUTE)\n'
    'set(_I "${_IMPORT_PREFIX}/usr/include")\n'
    'set(FAKE_FLAGS "-I/usr/include")\n'
    'set(FAKE_OTHER "/usrfoo" "/opt/x")\n'
)


def board_root(top: Path) -> Path:
    """A folder in `top` standing in for the board's `/`: the runtime libraries the board has
    installed, a plugin in a subfolder, a link to a folder, a CMake config of its own, and a
    link that leads out of it (to `top/outside/secret`)."""
    root = top / "root"
    libs = root / ARCH
    (libs / "qt5" / "plugins" / "x").mkdir(parents=True)
    (libs / "cmake" / "board").mkdir(parents=True)
    (libs / "plugins").mkdir()
    for name, data in {
        "libboard.so.1": b"board",
        "libfake.so.1": b"the board's",
        "libchain.so.1.2": b"chain",
        "qt5/plugins/x/libplug.so": b"plug",
        "cmake/board/boardConfig.cmake": b"",
        "plugins/p.so": b"p",
    }.items():
        (libs / name).write_bytes(data)
    (libs / "libdir").symlink_to("qt5")
    (libs / "libout.so.1").symlink_to("../../../../outside/secret")
    return root


def dev_package(folder: Path) -> str:
    """A -dev package in `folder` with every kind of link, CMake and pkg-config file the layout
    options handle."""
    return deb(
        folder,
        "libfake-dev.deb",
        {
            "usr": None,
            "usr/include": None,
            "usr/include/fake.h": b"int fake(void);",
            "usr/lib": None,
            ARCH: None,
            f"{ARCH}/libfake.so.1": b"ELF",
            f"{ARCH}/libfake.so": f"/{ARCH}/libfake.so.1",
            f"{ARCH}/libboard.so": "libboard.so.1",
            f"{ARCH}/libabsolute.so": f"/{ARCH}/libboard.so.1",
            f"{ARCH}/libnowhere.so": "libnowhere.so.1",
            f"{ARCH}/libchain.so": "libchain.so.1",
            f"{ARCH}/libchain.so.1": "libchain.so.1.2",
            f"{ARCH}/libout.so": "libout.so.1",
            f"{ARCH}/plugins": "../../../../outside",
            f"{ARCH}/cmake": None,
            f"{ARCH}/cmake/fake": None,
            f"{ARCH}/cmake/fake/fakeConfig.cmake": File(CMAKE.encode(), 0o640),
            f"{ARCH}/cmake/fake/link.cmake": "fakeConfig.cmake",
            f"{ARCH}/cmake/fake/fakeConfig.cmake.in": b'set(FAKE_ROOT "/usr")\n',
            f"{ARCH}/pkgconfig": None,
            f"{ARCH}/pkgconfig/fake.pc": b"prefix=/usr\n",
            "usr/bin": None,
            "usr/bin/tool.so": "../lib/aarch64-linux-gnu/libboard.so.1",
        },
    )


def laid_out(tmp_path: Path, **options) -> tuple[Path, str, Path, Path]:
    """A sysroot unpacked with `options` next to a fake board root, in a folder of its own in
    `tmp_path`: its tree, final folder, board root and the folder outside both."""
    new, final, outside = tree_in(tmp_path)
    root = board_root(new.parent)
    package = dev_package(tmp_path / "debs")
    sysroot.unpack(str(new), final, [package], **options, root=str(root))
    return new, final, root, outside


def links_in(tree: Path) -> dict[str, str]:
    """Each symlink in `tree`, by its path in it, and its target text."""
    return {
        str(path.relative_to(tree)): os.readlink(path)
        for path in tree.rglob("*")
        if path.is_symlink()
    }


def test_board_links_point_at_the_board_what_only_the_board_has(tmp_path: Path, dpkg_deb):
    new, _, root, outside = laid_out(tmp_path, board_links=True)
    libs, board = new / ARCH, root / ARCH
    assert os.readlink(libs / "libfake.so") == "libfake.so.1"  # the sysroot has it
    assert os.readlink(libs / "libboard.so") == str(board / "libboard.so.1")  # only the board
    assert os.readlink(libs / "libabsolute.so") == str(board / "libboard.so.1")
    assert os.readlink(new / "usr/bin/tool.so") == str(board / "libboard.so.1")
    assert os.readlink(libs / "libnowhere.so") == "libnowhere.so.1"  # neither has it
    assert os.readlink(libs / "libchain.so") == "libchain.so.1"  # a link of the sysroot's
    assert os.readlink(libs / "libchain.so.1") == str(board / "libchain.so.1.2")
    assert os.readlink(libs / "libout.so") == "libout.so.1"  # the board's leads out of it
    assert os.readlink(libs / "plugins") == "../../../../outside"  # out of both: as it is
    assert (libs / "libfake.so.1").read_bytes() == b"ELF"
    assert not (libs / sysroot.PARTIAL).exists()
    assert untouched(outside)
    plain, _, _, _ = laid_out(tmp_path / "plain")
    assert os.readlink(plain / ARCH / "libboard.so") == "libboard.so.1"  # not without


def test_cmake_paths_point_at_what_the_sysroot_has(tmp_path: Path, dpkg_deb):
    new, final, _, outside = laid_out(tmp_path, cmake_paths=True)
    config = new / ARCH / "cmake" / "fake"
    assert (config / "fakeConfig.cmake").read_text() == (
        f'set(FAKE_ROOT "{final}/usr")\n'
        f'set(FAKE_LIBS "{final}/{ARCH}/libfake.so.1;/{ARCH}/libboard.so.1")\n'
        f"set(FAKE_DEV {final}/{ARCH}/libfake.so)\n"
        f'set(FAKE_INCLUDE "{final}/usr/include/")\n'
        'set(FAKE_HINT "/usr/include/ni")\n'
        f'set(FAKE_AWAY "/{ARCH}/plugins/secret")\n'
        'get_filename_component(_P "${CMAKE_CURRENT_LIST_DIR}/../../usr" ABSOLUTE)\n'
        'set(_I "${_IMPORT_PREFIX}/usr/include")\n'
        'set(FAKE_FLAGS "-I/usr/include")\n'
        'set(FAKE_OTHER "/usrfoo" "/opt/x")\n'
    )
    assert stat_mode(config / "fakeConfig.cmake") == 0o640
    assert os.readlink(config / "link.cmake") == "fakeConfig.cmake"
    assert (config / "fakeConfig.cmake.in").read_bytes() == b'set(FAKE_ROOT "/usr")\n'
    assert (new / ARCH / "pkgconfig" / "fake.pc").read_text() == f"prefix={final}/usr\n"
    assert sorted(os.listdir(config)) == ["fakeConfig.cmake", "fakeConfig.cmake.in", "link.cmake"]
    assert untouched(outside)
    plain, _, _, _ = laid_out(tmp_path / "plain")
    assert (plain / ARCH / "cmake" / "fake" / "fakeConfig.cmake").read_text() == CMAKE


def test_board_libs_links_the_boards_files_the_sysroot_lacks(tmp_path: Path, dpkg_deb):
    new, _, root, outside = laid_out(tmp_path, board_libs=f"/{ARCH}")
    libs, board = new / ARCH, root / ARCH
    assert os.readlink(libs / "libboard.so.1") == str(board / "libboard.so.1")
    assert os.readlink(libs / "libchain.so.1.2") == str(board / "libchain.so.1.2")
    plug = "qt5/plugins/x/libplug.so"
    assert os.readlink(libs / plug) == str(board / plug)  # in a subfolder, made for it
    assert not (libs / "qt5").is_symlink() and not (libs / "qt5/plugins/x").is_symlink()
    assert os.readlink(libs / "libdir") == str(board / "libdir")  # a link to a folder, linked
    assert (libs / "libfake.so.1").read_bytes() == b"ELF"  # the sysroot's own stays
    assert os.readlink(libs / "libboard.so") == "libboard.so.1"  # its links too
    assert sorted(os.listdir(libs / "cmake")) == ["fake"]  # not the board's CMake configs
    assert not (libs / "libout.so.1").is_symlink()  # the board's leads out of it
    assert os.readlink(libs / "plugins") == "../../../../outside"  # not through a link out
    assert untouched(outside)
    missing, _, _, _ = laid_out(tmp_path / "missing", board_libs="/usr/lib/nothing")
    assert not (missing / "usr/lib/nothing").exists()  # a folder the board lacks: nothing


def board_side(root: Path, tree: Path) -> dict[str, tuple]:
    """Every entry under the board root but the tree and what is in it, by its path: its kind,
    mode, change time and its link target or contents."""
    seen: dict[str, tuple] = {}
    for folder, folders, files in os.walk(root):
        folders[:] = [name for name in folders if Path(folder, name) != tree]
        for name in folders + files:
            path = Path(folder, name)
            info = os.lstat(path)
            if path.is_symlink():
                what = os.readlink(path)
            elif path.is_file():
                what = path.read_bytes()
            else:
                what = None
            seen[str(path.relative_to(root))] = (info.st_mode, info.st_mtime_ns, what)
    return seen


def test_the_board_side_stays_as_it_was_with_the_tree_in_the_board_root(tmp_path: Path, dpkg_deb):
    """The production layout: the tree lies in the board's root, as `<into>.new` does under the
    board's `/`. All three options leave everything there but the tree as it was."""
    top = Path(os.path.realpath(tmp_path)) / "board"
    root = board_root(top)
    (top / "outside").mkdir()
    (top / "outside" / "secret").write_bytes(b"secret")
    trees = root / "home" / "sima" / "sima-demo" / "d" / "trees"
    new = trees / "sysroot.new"
    new.mkdir(parents=True)
    package = dev_package(tmp_path / "debs")
    before = board_side(root, new)
    options = {"board_links": True, "cmake_paths": True, "board_libs": f"/{ARCH}"}
    sysroot.unpack(str(new), str(trees / "sysroot"), [package], **options, root=str(root))
    assert board_side(root, new) == before
    assert untouched(top / "outside")
    libs, board = new / ARCH, root / ARCH
    assert os.readlink(libs / "libboard.so") == str(board / "libboard.so.1")  # it did its work
    assert os.readlink(libs / "qt5/plugins/x/libplug.so") == str(board / "qt5/plugins/x/libplug.so")
    for path in links_in(new):
        real = os.path.realpath(new / path)
        assert real.startswith(f"{root}/"), (path, real)


@pytest.mark.parametrize(
    ("root_in", "folder"),
    [("top", "/sysroot.new"), ("top", "/sysroot.new/usr"), ("tmp", "/board")],
)
def test_board_libs_that_meet_the_sysroot_are_refused(tmp_path: Path, dpkg_deb, root_in, folder):
    """A board folder that holds the tree (or lies in it) would be walked while it is linked
    into: refused before any link is made."""
    new, final, outside = tree_in(tmp_path)
    root = new.parent if root_in == "top" else new.parent.parent
    package = deb(tmp_path / "debs", "a.deb", {"usr": None, "usr/lib": None})
    meets = f"--board-libs {folder} is .* which meets the tree .*: give board_libs a board folder"
    with pytest.raises(sysroot.Refused, match=meets):
        sysroot.unpack(str(new), final, [package], board_libs=folder, root=str(root))
    assert links_in(new) == {} and sorted(os.listdir(new)) == ["usr"]
    assert untouched(outside)


@pytest.mark.parametrize("folder", ["usr/lib", "/", ""])
def test_board_libs_that_is_no_absolute_folder_below_root_says_what_to_give(
    tmp_path: Path, folder: str
):
    new, final, outside = tree_in(tmp_path)
    with pytest.raises(sysroot.Refused) as refused:
        sysroot.unpack(str(new), final, [], board_libs=folder, root=str(new.parent))
    assert str(refused.value) == (
        f"--board-libs {folder} is no absolute folder below /: give the board's library folder "
        "(/usr/lib/aarch64-linux-gnu, say)"
    )
    assert untouched(outside)


def test_the_links_made_point_into_the_sysroot_or_the_board_root(tmp_path: Path, dpkg_deb):
    """Every link the options make or change resolves into the tree or into the board's root."""
    options = {"board_links": True, "cmake_paths": True, "board_libs": f"/{ARCH}"}
    new, _, root, outside = laid_out(tmp_path / "laid", **options)
    plain, _, _, _ = laid_out(tmp_path / "plain")
    before, after = links_in(plain), links_in(new)
    made = {path for path, target in after.items() if before.get(path) != target}
    assert len(made) > 5
    for path in made:
        real = os.path.realpath(new / path)
        assert real.startswith((f"{new}/", f"{root}/")), (path, after[path], real)
    assert untouched(outside)


def test_the_script_reads_its_options(tmp_path: Path, dpkg_deb, capsys):
    new, final, outside = tree_in(tmp_path)
    root = board_root(new.parent)
    package = deb(tmp_path / "debs", "a.deb", {"usr": None, "usr/lib": None, ARCH: None})
    options = ["--board-links", "--cmake-paths", "--board-libs", f"/{ARCH}"]
    assert sysroot.main([*options, str(new), final, package], root=str(root)) == 0
    assert os.readlink(new / ARCH / "libboard.so.1") == str(root / ARCH / "libboard.so.1")
    out = capsys.readouterr().out
    assert "pointed 0 links at the board's files" in out and "rewrote 0 CMake files" in out
    assert f"linked 6 of the board's files in /{ARCH} into the tree" in out
    for wrong in (["--other"], ["--board-libs"], ["--board-links", str(new), final]):
        assert sysroot.main(wrong, root=str(root)) == 2
        assert "sima-demo: usage: python3 - [--board-links]" in capsys.readouterr().err
    assert sysroot.main(["--board-libs", ARCH, str(new), final, package], root=str(root)) == 1
    assert "--board-libs usr/lib/aarch64-linux-gnu is no absolute" in capsys.readouterr().err
    assert untouched(outside)


@pytest.mark.parametrize(
    "path",
    [
        "/",
        ".",
        "..",
        "",
        "relative/x",
        "{tree}",
        "{tree}/",
        "{tree}/..",
        "{tree}/usr/..",
        "{tree}/usr/.",
        "{tree}/../x",
        "{tree}/usr/../x",
        "{tree}/link/x",
        "{tree}x/y",
        "{tree}/.",
    ],
)
def test_the_script_makes_and_replaces_entries_only_in_its_own_folders(tmp_path: Path, path):
    """The check before every link the options make or replace, on plain paths: never the tree
    itself or anything out of it, nor through a symlink."""
    tree = Path(os.path.realpath(tmp_path)) / "tree"
    (tree / "usr").mkdir(parents=True)
    (tree / "link").symlink_to("usr")
    assert not sysroot._replaceable(str(tree), path.format(tree=tree))
    assert sysroot._replaceable(str(tree), f"{tree}/usr/x")
    assert sysroot._replaceable(str(tree), f"{tree}/x")


BAD_TREES = [
    "/",
    "",
    ".",
    "..",
    "relative",
    "{real}/linked",
    "{real}/missing",
    "{real}/./tree",
    "{real}/tree/",
    "{real}/tree/usr/..",
]


@pytest.mark.parametrize("tree", BAD_TREES)
def test_the_script_writes_in_no_tree_that_is_not_a_real_folder(tmp_path: Path, tree):
    """The check of the tree itself, on plain paths: `/`, empty, relative, a symlink, a missing
    folder or one spelt with `.`, `..` or a trailing slash is no tree, so no path in it may be
    written either."""
    real = Path(os.path.realpath(tmp_path))
    (real / "tree" / "usr").mkdir(parents=True)
    (real / "linked").symlink_to(real / "tree")
    tree = tree.format(real=real)
    assert not sysroot._real_tree(tree)
    with pytest.raises(sysroot.Refused, match="is not a real folder"):
        sysroot.check_tree(tree)
    for path in ("/etc/x", "/x", f"{real}/tree/usr/x", f"{tree}/usr/x", f"{tree}/x"):
        assert not sysroot._replaceable(tree, path)
    assert sysroot._real_tree(f"{real}/tree")


@pytest.mark.parametrize("tree", BAD_TREES)
def test_every_writer_refuses_a_tree_that_is_not_a_real_folder(tmp_path: Path, monkeypatch, tree):
    """Each function that writes checks the tree itself, whoever calls it. Every call that could
    write or start writing is stubbed to fail the test, so a missing check writes nothing."""
    real = Path(os.path.realpath(tmp_path))
    (real / "tree").mkdir()
    (real / "linked").symlink_to(real / "tree")
    tree = tree.format(real=real)

    def reached(*arguments, **keywords):
        raise AssertionError(f"a write was reached with the tree {tree!r}")

    for name in ("walk", "open", "replace", "symlink", "makedirs", "mkdir", "readlink"):
        monkeypatch.setattr(sysroot.os, name, reached)
    monkeypatch.setattr(sysroot.subprocess, "Popen", reached)
    monkeypatch.setattr(sysroot.tarfile, "open", reached)
    root = str(real)
    writers = [
        lambda: sysroot._extract(tree, "/nothing.deb"),
        lambda: sysroot.rewrite_pkgconfig(tree, "/final"),
        lambda: sysroot.rewrite_cmake(tree, "/final"),
        lambda: sysroot.link_to_board(tree, root),
        lambda: sysroot.link_board_libs(tree, root, "/usr/lib"),
        lambda: sysroot._link(tree, "/etc/x", "/y"),
        lambda: sysroot._relink(tree, "/etc/x", "/y"),
    ]
    for writer in writers:
        with pytest.raises(sysroot.Refused):
            writer()


def test_the_script_replaces_nothing_but_a_symlink(tmp_path: Path):
    tree = Path(os.path.realpath(tmp_path)) / "tree"
    (tree / "folder").mkdir(parents=True)
    (tree / "file").write_bytes(b"file")
    for name in ("file", "folder", "missing"):
        with pytest.raises(sysroot.Refused, match="no symlink in the tree"):
            sysroot._relink(str(tree), str(tree / name), "/elsewhere")
    with pytest.raises(sysroot.Refused, match="out of the tree"):
        sysroot._link(str(tree), str(tree / "folder" / ".."), "/elsewhere")
    assert (tree / "file").read_bytes() == b"file" and os.listdir(tree / "folder") == []
    assert sorted(os.listdir(tree)) == ["file", "folder"]


def test_the_script_refuses_slash_as_its_tree_and_a_board_root_not_a_real_folder(tmp_path: Path):
    """The checks alone, on plain paths: no unpacking reaches them here."""
    with pytest.raises(sysroot.Refused, match="not a real folder"):
        sysroot.check_tree("/")
    real = Path(os.path.realpath(tmp_path)) / "root"
    real.mkdir()
    (real.parent / "linked").symlink_to(real)
    for root in ("relative", str(real.parent / "linked"), str(real / "missing")):
        with pytest.raises(sysroot.Refused, match="board's root .* is not a real folder"):
            sysroot.check_root(root)
    sysroot.check_root(str(real))


def layout_script(tmp_path: Path, monkeypatch, **options) -> str:
    """The long command of the step with `options`."""
    step = unpacked_step(**options)
    fake = FakeBoard()
    fetched(fake, A, B)
    ctx = context(tmp_path, step, fake)
    runs = recording(monkeypatch, ctx)
    step.fix(ctx)
    return runs[0][1]


def test_options_change_the_stamp(tmp_path: Path, monkeypatch):
    variants = [
        {},
        {"board_links": True},
        {"cmake_paths": True},
        {"board_libs": f"/{ARCH}"},
        {"board_libs": "/usr/lib/other"},
        {"board_links": True, "cmake_paths": True, "board_libs": f"/{ARCH}"},
    ]
    scripts = [layout_script(tmp_path / str(i), monkeypatch, **v) for i, v in enumerate(variants)]
    stamps = [script.splitlines()[0].split()[-1] for script in scripts]
    assert len(set(stamps)) == len(variants)
    assert stamps[0] == stamp_of(A, B)  # without options: the stamp it had before them
    for script, stamp in zip(scripts, stamps, strict=True):
        assert script.endswith(f" && {stamp_write(stamp)}")
    every = f"python3 - --board-links --cmake-paths --board-libs /{ARCH} {NEW} {OUT} {PATHS} "
    assert every in scripts[-1]
    assert f"python3 - {NEW} {OUT} {PATHS} " in scripts[0]
    step = unpacked_step(board_links=True)
    fake = FakeBoard()
    fake.on(f"cat -- {STAMP}", stdout=f"{stamps[0]}\n")
    problem = step.check(context(tmp_path / "check", step, fake))
    assert problem is not None and problem.state == "outdated"


@pytest.mark.parametrize(
    "options",
    [
        {"board_libs": "usr/lib"},
        {"board_libs": ""},
        {"board_libs": "/"},
        {"board_libs": "/usr/lib/"},
        {"board_libs": "/usr/../lib"},
        {"board_libs": "/usr/./lib"},
        {"board_libs": 5},
        {"board_links": "yes"},
        {"cmake_paths": 1},
    ],
)
def test_the_layout_options_are_checked_when_the_step_is_made(options):
    with pytest.raises(ValueError, match="board_libs is an absolute folder|is True or False"):
        unpacked_step(**options)


def board_run(
    tmp_path: Path, *, stale: bytes | None = None, old: bytes | None = None, **options
) -> tuple[int, list[str], str, Path]:
    """The step's long command, run by bash in tmp_path through `run_board_command`: the board
    folder in tmp_path, the `rm` of its three guarded deletes (`.new`, and `.old` twice in the
    swap) recorded (nothing deleted), a stub dpkg-deb and this host's python3. With `stale`, a
    `.new` an earlier run left holds a file of it; with `old`, the folder is there already and
    holds a file of it. `options` are the step's. Returns the status, the recorded deletes,
    stderr and the board's demo folder."""
    home = Path(os.path.realpath(tmp_path)) / "board" / "home" / "sima"
    root = home / "sima-demo" / "d"
    entries = {"usr": None, "usr/x": "/usr", "usr/c.cmake": b'set(R "/usr")\n'}
    built = deb(tmp_path / "built", "ros-x_1.0_arm64.deb", entries)
    data = Path(built).read_bytes()
    pin = Pinned(f"{ORIGIN}/ros-x_1.0_arm64.deb", hashlib.sha256(data).hexdigest())
    (root / "downloads" / pin.sha256).mkdir(parents=True)
    Path(at_root(root, pin)).write_bytes(data)
    for folder, content in (("sysroot.new", stale), ("sysroot", old)):
        if content is not None:
            (root / "trees" / folder).mkdir(parents=True)
            (root / "trees" / folder / "file").write_bytes(content)
    if old is not None:  # the old folder's stamp, as the run that made it wrote it
        (root / ".stamps").mkdir()
        (root / ".stamps" / "sysroot.sha256").write_text("0" * 64 + "\n")
    step = debs_unpacked("sysroot", [pin], "sysroot", readme="Sysroot", **options)
    fake = FakeBoard(home=str(home))
    fetched(fake, pin)
    ctx = context(tmp_path, step, fake)
    runs: list[str] = []
    ctx.run_long = lambda name, script, progress=None: runs.append(script)
    step.fix(ctx)
    stub = stub_executables(tmp_path / "stub", {"dpkg-deb": DPKG_DEB})["PATH"].split(":")[0]
    status, calls, stderr = run_board_command(
        tmp_path,
        runs[0],
        str(home),
        tmp_path,
        deletes=3,
        tools=("mkdir", "mv", "chmod", "python3", "cat"),
        shell=SHELLS["bash"],
        prelude=f"PATH={shlex.quote(stub)}:$PATH; ",
    )
    return status, calls, stderr, root


def at_root(root: Path, pin: Pinned) -> str:
    return str(root / "downloads" / pin.sha256 / pin.name)


def stamp_on(root: Path) -> str | None:
    stamp = root / ".stamps" / "sysroot.sha256"
    return stamp.read_text() if stamp.exists() else None


def test_the_board_runs_the_whole_sequence_as_the_step_sends_it(tmp_path: Path):
    status, calls, stderr, root = board_run(tmp_path)
    partial = root / ".stamps" / "sysroot.sha256.partial"
    assert (status, calls) == (0, [f"PATH rm -f -- {partial}"]), stderr  # the stamp's writer
    trees = root / "trees"
    assert sorted(os.listdir(trees)) == ["sysroot"]  # filled, swapped in
    assert os.readlink(trees / "sysroot" / "usr" / "x") == "."
    (folder,) = os.listdir(root / "downloads")  # the folder of the deb's sha256
    pin_sum = hashlib.sha256((root / "downloads" / folder / "ros-x_1.0_arm64.deb").read_bytes())
    pin_sum = pin_sum.hexdigest()
    script = hashlib.sha256(Path(sysroot.__file__).read_bytes()).hexdigest()
    value = inputs_hash({"debs": pin_sum, "_sysroot.py": script})
    assert stamp_on(root) == f"{value}\n"
    assert sorted(os.listdir(root / ".stamps")) == ["sysroot.sha256"]  # no partial left


def test_the_board_runs_the_script_with_the_steps_options(tmp_path: Path):
    """The options reach the script through the long command (CMake files only: the others
    would read this host's own `/` as the board's)."""
    status, _, stderr, root = board_run(tmp_path, cmake_paths=True)
    out = root / "trees" / "sysroot"
    assert status == 0, stderr
    assert (out / "usr" / "c.cmake").read_text() == f'set(R "{out}/usr")\n'
    plain, _, stderr, root = board_run(tmp_path / "plain")
    assert plain == 0, stderr
    assert (root / "trees" / "sysroot" / "usr" / "c.cmake").read_text() == 'set(R "/usr")\n'


def test_the_swap_replaces_the_old_folder_then_the_stamp_is_written(tmp_path: Path):
    status, calls, stderr, root = board_run(tmp_path, old=b"old")
    trees = root / "trees"
    assert status == 0, stderr
    stamp = root / ".stamps" / "sysroot.sha256"
    # first the old stamp's removal (PATH's rm, one file), then the old folder's guarded delete,
    # then the stamp writer's removal of a stale partial file
    assert calls == [
        f"PATH rm -f -- {stamp}",
        str(trees / "sysroot.old"),
        f"PATH rm -f -- {stamp}.partial",
    ]
    assert os.readlink(trees / "sysroot" / "usr" / "x") == "."
    assert (trees / "sysroot.old" / "file").read_bytes() == b"old"  # rm only recorded
    assert stamp_on(root) not in (None, "0" * 64 + "\n")  # the new stamp, written last


def test_the_script_deletes_a_stale_new_folder_before_it_makes_and_fills_it(tmp_path: Path):
    status, calls, stderr, root = board_run(tmp_path, stale=b"stale")
    new = root / "trees" / "sysroot.new"
    assert calls == [str(new)]  # the guarded delete reached rm (recorded, nothing deleted)
    assert status != 0 and "mkdir" in stderr  # so the stub's .new was still there
    assert os.listdir(new) == ["file"]  # python3 never ran
    assert os.listdir(root / "trees") == ["sysroot.new"] and stamp_on(root) is None


def test_a_step_named_like_a_part_is_refused():
    step = debs_unpacked("stack", [A], "sysroot", readme="Sysroot")
    with pytest.raises(ValueError, match="'stack' runs a long board command named 'stack'"):
        Demo("d", parts=[Part("stack", "board", Command("run"))], steps=[step])
    installed = debs_installed("stack", [A], packages={"ros-x": "1"}, readme="ROS")
    with pytest.raises(ValueError, match="'stack' runs a long board command"):
        Demo("d", parts=[Part("stack", "board", Command("run"))], steps=[installed])
