"""colcon workspaces on the board: built when their inputs change.

The board is a FakeBoard whose demo folder lies in `tmp_path`: the check's one read runs by bash
on this host against the stamp and install files the test made there (it reads only).
`ctx.run_long` is replaced by a recorder (it has tests of its own). The build script runs here in
`tmp_path` through `run_board_command`, with a stub `colcon` and `rm` recorded: nothing in it
deletes.
"""

from __future__ import annotations

import os
import shlex
import subprocess
from dataclasses import dataclass
from pathlib import Path

import pytest
from test_safety import SHELLS, run_board_command

from sima_demo import Command, Demo, Part
from sima_demo.remote import Completed
from sima_demo.safety import (
    UnsafeBoardPath,
    board_remove_files_command,
    board_write_file_command,
    folder_made,
    refusal,
)
from sima_demo.steps import Problem, StepFailed, wrapped
from sima_demo.steps.debs import debs_installed, debs_unpacked
from sima_demo.steps.downloads import Pinned
from sima_demo.steps.ros import colcon_build
from sima_demo.steps.stamp import inputs_hash
from sima_demo.steps.trees import board_tree
from sima_demo.testing import Call, FakeBoard, make_context, stub_executables

ROS = "/bin/sh"  # a file every test board (a bash on this host) has, as the sources file must exist
FILES, MSGS, EXTRA = "1" * 64, "2" * 64, "pyneat 2.0.1"
PROGRESS = "^(Starting >>>|Finished <<<|Failed +<<<|Aborted +<<<) "


@dataclass(frozen=True)
class Board:
    """A board whose home and demo folder lie in the test's tmp_path."""

    home: Path
    root: Path
    fake: FakeBoard

    @property
    def ws(self) -> str:
        return f"{self.root}/trees/nodes_ws"

    @property
    def src(self) -> str:
        return f"{self.root}/trees/files/ros2_ws/src"

    @property
    def msgs(self) -> str:
        return f"{self.root}/trees/msgs_ws"

    @property
    def stamps(self) -> Path:
        return self.root / ".stamps"

    def stamp(self, name: str, value: str) -> None:
        self.stamps.mkdir(parents=True, exist_ok=True)
        (self.stamps / f"{name}.sha256").write_text(f"{value}\n")

    def install(self) -> None:
        install = Path(self.ws) / "install"
        install.mkdir(parents=True)
        (install / "local_setup.bash").write_text("")


def board_in(tmp_path: Path) -> Board:
    """A board in tmp_path: every command the step sends is a read, run here by bash."""
    home = Path(os.path.realpath(tmp_path)) / "board" / "home" / "sima"
    root = home / "sima-demo" / "d"
    root.mkdir(parents=True)
    fake = FakeBoard(home=str(home))

    def read_here(call: Call) -> Completed:
        assert not any(tool in call.remote for tool in ("rm ", "mv ", "mkdir ")), call.remote
        done = subprocess.run(
            ["bash", "-c", call.remote],
            env={"HOME": str(home), "PATH": "/usr/bin:/bin"},
            capture_output=True,
            text=True,
            check=False,
        )
        return Completed(done.returncode, done.stdout, done.stderr)

    fake.on("", respond=read_here)
    return Board(home, root, fake)


@pytest.fixture
def board(tmp_path: Path) -> Board:
    return board_in(tmp_path)


def nodes(**changes):
    arguments = {
        "src": "files/ros2_ws/src",
        "ws": "nodes_ws",
        "sources": [ROS],
        "underlays": ["msgs_ws"],
        "depends_on": ["files", "msgs"],
        "readme": "Nodes",
    }
    return colcon_build("nodes", **{**arguments, **changes})


def made_before() -> list:
    """The steps `nodes` depends on: the board tree of its sources, the workspace it builds on."""
    return [
        board_tree("files", "devkit", "files", readme="Files"),
        colcon_build(
            "msgs", "files/msgs", "msgs_ws", sources=[ROS], depends_on=["files"], readme="Msgs"
        ),
    ]


def context(tmp_path: Path, step, fake: FakeBoard, **demo_options):
    demo = Demo(
        "d",
        parts=[Part("stack", "board", Command("run"))],
        steps=[*made_before(), step],
        checkout=False,
        **demo_options,
    )
    return make_context(demo, tmp_path / "checkout", fake=fake)


def recording(monkeypatch, ctx) -> list[tuple[str, str, str | None]]:
    """`ctx.run_long` replaced by a recorder of `(name, script, progress)`."""
    runs: list[tuple[str, str, str | None]] = []
    monkeypatch.setattr(
        ctx, "run_long", lambda name, script, progress=None: runs.append((name, script, progress))
    )
    return runs


def build(board: Board, *argv: str) -> str:
    """The build command the stamp holds: into the workspace, ROS and the underlay sourced,
    colcon run."""
    q = shlex.quote
    colcon = shlex.join(["colcon", "build", "--base-paths", board.src, *argv])
    underlay = q(f"{board.msgs}/install/local_setup.bash")
    return f"cd -- {q(board.ws)} && . {q(ROS)} && . {underlay} && {colcon}"


def unchanged(board: Board, name: str, value: str) -> str:
    """The board text that fails when the stamp of `name` no longer holds `value`."""
    changed = refusal(
        f"sima-demo: {name} changed while nodes was building: run ./demo.py setup again"
    )
    read = f'"$(head -n 1 -- {shlex.quote(str(board.stamps / f"{name}.sha256"))} 2>/dev/null)"'
    return f"{{ [ {read} = {value} ] || {{ {changed}; }}; }}"


def stamp_of(board: Board, *, files=FILES, msgs=MSGS, extra=None, argv=()) -> str:
    inputs = {"depends_on": f"files={files}\nmsgs={msgs}", "build": build(board, *argv)}
    if extra is not None:
        inputs["extra_stamp"] = extra
    return inputs_hash(inputs)


def stamp_write(board: Board, value: str) -> str:
    """The board text that writes the stamp `value`: the library's board writer (test_safety
    pins its text), in the demo's folder."""
    stamp = f"{board.stamps}/nodes.sha256"
    return board_write_file_command(
        stamp, str(board.root), home=str(board.home), printf_value=value
    )


def built(board: Board, **inputs) -> None:
    """The board as a finished build left it: the dependencies' stamps, the workspace's install
    and its stamp."""
    board.stamp("files", FILES)
    board.stamp("msgs", MSGS)
    board.install()
    board.stamp("nodes", stamp_of(board, **inputs))


def reads(fake: FakeBoard) -> list[str]:
    return [text for text in fake.remote_commands if text != 'printf %s "$HOME"']


# --- the check ------------------------------------------------------------------------------------


def test_build_ok_when_the_stamp_matches_and_install_exists(tmp_path: Path, board: Board):
    step = nodes()
    built(board)
    ctx = context(tmp_path, step, board.fake)
    assert step.check(ctx) is None
    assert len(reads(board.fake)) == 1  # every stamp and the install in one ssh call
    assert step.detail(ctx) == f"{board.ws} at {stamp_of(board)[:12]}"
    assert (step.name, step.readme, step.fixable, step.role) == ("nodes", "Nodes", True, None)
    assert (step.in_up, step.optional, step.long_command) == ("check", False, "nodes")


def test_a_workspace_without_its_install_is_missing(tmp_path: Path, board: Board):
    step = nodes()
    built(board)
    (Path(board.ws) / "install" / "local_setup.bash").unlink()
    assert step.check(context(tmp_path, step, board.fake)) == Problem(
        f"{board.ws} is not built on the board", "Nodes"
    )


def test_extra_stamp_change_is_outdated(tmp_path: Path, board: Board):
    built(board, extra=EXTRA)
    ctx = context(tmp_path, nodes(), board.fake)
    assert nodes(extra_stamp=lambda ctx: EXTRA).check(ctx) is None
    outdated = Problem(
        f"{board.ws} on the board is outdated: its sources, underlays or build changed since it "
        "was built, or the build did not finish",
        "Nodes",
        state="outdated",
    )
    assert nodes(extra_stamp=lambda ctx: "pyneat 2.0.2").check(ctx) == outdated
    assert nodes().check(ctx) == outdated


def test_depends_on_stamp_change_is_outdated(tmp_path: Path, board: Board):
    step = nodes()
    built(board)
    ctx = context(tmp_path, step, board.fake)
    board.stamp("msgs", "3" * 64)
    assert step.check(ctx).state == "outdated"
    board.stamp("msgs", MSGS)
    assert step.check(ctx) is None
    # the order of depends_on does not count
    assert nodes(depends_on=["msgs", "files"]).check(ctx) is None


def sources_context(tmp_path: Path, board: Board, step, *others):
    demo = Demo(
        "d",
        parts=[Part("stack", "board", Command("run"))],
        steps=[*others, *made_before(), step],
        checkout=False,
    )
    return make_context(demo, tmp_path / "checkout", fake=board.fake)


def test_colcon_missing_sources_file_refused(tmp_path: Path, board: Board, monkeypatch):
    """The sources file is not on the board: a Problem from the check naming the step that
    makes it (a board folder step whose folder holds it), else plain `setup`; the fix does not
    start colcon."""
    made = f"{board.root}/trees/toolchain/setup.bash"
    step = nodes(sources=[made])
    built(board)
    maker = board_tree("toolchain", "devkit", "toolchain", readme="Toolchain")
    ctx = sources_context(tmp_path, board, step, maker)
    assert step.check(ctx) == Problem(
        f"the ROS 2 sources file {made} is not on the board: run ./demo.py setup --only toolchain",
        "Nodes",
    )
    other = nodes(sources=["/nowhere/setup.bash"])
    assert other.check(sources_context(tmp_path, board, other, maker)) == Problem(
        "the ROS 2 sources file /nowhere/setup.bash is not on the board: run ./demo.py setup",
        "Nodes",
    )
    runs = recording(monkeypatch, ctx)
    step.fix(ctx)  # the refusal is part of the board command: colcon is never reached
    assert "is not on the board: run ./demo.py setup --only toolchain" in runs[0][1]


def test_colcon_names_a_wrapped_step_that_makes_its_sources(tmp_path: Path, board: Board):
    """A board folder step a demo wrapped (`steps.wrapped`) is still the one that makes the
    sources file."""
    made = f"{board.root}/trees/toolchain/setup.bash"
    step = nodes(sources=[made])
    built(board)
    maker = wrapped(board_tree("toolchain", "devkit", "toolchain", readme="Toolchain"))
    assert step.check(sources_context(tmp_path, board, step, maker)) == Problem(
        f"the ROS 2 sources file {made} is not on the board: run ./demo.py setup --only toolchain",
        "Nodes",
    )


def test_colcon_missing_sources_file_stops_the_board_command(tmp_path: Path):
    status, calls, stderr, board = board_run(tmp_path, sourced=False)
    assert status != 0
    assert "sima-demo: the ROS 2 sources file " in stderr and "run ./demo.py setup" in stderr
    assert not (Path(board.ws) / "colcon-call").exists() and stamp_on(board) is None


def test_colcon_missing_dependency_names_steps(tmp_path: Path, board: Board, monkeypatch):
    step = nodes()
    board.stamp("files", FILES)
    ctx = context(tmp_path, step, board.fake)
    runs = recording(monkeypatch, ctx)
    with pytest.raises(StepFailed) as raised:
        step.fix(ctx)
    assert str(raised.value) == (
        "nodes needs msgs, which is not made: run ./demo.py setup --only msgs,nodes"
    )
    assert runs == []
    board.stamps.joinpath("files.sha256").unlink()  # both stamps absent
    with pytest.raises(StepFailed) as raised:
        step.fix(ctx)
    assert str(raised.value) == (
        "nodes needs files, msgs, which are not made: run ./demo.py setup --only files,msgs,nodes"
    )


def test_a_dependency_without_a_stamp_is_missing_and_stops_the_fix(
    tmp_path: Path, board: Board, monkeypatch
):
    step = nodes()
    board.stamp("files", FILES)
    ctx = context(tmp_path, step, board.fake)
    assert step.check(ctx) == Problem(
        f"{board.ws} cannot be built yet: msgs, which it depends on, has no stamp on the board: "
        "run ./demo.py setup --only msgs,nodes",
        "Nodes",
    )
    board.stamps.joinpath("files.sha256").unlink()  # both absent: named in the demo's order
    assert step.check(ctx).message == (
        f"{board.ws} cannot be built yet: files, msgs, which it depends on, have no stamp on the "
        "board: run ./demo.py setup --only files,msgs,nodes"
    )
    board.stamp("files", FILES)
    runs = recording(monkeypatch, ctx)
    with pytest.raises(StepFailed) as raised:
        step.fix(ctx)
    assert str(raised.value) == (
        "nodes needs msgs, which is not made: run ./demo.py setup --only msgs,nodes"
    )
    assert runs == []


# --- the fix --------------------------------------------------------------------------------------


def test_fix_runs_colcon_as_a_long_command_with_sources_and_underlays(
    tmp_path: Path, board: Board, monkeypatch
):
    """The long command owns everything from the stamp to the stamp: it removes the old stamp,
    makes the workspace's folders, builds and writes the stamp, so a run collected or followed
    by a later setup is finished whole. Outside it the fix changes nothing on the board."""
    step = nodes(sources=["/opt/ros/setup.bash", ROS])
    board.stamp("files", FILES)
    board.stamp("msgs", MSGS)
    ctx = context(tmp_path, step, board.fake)
    runs = recording(monkeypatch, ctx)
    step.fix(ctx)
    ((name, script, progress),) = runs
    assert (name, progress) == ("nodes", PROGRESS)
    q = shlex.quote
    command = (
        f"cd -- {q(board.ws)} && . /opt/ros/setup.bash && . {q(ROS)} && "
        f". {q(board.msgs + '/install/local_setup.bash')} && "
        f"colcon build --base-paths {q(board.src)}"
    )
    value = inputs_hash({"depends_on": f"files={FILES}\nmsgs={MSGS}", "build": command})
    first, chain = script.splitlines()
    assert first == f"# colcon_build nodes {value}"
    stamps = str(board.stamps)
    remove = board_remove_files_command(
        stamps, ["nodes.sha256"], str(board.root), home=str(board.home)
    )
    remove = f"{{ {{ [ ! -e {q(stamps)} ] && [ ! -L {q(stamps)} ]; }} || {remove}; }}"
    assert chain.startswith(f"{remove} && ")
    same = f"{unchanged(board, 'files', FILES)} && {unchanged(board, 'msgs', MSGS)}"
    assert chain.endswith(f" && {same} && {command} && {same} && {stamp_write(board, value)}")
    made = chain.index(folder_made(str(board.ws)))
    assert made < chain.index(f"[ -d {q(board.src)} ] ||") < chain.index(same)
    assert f"{board.src} is not on the board" in chain
    assert reads(board.fake) == [reads(board.fake)[0]]  # one read of the stamps, nothing else
    assert not [call for call in board.fake.calls if call.input is not None]  # no stamp written


def test_packages_up_to_and_workers_reach_argv(tmp_path: Path, board: Board, monkeypatch):
    step = nodes(packages_up_to=["sima_nodes", "sima_msgs"], workers=2)
    board.stamp("files", FILES)
    board.stamp("msgs", MSGS)
    ctx = context(tmp_path, step, board.fake)
    runs = recording(monkeypatch, ctx)
    step.fix(ctx)
    argv = ("--packages-up-to", "sima_nodes", "sima_msgs", "--parallel-workers", "2")
    value = stamp_of(board, argv=argv)
    assert runs[0][1].splitlines()[0] == f"# colcon_build nodes {value}"
    assert f" && {build(board, *argv)} && " in runs[0][1]


def test_colcon_cmake_args_in_command_and_stamp(tmp_path: Path, board: Board, monkeypatch):
    """`--cmake-args` comes last (colcon reads everything after it as CMake's), and changing
    the arguments makes the workspace outdated."""
    cmake_args = ("-DBUILD_TESTING=OFF", "-DPython3_EXECUTABLE=/usr/bin/python3")
    step = nodes(cmake_args=cmake_args, workers=2)
    board.stamp("files", FILES)
    board.stamp("msgs", MSGS)
    ctx = context(tmp_path, step, board.fake)
    runs = recording(monkeypatch, ctx)
    step.fix(ctx)
    argv = ("--parallel-workers", "2", "--cmake-args", *cmake_args)
    value = stamp_of(board, argv=argv)
    assert runs[0][1].splitlines()[0] == f"# colcon_build nodes {value}"
    assert f" && {build(board, *argv)} && " in runs[0][1]
    built(board, argv=argv)
    assert step.check(ctx) is None
    assert nodes(cmake_args=cmake_args[:1], workers=2).check(ctx).state == "outdated"
    assert nodes(workers=2).check(ctx).state == "outdated"


def test_cmake_args_keep_their_order_and_repeats(tmp_path: Path, board: Board, monkeypatch):
    """CMake's arguments are an argv: a repeated `-D` stays, in the command and in the stamp."""
    cmake_args = ["-D", "A=1", "-D", "B=2"]
    step = nodes(cmake_args=cmake_args)
    assert step.cmake_args == ("-D", "A=1", "-D", "B=2")
    board.stamp("files", FILES)
    board.stamp("msgs", MSGS)
    ctx = context(tmp_path, step, board.fake)
    runs = recording(monkeypatch, ctx)
    step.fix(ctx)
    argv = ("--cmake-args", "-D", "A=1", "-D", "B=2")
    assert f" && {build(board, *argv)} && " in runs[0][1]
    value = stamp_of(board, argv=argv)
    assert runs[0][1].splitlines()[0] == f"# colcon_build nodes {value}"
    assert value != stamp_of(board, argv=("--cmake-args", "-D", "A=1", "B=2"))


def test_extra_stamp_goes_into_the_stamp_and_the_script_text(
    tmp_path: Path, board: Board, monkeypatch
):
    """The script text identifies the run: another extra stamp is another run."""
    step = nodes(extra_stamp=lambda ctx: EXTRA)
    board.stamp("files", FILES)
    board.stamp("msgs", MSGS)
    ctx = context(tmp_path, step, board.fake)
    runs = recording(monkeypatch, ctx)
    step.fix(ctx)
    value = stamp_of(board, extra=EXTRA)
    lines = runs[0][1].splitlines()
    assert lines[:2] == [f"# colcon_build nodes {value}", f"# extra_stamp: {EXTRA}"]
    assert lines[2].endswith(stamp_write(board, value))


@pytest.mark.parametrize("extra", ["a\nb", "a\0b", 3, None])
def test_an_extra_stamp_is_one_line_of_text(tmp_path: Path, board: Board, extra):
    step = nodes(extra_stamp=lambda ctx: extra)
    board.stamp("files", FILES)
    board.stamp("msgs", MSGS)
    ctx = context(tmp_path, step, board.fake)
    for action in (step.check, step.fix):
        with pytest.raises(StepFailed, match="the extra_stamp of nodes is one line of text"):
            action(ctx)


def test_a_failing_extra_stamp_is_the_demos_mistake(tmp_path: Path, board: Board):
    step = nodes(extra_stamp=lambda ctx: 1 / 0)
    with pytest.raises(StepFailed, match="the demo's extra_stamp of nodes: ZeroDivisionError"):
        step.check(context(tmp_path, step, board.fake))


def test_a_workspace_in_a_declared_board_folder(tmp_path: Path, monkeypatch):
    home = Path(os.path.realpath(tmp_path)) / "home" / "sima"
    step = nodes(ws="/media/nvme/nodes_ws", depends_on=[], underlays=[])
    ctx = context(
        tmp_path, step, FakeBoard(home=str(home)), board_folders=lambda ctx: ["/media/nvme"]
    )
    runs = recording(monkeypatch, ctx)
    step.fix(ctx)
    assert " && cd -- /media/nvme/nodes_ws && " in runs[0][1]
    outside = nodes(ws="/opt/nodes_ws", depends_on=[], underlays=[])
    with pytest.raises(UnsafeBoardPath, match="refusing to use '/opt/nodes_ws'"):
        outside.fix(context(tmp_path, outside, FakeBoard()))


def test_a_checkout_the_board_sees_over_nfs_is_refused(tmp_path: Path):
    step = nodes()
    ctx = make_context(Demo("d", "d_app", steps=[*made_before(), step]), tmp_path / "checkout")
    assert ctx.mode == "nfs"
    message = (
        "colcon_build needs the demo's folder on the board, and this checkout reaches the board "
        "over nfs: declare Demo(checkout=False) or use a copy"
    )
    for action in (step.check, step.fix):
        with pytest.raises(StepFailed) as raised:
            action(ctx)
        assert str(raised.value) == message


# --- what the step takes --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "changes",
    [
        {"packages_up_to": ["Sima_nodes"]},
        {"packages_up_to": ["nodes;id"]},
        {"packages_up_to": ["1nodes"]},
        {"packages_up_to": [""]},
        {"packages_up_to": "sima_nodes"},
        {"workers": 0},
        {"workers": -1},
        {"workers": True},
        {"workers": "2"},
        {"sources": ["setup.bash"]},
        {"sources": ["/opt/../etc/profile"]},
        {"sources": "/opt/ros/setup.bash"},
        {"underlays": ["../msgs_ws"]},
        {"underlays": [""]},
        {"underlays": "msgs_ws"},
        {"depends_on": ["files/x"]},
        {"depends_on": [".."]},
        {"depends_on": "files"},
        {"src": "a/../b"},
        {"src": "/"},
        {"ws": ""},
        {"ws": "."},
        {"in_up": "sometimes"},
        {"cmake_args": "-DBUILD_TESTING=OFF"},
        {"cmake_args": [""]},
        {"cmake_args": [3]},
        {"cmake_args": ["-DA=1\n-DB=2"]},
        {"cmake_args": ["--trace"]},
    ],
)
def test_what_reaches_the_shell_is_checked(changes):
    with pytest.raises(ValueError):
        nodes(**changes)


@pytest.mark.parametrize("name", ["Nodes", "nodes.ws", "", "a b", "-nodes"])
def test_the_name_names_a_long_command(name: str):
    with pytest.raises(ValueError, match="not a step name"):
        colcon_build(name, "src", "ws", sources=[ROS], readme="Nodes")


def test_the_files_to_source_are_given():
    """Where ROS 2 is installed differs between boards: the step has no default for it."""
    with pytest.raises(TypeError, match="sources"):
        colcon_build("nodes", "src", "ws", readme="Nodes")
    assert colcon_build("nodes", "src", "ws", sources=(), readme="Nodes").sources == ()


def test_a_step_named_like_a_part_is_refused():
    step = colcon_build("stack", "src", "ws", sources=[ROS], readme="Nodes")
    with pytest.raises(ValueError, match="'stack' runs a long board command named 'stack'"):
        Demo("d", parts=[Part("stack", "board", Command("run"))], steps=[step])


def test_a_workspace_that_meets_a_board_folder_is_refused():
    parts = [Part("s", "board", Command("run"))]
    tree = board_tree("files", "devkit", "files", readme="Files")
    inside = nodes(ws="files/ros2_ws")
    with pytest.raises(
        ValueError, match="the board_tree and colcon_build steps 'files' and 'nodes'"
    ):
        Demo("d", parts=parts, steps=[tree, inside])
    sysroot = debs_unpacked(
        "sysroot", [Pinned("https://x.example/a.deb", "a" * 64)], "nodes_ws", readme="S"
    )
    with pytest.raises(ValueError, match="the debs_unpacked and colcon_build steps"):
        Demo("d", parts=parts, steps=[sysroot, nodes()])
    other = colcon_build("msgs", "files/msgs", "nodes_ws/msgs", sources=[ROS], readme="Msgs")
    with pytest.raises(ValueError, match="colcon_build steps 'msgs' and 'nodes'"):
        Demo("d", parts=parts, steps=[other, nodes()])
    # the sources in a board tree, the build beside
    Demo("d", parts=parts, steps=[*made_before(), nodes()])


def demo_of(*steps, roles=("board",)) -> Demo:
    return Demo(
        "d", parts=[Part("stack", roles[0], Command("run"))], steps=list(steps), roles=roles
    )


def test_a_dependency_is_a_board_folder_step_of_the_demo():
    files, msgs = made_before()
    with pytest.raises(ValueError) as raised:
        demo_of(files, nodes(depends_on=["files", "mgs"], underlays=[]))
    assert str(raised.value) == (
        "the colcon_build step 'nodes' depends on 'mgs', which is no board_tree, debs_unpacked, "
        "tarballs_unpacked or colcon_build step of the demo: name the step that makes its stamp"
    )
    ros = debs_installed(
        "ros", [Pinned("https://x.example/a.deb", "a" * 64)], packages={"ros": "1"}, readme="R"
    )
    with pytest.raises(ValueError, match="depends on 'ros', which is no board_tree"):
        demo_of(ros, files, nodes(depends_on=["files", "ros"], underlays=[]))
    sysroot = debs_unpacked(
        "sysroot", [Pinned("https://x.example/a.deb", "a" * 64)], "sysroot", readme="S"
    )
    demo_of(sysroot, files, nodes(depends_on=["files", "sysroot"], underlays=[]))


def test_a_dependency_works_on_the_same_board():
    files = board_tree("files", "devkit", "files", readme="Files", role="car")
    with pytest.raises(ValueError) as raised:
        demo_of(files, nodes(depends_on=["files"], underlays=[]), roles=("board", "car"))
    assert str(raised.value) == (
        "the colcon_build step 'nodes' depends on 'files', which works on the board of the role "
        "'car', not 'board': name a step of the same board"
    )
    demo_of(files, nodes(depends_on=["files"], underlays=[], role="car"), roles=("board", "car"))


def test_a_dependency_comes_before():
    files, msgs = made_before()
    with pytest.raises(ValueError) as raised:
        demo_of(files, nodes(), msgs)
    assert str(raised.value) == (
        "the colcon_build step 'nodes' depends on 'msgs', which comes after it: list 'msgs' "
        "before 'nodes'"
    )


@pytest.mark.parametrize("underlay", ["msgs_ws", "msgs_ws/", "./msgs_ws"])
def test_an_underlay_of_the_demo_is_a_dependency(underlay: str):
    files, msgs = made_before()
    with pytest.raises(ValueError) as raised:
        demo_of(files, msgs, nodes(depends_on=["files"], underlays=[underlay]))
    assert str(raised.value) == (
        f"the colcon_build step 'nodes' builds on {underlay!r}, the board folder of the step "
        "'msgs', which its depends_on does not name: add 'msgs'"
    )
    # one that no step of the demo makes, or the same path on another board, is not checked
    demo_of(files, msgs, nodes(depends_on=["files"], underlays=["other_ws"]))
    car = colcon_build("msgs", "files/msgs", "msgs_ws", sources=[ROS], readme="Msgs", role="car")
    demo_of(files, car, nodes(depends_on=["files"]), roles=("board", "car"))


def test_underlay_inside_a_built_folder_counts():
    files, msgs = made_before()
    with pytest.raises(ValueError) as raised:
        demo_of(files, msgs, nodes(depends_on=["files"], underlays=["msgs_ws/install"]))
    assert str(raised.value) == (
        "the colcon_build step 'nodes' builds on 'msgs_ws/install', the board folder of the step "
        "'msgs', which its depends_on does not name: add 'msgs'"
    )
    demo_of(files, msgs, nodes(underlays=["msgs_ws/install"]))  # named: fine


def test_underlay_sibling_prefix_is_not_inside():
    files, msgs = made_before()
    demo_of(files, msgs, nodes(depends_on=["files"], underlays=["msgs_ws2/install"]))


# --- the build script on a board in tmp_path ------------------------------------------------------

COLCON = """#!/bin/sh
printf 'colcon\\n' >> "$ORDER"
printf '%s\\n' "$PWD" "$*" "$SOURCED" > colcon-call
[ -z "$COLCON_CHANGES" ] || printf '%s\\n' "$COLCON_CHANGES" > "$MSGS_STAMP"
[ -z "$COLCON_FAILS" ] || { echo 'Failed   <<< sima_nodes' >&2; exit 1; }
mkdir -p install && : > install/local_setup.bash
echo 'Starting >>> sima_nodes'
echo 'Finished <<< sima_nodes [1.0s]'
"""


def board_run(
    tmp_path: Path,
    *,
    src: bool = True,
    old: bool = False,
    fails: bool = False,
    sourced: bool = True,
    before: str | None = None,
    during: str | None = None,
) -> tuple[int, list[str], str, Board]:
    """The step's long command, run by bash in tmp_path through `run_board_command`: the board's
    demo folder in tmp_path, a stub `colcon` (it records where it ran, its arguments and what the
    sourced files set, and makes the install), the sources stub files that set `SOURCED`, `rm`
    recorded (nothing deleted). With `src` the sources' folder is there; with `old` the stamp of
    an earlier build; with `fails` colcon fails. `before` is the stamp of `msgs` once the fix
    read it, before the script runs; `during` the one colcon writes there. Every `rm` and colcon
    run is written to `<tmp_path>/order`, in their order."""
    board = board_in(tmp_path)
    if src:
        Path(board.src).mkdir(parents=True)
    ros = tmp_path / "ros" / "setup.bash"
    ros.parent.mkdir()
    if sourced:
        ros.write_text('SOURCED="${SOURCED}ros "\n')
    underlay = Path(board.msgs) / "install" / "local_setup.bash"
    underlay.parent.mkdir(parents=True)
    underlay.write_text('SOURCED="${SOURCED}msgs"; export SOURCED\n')
    board.stamp("files", FILES)
    board.stamp("msgs", MSGS)
    if old:
        board.stamp("nodes", "0" * 64)
    step = nodes(sources=[str(ros)])
    ctx = context(tmp_path, step, board.fake)
    runs: list[str] = []
    ctx.run_long = lambda name, script, progress=None: runs.append(script)
    step.fix(ctx)
    stub = stub_executables(tmp_path / "stub", {"colcon": COLCON})["PATH"].split(":")[0]
    if before is not None:
        board.stamp("msgs", before)
    q = shlex.quote
    order = q(str(tmp_path / "order"))
    variables = {
        "ORDER": order,
        "COLCON_FAILS": "1" if fails else "''",
        "COLCON_CHANGES": q(during or ""),
        "MSGS_STAMP": q(str(board.stamps / "msgs.sha256")),
    }
    status, calls, stderr = run_board_command(
        tmp_path,
        runs[0],
        str(board.home),
        tmp_path,
        deletes=0,
        tools=("mkdir", "mv", "head"),
        shell=SHELLS["bash"],
        prelude=f"PATH={q(stub)}:$PATH; "
        + "".join(f"{key}={value}; export {key}; " for key, value in variables.items())
        + f'rm() {{ printf "rm\\n" >> {order}; command rm "$@"; }}; ',
    )
    return status, calls, stderr, board


def stamp_on(board: Board) -> str | None:
    stamp = board.stamps / "nodes.sha256"
    return stamp.read_text() if stamp.exists() else None


def test_the_board_builds_in_the_workspace_and_writes_the_stamp_last(tmp_path: Path):
    status, calls, stderr, board = board_run(tmp_path, old=True)
    assert status == 0, stderr
    assert order(tmp_path) == ["rm", "colcon", "rm"]  # the stamp, the build, the stale partial
    # the old stamp's removal first (PATH's rm, one file: recorded, nothing deleted), last the
    # stamp writer's removal of a stale partial file
    stamp = f"{board.stamps}/nodes.sha256"
    assert calls == [f"PATH rm -f -- {stamp}", f"PATH rm -f -- {stamp}.partial"]
    ws = Path(board.ws)
    assert (ws / "colcon-call").read_text().splitlines() == [
        board.ws,
        f"build --base-paths {board.src}",
        "ros msgs",  # the sources, then the underlay
    ]
    assert (ws / "install" / "local_setup.bash").exists()
    assert stamp_on(board) not in (None, "0" * 64 + "\n")  # the new stamp
    assert sorted(os.listdir(board.stamps)) == ["files.sha256", "msgs.sha256", "nodes.sha256"]


def order(tmp_path: Path) -> list[str]:
    path = tmp_path / "order"
    return path.read_text().splitlines() if path.exists() else []


def test_a_failed_build_writes_no_stamp(tmp_path: Path):
    status, calls, stderr, board = board_run(tmp_path, old=True, fails=True)
    assert status != 0 and "Failed   <<< sima_nodes" in stderr
    # the old stamp's removal (recorded, nothing deleted) came before colcon ran
    assert calls == [f"PATH rm -f -- {board.stamps}/nodes.sha256"]
    assert order(tmp_path) == ["rm", "colcon"]  # no stamp write after the failed build
    assert stamp_on(board) == "0" * 64 + "\n"  # the old one, there only as rm was a stub


def test_a_dependency_changed_before_the_build_stops_it(tmp_path: Path):
    status, calls, stderr, board = board_run(tmp_path, before="3" * 64)
    assert status != 0
    assert "sima-demo: msgs changed while nodes was building: run ./demo.py setup again" in stderr
    assert order(tmp_path) == ["rm"] and stamp_on(board) is None


def test_a_dependency_changed_during_the_build_writes_no_stamp(tmp_path: Path):
    status, calls, stderr, board = board_run(tmp_path, during="3" * 64)
    assert status != 0
    assert "sima-demo: msgs changed while nodes was building: run ./demo.py setup again" in stderr
    assert order(tmp_path) == ["rm", "colcon"] and stamp_on(board) is None


def test_missing_sources_are_refused_before_colcon_runs(tmp_path: Path):
    status, calls, stderr, board = board_run(tmp_path, src=False)
    assert status != 0
    assert f"sima-demo: {board.src} is not on the board" in stderr
    assert not (Path(board.ws) / "colcon-call").exists() and stamp_on(board) is None
