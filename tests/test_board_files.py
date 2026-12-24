"""Board files: files the demo renders, kept on the board exactly as rendered.

The board is a FakeBoard: its commands are checked as text, and nothing it is sent runs. Where a
command runs for real, it runs in `tmp_path` only, on dummy files there: the check's script,
which only reads, and the fix's writes and removes with every `rm` replaced by one that records
its arguments (`run_board_command`). The refusals (a folder or path out of bounds, a symlinked
folder) are tested on strings and with the FakeBoard, never with a command that removes.
"""

from __future__ import annotations

import hashlib
import os
import subprocess
from pathlib import Path

import pytest
from test_safety import in_test_temp, run_board_command
from test_trees import board_in, delete_dummy

from sima_demo import Command, Demo, Part
from sima_demo.remote import CommandFailed
from sima_demo.safety import board_remove_files_command, board_write_file_command
from sima_demo.steps import Problem, StepFailed
from sima_demo.steps.files import board_files, check_script
from sima_demo.steps.trees import board_tree
from sima_demo.testing import FakeBoard, make_context

HOME = "/home/sima"
ROOT = "/home/sima/sima-demo/d"  # the demo's board folder (no checkout on the board)
OUT = f"{ROOT}/trees/env"  # the step's folder: relative board paths lie in `trees`
ASK_HOME = 'printf %s "$HOME"'
SCRIPT = "# board_files env\n"  # the first line of the check's script
RENDERED = {"demo.env": "DOMAIN=42\n", "setup.bash": ". /opt/ros/setup.bash\n", "profile.xml": None}
MISSING = "missing"


def sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def env_step(files=None, folder: str = "env", **options):
    rendered = RENDERED if files is None else files
    return board_files("env", folder, lambda ctx: rendered, readme="Env", **options)


def context(tmp_path: Path, step, fake: FakeBoard, *, board_folders=None):
    demo = Demo(
        "d",
        parts=[Part("stack", "board", Command("run"))],
        steps=[step],
        checkout=False,
        board_folders=board_folders,
    )
    return make_context(demo, tmp_path / "checkout", fake=fake)


def answering(*states: str) -> FakeBoard:
    """A board whose check finds the files in these states, one line each, in their order."""
    fake = FakeBoard()
    fake.on(SCRIPT, stdout="".join(f"{state}\n" for state in states))
    return fake


def board_commands(fake: FakeBoard) -> list[str]:
    return [text for text in fake.remote_commands if text != ASK_HOME]


def writes(fake: FakeBoard) -> list[tuple[str, bytes | None]]:
    return [(c.text, c.input) for c in fake.calls if c.script is None and ".partial" in c.text]


def removes(fake: FakeBoard) -> list[str]:
    return [text for text in board_commands(fake) if text.startswith('if [ "$(CDPATH=')]


def test_board_files_ok_when_equal(tmp_path: Path):
    step = env_step()
    fake = answering(sha("DOMAIN=42\n"), sha(". /opt/ros/setup.bash\n"), MISSING)
    ctx = context(tmp_path, step, fake)
    assert step.check(ctx) is None
    assert step.detail(ctx) == f"{OUT}: demo.env, setup.bash"


def test_board_files_check_is_one_command(tmp_path: Path):
    """One script over ssh's stdin, whatever the contents' size: they never travel in it."""
    big = "x" * 300_000
    step = env_step({"demo.env": big, "sub/deep/b.conf": "b\n", "gone.conf": None})
    fake = answering(sha(big), MISSING, MISSING)
    ctx = context(tmp_path, step, fake)
    assert step.check(ctx) == Problem(
        f"{OUT} on the board is not as the demo renders it: missing sub/deep/b.conf", "Env"
    )
    (command,) = board_commands(fake)
    (call,) = [call for call in fake.calls if call.script is not None]
    assert (
        call.script
        == command
        == check_script("env", OUT, ["demo.env", "sub/deep/b.conf", "gone.conf"])
    )
    assert big not in command and command.startswith(SCRIPT)


def test_board_files_writes_changed_only(tmp_path: Path):
    files = {"demo.env": "DOMAIN=42\n", "setup.bash": "new\n", "sub/b.conf": "b\n"}
    step = env_step(files)
    fake = answering(sha("DOMAIN=42\n"), sha("old\n"), MISSING)
    ctx = context(tmp_path, step, fake)
    problem = step.check(ctx)
    assert problem == Problem(
        f"{OUT} on the board is not as the demo renders it: missing sub/b.conf; outdated "
        "setup.bash",
        "Env",
        state="outdated",
    )
    step.fix(ctx)
    expected = [
        (board_write_file_command(f"{OUT}/{path}", ROOT, home=HOME, content_on_stdin=True), text)
        for path, text in (("setup.bash", b"new\n"), ("sub/b.conf", b"b\n"))
    ]
    assert writes(fake) == expected
    assert removes(fake) == []
    assert f"  writing {OUT}/setup.bash" in ctx.host.stdout.getvalue()
    assert f"{OUT}/demo.env" not in ctx.host.stdout.getvalue()


def test_board_files_removes_leftover(tmp_path: Path):
    step = env_step()
    fake = answering(sha("DOMAIN=42\n"), sha(". /opt/ros/setup.bash\n"), sha("<profile/>"))
    ctx = context(tmp_path, step, fake)
    assert step.check(ctx) == Problem(
        f"{OUT} on the board is not as the demo renders it: left over profile.xml (which must "
        "not exist)",
        "Env",
        state="outdated",
    )
    step.fix(ctx)
    assert writes(fake) == []
    assert removes(fake) == [board_remove_files_command(OUT, ["profile.xml"], ROOT, home=HOME)]
    assert f"  removing {OUT}/profile.xml" in ctx.host.stdout.getvalue()


def test_leftovers_in_one_folder_go_in_one_remove(tmp_path: Path):
    step = env_step({"a": None, "sub/b": None, "sub/c": None, "d": "d\n"})
    fake = answering("other", sha("b"), sha("c"), sha("d\n"))  # a symlink at `a`, say
    step.fix(context(tmp_path, step, fake))
    assert removes(fake) == [
        board_remove_files_command(OUT, ["a"], ROOT, home=HOME),
        board_remove_files_command(f"{OUT}/sub", ["b", "c"], ROOT, home=HOME),
    ]


def test_something_else_at_a_files_path_is_outdated(tmp_path: Path):
    """A folder or symlink where a file belongs: the write refuses it on the board."""
    step = env_step({"demo.env": "DOMAIN=42\n"})
    fake = answering("other")
    problem = step.check(context(tmp_path, step, fake))
    assert problem.state == "outdated" and "outdated demo.env" in problem.message


def test_board_files_refuses_symlinked_folder(tmp_path: Path):
    """On strings and with the FakeBoard: the check's script refuses a folder that is a symlink
    or lies in one, and the fix writes and removes nothing after that refusal."""
    step = env_step({"sub/b.conf": "b\n", "gone": None})
    script = check_script("env", OUT, ["sub/b.conf", "gone"])
    for folder in (OUT, f"{OUT}/sub"):
        assert (
            f"sima-demo: {folder} on the board is a symlink or inside one: board_files does not "
            "read or write through it; make it a real folder" in script
        )
    refused = f"sima-demo: {OUT} on the board is a symlink or inside one: ...\n"
    fake = FakeBoard()
    fake.on(SCRIPT, returncode=1, stderr=refused)
    ctx = context(tmp_path, step, fake)
    with pytest.raises(CommandFailed, match="is a symlink or inside one"):
        step.check(ctx)
    with pytest.raises(CommandFailed, match="is a symlink or inside one"):
        step.fix(ctx)
    assert board_commands(fake) == [script, script]


# --- configuration errors, before any board command ---------------------------------------------


@pytest.mark.parametrize(
    "path",
    [
        "/etc/passwd",
        "",
        ".",
        "..",
        "../x",
        "a/../../x",
        "a/..",
        "a/",
        "a//b",
        "./a",
        "-rf",
        "a/-b",
        "x.partial",
        "a\nb",
        7,
    ],
)
def test_a_path_out_of_the_folder_is_a_configuration_error(tmp_path: Path, path):
    step = env_step({"demo.env": "a", path: None})
    fake = FakeBoard()
    ctx = context(tmp_path, step, fake)
    for run in (step.check, step.fix):
        with pytest.raises(StepFailed, match="the files of env: "):
            run(ctx)
    assert fake.calls == []


@pytest.mark.parametrize(
    ("files", "message"),
    [
        ({}, "no files: give at least one"),
        (["demo.env"], "a mapping of paths .* not a list"),
        ({"a": b"bytes"}, "the content of 'a' is text or None, not a bytes"),
        ({"a": "\udcff"}, "the content of 'a' is no UTF-8 text"),
        ({"a": "x", "a/b": None}, "'a' is a file and the folder of 'a/b' at once"),
    ],
)
def test_files_the_step_cannot_write_are_a_configuration_error(tmp_path: Path, files, message):
    step = env_step(files)
    fake = FakeBoard()
    with pytest.raises(StepFailed, match=message):
        step.check(context(tmp_path, step, fake))
    assert fake.calls == []


def test_a_failing_files_function_fails_the_step(tmp_path: Path):
    step = board_files("env", "env", lambda ctx: 1 / 0, readme="Env")
    with pytest.raises(StepFailed, match="the demo's files of env: ZeroDivisionError"):
        step.check(context(tmp_path, step, FakeBoard()))


@pytest.mark.parametrize("folder", ["/", ".", "..", "", "a/../b", "a/..", None])
def test_a_folder_that_is_no_board_path_is_refused_when_the_step_is_made(folder):
    with pytest.raises(ValueError, match="is not a board path without '..'"):
        env_step(folder=folder)


@pytest.mark.parametrize(
    "folder", [HOME, "/home", "/etc/sima", "/tmp/x", f"{ROOT}/x", ROOT, "/media/nvme"]
)
def test_an_absolute_folder_outside_the_declared_folders_is_refused(tmp_path: Path, folder):
    """Only the home is asked, for the string checks; nothing is read, written or removed."""
    step = env_step(folder=folder)
    fake = answering(MISSING, MISSING, MISSING)
    ctx = context(tmp_path, step, fake, board_folders=lambda ctx: ["/media/nvme"])
    for run in (step.check, step.fix):
        with pytest.raises(StepFailed, match="refusing to use"):
            run(ctx)
    assert board_commands(fake) == []


def test_an_absolute_folder_in_a_declared_folder(tmp_path: Path):
    step = env_step(folder="/media/nvme/env")
    fake = answering(MISSING, MISSING, MISSING)
    ctx = context(tmp_path, step, fake, board_folders=lambda ctx: ["/media/nvme"])
    step.fix(ctx)
    assert [text for text, _ in writes(fake)] == [
        board_write_file_command(
            f"/media/nvme/env/{name}", "/media/nvme", home=HOME, content_on_stdin=True
        )
        for name in ("demo.env", "setup.bash")
    ]


def test_a_relative_folder_needs_the_demos_folder_on_the_board(tmp_path: Path):
    step = env_step()
    fake = FakeBoard()
    ctx = make_context(Demo("d", "d_app", steps=[step]), tmp_path / "checkout", fake=fake)
    for run in (step.check, step.fix):
        with pytest.raises(StepFailed, match="board_files needs the demo's folder on the board"):
            run(ctx)
    assert not any(call.script for call in fake.calls)


def test_the_steps_flags():
    step = env_step(role="car", in_up="check")
    assert (step.name, step.readme, step.fixable, step.optional) == ("env", "Env", True, False)
    assert (step.role, step.in_up, step.board_path) == ("car", "check", "env")
    assert (env_step().role, env_step().in_up) == (None, "fix")
    with pytest.raises(ValueError, match="is not a step name"):
        board_files("../env", "env", lambda ctx: {}, readme="Env")
    with pytest.raises(ValueError, match="are a function of the context"):
        board_files("env", "env", {"a": "b"}, readme="Env")
    with pytest.raises(ValueError, match="in_up is 'fix', 'check' or 'present'"):
        env_step(in_up="sometimes")


@pytest.mark.parametrize(
    ("files_folder", "tree_path"),
    [("env", "env"), ("env/sub", "env"), ("env", "env/sub"), ("env.new", "env"), ("/m/a", "/m/a")],
)
def test_a_folder_a_board_tree_uses_is_refused_when_the_demo_is_made(files_folder, tree_path):
    files = env_step(folder=files_folder)
    tree = board_tree("tree", "data", tree_path, readme="Tree")
    with pytest.raises(ValueError, match="the board_files step 'env' and the board_tree step"):
        Demo("d", parts=[Part("s", "board", Command("run"))], steps=[tree, files], checkout=False)


@pytest.mark.parametrize(("files_folder", "tree_path"), [("env", "envs"), ("env", "/m/env")])
def test_folders_apart_are_fine(files_folder, tree_path):
    steps = [env_step(folder=files_folder), board_tree("tree", "data", tree_path, readme="Tree")]
    Demo("d", parts=[Part("s", "board", Command("run"))], steps=steps, checkout=False)


# --- run for real in tmp_path, on dummy files ---------------------------------------------------


def run_check_script(tmp_path: Path, script: str, home: Path) -> subprocess.CompletedProcess:
    """The check's script run here, on files in tmp_path; it only reads (asserted first)."""
    in_test_temp(home, tmp_path)
    for writing in ("rm ", "mv ", "mkdir ", "chmod ", " > ", ">>", "cat "):
        assert writing not in script, writing
    return subprocess.run(
        ["bash", "-c", script],
        env={"HOME": str(home), "PATH": "/usr/bin:/bin"},
        capture_output=True,
        text=True,
        check=False,
    )


def test_the_check_script_run_in_tmp_path_reads_each_files_state(tmp_path: Path):
    _, root = board_in(tmp_path)
    folder = root / "trees" / "env"
    (folder / "dir").mkdir(parents=True)
    (folder / "same").write_text("same\n")
    (folder / "link").symlink_to("same")
    script = check_script("env", str(folder), ["same", "link", "dir", "none", "sub/none"])
    done = run_check_script(tmp_path, script, root.parent.parent)
    assert (done.returncode, done.stderr) == (0, "")
    assert done.stdout.splitlines() == [sha("same\n"), "other", "other", MISSING, MISSING]


@pytest.mark.parametrize("linked", ["trees", "trees/env", "trees/env/sub"])
def test_the_check_script_run_in_tmp_path_refuses_a_symlinked_folder(tmp_path: Path, linked):
    """`linked` (in the demo's folder) is a symlink to a folder outside that holds the file."""
    _, root = board_in(tmp_path)
    outside = Path(os.path.realpath(tmp_path)) / "outside"
    target = outside / linked
    (target / "env" / "sub").mkdir(parents=True)
    (target / "env" / "sub" / "b").write_text("b")
    (target / "sub").mkdir()
    (target / "sub" / "b").write_text("b")
    place = root / linked
    place.parent.mkdir(parents=True, exist_ok=True)
    place.symlink_to(target)
    folder = root / "trees" / "env"
    done = run_check_script(
        tmp_path, check_script("env", str(folder), ["sub/b"]), root.parent.parent
    )
    assert done.returncode != 0 and done.stdout == ""
    assert "is a symlink or inside one: board_files does not read or write through it" in (
        done.stderr
    )


def test_the_fix_replayed_in_tmp_path_converges(tmp_path: Path):
    """The check's script and the fix's commands run here, each `rm` recorded only; the
    recorded removes are then done on the test's files (`delete_dummy`), and the check finds
    the folder as rendered."""
    home, root = board_in(tmp_path)
    folder = root / "trees" / "env"
    folder.mkdir(parents=True)
    (folder / "demo.env").write_text("DOMAIN=42\n")
    (folder / "setup.bash").write_text("an older render\n")
    (folder / "profile.xml").write_text("<profile/>")
    files = {**RENDERED, "sub/b.conf": "b\n"}
    step = env_step(files)
    script = check_script("env", str(folder), list(files))
    fake = FakeBoard(home=str(home))
    fake.on(SCRIPT, stdout=run_check_script(tmp_path, script, home).stdout)
    ctx = context(tmp_path, step, fake)
    step.fix(ctx)
    recorded = []
    for call in fake.calls:
        if call.text == ASK_HOME or call.script is not None:
            continue
        status, calls, stderr = run_board_command(
            tmp_path,
            call.text,
            str(home),
            tmp_path,
            deletes=0,
            tools=("mv", "mkdir", "cat"),
            stdin=(call.input or b"").decode(),
        )
        assert (status, stderr) == (0, ""), call.text
        recorded += calls
    assert recorded == [
        f"PATH rm -f -- {folder}/setup.bash.partial",
        f"PATH rm -f -- {folder}/sub/b.conf.partial",
        f"PATH rm -f -- {folder}/profile.xml",
    ]
    delete_dummy(f"{folder}/profile.xml", root, tmp_path)
    assert (folder / "setup.bash").read_text() == ". /opt/ros/setup.bash\n"
    assert (folder / "sub" / "b.conf").read_text() == "b\n"
    assert sorted(os.listdir(folder)) == ["demo.env", "setup.bash", "sub"]
    fake.on(SCRIPT, stdout=run_check_script(tmp_path, script, home).stdout)
    assert step.check(ctx) is None
