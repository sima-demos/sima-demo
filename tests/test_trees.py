"""Board trees: a folder of the checkout or the host, copied to the board, stamped, swapped in.

The board is a FakeBoard: its commands are checked as text. Where they run for real, they run in
`tmp_path` only, against a board folder made there, with every `rm` of the guarded deletes
replaced by one that records its arguments (`run_board_command`) and ssh by a stub that runs the
board's command on this host.
"""

from __future__ import annotations

import os
import shlex
import shutil
import stat
import subprocess
from pathlib import Path

import pytest
from test_safety import in_test_temp, run_board_command

from sima_demo import Command, Demo, Part
from sima_demo.remote import CommandFailed
from sima_demo.safety import UnsafeBoardPath, UnsafeDelete, board_delete_command, folder_made
from sima_demo.steps import Problem, StepFailed
from sima_demo.steps.stamp import board_swap_command, tree_hash
from sima_demo.steps.trees import board_tree
from sima_demo.testing import FakeBoard, make_context

HOME = "/home/sima"
ROOT = "/home/sima/sima-demo/d"  # the demo's board folder (no checkout on the board)
TREES = f"{ROOT}/trees"  # where relative board paths lie
OUT, NEW, OLD = f"{TREES}/maps", f"{TREES}/maps.new", f"{TREES}/maps.old"
STAMP = f"{ROOT}/.stamps/maps.sha256"
ASK_HOME = 'printf %s "$HOME"'
TAR_ABSOLUTE = ("-P", "--absolute-names")


def board_side(stream: str) -> str:
    """The board's command in a host stream (`bash -c "tar ... | ssh ... -- <command>"`)."""
    return shlex.split(stream)[-1]


def context(tmp_path: Path, step, fake: FakeBoard | None = None):
    demo = Demo("d", parts=[Part("stack", "board", Command("run"))], steps=[step], checkout=False)
    return make_context(demo, tmp_path / "checkout", fake=fake or FakeBoard())


def make_tree(root: Path) -> Path:
    (root / "sub" / "__pycache__").mkdir(parents=True)
    (root / "a.txt").write_text("a")
    (root / "run.sh").write_text("#!/bin/sh\n")
    (root / "run.sh").chmod(0o755)
    (root / "sub" / "b.txt").write_text("b")
    (root / "sub" / "__pycache__" / "b.pyc").write_bytes(b"\0")
    return root


def stamp_written(fake: FakeBoard) -> str:
    """The value the last stamp write sent to the board (on stdin)."""
    writes = [call for call in fake.calls if call.input is not None and STAMP in call.text]
    assert writes, "no stamp was written"
    return writes[-1].input.decode().strip()


def converged(tmp_path: Path, step, fake: FakeBoard | None = None):
    """A context whose board has the tree as the step's fix left it: the stamp it wrote."""
    fake = fake or FakeBoard()
    ctx = context(tmp_path, step, fake)
    step.fix(ctx)
    fake.on(f"cat -- {STAMP}", stdout=stamp_written(fake) + "\n")
    return ctx, fake


def test_tree_check_ok_when_the_stamp_matches(tmp_path: Path):
    step = board_tree("maps", "data/maps", "maps", readme="Maps")
    make_tree(tmp_path / "checkout" / "data" / "maps")
    ctx, fake = converged(tmp_path, step)
    assert step.check(ctx) is None
    assert f"test -d {OUT}" in fake.remote_commands
    assert step.detail(ctx) == f"{OUT} at {stamp_written(fake)[:12]}"


def test_the_steps_flags(tmp_path: Path):
    step = board_tree("maps", "data/maps", "maps", readme="Maps", role="car")
    assert (step.name, step.readme, step.fixable) == ("maps", "Maps", True)
    assert (step.in_up, step.optional, step.role) == ("fix", False, "car")
    assert board_tree("maps", "data/maps", "maps", readme="Maps").role is None
    assert board_tree("maps", "data/maps", "maps", readme="Maps", in_up="check").in_up == "check"
    with pytest.raises(ValueError, match="the step 'maps': in_up is 'fix', 'check' or 'present'"):
        board_tree("maps", "data/maps", "maps", readme="Maps", in_up="sometimes")


def test_tree_changed_file_is_outdated(tmp_path: Path):
    step = board_tree("maps", "data/maps", "maps", readme="Maps")
    tree = make_tree(tmp_path / "checkout" / "data" / "maps")
    ctx, _ = converged(tmp_path, step)
    (tree / "sub" / "b.txt").write_text("changed")
    problem = step.check(ctx)
    assert problem == Problem(
        f"{OUT} on the board is outdated: its sources changed since it was copied, or the copy "
        "did not finish",
        "Maps",
        state="outdated",
    )


def test_a_skipped_file_changes_nothing(tmp_path: Path):
    step = board_tree("maps", "data/maps", "maps", readme="Maps")
    tree = make_tree(tmp_path / "checkout" / "data" / "maps")
    ctx, _ = converged(tmp_path, step)
    (tree / "sub" / "__pycache__" / "b.pyc").write_bytes(b"\1")
    assert step.check(ctx) is None


def test_a_tree_not_on_the_board_is_missing(tmp_path: Path):
    step = board_tree("maps", "data/maps", "maps", readme="Maps")
    make_tree(tmp_path / "checkout" / "data" / "maps")
    ctx, fake = converged(tmp_path, step)
    fake.on(f"test -d {OUT}", returncode=1)
    assert step.check(ctx) == Problem(f"{OUT} is not on the board", "Maps")


def test_no_stamp_on_the_board_is_outdated(tmp_path: Path):
    step = board_tree("maps", "data/maps", "maps", readme="Maps")
    make_tree(tmp_path / "checkout" / "data" / "maps")
    fake = FakeBoard()
    fake.on(f"cat -- {STAMP}", returncode=1, stderr="cat: no such file\n")
    problem = step.check(context(tmp_path, step, fake))
    assert problem is not None and problem.state == "outdated"


def test_two_sources_one_stamp(tmp_path: Path):
    host_b = make_tree(tmp_path / "host" / "b")
    sources = {"a": "data/a", "b": str(host_b)}
    step = board_tree("maps", sources, "maps", readme="Maps")
    tree_a = make_tree(tmp_path / "checkout" / "data" / "a")
    ctx, fake = converged(tmp_path, step)
    first = stamp_written(fake)
    writes = [call for call in fake.calls if call.input is not None]
    assert len(writes) == 1 and STAMP in writes[0].text
    made = f"mkdir -- {NEW} && mkdir -- {NEW}/a && mkdir -- {NEW}/b"
    assert [text for text in fake.remote_commands if text.endswith(made)]
    streams = [call.argv[-1] for call in fake.calls if call.argv[0] == "bash"]
    assert len(streams) == 2
    assert f"-C {tree_a}" in streams[0]
    assert board_side(streams[0]).endswith(f" && tar -x -f - -C {NEW}/a")
    assert f"-C {host_b}" in streams[1]
    assert board_side(streams[1]).endswith(f" && tar -x -f - -C {NEW}/b")
    assert step.check(ctx) is None
    for tree in (tree_a, host_b):  # a change in either source changes the one stamp
        (tree / "a.txt").write_text("changed")
        assert step.check(ctx).state == "outdated"
        (tree / "a.txt").write_text("a")
        assert step.check(ctx) is None
    # keyed by subfolder: the same trees under another subfolder are other sources
    board_tree("maps", {"a": "data/a", "c": str(host_b)}, "maps", readme="Maps").fix(ctx)
    assert stamp_written(fake) != first


def test_sources_from_a_function_of_the_context(tmp_path: Path):
    host_b = make_tree(tmp_path / "host" / "b")
    seen = []

    def sources(ctx):
        seen.append(ctx)
        return {"b": str(host_b)}

    step = board_tree("maps", sources, "maps", readme="Maps")
    ctx, fake = converged(tmp_path, step)
    assert step.check(ctx) is None and seen == [ctx, ctx]  # asked by the fix and the check
    (stream,) = [call.argv[-1] for call in fake.calls if call.argv[0] == "bash"]
    assert f"-C {host_b}" in stream
    assert board_side(stream).endswith(f" && tar -x -f - -C {NEW}/b")


def test_a_function_giving_no_sources_fails_the_step(tmp_path: Path):
    step = board_tree("maps", lambda ctx: {"../up": "data"}, "maps", readme="Maps")
    with pytest.raises(StepFailed, match=r"the sources of maps: .*'\.\./up'"):
        step.check(context(tmp_path, step))
    step = board_tree("maps", lambda ctx: 1 / 0, "maps", readme="Maps")
    with pytest.raises(StepFailed, match="the demo's sources of maps: ZeroDivisionError"):
        step.check(context(tmp_path, step))


def real(folder: str) -> str:
    return f'[ "$(CDPATH= cd -P {folder} 2>/dev/null && pwd -P)" = {folder} ]'


def test_fix_streams_tar_and_swaps_with_guarded_deletes(tmp_path: Path):
    step = board_tree("maps", "data/maps", "maps", readme="Maps")
    source = make_tree(tmp_path / "checkout" / "data" / "maps")
    fake = FakeBoard()
    ctx = context(tmp_path, step, fake)
    step.fix(ctx)
    calls = [call for call in fake.calls if call.text != ASK_HOME]
    assert [call.text for call in calls[:2]] == [
        board_delete_command(STAMP, ROOT, home=HOME),  # a stopped fix copies again
        board_delete_command(NEW, ROOT, home=HOME),  # what a stopped fix left
    ]
    # the folders down to the board path's, each checked before anything is made in it
    # nothing is made at or above the root, which must exist and be its real path; a symlink at
    # the board path is refused; the folders below the root are checked before anything is
    # made in them
    made = calls[2].text
    assert made.startswith(f"{{ [ -e {ROOT} ] || [ -L {ROOT} ] || {{ printf ")
    assert "mkdir -p" not in made and f"mkdir -- {ROOT} " not in made
    assert f"{ROOT} does not exist on the board: run ./demo.py setup" in made
    assert f"&& {{ [ ! -L {OUT} ] || {{ printf " in made
    made_trees = folder_made(TREES)
    assert f"&& {made_trees} && {{ {real(TREES)} || " in made
    assert made.endswith(f"; }}; }} && mkdir -- {NEW}")
    order = [real(ROOT), f"[ ! -L {OUT} ]", f"mkdir -- {TREES}", real(TREES), f"mkdir -- {NEW}"]
    assert [made.index(text) for text in order] == sorted(made.index(text) for text in order)
    create = ["tar", "-c", "-f", "-", "-C", str(source), "--no-wildcards"]
    create += ["--exclude=__pycache__", "--", "."]
    assert calls[3].argv[:4] == ["bash", "-o", "pipefail", "-c"]
    host, board = calls[3].argv[-1].split(" | ")
    assert host == shlex.join(create)
    assert shlex.split(board)[:-1] == ctx.remote.ssh_argv
    assert board_side(calls[3].argv[-1]).startswith(f"{{ {real(NEW)} || {{ printf ")
    assert board_side(calls[3].argv[-1]).endswith(f" && tar -x -f - -C {NEW}")
    # folders the copy brought read-only become writable, in .new only, before the swap
    assert calls[4].text.startswith(f"{{ {real(NEW)} || {{ printf ")
    assert calls[4].text.endswith(f" && find {NEW} -type d ! -perm -u+w -exec chmod u+w {{}} +")
    assert calls[5].text == board_swap_command(ctx, NEW, OUT)
    assert calls[5].text.startswith(f"if {real(TREES)}; then ")
    assert calls[5].text.count(board_delete_command(OLD, ROOT, home=HOME)) == 2
    assert STAMP in calls[6].text and calls[6].input is not None  # the stamp, last
    assert len(calls) == 7
    every = " ".join(call.text for call in calls)
    assert every.count("rm -rf") == 4  # only in the guarded deletes: stamp, .new, .old twice
    tars = [host, board]  # neither tar may keep absolute member names
    assert not [word for tar in tars for word in shlex.split(tar) if word in TAR_ABSOLUTE]
    assert "$ bash -o pipefail" in ctx.log_path("setup").read_text()


def test_a_failed_stream_stops_before_the_swap(tmp_path: Path):
    step = board_tree("maps", "data/maps", "maps", readme="Maps")
    make_tree(tmp_path / "checkout" / "data" / "maps")
    fake = FakeBoard()
    fake.on("tar -c", returncode=2, stderr="tar: ./a.txt: Cannot open: Permission denied\n")
    ctx = context(tmp_path, step, fake)
    with pytest.raises(CommandFailed, match="exit status 2: tar: ./a.txt: Cannot open"):
        step.fix(ctx)
    assert not [text for text in fake.remote_commands if "mv --" in text or "cat >" in text]


@pytest.mark.parametrize(
    "board_path", ["/etc/maps", HOME, f"{HOME}/maps", ROOT, f"{ROOT}/maps", f"{ROOT}/state"]
)
def test_board_path_outside_the_roots_is_refused(tmp_path: Path, board_path: str):
    step = board_tree("maps", "data/maps", board_path, readme="Maps")
    make_tree(tmp_path / "checkout" / "data" / "maps")
    fake = FakeBoard()
    ctx = context(tmp_path, step, fake)
    with pytest.raises(UnsafeBoardPath, match=f"refusing to use '{board_path}'"):
        step.fix(ctx)
    with pytest.raises(StepFailed, match=f"refusing to use '{board_path}'"):
        step.check(ctx)
    assert set(fake.remote_commands) == {ASK_HOME}  # nothing was deleted, made or copied
    assert not [call for call in fake.calls if call.argv[0] == "bash"]


def test_a_board_path_inside_a_declared_board_folder(tmp_path: Path):
    step = board_tree("maps", "data/maps", "/media/nvme/maps/v1", readme="Maps")
    make_tree(tmp_path / "checkout" / "data" / "maps")
    demo = Demo(
        "d",
        parts=[Part("stack", "board", Command("run"))],
        steps=[step],
        checkout=False,
        board_folders=lambda ctx: ["/media/nvme/maps"],
    )
    fake = FakeBoard()
    ctx = make_context(demo, tmp_path / "checkout", fake=fake)
    step.fix(ctx)
    out = "/media/nvme/maps/v1"
    assert board_swap_command(ctx, f"{out}.new", out) in fake.remote_commands
    assert board_delete_command(f"{out}.new", "/media/nvme/maps", home=HOME) in (
        fake.remote_commands
    )
    assert stamp_written(fake)  # the stamp stays in the demo's own folder


@pytest.mark.parametrize("board_path", ["state", "checkout", "lib", ".stamps", "x.partial"])
def test_a_relative_board_path_lies_in_trees(tmp_path: Path, board_path: str):
    """So it never meets the demo folder's own folders, nor a push's `.partial` or `.old`."""
    step = board_tree("maps", "data/maps", board_path, readme="Maps")
    make_tree(tmp_path / "checkout" / "data" / "maps")
    fake = FakeBoard()
    ctx = context(tmp_path, step, fake)
    step.fix(ctx)
    out = f"{TREES}/{board_path}"
    assert fake.remote_commands[-2] == board_swap_command(ctx, f"{out}.new", out)


@pytest.mark.parametrize("board_path", [f"{ROOT}/maps", f"/{ROOT}//trees/maps/"])
def test_an_absolute_board_path_in_the_demos_own_folder_is_refused(tmp_path: Path, board_path):
    step = board_tree("maps", "data/maps", board_path, readme="Maps")
    make_tree(tmp_path / "checkout" / "data" / "maps")
    fake = FakeBoard()
    with pytest.raises(UnsafeBoardPath, match="lies in one of the demo's board_folders"):
        step.fix(context(tmp_path, step, fake))
    assert set(fake.remote_commands) == {ASK_HOME}


def test_a_checkout_the_board_sees_over_nfs_is_refused_by_the_check(tmp_path: Path):
    step = board_tree("maps", "data/maps", "maps", readme="Maps")
    make_tree(tmp_path / "checkout" / "data" / "maps")
    fake = FakeBoard()  # `test -f <checkout>/board/d_app/__main__.py` succeeds: nfs
    ctx = make_context(Demo("d", "d_app", steps=[step]), tmp_path / "checkout", fake=fake)
    assert ctx.mode == "nfs"
    message = (
        "board_tree needs the demo's folder on the board, and this checkout reaches the board "
        "over nfs: declare Demo(checkout=False) or use a copy"
    )
    with pytest.raises(StepFailed) as raised:
        step.check(ctx)
    assert str(raised.value) == message
    with pytest.raises(StepFailed, match="needs the demo's folder on the board"):
        step.fix(ctx)
    assert not [text for text in fake.remote_commands if not text.startswith(("test -f", "printf"))]


@pytest.mark.parametrize("source", ["/", "home", "above home"])
def test_a_source_that_is_root_or_the_home_is_refused(tmp_path: Path, source: str):
    home = tmp_path / "checkout"  # make_context's host home
    given = {"/": "/", "home": str(home), "above home": str(tmp_path)}[source]
    step = board_tree("maps", {"a": given}, "maps", readme="Maps")
    fake = FakeBoard()
    ctx = context(tmp_path, step, fake)
    with pytest.raises(StepFailed, match=r"is / or the home folder .* give a folder inside it"):
        step.check(ctx)
    with pytest.raises(StepFailed, match="is / or the home folder"):
        step.fix(ctx)
    assert set(fake.remote_commands) <= {ASK_HOME}


def test_source_missing_is_a_problem_naming_it(tmp_path: Path):
    gone = tmp_path / "host" / "gone"
    step = board_tree("maps", {"a": "data/a", "b": str(gone)}, "maps", readme="Maps")
    make_tree(tmp_path / "checkout" / "data" / "a")
    fake = FakeBoard()
    ctx = context(tmp_path, step, fake)
    message = f"the source folder {gone} of maps is missing on this host"
    assert step.check(ctx) == Problem(message, "Maps")
    with pytest.raises(StepFailed, match=message):
        step.fix(ctx)
    assert set(fake.remote_commands) <= {ASK_HOME}
    one = board_tree("maps", "data/maps", "maps", readme="Maps")
    assert "the source folder data/maps of maps" in one.check(context(tmp_path, one)).message


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        (("../maps", "data/maps", "maps"), "not a step name"),
        (("maps", "../data", "maps"), "not a path inside the checkout"),
        (("maps", "/a/../b", "maps"), "not a host folder"),
        (("maps", {}, "maps"), "no sources"),
        (("maps", {"a/b": "data"}, "maps"), "not one folder name"),
        (("maps", {".": "data"}, "maps"), "not one folder name"),
        (("maps", ["data"], "maps"), "a checkout folder"),
        (("maps", "data", "../maps"), "not a board path"),
        (("maps", "data", ""), "not a board path"),
        (("maps", "data", "/a/../b"), "not a board path"),
    ],
)
def test_arguments_are_checked_when_the_step_is_made(arguments, message):
    with pytest.raises(ValueError, match=message):
        board_tree(*arguments, readme="Maps")


@pytest.mark.parametrize("skip", ["__pycache__", ["a/b"], [""]])
def test_skip_is_a_list_of_names(skip):
    with pytest.raises(ValueError, match="skip"):
        board_tree("maps", "data", "maps", readme="Maps", skip=skip)


# --- the fix replayed in tmp_path ----------------------------------------------------------------

SSH_STUB = '#!/bin/sh\nfor last; do :; done\nexec /bin/sh -c "$last"\n'  # the board is this host


def board_in(tmp_path: Path) -> tuple[Path, Path]:
    """A board's home (`$HOME`, its real path) and the demo's folder in it, in tmp_path."""
    home = Path(os.path.realpath(tmp_path)) / "board" / "home" / "sima"
    root = home / "sima-demo" / "d"
    root.mkdir(parents=True)
    return home, root


def delete_dummy(path: str, root: Path, tmp_path: Path) -> None:
    """What the board's `rm` does to a path the guarded delete let through, done here on the
    test's own files: only strictly inside `root`, which lies in the test's `tmp_path`, and only
    a path that is its own resolved form (no `..`, `.`, symlink, or doubled or trailing `/`).
    Anything else raises UnsafeDelete before anything is deleted."""
    root_path = in_test_temp(root, tmp_path)
    if str(root_path) != str(root) or root_path == Path(os.path.realpath(tmp_path)):
        raise UnsafeDelete(f"the root {root} is not a folder of its own in {tmp_path}")
    if os.path.realpath(path) != path:
        raise UnsafeDelete(f"{path!r} is not its own resolved form")
    target = Path(path)
    if target == root_path or not target.is_relative_to(root_path):
        raise UnsafeDelete(f"{path!r} is not strictly inside {root}")
    if target.is_dir():
        shutil.rmtree(target)
    elif target.exists():
        target.unlink()


def replay(fake: FakeBoard, home: Path, tmp_path: Path, *, delete: bool = False) -> list[str]:
    """Run every command the fix sent, in order, on the board folder in tmp_path: the board's
    with every `rm` recorded (and, when `delete`, then done by `delete_dummy`), the host's tar
    streams through an ssh that runs the board's side here. The stamp (stdin) is left out.
    Returns the recorded deletes."""
    stubs = tmp_path / "stubs"
    stubs.mkdir(exist_ok=True)
    (stubs / "ssh").write_text(SSH_STUB)
    (stubs / "ssh").chmod(0o755)
    recorded = []
    for call in fake.calls:
        if call.text == ASK_HOME or call.input is not None:
            continue
        if call.argv[0] == "bash":
            done = subprocess.run(
                call.argv,
                env={"PATH": f"{stubs}:/usr/bin:/bin"},
                capture_output=True,
                text=True,
                check=False,
            )
            assert (done.returncode, done.stderr) == (0, "")
            continue
        status, calls, stderr = run_board_command(
            tmp_path,
            call.text,
            str(home),
            tmp_path,
            deletes=call.text.count("rm -rf --one-file-system -- "),
            tools=("mv", "mkdir", "chmod"),
        )
        assert (status, stderr) == (0, ""), call.text
        recorded += calls
        for path in calls if delete else ():
            delete_dummy(path, home / "sima-demo" / "d", tmp_path)
    return recorded


def test_the_fix_replayed_in_tmp_path_copies_what_the_stamp_covers(tmp_path: Path):
    """The deletes with `rm` recorded only; a folder that is read-only in its source arrives
    writable, so the guarded delete can empty it once it is replaced."""
    home, root = board_in(tmp_path)
    out = root / "trees" / "maps"
    out.mkdir(parents=True)
    (out / "stale.txt").write_text("the copy before")
    host_b = make_tree(tmp_path / "host" / "b")
    (host_b / "link").symlink_to("a.txt")
    (host_b / "ro").mkdir()
    (host_b / "ro" / "f").write_text("f")
    (host_b / "ro").chmod(0o555)
    step = board_tree("maps", {"a": "data/a", "b": str(host_b)}, "maps", readme="Maps")
    tree_a = make_tree(tmp_path / "checkout" / "data" / "a")
    fake = FakeBoard(home=str(home))
    try:
        step.fix(context(tmp_path, step, fake))
        recorded = replay(fake, home, tmp_path)
    finally:
        (host_b / "ro").chmod(0o755)  # for pytest's cleanup
    assert recorded == [f"{out}.old"]  # recorded, not deleted: the copy before is still there
    assert (out.with_name("maps.old") / "stale.txt").is_file()
    assert sorted(os.listdir(out)) == ["a", "b"] and not out.with_name("maps.new").exists()
    # what the stamp covers, file modes and all (folder modes are not part of tree_hash, so the
    # read-only folder made writable on the board compares equal)
    assert tree_hash(out / "a") == tree_hash(tree_a)
    assert tree_hash(out / "b") == tree_hash(host_b)
    assert stat.S_IMODE((out / "b" / "ro").stat().st_mode) & stat.S_IWUSR
    assert not (out / "a" / "sub" / "__pycache__").exists()


def test_a_fix_after_an_interrupted_swap_converges(tmp_path: Path):
    """A swap stopped between its two moves: no `maps`, the copy before at `maps.old` and the
    copy at `maps.new`. The next fix, its deletes done on the test's files, ends with the
    sources at `maps` and neither `.old` nor `.new` left."""
    home, root = board_in(tmp_path)
    trees = root / "trees"
    for name in ("maps.old", "maps.new"):
        (trees / name).mkdir(parents=True)
        (trees / name / "v").write_text(name)
    step = board_tree("maps", "data/maps", "maps", readme="Maps")
    source = make_tree(tmp_path / "checkout" / "data" / "maps")
    fake = FakeBoard(home=str(home))
    step.fix(context(tmp_path, step, fake))
    recorded = replay(fake, home, tmp_path, delete=True)
    out = trees / "maps"
    # the leftover .new; then the stale .old, by both of the swap's deletes, as the recording
    # rm leaves it there within the command (`delete_dummy` removes it after)
    assert recorded == [f"{out}.new", f"{out}.old", f"{out}.old"]
    assert sorted(os.listdir(trees)) == ["maps"]
    assert tree_hash(out) == tree_hash(source)


@pytest.mark.parametrize(
    ("path", "root"),
    [
        ("{root}/..", "{root}"),  # the root's parent
        ("{root}/x/..", "{root}"),  # the root itself
        ("{root}/./x", "{root}"),
        ("{root}//x", "{root}"),
        ("{root}/x/", "{root}"),
        ("{root}", "{root}"),
        ("{tmp}/other", "{root}"),  # beside the root
        ("relative", "{root}"),
        ("/home/sima/sima-demo/d/x", "/home/sima/sima-demo/d"),  # a root outside tmp_path
        ("{tmp}/x", "{tmp}"),  # tmp_path itself as the root
        ("{root}/x", "{root}/../d"),  # a root that is not its own resolved form
    ],
)
def test_delete_dummy_refuses_on_strings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, path: str, root: str
):
    """Nothing is deleted whatever the guard says: both deleting calls are stubbed."""
    removed = []
    monkeypatch.setattr(shutil, "rmtree", removed.append)
    monkeypatch.setattr(Path, "unlink", lambda self, *args, **kwargs: removed.append(self))
    top = Path(os.path.realpath(tmp_path))
    names = {"tmp": top, "root": top / "board" / "home" / "sima" / "sima-demo" / "d"}
    with pytest.raises(UnsafeDelete):
        delete_dummy(path.format(**names), Path(root.format(**names)), tmp_path)
    assert removed == []


def test_delete_dummy_deletes_a_folder_strictly_inside_the_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    removed = []
    monkeypatch.setattr(shutil, "rmtree", removed.append)
    root = Path(os.path.realpath(tmp_path)) / "board" / "d"
    (root / "x").mkdir(parents=True)
    delete_dummy(f"{root}/x", root, tmp_path)
    assert removed == [root / "x"]


def folder_line(fake: FakeBoard) -> str:
    """The fix's command that makes the folders (the third the board got, after the home), not
    the stamp's write, which starts with the same check of the root."""
    (command,) = [
        text
        for text in fake.remote_commands
        if text.startswith("{ [ -e ") and ".partial" not in text
    ]
    return command


def run_folder_line(tmp_path: Path, home: Path, fake: FakeBoard) -> tuple[int, str]:
    status, calls, stderr = run_board_command(
        tmp_path, folder_line(fake), str(home), tmp_path, deletes=0, tools=("mkdir",)
    )
    assert calls == []
    return status, stderr


def test_a_missing_demo_folder_is_not_made_by_the_fix(tmp_path: Path):
    home = Path(os.path.realpath(tmp_path)) / "board" / "home" / "sima"
    home.mkdir(parents=True)
    step = board_tree("maps", "data/maps", "maps", readme="Maps")
    make_tree(tmp_path / "checkout" / "data" / "maps")
    fake = FakeBoard(home=str(home))
    step.fix(context(tmp_path, step, fake))
    status, stderr = run_folder_line(tmp_path, home, fake)
    root = home / "sima-demo" / "d"
    assert status != 0
    assert stderr == f"sima-demo: {root} does not exist on the board: run ./demo.py setup\n"
    assert os.listdir(home) == []


def test_a_missing_declared_folder_says_to_create_or_mount_it(tmp_path: Path):
    step = board_tree("maps", "data/maps", "/media/nvme/maps/v1", readme="Maps")
    make_tree(tmp_path / "checkout" / "data" / "maps")
    demo = Demo(
        "d",
        parts=[Part("stack", "board", Command("run"))],
        steps=[step],
        checkout=False,
        board_folders=lambda ctx: ["/media/nvme/maps"],
    )
    fake = FakeBoard()
    step.fix(make_context(demo, tmp_path / "checkout", fake=fake))
    line = folder_line(fake)
    assert "/media/nvme/maps does not exist on the board: create it, or mount the drive" in line
    assert "mkdir -p" not in line and "mkdir -- /media/nvme/maps " not in line


def test_a_demo_folder_under_a_symlink_gets_nothing_made_outside(tmp_path: Path):
    top = Path(os.path.realpath(tmp_path))
    home = top / "board" / "home" / "sima"
    home.mkdir(parents=True)
    outside = top / "outside"
    (outside / "d").mkdir(parents=True)
    (home / "sima-demo").symlink_to(outside)  # the demo's folder resolves to outside/d
    step = board_tree("maps", "data/maps", "maps", readme="Maps")
    make_tree(tmp_path / "checkout" / "data" / "maps")
    fake = FakeBoard(home=str(home))
    step.fix(context(tmp_path, step, fake))
    status, stderr = run_folder_line(tmp_path, home, fake)
    assert (
        status != 0
        and "is a symlink or inside one: not writing into it; make it a real folder" in stderr
    )
    assert os.listdir(outside / "d") == []


def test_a_symlink_at_the_board_path_is_refused_before_anything_is_made(tmp_path: Path):
    home, root = board_in(tmp_path)
    outside = Path(os.path.realpath(tmp_path)) / "outside"
    outside.mkdir()
    (root / "trees").mkdir()
    (root / "trees" / "maps").symlink_to(outside)
    step = board_tree("maps", "data/maps", "maps", readme="Maps")
    make_tree(tmp_path / "checkout" / "data" / "maps")
    fake = FakeBoard(home=str(home))
    step.fix(context(tmp_path, step, fake))
    status, stderr = run_folder_line(tmp_path, home, fake)
    assert status != 0
    assert f"{root}/trees/maps on the board is a symlink, which board_tree does not replace" in (
        stderr
    )
    assert sorted(os.listdir(root / "trees")) == ["maps"] and os.listdir(outside) == []


def test_nfs_is_refused_before_a_missing_source(tmp_path: Path):
    step = board_tree("maps", "data/not-there", "maps", readme="Maps")
    ctx = make_context(Demo("d", "d_app", steps=[step]), tmp_path / "checkout")
    with pytest.raises(StepFailed, match="needs the demo's folder on the board"):
        step.check(ctx)
    with pytest.raises(StepFailed, match="needs the demo's folder on the board"):
        step.fix(ctx)


def demo_of(*steps, roles=("board",)):
    return Demo(
        "d", parts=[Part("stack", roles[0], Command("run"))], steps=list(steps), roles=roles
    )


@pytest.mark.parametrize(
    ("first", "second"),
    [
        ("a", "a/b"),  # nested
        ("maps", "maps.new"),  # one's copy is the other's path
        ("maps.old", "maps"),
        ("maps/", "./maps"),  # the same, written apart
        ("/media/nvme/maps", "/media/nvme/maps/v1"),
        ("/media/nvme/maps", "//media/nvme/maps.new"),
    ],
)
def test_two_board_trees_on_the_same_folders_are_refused(first: str, second: str):
    a = board_tree("one", "data/a", first, readme="Maps")
    b = board_tree("two", "data/b", second, readme="Maps")
    with pytest.raises(ValueError, match="the board_tree steps 'one' and 'two' use the same"):
        demo_of(a, b)


@pytest.mark.parametrize(
    ("first", "second"),
    [
        ("maps", "maps.newer"),
        ("a/b", "a/c"),
        ("maps", "/media/nvme/maps"),  # relative and absolute never meet
    ],
)
def test_board_trees_apart_are_fine(first: str, second: str):
    demo_of(board_tree("one", "a", first, readme="M"), board_tree("two", "b", second, readme="M"))


def test_board_trees_of_two_roles_may_use_the_same_path():
    a = board_tree("one", "a", "maps", readme="M")
    b = board_tree("two", "b", "maps", readme="M", role="car")
    demo_of(a, b, roles=("board", "car"))
    with pytest.raises(ValueError, match="'one' and 'two'"):
        demo_of(a, board_tree("two", "b", "maps", readme="M", role="board"), roles=("board", "car"))


def test_ctx_step_stamp_reads_written(tmp_path: Path):
    step = board_tree("tree", "data/maps", "maps", readme="Maps")
    make_tree(tmp_path / "checkout" / "data" / "maps")
    fake = FakeBoard()
    ctx = context(tmp_path, step, fake)
    step.fix(ctx)
    stamp = f"{ROOT}/.stamps/tree.sha256"
    written = (
        [c for c in fake.calls if c.input is not None and stamp in c.text][-1]
        .input.decode()
        .strip()
    )
    fake.on(f"cat -- {stamp}", stdout=written + "\n")
    assert ctx.step_stamp("tree") == written


def test_ctx_step_stamp_missing_none(tmp_path: Path):
    step = board_tree("tree", "data/maps", "maps", readme="Maps")
    ctx = context(tmp_path, step)
    assert ctx.step_stamp("tree") is None


def test_ctx_step_stamp_unknown_name(tmp_path: Path):
    step = board_tree("tree", "data/maps", "maps", readme="Maps")
    ctx = context(tmp_path, step)
    with pytest.raises(ValueError, match="other"):
        ctx.step_stamp("other")
