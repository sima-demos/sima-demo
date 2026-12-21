"""Stamped outputs: tree and input hashes, host and board stamps, swaps.

Swaps run only inside `tmp_path`, under the context's host root (`.demo`). The board's swap is
checked as text; it runs only in `tmp_path`, with every `rm` of its deletes replaced by one that
records its arguments (`run_board_command`).
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from test_safety import SHELLS, run_board_command

from sima_demo import Command, Demo, Part
from sima_demo.safety import UnsafeBoardPath, UnsafeDelete, swap_command
from sima_demo.steps import Problem
from sima_demo.steps.stamp import (
    BoardStamp,
    HostStamp,
    board_swap_command,
    hash_files,
    inputs_hash,
    leftover_old,
    remove_leftover_old,
    swap_in,
    tree_hash,
)
from sima_demo.testing import FakeBoard, make_context


def make_tree(root: Path) -> Path:
    (root / "sub").mkdir(parents=True)
    (root / "a.txt").write_text("a")
    (root / "sub" / "b.txt").write_text("b")
    return root


def context(tmp_path: Path, fake: FakeBoard | None = None):
    return make_context(Demo("d", "d_app", steps=[]), tmp_path / "checkout", fake=fake)


def test_tree_hash_is_stable_and_follows_contents(tmp_path: Path):
    tree = make_tree(tmp_path / "t")
    first = tree_hash(tree)
    assert tree_hash(tree) == first
    (tree / "sub" / "b.txt").write_text("changed")
    assert tree_hash(tree) != first


def test_tree_hash_changes_with_mode(tmp_path: Path):
    tree = make_tree(tmp_path / "t")
    before = tree_hash(tree)
    (tree / "a.txt").chmod(0o755)
    assert tree_hash(tree) != before


def test_tree_hash_skips_pycache(tmp_path: Path):
    tree = make_tree(tmp_path / "t")
    before = tree_hash(tree)
    (tree / "sub" / "__pycache__").mkdir()
    (tree / "sub" / "__pycache__" / "x.pyc").write_bytes(b"\0")
    assert tree_hash(tree) == before
    assert tree_hash(tree, skip=()) != before


def test_tree_hash_does_not_follow_a_symlink(tmp_path: Path):
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "f").write_text("one")
    tree = make_tree(tmp_path / "t")
    (tree / "link").symlink_to(outside)
    before = tree_hash(tree)
    (outside / "f").write_text("two")  # behind the link: not part of the tree
    assert tree_hash(tree) == before
    (tree / "link").unlink()
    (tree / "link").symlink_to(tmp_path)  # another target text
    assert tree_hash(tree) != before


def test_inputs_hash_mixes_text_and_trees(tmp_path: Path):
    tree = make_tree(tmp_path / "t")
    file = tmp_path / "f"
    file.write_text("x")
    inputs = {"flags": "-O2", "tree": tree, "file": file}
    first = inputs_hash(inputs)
    assert inputs_hash(dict(reversed(inputs.items()))) == first
    assert inputs_hash({**inputs, "flags": "-O3"}) != first
    (tree / "a.txt").write_text("changed")
    assert inputs_hash(inputs) != first
    file.write_text("y")
    assert inputs_hash({**inputs, "tree": tree}) != inputs_hash(
        {**inputs, "file": file, "flags": ""}
    )
    # the text "x" and the file holding "x" are not the same input
    file.write_text("x")
    assert inputs_hash({"a": "x"}) != inputs_hash({"a": file})


def test_inputs_hash_takes_a_file_set_through_hash_files(tmp_path: Path):
    files = [tmp_path / "a", tmp_path / "b", tmp_path / "missing"]
    files[0].write_text("a")
    files[1].write_text("b")
    first = inputs_hash({"set": files})
    assert first == inputs_hash({"set": files})
    files[1].write_text("changed")
    assert inputs_hash({"set": files}) != first


def test_hash_files_keeps_its_frozen_entry_format(tmp_path: Path):
    import hashlib

    (tmp_path / "x").write_text("x")
    entry = f"x\0{hashlib.sha256(b'x').hexdigest()}\n"
    assert hash_files(tmp_path, [tmp_path / "x", tmp_path / "gone"]) == (
        hashlib.sha256(entry.encode()).hexdigest()
    )


def test_host_stamp_round_trip(tmp_path: Path):
    stamp = HostStamp(tmp_path / "deep" / "out.hash")
    assert stamp.read() is None
    stamp.write("abc")
    assert stamp.read() == "abc"
    assert stamp.path.read_text() == "abc\n"
    stamp.write("def")
    assert stamp.read() == "def"
    assert [p.name for p in stamp.path.parent.iterdir()] == ["out.hash"]


def test_board_stamp_writes_through_stdin(tmp_path: Path):
    fake = FakeBoard()
    ctx = context(tmp_path, fake)
    path = f"{ctx.layout.root}/stamps/out.hash"
    BoardStamp(ctx, path).write("secret-ish value")
    call = fake.calls[-1]
    assert call.input == b"secret-ish value\n"
    assert "secret-ish" not in call.text
    assert f"{path}.partial" in call.text and "mv -f" in call.text


def test_board_stamp_reads_the_file_or_none(tmp_path: Path):
    fake = FakeBoard()
    ctx = context(tmp_path, fake)
    path = f"{ctx.layout.root}/out.hash"
    fake.on("cat --", returncode=1)
    assert BoardStamp(ctx, path).read() is None
    fake.on("cat --", stdout="abc\n")
    assert BoardStamp(ctx, path).read() == "abc"


@pytest.mark.parametrize("path", ["/etc/hash", "/home/sima/out.hash", "relative/hash"])
def test_board_stamp_refuses_paths_outside_the_boards_roots(tmp_path: Path, path: str):
    ctx = context(tmp_path)
    with pytest.raises(UnsafeBoardPath, match="refusing to use"):
        BoardStamp(ctx, path).write("x")
    with pytest.raises(UnsafeBoardPath, match="refusing to use"):
        BoardStamp(ctx, path).read()


def swap_rig(tmp_path: Path):
    ctx = context(tmp_path)
    folder = ctx.host_state / "outputs"
    folder.mkdir(parents=True)
    out, built = folder / "out", folder / "out.tmp"
    out.mkdir()
    (out / "v").write_text("old")
    built.mkdir()
    (built / "v").write_text("new")
    return ctx, out, built


def test_swap_in_replaces_and_deletes_the_old_inside_tmp_path(tmp_path: Path):
    ctx, out, built = swap_rig(tmp_path)
    swap_in(ctx, built, out)
    assert (out / "v").read_text() == "new"
    assert not built.exists() and not out.with_name("out.old").exists()
    assert ctx.host.remover.removed == [str(out.with_name("out.old"))]


def test_swap_in_without_an_old_output(tmp_path: Path):
    ctx, out, built = swap_rig(tmp_path)
    ctx.delete_host(out)
    swap_in(ctx, built, out)
    assert (out / "v").read_text() == "new"


def test_swap_in_stopped_before_the_new_output_is_in_place_leaves_the_old(tmp_path: Path):
    ctx, out, built = swap_rig(tmp_path)

    def rename(source: Path, target: Path) -> None:
        if source == built:
            raise KeyboardInterrupt
        os.rename(source, target)

    with pytest.raises(KeyboardInterrupt):
        swap_in(ctx, built, out, rename=rename)
    assert (out.with_name("out.old") / "v").read_text() == "old"
    swap_in(ctx, built, out)  # the next swap goes on from there
    assert (out / "v").read_text() == "new"
    assert not out.with_name("out.old").exists()


def test_swap_in_stopped_before_the_old_is_deleted_leaves_the_new_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    ctx, out, built = swap_rig(tmp_path)

    def stop(path):
        raise KeyboardInterrupt

    monkeypatch.setattr(ctx, "delete_host", stop)
    with pytest.raises(KeyboardInterrupt):
        swap_in(ctx, built, out)
    assert (out / "v").read_text() == "new"
    monkeypatch.undo()
    built.mkdir()
    (built / "v").write_text("newer")
    swap_in(ctx, built, out)  # a left-over .old does not stop the next swap
    assert (out / "v").read_text() == "newer"
    assert not out.with_name("out.old").exists()


def interrupted_swap(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """A swap stopped after the new output is in place, before `<out>.old` is deleted."""
    ctx, out, built = swap_rig(tmp_path)
    (out / "big").write_bytes(b"\0" * 2_500_000)

    def stop(path):
        raise KeyboardInterrupt

    monkeypatch.setattr(ctx, "delete_host", stop)
    with pytest.raises(KeyboardInterrupt):
        swap_in(ctx, built, out)
    monkeypatch.undo()
    return ctx, out


class Swapped:
    """A demo's own step whose output `out` is built by `swap_in`: ready when its stamp holds
    WANT, and then a leftover `<out>.old` is its problem and its fix's only work."""

    name, readme, fixable = "outputs", "Outputs", True
    WANT = "new"

    def __init__(self, out: Path):
        self.out = out

    def check(self, ctx) -> Problem | None:
        if (self.out / "v").read_text() != self.WANT:
            return Problem("the output is not built", self.readme)
        left = leftover_old(ctx, self.out)
        return None if left is None else Problem(left, self.readme)

    def fix(self, ctx) -> None:
        remove_leftover_old(ctx, self.out)
        if (self.out / "v").read_text() != self.WANT:
            raise AssertionError("this test's step never builds")


def test_leftover_old_reported_and_removed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    ctx, out = interrupted_swap(tmp_path, monkeypatch)
    step = Swapped(out)
    built = {path.name: path.read_bytes() for path in out.iterdir()}
    assert step.check(ctx) == Problem(
        "a leftover .demo/outputs/out.old from an interrupted setup (2 MB)", "Outputs"
    )
    step.fix(ctx)
    assert ctx.host.remover.removed == [str(out.with_name("out.old"))]
    assert not os.path.lexists(out.with_name("out.old"))
    assert {path.name: path.read_bytes() for path in out.iterdir()} == built
    assert step.check(ctx) is None
    assert leftover_old(ctx, out) is None
    remove_leftover_old(ctx, out)  # nothing left: nothing to do
    assert ctx.host.remover.removed == [str(out.with_name("out.old"))]


def test_leftover_old_symlink_refused(tmp_path: Path):
    """A `<out>.old` that is a symlink (to a folder in another tmp_path folder) is reported, and
    refused by the fix and by the next swap; its target stays."""
    ctx, out, built = swap_rig(tmp_path)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (elsewhere / "sentinel").write_text("keep")
    old = out.with_name("out.old")
    old.symlink_to(elsewhere, target_is_directory=True)
    assert leftover_old(ctx, out).startswith("a leftover .demo/outputs/out.old from an ")
    with pytest.raises(UnsafeDelete, match="is a symlink"):
        remove_leftover_old(ctx, out)
    with pytest.raises(UnsafeDelete, match="is a symlink"):
        swap_in(ctx, built, out)
    assert ctx.host.remover.removed == []
    assert old.is_symlink() and (elsewhere / "sentinel").read_text() == "keep"
    assert (out / "v").read_text() == "old" and (built / "v").read_text() == "new"


def test_a_leftover_old_outside_the_host_roots_is_refused(tmp_path: Path):
    ctx = context(tmp_path)
    out = tmp_path / "elsewhere" / "out"
    old = out.with_name("out.old")
    old.mkdir(parents=True)
    (old / "sentinel").write_text("keep")
    with pytest.raises(UnsafeDelete, match="not strictly inside"):
        remove_leftover_old(ctx, out)
    assert (old / "sentinel").read_text() == "keep"
    assert leftover_old(ctx, out) == (f"a leftover {old} from an interrupted setup (0 MB)")


@pytest.mark.parametrize("first", [True, False])
def test_swap_in_outside_the_host_roots_moves_nothing(tmp_path: Path, first: bool):
    """An `out` whose `<out>.old` the host may not delete is refused before any rename, also
    on a first swap (no `out` yet)."""
    ctx, _, built = swap_rig(tmp_path)
    out = tmp_path / "elsewhere" / "out"
    if not first:
        out.mkdir(parents=True)
        (out / "v").write_text("old")
    renames = []
    with pytest.raises(UnsafeDelete, match="not strictly inside"):
        swap_in(ctx, built, out, rename=lambda source, target: renames.append(source))
    assert renames == [] and (built / "v").read_text() == "new"
    assert not os.path.lexists(out.with_name("out.old"))
    assert os.path.lexists(out) is not first


def test_a_first_swap_beside_a_symlinked_old_moves_nothing(tmp_path: Path):
    """No `out` yet, and `<out>.old` a symlink (to a folder in another tmp_path folder): refused
    before the new output is moved in; the link's target stays."""
    ctx, out, built = swap_rig(tmp_path)
    ctx.delete_host(out)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (elsewhere / "sentinel").write_text("keep")
    out.with_name("out.old").symlink_to(elsewhere, target_is_directory=True)
    renames = []
    with pytest.raises(UnsafeDelete, match="is a symlink"):
        swap_in(ctx, built, out, rename=lambda source, target: renames.append(source))
    assert renames == [] and not os.path.lexists(out) and (built / "v").read_text() == "new"
    assert (elsewhere / "sentinel").read_text() == "keep"


def test_swap_in_removes_leftover_old(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    ctx, out = interrupted_swap(tmp_path, monkeypatch)
    old = out.with_name("out.old")
    assert (old / "v").read_text() == "old"
    built = out.with_name("out.tmp")
    built.mkdir()
    (built / "v").write_text("newer")
    swap_in(ctx, built, out)
    assert (out / "v").read_text() == "newer"
    assert not os.path.lexists(old) and not built.exists()
    # the leftover before `out` moved aside, then the output it replaced
    assert ctx.host.remover.removed == [str(old), str(old)]


def test_a_page_converged_by_the_old_code_does_not_build_again(tmp_path: Path):
    import hashlib

    from sima_demo.steps.page import NPM_HASH, PAGE_HASH, page

    ctx = make_context(Demo("d", "d_app", steps=[]), tmp_path / "checkout")
    ui = ctx.checkout / "ui"
    (ui / "src").mkdir(parents=True)
    (ui / "public").mkdir()
    (ui / "dist").mkdir()
    (ui / "dist" / "index.html").write_text("<html>")
    (ui / "src" / "main.ts").write_text("// page")
    for name in ("package.json", "package-lock.json", "angular.json", "tsconfig.json"):
        (ui / name).write_text("{}")

    def old(names: list[str]) -> str:  # the old algorithm, written out again
        digest = hashlib.sha256()
        for name in sorted(names):
            content = hashlib.sha256((ui / name).read_bytes()).hexdigest()
            digest.update(f"{name}\0{content}\n".encode())
        return digest.hexdigest()

    ctx.host_state.mkdir(parents=True, exist_ok=True)
    built = ["src/main.ts", "package.json", "package-lock.json", "angular.json", "tsconfig.json"]
    (ctx.host_state / PAGE_HASH).write_text(old(built) + "\n")
    (ctx.host_state / NPM_HASH).write_text(old(["package-lock.json"]) + "\n")
    assert page("ui").check(ctx) is None
    (ui / "src" / "main.ts").write_text("// changed")
    assert page("ui").check(ctx) is not None


# --- the board's swap ------------------------------------------------------------------------

BOARD_ROOT = "/home/sima/sima-demo/d"  # the demo's board folder without its checkout there


def board_context(tmp_path: Path, fake: FakeBoard | None = None):
    demo = Demo("d", parts=[Part("stack", "board", Command("run"))], steps=[], checkout=False)
    return make_context(demo, tmp_path / "checkout", fake=fake)


def test_board_swap_command_is_the_safety_swap_in_the_contexts_roots(tmp_path: Path):
    ctx = board_context(tmp_path)
    out, new, old = (
        f"{BOARD_ROOT}/my maps",
        f"{BOARD_ROOT}/my maps.new",
        f"{BOARD_ROOT}/my maps.old",
    )
    assert board_swap_command(ctx, new, out) == swap_command(
        new, out, old, BOARD_ROOT, home="/home/sima"
    )


def test_board_swap_command_keeps_the_three_in_one_root(tmp_path: Path):
    demo = Demo(
        "d",
        parts=[Part("stack", "board", Command("run"))],
        steps=[],
        checkout=False,
        board_folders=lambda ctx: ["/media/nvme/maps"],
    )
    fake = FakeBoard()
    ctx = make_context(demo, tmp_path / "checkout", fake=fake)
    with pytest.raises(UnsafeBoardPath, match="different roots"):
        board_swap_command(ctx, "/media/nvme/maps/v1.new", f"{BOARD_ROOT}/v1")
    assert "mv --" in board_swap_command(ctx, "/media/nvme/maps/v1.new", "/media/nvme/maps/v1")


def test_board_swap_command_takes_the_old_beside_the_normalised_output(tmp_path: Path):
    ctx = board_context(tmp_path)
    command = board_swap_command(ctx, f"{BOARD_ROOT}//maps.new", f"{BOARD_ROOT}/maps/")
    assert f"mv -- {BOARD_ROOT}/maps {BOARD_ROOT}/maps.old;" in command
    assert f"mv -- {BOARD_ROOT}/maps.new {BOARD_ROOT}/maps &&" in command
    assert "maps/.old" not in command


@pytest.mark.parametrize(
    ("new", "out"),
    [
        (f"{BOARD_ROOT}/maps.new", "/etc/maps"),  # outside every root
        ("/home/sima/maps.new", f"{BOARD_ROOT}/maps"),  # in the home, not in a root
        (f"{BOARD_ROOT}/maps.new", BOARD_ROOT),  # the root itself
        (f"{BOARD_ROOT}/maps.new", f"{BOARD_ROOT}/../maps"),
        ("", f"{BOARD_ROOT}/maps"),
        (f"{BOARD_ROOT}/maps.new", "maps"),  # relative
        (f"{BOARD_ROOT}/maps", f"{BOARD_ROOT}/maps"),  # the same folder
        (f"{BOARD_ROOT}/maps/new", f"{BOARD_ROOT}/maps"),  # new inside out
        (f"{BOARD_ROOT}/new", f"{BOARD_ROOT}/new/maps"),  # out inside new
        (f"{BOARD_ROOT}/maps.old", f"{BOARD_ROOT}/maps"),  # new is the old
    ],
)
def test_board_swap_command_refuses_paths_before_making_any_text(
    tmp_path: Path, new: str, out: str
):
    fake = FakeBoard()
    ctx = board_context(tmp_path, fake)
    with pytest.raises(UnsafeBoardPath, match="refusing to"):
        board_swap_command(ctx, new, out)
    assert fake.remote_commands == ['printf %s "$HOME"']  # only the home was asked


def test_board_swap_under_a_symlinked_folder_moves_nothing(tmp_path: Path):
    """The probe: a folder in the root that is a symlink to a folder outside every root. The
    paths pass on strings, and with no `maps.old` the first guarded delete has nothing to do;
    on the board the swap refuses before any `mv`, which would rename `outside/maps`."""
    top = Path(os.path.realpath(tmp_path))
    home = top / "board" / "home" / "sima"
    root = home / "sima-demo" / "d"
    root.mkdir(parents=True)
    outside = top / "outside"
    for name in ("maps", "maps.new"):
        (outside / name).mkdir(parents=True)
        (outside / name / "v").write_text(name)
    (root / "trees").symlink_to(outside)
    ctx = board_context(tmp_path, FakeBoard(home=str(home)))
    trees = root / "trees"
    command = board_swap_command(ctx, f"{trees}/maps.new", f"{trees}/maps")
    status, calls, stderr = run_board_command(
        tmp_path, command, str(home), tmp_path, deletes=2, tools=("mv",)
    )
    assert status != 0 and calls == []
    assert "refusing to swap" in stderr and "nothing moved" in stderr
    assert sorted(os.listdir(outside)) == ["maps", "maps.new"]
    for name in ("maps", "maps.new"):
        assert (outside / name / "v").read_text() == name


def test_board_swap_of_a_symlinked_output_moves_nothing(tmp_path: Path):
    """`maps` a symlink to a folder outside every root: moved to `maps.old` it would stay there
    for good, as the guarded delete refuses a symlink. The swap refuses before any `mv`."""
    top = Path(os.path.realpath(tmp_path))
    home = top / "board" / "home" / "sima"
    root = home / "sima-demo" / "d"
    (root / "maps.new").mkdir(parents=True)
    outside = top / "outside"
    outside.mkdir()
    (outside / "v").write_text("outside")
    (root / "maps").symlink_to(outside)
    ctx = board_context(tmp_path, FakeBoard(home=str(home)))
    command = board_swap_command(ctx, f"{root}/maps.new", f"{root}/maps")
    status, calls, stderr = run_board_command(
        tmp_path, command, str(home), tmp_path, deletes=2, tools=("mv",)
    )
    assert status != 0 and calls == []
    assert f"{root}/maps is a symlink: nothing moved" in stderr
    assert sorted(os.listdir(root)) == ["maps", "maps.new"] and (root / "maps").is_symlink()
    assert sorted(os.listdir(outside)) == ["v"]


def swap_board(tmp_path: Path, *, out: bool, stale_old: bool):
    """A board's demo folder in `tmp_path` (its `$HOME` the real folder `board/home/sima`) with
    a complete `maps.new`, an older `maps` when `out` and a stale `maps.old` when `stale_old`; the
    context and the three paths."""
    home = Path(os.path.realpath(tmp_path)) / "board" / "home" / "sima"
    root = home / "sima-demo" / "d"
    for name, there in (("maps", out), ("maps.old", stale_old), ("maps.new", True)):
        if there:
            (root / name).mkdir(parents=True)
            (root / name / "v").write_text(name)
    ctx = board_context(tmp_path, FakeBoard(home=str(home)))
    return ctx, home, root / "maps.new", root / "maps", root / "maps.old"


@pytest.mark.parametrize("shell", ["dash", "bash", "busybox"])
def test_board_swap_puts_new_in_place_and_deletes_the_old_with_rm_stubbed(
    tmp_path: Path, shell: str
):
    ctx, home, new, out, old = swap_board(tmp_path, out=True, stale_old=False)
    command = board_swap_command(ctx, str(new), str(out))
    status, calls, stderr = run_board_command(
        tmp_path, command, str(home), tmp_path, deletes=2, tools=("mv",), shell=SHELLS[shell]
    )
    assert (status, stderr) == (0, "")
    assert (out / "v").read_text() == "maps.new" and not new.exists()
    assert calls == [str(old)]  # the stub only recorded it: the old output is still there
    assert (old / "v").read_text() == "maps"


def test_board_swap_without_an_output_deletes_nothing(tmp_path: Path):
    ctx, home, new, out, old = swap_board(tmp_path, out=False, stale_old=False)
    command = board_swap_command(ctx, str(new), str(out))
    status, calls, stderr = run_board_command(
        tmp_path, command, str(home), tmp_path, deletes=2, tools=("mv",)
    )
    assert (status, stderr, calls) == (0, "", [])
    assert (out / "v").read_text() == "maps.new" and not old.exists()


def test_board_swap_deletes_a_stale_old_first(tmp_path: Path):
    ctx, home, new, out, old = swap_board(tmp_path, out=True, stale_old=True)
    command = board_swap_command(ctx, str(new), str(out))
    status, calls, stderr = run_board_command(
        tmp_path, command, str(home), tmp_path, deletes=2, tools=("mv",)
    )
    # The stub deletes nothing, so `maps` then moved into the stale `maps.old`; on the board the
    # first delete has emptied that place. What counts here: the guarded delete ran first.
    assert (status, stderr) == (0, "")
    assert calls == [str(old), str(old)]
    assert (old / "v").read_text() == "maps.old"


def test_host_stamp_uses_it(tmp_path: Path):
    """The stamp is written through `write_replacing`: a symlink at its `.partial` is refused, not
    followed, and the file it points to stays as it was."""
    (tmp_path / "elsewhere").mkdir()
    sentinel = tmp_path / "elsewhere" / "sentinel"
    sentinel.write_text("keep")
    stamp = HostStamp(tmp_path / "state" / "out.hash")
    stamp.write("abc")
    partial = tmp_path / "state" / "out.hash.partial"
    partial.symlink_to(sentinel)
    with pytest.raises(UnsafeDelete, match="is a symlink"):
        stamp.write("def")
    assert sentinel.read_text() == "keep"
    assert stamp.read() == "abc"
    assert partial.is_symlink()


def test_host_stamp_clear_removes_a_stale_partial(tmp_path: Path):
    """`clear`, which a fix calls before it builds, deletes the stamp and a partial file a
    cut-off write (a killed setup) left."""
    ctx = make_context(Demo("d", "d_app", steps=[]), tmp_path / "checkout")
    stamp = HostStamp(ctx.host_state / "out.hash")
    stamp.write("abc")
    partial = ctx.host_state / "out.hash.partial"
    partial.write_text("a cut-off write's")
    stamp.clear(ctx)
    assert not os.path.lexists(stamp.path) and not os.path.lexists(partial)
    stamp.clear(ctx)  # nothing there: nothing happens
    stamp.write("def")
    assert stamp.read() == "def"


def test_host_stamp_write_takes_over_a_stale_partial(tmp_path: Path):
    stamp = HostStamp(tmp_path / "state" / "out.hash")
    stamp.write("abc")
    partial = tmp_path / "state" / "out.hash.partial"
    partial.write_text("a cut-off write's, longer than the stamp")
    stamp.write("def")
    assert stamp.path.read_text() == "def\n"
    assert [path.name for path in stamp.path.parent.iterdir()] == ["out.hash"]


def test_host_stamp_clear_refuses_a_symlinked_partial(tmp_path: Path):
    (tmp_path / "elsewhere").mkdir()
    sentinel = tmp_path / "elsewhere" / "sentinel"
    sentinel.write_text("keep")
    ctx = make_context(Demo("d", "d_app", steps=[]), tmp_path / "checkout")
    stamp = HostStamp(ctx.host_state / "out.hash")
    stamp.write("abc")
    partial = ctx.host_state / "out.hash.partial"
    partial.symlink_to(sentinel)
    with pytest.raises(UnsafeDelete, match="is a symlink"):
        stamp.clear(ctx)
    assert sentinel.read_text() == "keep"
    assert partial.is_symlink()
    assert str(partial) not in ctx.host.remover.removed
