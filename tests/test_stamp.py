"""Stamped outputs: tree and input hashes, host and board stamps, swaps.

Swaps run only inside `tmp_path`, under the context's host root (`.demo`).
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from sima_demo import Demo
from sima_demo.safety import UnsafeBoardPath
from sima_demo.steps.stamp import BoardStamp, HostStamp, hash_files, inputs_hash, swap_in, tree_hash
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
