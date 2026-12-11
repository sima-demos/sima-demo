"""A demo-style test of one custom step with `sima_demo.testing`: no board, a stubbed host tool."""

from pathlib import Path

import pytest

from sima_demo import Demo, StepFailed
from sima_demo.testing import BOARD_ADDRESS, FakeBoard, make_context, stub_executables

FETCH_CATS = """#!/bin/sh
echo "$@" >> "$HOME/fetch-cats.calls"
[ -e "$HOME/fetch-cats.fails" ] && { echo "no network" >&2; exit 3; }
mkdir -p "$1" && echo meow > "$1/cats.txt"
"""


def cats_demo() -> Demo:
    demo = Demo("cat-demo", "cat_app", steps=[])

    @demo.step("cats", readme="Cats").check
    def cats_present(ctx):
        return None if (ctx.checkout / "data" / "cats.txt").is_file() else "the cats are missing"

    @demo.step("cats").fix
    def fetch_cats(ctx):
        ctx.run_logged(["fetch-cats", str(ctx.checkout / "data")])

    return demo


def make(tmp_path: Path, fake: FakeBoard | None = None):
    environ = stub_executables(tmp_path / "stub", {"fetch-cats": FETCH_CATS})
    return make_context(cats_demo(), tmp_path / "checkout", fake=fake, environ=environ)


def test_the_step_finds_the_cats_missing_then_its_fix_makes_them_ready(tmp_path):
    ctx = make(tmp_path)
    step = ctx.demo.steps[0]

    problem = step.check(ctx)
    assert problem is not None and problem.message == "the cats are missing"
    assert problem.readme == "Cats"

    step.fix(ctx)

    assert step.check(ctx) is None
    assert [call.argv[0] for call in ctx.host.runner.calls] == ["fetch-cats"]
    assert "fetch-cats" in (ctx.checkout / ".demo" / "logs" / "setup.log").read_text()


def test_a_failing_tool_fails_the_fix_with_its_message(tmp_path):
    ctx = make(tmp_path)
    (tmp_path / "stub" / "fetch-cats.fails").touch()

    with pytest.raises(StepFailed, match="fetch-cats failed with exit status 3: no network"):
        ctx.demo.steps[0].fix(ctx)


def test_the_whole_demo_runs_its_setup_on_the_fake_board(tmp_path):
    fake = FakeBoard()
    ctx = make(tmp_path, fake)

    code = ctx.demo.run(["setup", "--check", "--board", f"sima@{BOARD_ADDRESS}"], host=ctx.host)

    assert code == 1  # the cats are missing: setup --check changes nothing
    assert "missing   cats: the cats are missing [README.md, Requirements: Cats]" in (
        ctx.host.stdout.getvalue()
    )
