"""A demo-style test of one custom step with `sima_demo.testing`: no board, a stubbed host tool."""

import os
import subprocess
import sys
import threading
from pathlib import Path

import pytest

from sima_demo import Demo, StepFailed
from sima_demo.boards import Board
from sima_demo.demo import DockerUnavailable
from sima_demo.remote import Completed
from sima_demo.safety import UnsafeDelete
from sima_demo.testing import (
    BOARD_ADDRESS,
    Call,
    CheckoutRemover,
    Clock,
    FakeBoard,
    make_context,
    stub_executables,
)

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


def test_host_time_moves_only_when_the_code_sleeps(tmp_path):
    ctx = make(tmp_path)
    before = ctx.host.clock()
    assert ctx.host.clock() == before
    ctx.host.sleep(5)
    assert ctx.host.clock() == before + 5


@pytest.mark.parametrize(
    "inside", ["..", "../elsewhere", ".demo/../../elsewhere", "", ".", ".demo/.."]
)
def test_the_test_remover_refuses_paths_that_leave_the_checkout(tmp_path, inside):
    remover = CheckoutRemover(tmp_path / "checkout")
    with pytest.raises(UnsafeDelete, match="a test deletes only inside its checkout"):
        remover.check(f"{tmp_path / 'checkout'}/{inside}")
    assert remover.removed == []


def test_the_test_remover_refuses_a_path_through_a_symlink_out_of_the_checkout(tmp_path):
    (tmp_path / "checkout").mkdir()
    (tmp_path / "elsewhere").mkdir()
    (tmp_path / "checkout" / "link").symlink_to(tmp_path / "elsewhere")
    remover = CheckoutRemover(tmp_path / "checkout")
    with pytest.raises(UnsafeDelete, match="a test deletes only inside its checkout"):
        remover.check(str(tmp_path / "checkout" / "link" / "file"))
    assert remover.check(str(tmp_path / "checkout" / "link")) == str(
        tmp_path / "checkout" / "link"
    )  # the link itself is inside: deleting it leaves its target alone
    assert remover.check(str(tmp_path / "checkout" / ".demo" / "x")) == str(
        tmp_path / "checkout" / ".demo" / "x"
    )


def test_up_and_down_of_an_app_that_never_answers_end_after_their_timeouts(tmp_path):
    def app_runs(call: Call) -> Completed:  # whatever up marked it with, and ignores TERM
        mark = call.text.split("DEMO_INSTANCE=")[1].split()[0]
        found = f"/proc/4242/environ:DEMO_INSTANCE={mark}\n/proc/4242/environ:DEMO_PART=app\n"
        return Completed(0, found, "")

    fake = FakeBoard()
    fake.on("SSH_CLIENT", stdout="192.0.2.2")  # where the board sees this host's ssh come from
    fake.on("grep -Hzx -e DEMO_INSTANCE=", respond=app_runs)
    ctx = make(tmp_path, fake)
    board = ["--board", f"sima@{BOARD_ADDRESS}"]

    assert ctx.demo.run(["up", *board], host=ctx.host) == 5
    assert ctx.demo.run(["down"], host=ctx.host) == 1

    errors = ctx.host.stderr.getvalue()
    assert f"the demo gave no result in {ctx.demo.up_timeout_s} s" in errors
    assert "could not make sure the app stopped (processes 4242" in errors
    assert ctx.host.clock.slept >= ctx.demo.up_timeout_s + ctx.demo.stop_timeout_s


def test_the_test_context_of_a_demo_with_an_https_page_has_no_page_either(tmp_path):
    demo = Demo("cat-demo", "cat_app", steps=[], page_cert=".demo/tls/cert.pem")
    ctx = make_context(demo, tmp_path / "checkout")
    assert ctx.page_health("1-2-3") == "none"


def test_the_test_context_has_the_demos_board_app(tmp_path):
    ctx = make(tmp_path)
    assert (ctx.checkout / "board" / "cat_app" / "__main__.py").is_file()


def test_the_test_context_is_the_demos_first_role_on_the_test_board(tmp_path):
    assert make(tmp_path).boards == {"board": Board(host=BOARD_ADDRESS)}
    demo = Demo("cat-demo", "cat_app", steps=[], roles=("stage0", "stage1"))
    lab = Board(host="lab")
    ctx = make_context(demo, tmp_path / "staged", board=lab)
    assert (ctx.role, ctx.board, ctx.boards, ctx.setup) == ("stage0", lab, {"stage0": lab}, None)


def test_the_test_context_has_the_demos_settings_with_the_ones_given(tmp_path):
    demo = Demo("cat-demo", "cat_app", steps=[], settings={"cats": "3", "dogs": "0"})
    ctx = make_context(demo, tmp_path / "checkout", settings={"dogs": "1"})
    assert ctx.settings == {"cats": "3", "dogs": "1"}


def test_the_test_remover_refuses_also_when_python_drops_asserts(tmp_path):
    """`python -O` strips asserts: the refusal must not be one. Only `check` runs, on a string."""
    code = (
        "import sys\n"
        "from pathlib import Path\n"
        "from sima_demo.safety import UnsafeDelete\n"
        "from sima_demo.testing import CheckoutRemover\n"
        "checkout = Path(sys.argv[1])\n"
        "try:\n"
        "    CheckoutRemover(checkout).check(f'{checkout}/../elsewhere')\n"
        "except UnsafeDelete:\n"
        "    print('refused')\n"
        "else:\n"
        "    print('accepted')\n"
    )
    done = subprocess.run(
        [sys.executable, "-O", "-c", code, str(tmp_path / "checkout")],
        capture_output=True,
        text=True,
        check=True,
    )
    assert done.stdout == "refused\n"


def key_step(ctx):
    key = ctx.checkout / "tls" / "key.pem"
    key.parent.mkdir(parents=True, exist_ok=True)
    key.write_text("key")
    ctx.give_to_board(key)
    return key


def test_the_test_host_is_no_root_so_give_to_board_changes_nothing(tmp_path):
    fake = FakeBoard()
    ctx = make(tmp_path, fake)
    key_step(ctx)
    assert ctx.host.chown.given == [] and fake.remote_commands == []


def test_a_test_host_made_root_records_what_give_to_board_gives_and_changes_no_owner(tmp_path):
    fake = FakeBoard()
    fake.on("id -u", stdout="1000\n1000\n")
    ctx = make(tmp_path, fake)
    ctx.host.euid = lambda: 0
    key = key_step(ctx)
    assert ctx.host.chown.given == [(str(key), 1000, 1000)]
    assert key.stat().st_uid == os.geteuid()


def test_a_step_that_raises_docker_unavailable_exits_6(tmp_path):
    demo = Demo("cat-demo", "cat_app", steps=[])

    @demo.step("docker", readme="Docker", fixable=False).check
    def docker_usable(ctx):
        raise DockerUnavailable("Docker is not usable: start it, then run ./demo.py again")

    ctx = make_context(demo, tmp_path / "checkout")

    code = ctx.demo.run(["setup", "--check", "--board", f"sima@{BOARD_ADDRESS}"], host=ctx.host)

    assert code == 6
    assert "demo.py: Docker is not usable" in ctx.host.stderr.getvalue()


def test_clock_moves_by_each_sleep_also_across_threads():
    clock = Clock(100)
    assert clock() == 100

    def worker() -> None:
        clock()
        clock.sleep(5)

    thread = threading.Thread(target=worker)
    thread.start()
    thread.join()
    clock.sleep(1)
    assert (clock(), clock.slept) == (106, 6)


def test_clock_loses_no_sleep_of_threads_sleeping_at_once():
    clock = Clock(0)
    sleepers = [
        threading.Thread(target=lambda: [clock.sleep(1) for _ in range(1000)]) for _ in range(8)
    ]
    for thread in sleepers:
        thread.start()
    for thread in sleepers:
        thread.join()
    assert (clock(), clock.slept) == (8000, 8000)
