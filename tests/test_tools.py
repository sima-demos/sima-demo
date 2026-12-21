"""A demo's own commands: their names, their command line, `--help` and their exit codes."""

from __future__ import annotations

import io
from pathlib import Path

import pytest

from sima_demo import Demo, Host, StepFailed, Tool, ToolContext
from sima_demo.cli import USAGE, UsageError, parse
from sima_demo.remote import BoardUnreachable


def tool(name: str, run=None, summary: str = "does it", usage: str = "") -> Tool:
    return Tool(name, run or (lambda ctx, args: 0), summary, usage)


def demo_of(*tools: Tool) -> Demo:
    return Demo("demo-template", "tracker_demo", steps=[], tools=tools)


@pytest.mark.parametrize("name", ["board-run", "fetch-drives", "rec", "a1", "x" * 32])
def test_tool_name_accepted(name: str):
    assert demo_of(tool(name)).tools[0].name == name


@pytest.mark.parametrize(
    "name",
    ["Setup", "up", "help", "setup", "selftest", "a_b", "-x", "x-", "a--b", "1a", "", "x" * 33],
)
def test_tool_name_rules(name: str):
    with pytest.raises(ValueError, match="tool name"):
        demo_of(tool(name))


def test_tool_name_must_be_unique():
    with pytest.raises(ValueError, match="two tools named rec"):
        demo_of(tool("rec"), tool("rec"))


def test_tools_are_tools():
    with pytest.raises(ValueError, match="a Tool"):
        Demo("demo-template", "tracker_demo", steps=[], tools=["rec"])


def test_parse_tool_takes_library_options_anywhere():
    args = parse(
        ["rec", "NAME", "--setup", "s", "--seconds", "5", "--set=k=v", "--board", "r=b"], ["rec"]
    )
    assert args.verb == "rec"
    assert args.setup == "s"
    assert args.settings == (("k", "v"),)
    assert args.boards == (("r", "b"),)
    assert args.tool_args == ("NAME", "--seconds", "5")


def test_parse_tool_double_dash():
    args = parse(["rec", "--", "--setup", "x"], ["rec"])
    assert args.tool_args == ("--setup", "x")
    assert args.setup is None


def test_parse_tool_options_before_double_dash_still_count():
    args = parse(["rec", "--setup=s", "--", "--", "--set", "k"], ["rec"])
    assert (args.setup, args.settings, args.tool_args) == ("s", (), ("--", "--set", "k"))


def test_parse_tool_help_goes_to_tool():
    assert parse(["rec", "--help"], ["rec"]).tool_args == ("--help",)
    assert parse(["rec", "-h"], ["rec"]).tool_args == ("-h",)


def test_parse_tool_option_errors():
    with pytest.raises(UsageError, match="--setup needs a value"):
        parse(["rec", "--setup"], ["rec"])
    with pytest.raises(UsageError, match="--set needs KEY=VALUE"):
        parse(["rec", "--set", "k"], ["rec"])


def test_parse_unknown_first_word_stays_unknown():
    with pytest.raises(UsageError, match="unknown command: rec"):
        parse(["rec"])
    with pytest.raises(UsageError, match="unknown command: other"):
        parse(["other"], ["rec"])


class World:
    def __init__(self, tmp_path: Path):
        (tmp_path / "board" / "tracker_demo").mkdir(parents=True)
        (tmp_path / "board" / "tracker_demo" / "__main__.py").write_text("")
        self.checkout = tmp_path

    def run(self, demo: Demo, *args: str) -> tuple[int, str, str]:
        host = Host(checkout=self.checkout, stdout=io.StringIO(), stderr=io.StringIO())
        code = demo.run(list(args), host=host)
        return code, host.stdout.getvalue(), host.stderr.getvalue()


@pytest.fixture
def world(tmp_path: Path) -> World:
    return World(tmp_path)


def test_help_lists_tools(world: World):
    demo = demo_of(
        tool("rec", summary="Records a clip.", usage="NAME [--seconds N]"),
        tool("check", summary="Checks it."),
    )
    code, out, _ = world.run(demo, "--help")
    assert code == 0
    assert out == (
        USAGE
        + "\nTools of this demo:\n"
        + "  ./demo.py rec NAME [--seconds N]\n"
        + "        Records a clip.\n"
        + "  ./demo.py check\n"
        + "        Checks it.\n"
    )


def test_help_without_tools_is_usage_only(world: World):
    assert world.run(demo_of(), "--help")[1] == USAGE


def test_tool_runs_with_its_arguments_and_context(world: World):
    seen = []

    def run(ctx: ToolContext, args: list[str]) -> int:
        seen.append((ctx.checkout, ctx.host.checkout, args))
        return 0

    code, _, err = world.run(demo_of(tool("rec", run)), "rec", "a", "--set", "k=v", "--", "-h")
    assert (code, err) == (0, "")
    assert seen == [(world.checkout, world.checkout, ["a", "-h"])]


def test_tool_exit_codes(world: World):
    def exits(error_or_code):
        def run(ctx, args):
            if isinstance(error_or_code, Exception):
                raise error_or_code
            return error_or_code

        return world.run(demo_of(tool("rec", run)), "rec")

    assert exits(3)[0] == 3
    assert exits(0)[0] == 0
    code, _, err = exits(300)
    assert (code, err) == (1, "demo.py: the tool rec returned 300, not an exit code 0-255\n")
    assert exits(-1)[0] == 1
    assert exits(None)[0] == 1
    assert exits(True)[0] == 1
    code, _, err = exits(UsageError("bad"))
    assert (code, err) == (2, "demo.py: bad (./demo.py --help)\n")
    assert exits(BoardUnreachable("no answer"))[0] == 4
    assert exits(StepFailed("no network"))[1:] == ("", "demo.py: no network\n")
    assert exits(StepFailed("no network"))[0] == 1
    assert exits(OSError("disk full"))[1:] == ("", "demo.py: disk full\n")
    assert exits(OSError("disk full"))[0] == 1
    with pytest.raises(RuntimeError):
        exits(RuntimeError("bug"))
