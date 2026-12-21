"""A demo's own commands: their names, their command line, `--help` and their exit codes."""

from __future__ import annotations

import io
from pathlib import Path

import pytest

from sima_demo import Demo, Host, Setting, StepFailed, Tool, ToolContext
from sima_demo.boards import Board
from sima_demo.cli import USAGE, UsageError, parse
from sima_demo.context import Context
from sima_demo.remote import BoardUnreachable
from sima_demo.settings import LOCAL_FILE, LocalConfig
from sima_demo.state import BoardRecord, PartRecord, UpRecord, save_up
from sima_demo.testing import BOARD_ADDRESS, make_context, make_tool_context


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


def test_tools_from_a_generator_are_kept():
    demo = Demo("demo-template", "tracker_demo", steps=[], tools=(t for t in [tool("rec")]))
    assert [t.name for t in demo.tools] == ["rec"]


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


def test_no_command_prints_usage_with_the_tools(world: World):
    demo = demo_of(tool("rec", summary="Records a clip."))
    code, out, err = world.run(demo)
    assert (code, out) == (2, "")
    assert err == (
        USAGE
        + "\nTools of this demo:\n"
        + "  ./demo.py rec\n"
        + "        Records a clip.\n"
        + "demo.py: no command (./demo.py --help)\n"
    )


def test_help_without_tools_is_usage_only(world: World):
    assert world.run(demo_of(), "--help")[1] == USAGE


def test_tool_runs_with_its_arguments_and_context(world: World):
    seen = []

    def run(ctx: ToolContext, args: list[str]) -> int:
        seen.append((ctx.checkout, ctx.host.checkout, args))
        return 0

    code, _, err = world.run(demo_of(tool("rec", run)), "rec", "a", "--setup", "s", "--", "-h")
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


# --- the settings, the setup and the board context a tool gets ---------------------------

SETTINGS = {"fps": Setting("30", kind=int, min=1), "label": "plain"}


def tool_demo(run, **options) -> Demo:
    return Demo(
        "demo-template",
        "tracker_demo",
        steps=[],
        settings=SETTINGS,
        tools=[tool("rec", run)],
        **options,
    )


class ToolWorld:
    """A checkout and a host whose runner and pairing file show what a tool resolved."""

    def __init__(self, tmp_path: Path):
        self.checkout = tmp_path / "checkout"
        self.host = make_context(Demo("d", "tracker_demo", steps=[]), self.checkout).host
        self.state = self.checkout / ".demo"

    def run(self, demo: Demo, *args: str) -> tuple[int, str]:
        code = demo.run(["rec", *args], host=self.host)
        return code, self.host.stderr.getvalue()

    def up(self, **changes) -> UpRecord:
        board = Board(host="192.0.2.77", user="sima", name="running")
        record = UpRecord(
            instance="abc-123",
            setup=None,
            boards={
                "board": BoardRecord(
                    board=board,
                    mode="copy",
                    board_dir="/home/sima/sima-demo/app/checkout",
                    state_dir="/home/sima/sima-demo/app/state",
                    transport="rsync",
                    pushed=None,
                )
            },
            parts=[PartRecord("app", "board", fingerprint="f1")],
            started="2026-12-11T10:00:00+00:00",
            settings={"fps": "15"},
        )
        record = UpRecord(**{**record.__dict__, **changes})
        save_up(self.state / "up.json", record)
        return record


@pytest.fixture
def tool_world(tmp_path: Path) -> ToolWorld:
    return ToolWorld(tmp_path)


def seen_settings(into: list):
    def run(ctx: ToolContext, args: list[str]) -> int:
        into.append(dict(ctx.settings))
        return 0

    return run


def test_tool_settings_precedence(tool_world: ToolWorld):
    seen: list = []
    demo = tool_demo(seen_settings(seen))
    assert tool_world.run(demo)[0] == 0
    (tool_world.checkout / LOCAL_FILE).write_text('[settings]\nfps = "20"\nlabel = "local"\n')
    assert tool_world.run(demo)[0] == 0
    tool_world.host.environ = {**tool_world.host.environ, "SIMA_DEMO_FPS": "25"}
    assert tool_world.run(demo)[0] == 0
    assert tool_world.run(demo, "--set", "fps=40")[0] == 0
    assert seen == [
        {"fps": "30", "label": "plain"},
        {"fps": "20", "label": "local"},
        {"fps": "25", "label": "local"},
        {"fps": "40", "label": "local"},
    ]


def test_tool_settings_while_up_come_from_the_record(tool_world: ToolWorld):
    seen: list = []
    tool_world.up()
    assert tool_world.run(tool_demo(seen_settings(seen)))[0] == 0
    assert tool_world.run(tool_demo(seen_settings(seen)), "--set", "label=x")[0] == 0
    assert seen == [{"fps": "15", "label": "plain"}, {"fps": "15", "label": "x"}]


def test_tool_settings_are_read_only(tool_world: ToolWorld):
    def run(ctx: ToolContext, args: list[str]) -> int:
        with pytest.raises(TypeError):
            ctx.settings["fps"] = "1"  # type: ignore[index]
        return 0

    assert tool_world.run(tool_demo(run))[0] == 0


def test_tool_with_a_bad_or_removed_setting_is_exit_2_before_run(tool_world: ToolWorld):
    ran: list = []
    demo = tool_demo(lambda ctx, args: ran.append(1) or 0, removed={"old": "use fps"})
    code, err = tool_world.run(demo, "--set", "fps=0")
    assert (code, ran) == (2, [])
    assert "fps" in err
    (tool_world.checkout / LOCAL_FILE).write_text('[settings]\nold = "1"\n')
    code, err = tool_world.run(demo)
    assert (code, ran) == (2, [])
    assert "old" in err and "use fps" in err


def test_tool_runs_check_settings(tool_world: ToolWorld):
    demo = tool_demo(
        lambda ctx, args: 0, check_settings=lambda s: "no" if s["label"] == "bad" else None
    )
    assert tool_world.run(demo)[0] == 0
    code, err = tool_world.run(demo, "--set", "label=bad")
    assert (code, err.startswith("demo.py: the settings: no")) == (2, True)


def test_tool_without_board_needs_no_pairing(tool_world: ToolWorld):
    """No pairing file, no boards file, no setups.toml: nothing is resolved unless asked."""
    assert not tool_world.host.pairing_file.exists()
    code, err = tool_world.run(tool_demo(lambda ctx, args: 0))
    assert (code, err) == (0, "")
    assert tool_world.host.runner.calls == []


def test_tool_context_without_any_board_is_exit_2(tool_world: ToolWorld):
    code, err = tool_world.run(tool_demo(lambda ctx, args: ctx.context() and 0))
    assert code == 2
    assert err.startswith("demo.py: no board:")


def test_tool_context_while_up_is_recorded(tool_world: ToolWorld):
    record = tool_world.up()
    seen: list[Context] = []

    def run(ctx: ToolContext, args: list[str]) -> int:
        assert ctx.is_up
        seen.append(ctx.context())
        return 0

    assert tool_world.run(tool_demo(run), "--set", "label=x")[0] == 0
    [context] = seen
    layout = record.boards["board"].state_dir
    assert context.board.host == "192.0.2.77"
    assert context.state_dir == layout
    assert context.settings == {"fps": "15", "label": "x"}
    assert tool_world.host.runner.calls == []  # no board resolution, no board question


def test_tool_context_other_setup_while_up_refused(tool_world: ToolWorld):
    tool_world.up()
    ran: list = []
    demo = tool_demo(lambda ctx, args: ran.append(ctx.context()) or 0)
    code, err = tool_world.run(demo, "--board", "board=sima@192.0.2.88")
    assert (code, ran) == (2, [])
    assert err.startswith("demo.py: the demo is up on running (sima@192.0.2.77:22): ")
    assert "./demo.py down first" in err
    (tool_world.checkout / "setups.toml").write_text(
        '[setups.other]\nlabel = "x"\nroles = { board = "sima@192.0.2.77" }\n'
    )
    code, err = tool_world.run(demo, "--setup", "other")
    assert (code, ran) == (2, [])
    assert "the demo is up without a setup" in err or "./demo.py down first" in err
    assert tool_world.host.runner.calls == []


def test_tool_context_not_up_resolves_like_up(tool_world: ToolWorld):
    (tool_world.checkout / "setups.toml").write_text(
        '[setups.lab]\nlabel = "Lab"\nroles = { board = "sima@192.0.2.50" }\n'
    )
    seen: list[Context] = []

    def run(ctx: ToolContext, args: list[str]) -> int:
        assert not ctx.is_up
        seen.append(ctx.context())
        return 0

    assert tool_world.run(tool_demo(run), "--setup", "lab")[0] == 0
    assert tool_world.run(tool_demo(run), "--board", "board=sima@192.0.2.60")[0] == 0
    assert [(c.setup and c.setup.name, c.board.host) for c in seen] == [
        ("lab", "192.0.2.50"),
        (None, "192.0.2.60"),
    ]
    assert seen[0].settings == {"fps": "30", "label": "plain"}


def test_tool_context_cached(tool_world: ToolWorld):
    seen: list[Context] = []

    def run(ctx: ToolContext, args: list[str]) -> int:
        seen.extend([ctx.context(), ctx.context()])
        return 0

    assert tool_world.run(tool_demo(run), "--board", "sima@192.0.2.60")[0] == 0
    assert seen[0] is seen[1]


def test_verb_args_as_given(tool_world: ToolWorld):
    seen: list = []

    def run(ctx: ToolContext, args: list[str]) -> int:
        seen.append((ctx.verb_args(), args))
        return 0

    run_ok = tool_demo(run)
    assert tool_world.run(run_ok, "--board=r=b", "x", "--set", "fps=3", "--setup", "s")[0] == 0
    assert seen == [
        (["--board", "r=b", "--set", "fps=3", "--setup", "s"], ["x"]),
    ]
    assert tool_world.run(run_ok)[0] == 0
    assert seen[-1] == ([], [])


def test_make_tool_context(tmp_path: Path):
    demo = tool_demo(lambda ctx, args: 0)
    ctx = make_tool_context(demo, tmp_path / "checkout")
    assert isinstance(ctx, ToolContext)
    assert (ctx.demo, ctx.checkout, ctx.host.checkout) == (
        demo,
        tmp_path / "checkout",
        ctx.host.checkout,
    )
    assert dict(ctx.settings) == {"fps": "30", "label": "plain"}
    assert ctx.local == LocalConfig(None, {}, {})
    assert not ctx.is_up
    assert ctx.verb_args() == []
    assert ctx.context().board.host == BOARD_ADDRESS
    ctx.say("hello")
    ctx.warn("careful")
    assert ctx.host.stdout.getvalue() == "hello\n"
    assert ctx.host.stderr.getvalue() == "careful\n"

    own = make_context(demo, tmp_path / "other", board=Board(host="192.0.2.9"))
    given = make_tool_context(
        demo,
        tmp_path / "other",
        settings={"fps": "5"},
        local=LocalConfig("lab", {}, {"mine": {"a": 1}}),
        up=UpRecord("i", None, {}, [], "2026-12-11T10:00:00+00:00", {}),
        context=own,
    )
    assert dict(given.settings) == {"fps": "5", "label": "plain"}
    assert given.local.tables == {"mine": {"a": 1}}
    assert given.is_up
    assert given.context() is own
    assert given.host is own.host
