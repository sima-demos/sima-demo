"""The command line of a demo's `./demo.py`, and the `sima-demo` command.

`parse` turns a demo's arguments into `Args` or raises UsageError; `Demo.main` runs the verb.
"""

from __future__ import annotations

import math
import sys
from collections.abc import Collection
from dataclasses import dataclass

from sima_demo.names import NAME

USAGE = """\
Usage: ./demo.py setup [--check] [--only STEP[,STEP]] [--setup SETUP] [--board [ROLE=]BOARD]...
                       [--set KEY=VALUE]... [--install-key-with-default-login]
       ./demo.py setup --stop [--setup SETUP] [--board [ROLE=]BOARD]... [--set KEY=VALUE]...
       ./demo.py up    [--setup SETUP] [--board [ROLE=]BOARD]... [--set KEY=VALUE]...
                       [--install-key-with-default-login]
       ./demo.py down
       ./demo.py status
       ./demo.py logs  [PART|setup]
       ./demo.py selftest [--duration S] [--setup SETUP] [--board [ROLE=]BOARD]...
                          [--set KEY=VALUE]...

  setup    The one-time work and the checks of what the demo needs (the board, its Neat, Insight,
           the video source, the model, the page). Running it again does only what is missing.
           It stops at the first step whose fix failed, or whose problem is a gate's (baseline,
           pairing), and lists the steps after it as NOT RUN (exit 1). --check changes nothing:
           it lists what is missing or wrong, with the README section that says more, and exits
           0 when all is ready. Optional steps run only with --only (--check lists them as
           SKIPPED). --stop stops the demo's long commands running on its boards (a build
           setup started there, which runs on without setup): INT, then TERM after 10 s, then
           KILL after 5 s; the next setup starts them again. A setup following one in this
           checkout is left with Ctrl-C first (the command runs on).
  up       Runs setup when something is missing, starts the demo's parts in order on the host
           and the boards, each once the one before is ready, and prints the page's address. Up
           again changes nothing while the demo runs as it was started (settings given with --set
           stay until down); a part that died, or whose copied checkout, settings or
           configuration changed, is stopped and started again in its place, and the other parts
           keep running. When a part does not come up, up stops the parts it started. Up on
           another board or setup than the running one is refused: down first.
  down     Stops what up started, the last part first, also after a crash or a Ctrl-C of up.
           Nothing up is no error.
  status   One line per part (OK, STARTING, FAILING or DOWN, and its restarts) and per node it
           watches, the lines of the demo's status parts (one may print several), and the page's
           address. Exit 0 when every part (or node) passes: its state,
           the first word of its status line, is OK.
  logs     The last lines of a part's log (default the first part; DEMO_LOG_LINES=200 for more),
           or setup's.
  selftest Runs up, then measures for --duration seconds (default 60): the demo's own checks,
           and that every part stayed up (restarts within its limit, its nodes ready at the
           end). Prints a table of results and PASS or FAIL, writes .demo/selftest.json and
           leaves the demo running. Exit 0 on pass, 1 on fail; when up fails, up's exit code.
           While the demo is up, it runs on the setup and boards up used; --setup and --board
           are taken as up takes them, so others than the running ones are refused.

  --only STEP[,STEP]  setup: runs exactly those steps, optional ones included.
  --setup SETUP    One of the setups in the demo's setups.toml: which board each of its roles
                   runs on (default: setup in demo.local.toml, else the file's default).
  --board BOARD    Where the demo runs: a board named in ~/.config/sima-demo/boards.toml or the
                   demo's boards.toml, user@address[:port], an IPv6 address as user@2001:db8::7
                   or user@[2001:db8::7]:port, or an ssh host (default: the setup's board, else
                   the board the SDK is paired with). ROLE=BOARD for one role of a demo with
                   several; it wins over the setup's board for that role. down, status and logs
                   act on the boards up used, and so does selftest without --setup and --board
                   while the demo is up.
  --set KEY=VALUE  Overrides one of the demo's settings for this run (as SIMA_DEMO_<KEY> does).
  --duration S     selftest: how long it measures, in seconds.
  --install-key-with-default-login
                   setup and up: a board that does not take this machine's ssh key (a new
                   DevKit) gets it, with one login as its factory user (sima) and factory
                   password; ssh-keygen makes a key first when this machine has none. Every other
                   ssh call uses the key alone, never a password.

Exit codes: 0 done, 1 failed or not ready (the message says why and what to do), 2 usage or
configuration error, 4 a board does not answer, 5 the demo did not come up, 6 Docker is not usable.
"""

EXIT_OK = 0
EXIT_FAILED = 1
EXIT_USAGE = 2
EXIT_UNREACHABLE = 4
EXIT_NOT_UP = 5
EXIT_DOCKER = 6

VERBS = ("setup", "up", "down", "status", "logs", "selftest")
TAKES_BOARD = ("setup", "up", "selftest")
TAKES_SETUP = ("setup", "up", "selftest")
TAKES_SETTINGS = ("setup", "up", "selftest")


class UsageError(Exception):
    """The command line is wrong; the message says how."""


@dataclass(frozen=True)
class Args:
    verb: str
    check: bool = False
    setup: str | None = None
    boards: tuple[tuple[str | None, str], ...] = ()  # each --board: (its role or None, the board)
    part: str | None = None  # logs: the part (or setup) whose log; None: the first part's
    settings: tuple[tuple[str, str], ...] = ()
    only: tuple[str, ...] = ()  # setup --only: exactly these steps; empty: all but the optional
    duration: float | None = None  # selftest --duration; None: its default
    stop: bool = False  # setup --stop: stop the demo's long commands on its boards
    install_key: bool = False  # --install-key-with-default-login (setup, up)
    tool_args: tuple[str, ...] = ()  # a tool's arguments: all but the library's own options
    tool_options: tuple[
        str, ...
    ] = ()  # a tool's --setup, --board, --set as given: flag, value, ...


def _option(arg: str, rest: list[str], name: str) -> str:
    """The value of `--name VALUE` or `--name=VALUE`, taken off `rest` in the first form."""
    if arg.startswith(f"{name}="):
        return arg.removeprefix(f"{name}=")
    if not rest:
        raise UsageError(f"{name} needs a value")
    return rest.pop(0)


def _board_arg(text: str) -> tuple[str | None, str]:
    """`--board`'s value as (role, board): `ROLE=BOARD` when the part before the first `=` is a
    role's name, else (None, the whole value), so `user@host` is never split."""
    role, equals, board = text.partition("=")
    if not (equals and NAME.fullmatch(role)):
        return None, text
    if not board:
        raise UsageError(f"--board {text} names no board")
    return role, board


def _duration(text: str) -> float:
    """`--duration`'s value: seconds, a finite number above 0."""
    try:
        seconds = float(text)
    except ValueError:
        seconds = math.nan
    if not (math.isfinite(seconds) and seconds > 0):
        raise UsageError(f"--duration {text} is not a number of seconds above 0")
    return seconds


def _parse_tool(tool: str, rest: list[str]) -> Args:
    """A demo's tool: the library takes `--setup`, `--board` and `--set` before a `--`, wherever
    they stand; every other argument goes to the tool in order, and so does everything after
    `--` (which itself is dropped)."""
    setup, boards, settings, tool_args, options = None, [], [], [], []
    while rest:
        arg = rest.pop(0)
        if arg == "--":
            tool_args.extend(rest)
            break
        if arg == "--board" or arg.startswith("--board="):
            value = _option(arg, rest, "--board")
            boards.append(_board_arg(value))
            options += ["--board", value]
        elif arg == "--setup" or arg.startswith("--setup="):
            setup = _option(arg, rest, "--setup")
            options += ["--setup", setup]
        elif arg == "--set" or arg.startswith("--set="):
            value = _option(arg, rest, "--set")
            settings.append(_setting_arg(value))
            options += ["--set", value]
        else:
            tool_args.append(arg)
    return Args(
        tool,
        setup=setup,
        boards=tuple(boards),
        settings=tuple(settings),
        tool_args=tuple(tool_args),
        tool_options=tuple(options),
    )


def _setting_arg(text: str) -> tuple[str, str]:
    """`--set`'s value as (key, value)."""
    key, equals, value = text.partition("=")
    if not equals or not key:
        raise UsageError("--set needs KEY=VALUE")
    return key, value


def parse(argv: list[str], tools: Collection[str] = ()) -> Args | None:
    """The verb (or one of the demo's `tools`) and its options; None when help is asked for."""
    if not argv:
        raise UsageError("no command")
    verb, rest = argv[0], list(argv[1:])
    if verb in ("-h", "--help", "help"):
        return None
    if verb in tools:
        return _parse_tool(verb, rest)
    if verb not in VERBS:
        raise UsageError(f"unknown command: {verb}")
    check, setup, boards, part, settings, only, duration = False, None, [], None, [], [], None
    stop = install_key = False
    while rest:
        arg = rest.pop(0)
        if arg == "--board" or arg.startswith("--board="):
            if verb not in TAKES_BOARD:
                raise UsageError(f"{verb} takes no --board: it acts on the boards up used")
            boards.append(_board_arg(_option(arg, rest, "--board")))
        elif arg == "--setup" or arg.startswith("--setup="):
            if verb not in TAKES_SETUP:
                raise UsageError(f"{verb} takes no --setup: it acts on the setup up used")
            setup = _option(arg, rest, "--setup")
        elif arg == "--set" or arg.startswith("--set="):
            if verb not in TAKES_SETTINGS:
                raise UsageError(f"{verb} takes no --set")
            settings.append(_setting_arg(_option(arg, rest, "--set")))
        elif arg == "--only" or arg.startswith("--only="):
            if verb != "setup":
                raise UsageError("only setup takes --only")
            names = [name for name in _option(arg, rest, "--only").split(",") if name]
            if not names:
                raise UsageError("--only needs step names")
            only.extend(names)
        elif arg == "--duration" or arg.startswith("--duration="):
            if verb != "selftest":
                raise UsageError("only selftest takes --duration")
            duration = _duration(_option(arg, rest, "--duration"))
        elif arg == "--check":
            if verb != "setup":
                raise UsageError("only setup takes --check")
            check = True
        elif arg == "--stop":
            if verb != "setup":
                raise UsageError("only setup takes --stop")
            stop = True
        elif arg == "--install-key-with-default-login":
            if verb not in ("setup", "up"):
                raise UsageError("only setup and up take --install-key-with-default-login")
            install_key = True
        elif verb == "logs" and part is None and not arg.startswith("-"):
            part = arg  # the demo knows its parts: it checks the name
        else:
            raise UsageError(f"unknown argument: {arg}")
    if stop and (check or only):
        raise UsageError("setup --stop takes no --check or --only: it runs no step")
    if install_key and (check or stop):
        raise UsageError(
            "setup --check and --stop take no --install-key-with-default-login: they fix nothing"
        )
    return Args(
        verb,
        check=check,
        setup=setup,
        boards=tuple(boards),
        part=part,
        settings=tuple(settings),
        only=tuple(only),
        duration=duration,
        stop=stop,
        install_key=install_key,
    )


def main(argv: list[str] | None = None) -> None:
    """The `sima-demo` command: a demo runs through its own `./demo.py`."""
    from sima_demo import __version__

    argv = sys.argv[1:] if argv is None else argv
    if argv in (["--version"], ["-V"]):
        print(f"sima-demo {__version__}")
        raise SystemExit(0)
    print(
        f"sima-demo {__version__}: a demo runs through its ./demo.py; ./demo.py --help in the "
        "demo's checkout lists its commands",
        file=sys.stdout if argv in (["--help"], ["-h"]) else sys.stderr,
    )
    raise SystemExit(0 if argv in (["--help"], ["-h"]) else 2)
