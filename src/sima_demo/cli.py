"""The command line of a demo's `./demo.py`, and the `sima-demo` command.

`parse` turns a demo's arguments into `Args` or raises UsageError; `Demo.main` runs the verb.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass

LOG_PARTS = ("app", "setup")

USAGE = """\
Usage: ./demo.py setup [--check] [--board BOARD] [--set KEY=VALUE]...
       ./demo.py up    [--board BOARD] [--set KEY=VALUE]...
       ./demo.py down
       ./demo.py status
       ./demo.py logs  [app|setup]

  setup    The one-time work and the checks of what the demo needs (the board, its Neat, Insight,
           the video source, the model, the page). Running it again does only what is missing.
           --check changes nothing: it lists what is missing or wrong, with the README section
           that says more, and exits 0 when all is ready.
  up       Runs setup when something is missing, starts the demo on the board, waits until its
           first results arrive and prints the page's address. Up again changes nothing while the
           demo runs as it was started (settings given with --set stay until down); a demo that
           died, or whose copied checkout changed, or for which a setting was given another
           value, is started again. Up on another board than the running one is refused: down
           first.
  down     Stops what up started, also after a crash or a Ctrl-C of up. Nothing up is no error.
  status   One line per part (OK, STARTING, FAILING or DOWN) and the page's address. Exit 0 when
           all OK.
  logs     The last lines of a part's log (default app; DEMO_LOG_LINES=200 for more).

  --board BOARD    Where the demo runs: a board named in ~/.config/sima-demo/boards.toml,
                   user@address[:port] or an ssh host (default: the board the SDK is paired
                   with). down, status and logs act on the board up used.
  --set KEY=VALUE  Overrides one of the demo's settings for this run (as SIMA_DEMO_<KEY> does).

Exit codes: 0 done, 1 failed or not ready (the message says why and what to do), 2 usage or
configuration error, 4 a board does not answer, 5 the demo did not come up, 6 Docker is not usable.
"""

EXIT_OK = 0
EXIT_FAILED = 1
EXIT_USAGE = 2
EXIT_UNREACHABLE = 4
EXIT_NOT_UP = 5
EXIT_DOCKER = 6

VERBS = ("setup", "up", "down", "status", "logs")
TAKES_BOARD = ("setup", "up")
TAKES_SETTINGS = ("setup", "up")


class UsageError(Exception):
    """The command line is wrong; the message says how."""


@dataclass(frozen=True)
class Args:
    verb: str
    check: bool = False
    board: str | None = None
    part: str = "app"
    settings: tuple[tuple[str, str], ...] = ()


def _option(arg: str, rest: list[str], name: str) -> str:
    """The value of `--name VALUE` or `--name=VALUE`, taken off `rest` in the first form."""
    if arg.startswith(f"{name}="):
        return arg.removeprefix(f"{name}=")
    if not rest:
        raise UsageError(f"{name} needs a value")
    return rest.pop(0)


def parse(argv: list[str]) -> Args | None:
    """The verb and its options; None when help is asked for."""
    if not argv:
        raise UsageError("no command")
    verb, rest = argv[0], list(argv[1:])
    if verb in ("-h", "--help", "help"):
        return None
    if verb not in VERBS:
        raise UsageError(f"unknown command: {verb}")
    check, board, part, settings = False, None, "app", []
    while rest:
        arg = rest.pop(0)
        if arg == "--board" or arg.startswith("--board="):
            if verb not in TAKES_BOARD:
                raise UsageError(f"{verb} takes no --board: it acts on the board up used")
            board = _option(arg, rest, "--board")
        elif arg == "--set" or arg.startswith("--set="):
            if verb not in TAKES_SETTINGS:
                raise UsageError(f"{verb} takes no --set")
            key, equals, value = _option(arg, rest, "--set").partition("=")
            if not equals or not key:
                raise UsageError("--set needs KEY=VALUE")
            settings.append((key, value))
        elif arg == "--check":
            if verb != "setup":
                raise UsageError("only setup takes --check")
            check = True
        elif verb == "logs" and arg in LOG_PARTS:
            part = arg
        elif verb == "logs" and not arg.startswith("-"):
            raise UsageError(f"no such log: {arg} ({', '.join(LOG_PARTS)})")
        else:
            raise UsageError(f"unknown argument: {arg}")
    return Args(verb, check=check, board=board, part=part, settings=tuple(settings))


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
