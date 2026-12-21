"""A demo's own commands: `./demo.py TOOL [ARG]...`.

A `Tool` is a function the demo adds to its command line next to the verbs. The library parses
its `--setup`, `--board` and `--set` (`cli.parse`), lists it in `--help` and maps what it returns
or raises to an exit code (`demo._Session.tool`).
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING

from sima_demo.cli import VERBS
from sima_demo.context import Context, Host
from sima_demo.settings import LocalConfig

if TYPE_CHECKING:
    from sima_demo.demo import Demo

TOOL_NAME = re.compile(r"[a-z][a-z0-9]*(-[a-z0-9]+)*")
TOOL_NAME_MAX = 32
INDENT = "  "


class ToolContext:
    """What a tool runs with.

    `demo`, `host` and `checkout` (the demo's folder); `settings` (read-only): the demo's
    defaults, `demo.local.toml`, the ones `up` recorded while the demo is up, `SIMA_DEMO_<KEY>`
    and `--set`, checked together as `setup` and `up` check them; `local`: `demo.local.toml`
    (`local.tables` holds the demo's own tables); `is_up`: the checkout has an up record.

    `context()` is the board context the verbs would use, made on first call and the same after:
    while up and without `--setup` and `--board`, the one `up` recorded; otherwise as `up`
    resolves it, and while up another setup or board than the running one is refused. A tool that
    never calls it resolves no board. `is_up`, `settings` and the record `context()` follows are
    as they were when the tool started. `verb_args()` are the `--setup`, `--board` and `--set`
    options of this command line, for a tool that runs `./demo.py setup`, `up` or `selftest`
    itself; `down`, `status` and `logs` take none (they act on what `up` recorded).

    A tool takes no checkout lock: the verbs it runs take theirs.
    """

    def __init__(
        self,
        demo: Demo,
        host: Host,
        settings: Mapping[str, str],
        local: LocalConfig,
        *,
        is_up: bool,
        verb_args: Sequence[str],
        make_context: Callable[[], Context],
    ):
        self.demo = demo
        self.host = host
        self.settings: Mapping[str, str] = MappingProxyType(dict(settings))
        self.local = local
        self.is_up = is_up
        self._verb_args = list(verb_args)
        self._make_context = make_context
        self._context: Context | None = None

    @property
    def checkout(self) -> Path:
        return self.host.checkout

    def say(self, text: str) -> None:
        self.host.say(text)

    def warn(self, text: str) -> None:
        self.host.warn(text)

    def verb_args(self) -> list[str]:
        """The `--setup`, `--board` and `--set` options as given, in order, each as `--x V`: for
        the command line of `setup`, `up` or `selftest` (`down`, `status` and `logs` take none)."""
        return list(self._verb_args)

    def context(self) -> Context:
        """The board context of this run (see the class); errors are the verbs' (exit 2 for a
        board or setup that cannot be resolved or that is not the running one)."""
        if self._context is None:
            self._context = self._make_context()
        return self._context


@dataclass(frozen=True)
class Tool:
    """One command of a demo: `./demo.py NAME [ARG]...` calls `run(context, args)`, which
    returns the exit code (0-255).

    `summary` is the one line `--help` shows, `usage` the arguments after the name
    (`"NAME [--seconds N]"`)."""

    name: str
    run: Callable[[ToolContext, list[str]], int]
    summary: str
    usage: str = ""


def check_tools(tools: Sequence[Tool]) -> tuple[Tool, ...]:
    """`tools` when each is a Tool with a name of its own that no verb has (ValueError else)."""
    if isinstance(tools, Tool) or isinstance(tools, str):
        raise ValueError(f"tools is a list of Tool, not {tools!r}")
    tools = tuple(tools)  # a generator is read once: checked and kept the same
    names: set[str] = set()
    for tool in tools:
        if not isinstance(tool, Tool):
            raise ValueError(f"a demo's tool is a Tool, not {tool!r}")
        name = tool.name
        if not (isinstance(name, str) and len(name) <= TOOL_NAME_MAX and TOOL_NAME.fullmatch(name)):
            raise ValueError(
                f"the tool name {name!r} is not a command name (a-z, 0-9 and single '-', "
                f"starting with a letter, at most {TOOL_NAME_MAX} characters)"
            )
        if name in VERBS or name == "help":
            raise ValueError(f"the tool name {name!r} is one of the library's commands")
        if name in names:
            raise ValueError(f"the demo has two tools named {name}")
        names.add(name)
        if not callable(tool.run):
            raise ValueError(f"the tool {name} has no function to run: {tool.run!r}")
    return tools


def help_lines(tools: Sequence[Tool]) -> str:
    """The `--help` section of the demo's tools, in declaration order; empty without tools."""
    if not tools:
        return ""
    lines = ["", "Tools of this demo:"]
    for tool in tools:
        lines.append(f"{INDENT}./demo.py {tool.name} {tool.usage}".rstrip())
        lines.append(f"{INDENT * 4}{tool.summary}")
    return "\n".join(lines) + "\n"
