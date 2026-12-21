"""A demo's own commands: `./demo.py TOOL [ARG]...`.

A `Tool` is a function the demo adds to its command line next to the verbs. The library parses
its `--setup`, `--board` and `--set` (`cli.parse`), lists it in `--help` and maps what it returns
or raises to an exit code (`demo._Session.tool`).
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from sima_demo.cli import VERBS
from sima_demo.context import Host

TOOL_NAME = re.compile(r"[a-z][a-z0-9]*(-[a-z0-9]+)*")
TOOL_NAME_MAX = 32
INDENT = "  "


@dataclass(frozen=True)
class ToolContext:
    """What a tool runs with: the host and the demo's checkout."""

    host: Host
    checkout: Path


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
    return tuple(tools)


def help_lines(tools: Sequence[Tool]) -> str:
    """The `--help` section of the demo's tools, in declaration order; empty without tools."""
    if not tools:
        return ""
    lines = ["", "Tools of this demo:"]
    for tool in tools:
        lines.append(f"{INDENT}./demo.py {tool.name} {tool.usage}".rstrip())
        lines.append(f"{INDENT * 4}{tool.summary}")
    return "\n".join(lines) + "\n"
