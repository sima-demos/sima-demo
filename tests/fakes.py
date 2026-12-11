"""A fake board for tests: a `Runner` that records every command and serves canned results.

Nothing is ever run. A call over ssh is matched by the command it sends to the board, any other
call (rsync, the tar pipeline, a host tool's version check) by its argv joined into one string.
"""

from __future__ import annotations

import shlex
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from sima_demo.remote import Completed

UNREACHABLE = Completed(255, "", "ssh: connect to host board port 22: No route to host\n")


@dataclass(frozen=True)
class Call:
    argv: list[str]
    input: bytes | None
    cwd: Path | None = None
    env: Mapping[str, str] | None = None

    @property
    def remote(self) -> str | None:
        """The command sent to the board, when this call is `ssh ... -- target command`."""
        if self.argv[:1] == ["ssh"] and "--" in self.argv:
            return self.argv[-1]
        return None

    @property
    def text(self) -> str:
        return self.remote if self.remote is not None else shlex.join(self.argv)


@dataclass
class FakeBoard:
    """Plays the host's tools and the board; `on()` sets what a command returns.

    The board's home is served for `printf %s "$HOME"`; an unreachable board answers every ssh,
    rsync and tar-over-ssh call with ssh's exit status 255. Anything else succeeds with no output
    unless a rule says otherwise; the rule added last wins. A rule's `respond` plays a board with
    state: it gets the call and returns the result.
    """

    home: str = "/home/sima"
    unreachable: bool = False
    calls: list[Call] = field(default_factory=list)
    _rules: list[tuple[str, Completed | BaseException | Callable[[Call], Completed]]] = field(
        default_factory=list
    )

    def on(
        self,
        text: str,
        *,
        returncode: int = 0,
        stdout: str = "",
        stderr: str = "",
        raises: BaseException | None = None,
        respond: Callable[[Call], Completed] | None = None,
    ) -> None:
        """Calls whose text contains `text` return this result (or raise `raises`, or return
        what `respond` returns for the call)."""
        self._rules.append((text, raises or respond or Completed(returncode, stdout, stderr)))

    def __call__(
        self,
        argv: Sequence[str],
        *,
        input: bytes | None = None,
        cwd: Path | None = None,
        env: Mapping[str, str] | None = None,
    ) -> Completed:
        call = Call(list(argv), input, cwd, env)
        self.calls.append(call)
        if self.unreachable and _reaches_board(call):
            return UNREACHABLE
        for text, result in reversed(self._rules):
            if text in call.text:
                if isinstance(result, BaseException):
                    raise result
                return result(call) if callable(result) else result
        if call.remote == 'printf %s "$HOME"':
            return Completed(0, self.home, "")
        return Completed(0, "", "")

    @property
    def remote_commands(self) -> list[str]:
        return [call.remote for call in self.calls if call.remote is not None]

    @property
    def host_commands(self) -> list[list[str]]:
        return [call.argv for call in self.calls if call.remote is None]


def _reaches_board(call: Call) -> bool:
    tool = call.argv[0]
    if tool in ("ssh", "rsync"):
        return "--version" not in call.argv
    return tool == "bash" and "ssh " in call.text
