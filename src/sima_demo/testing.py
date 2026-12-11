"""What a demo needs to test its own steps without a board.

- `FakeBoard`: a `Runner` that records every command and serves canned results; nothing is run.
- `stub_executables`: scripts under a folder, for the host tools a step runs (`sima-cli`, `curl`),
  on a PATH of their own.
- `HostTools`: the host's runner for a test: ssh, rsync and bash go to the `FakeBoard`, every
  other tool runs its stub.
- `make_context`: a `Context` for a demo in a temporary checkout, wired to these.

```python
def test_cats_fix(tmp_path):
    environ = stub_executables(tmp_path / "stub", {"fetch-cats": "#!/bin/sh\ntouch cats.txt\n"})
    ctx = make_context(demo, tmp_path / "checkout", environ=environ)
    ...
```
"""

from __future__ import annotations

import io
import os
import shlex
import shutil
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from sima_demo.boards import Board
from sima_demo.context import Context, Host
from sima_demo.demo import Demo
from sima_demo.remote import Completed, run_process

__all__ = [
    "BOARD_ADDRESS",
    "UNREACHABLE",
    "Call",
    "FakeBoard",
    "HostTools",
    "make_context",
    "stub_executables",
]

BOARD_ADDRESS = "192.0.2.10"  # a documentation address (RFC 5737)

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


@dataclass
class HostTools:
    """The host's runner for a test: ssh, rsync and bash go to the fake board, every other tool
    runs for real, which with `stub_executables`' PATH is its stub. Calls of the other tools are
    recorded in `calls` with their stdin."""

    fake: FakeBoard
    environ: Mapping[str, str]
    calls: list[Call] = field(default_factory=list)

    def __call__(
        self,
        argv: Sequence[str],
        *,
        input: bytes | None = None,
        cwd: Path | None = None,
        env: Mapping[str, str] | None = None,
    ) -> Completed:
        if argv[0] in ("ssh", "rsync", "bash"):
            return self.fake(argv, input=input, cwd=cwd, env=env)
        self.calls.append(Call(list(argv), input, cwd, env))
        return run_process(argv, input=input, cwd=cwd, env=self.environ if env is None else env)


def stub_executables(folder: Path, scripts: Mapping[str, str]) -> dict[str, str]:
    """Write each script (name to full text, shebang included) as an executable into
    `folder/bin`; returns an environment (`PATH` with only that folder and the system's, `HOME`
    the folder) to give `make_context`."""
    bin_dir = folder / "bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    for name, text in scripts.items():
        (bin_dir / name).write_text(text)
        (bin_dir / name).chmod(0o755)
    return {"PATH": f"{bin_dir}:/usr/bin:/bin", "HOME": str(folder)}


def make_context(
    demo: Demo,
    checkout: Path,
    *,
    board: Board | None = None,
    fake: FakeBoard | None = None,
    environ: Mapping[str, str] | None = None,
    settings: Mapping[str, str] | None = None,
    fetch: Callable[[str], str] | None = None,
) -> Context:
    """A `Context` for `demo` in the folder `checkout` (made when missing) and a board played by
    `fake` (a new FakeBoard by default).

    Host time stands still and `sleep` returns at once; deletes happen only inside `checkout`.
    Output goes to `ctx.host.stdout` and `.stderr` (StringIO); `ctx.host.runner.calls` lists the
    host tools run. The board's answers are `fake`'s rules (`fake.on(...)`).
    """
    checkout.mkdir(parents=True, exist_ok=True)
    fake = fake if fake is not None else FakeBoard()
    environ = {"PATH": "/usr/bin:/bin", "HOME": str(checkout)} if environ is None else environ

    def remove(path: str) -> None:
        inside = Path(path).is_relative_to(checkout) and Path(path) != checkout
        assert inside, f"a test deletes only inside its checkout, not {path}"
        if os.path.isdir(path) and not os.path.islink(path):
            shutil.rmtree(path)
        else:
            os.unlink(path)

    def no_fetch(url: str) -> str:
        raise OSError(f"no answer for {url} (give make_context a fetch)")

    host = Host(
        environ=environ,
        runner=HostTools(fake, environ),
        fetch=fetch or no_fetch,
        clock=lambda: 0.0,
        sleep=lambda seconds: None,
        remover=remove,
        checkout=checkout,
        stdout=io.StringIO(),
        stderr=io.StringIO(),
    )
    return Context(demo, host, board or Board(host=BOARD_ADDRESS), settings or {})
