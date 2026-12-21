"""What a demo needs to test its own steps without a board.

- `FakeBoard`: a `Runner` that records every command and serves canned results; nothing is run.
- `stub_executables`: scripts under a folder, for the host tools a step runs (`sima-cli`, `curl`),
  on a PATH of their own.
- `FakeDocker`: plays `docker` on the host: keeps containers and their labels, records its calls;
  no test talks to a real daemon.
- `HostTools`: the host's runner for a test: ssh, rsync and bash go to the `FakeBoard`, docker to
  the `FakeDocker`, every other tool runs its stub.
- `Clock`: host time that moves only when the code sleeps.
- `CheckoutRemover`: the host's remover for a test, which deletes only inside the checkout.
- `OwnerRecorder`: the host's chown for a test, which records what `give_to_board` gives and
  changes no owner.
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
import itertools
import json
import os
import re
import shlex
import shutil
import tarfile
import threading
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import BinaryIO

from sima_demo.boards import Board
from sima_demo.context import Context, Host
from sima_demo.demo import CHECKOUT_MARKER, Demo
from sima_demo.remote import SCRIPT_COMMAND, SCRIPT_END, SCRIPT_START, Completed, run_process
from sima_demo.safety import UnsafeDelete
from sima_demo.settings import LocalConfig
from sima_demo.state import Fetch, UpRecord
from sima_demo.tools import ToolContext

__all__ = [
    "BOARD_ADDRESS",
    "UNREACHABLE",
    "Call",
    "CheckoutRemover",
    "Clock",
    "FakeBoard",
    "FakeContainer",
    "FakeDocker",
    "HostTools",
    "OwnerRecorder",
    "make_context",
    "make_tool_context",
    "stub_executables",
]

BOARD_ADDRESS = "192.0.2.10"  # a documentation address (RFC 5737)

TEST_EUID = 1000  # make_context's host user: no root, so give_to_board changes nothing
TEST_EGID = 1001
NO_SUCH_CONTAINER = "Error response from daemon: No such container: "

UNREACHABLE = Completed(255, "", "ssh: connect to host board port 22: No route to host\n")


@dataclass(frozen=True)
class Call:
    argv: list[str]
    input: bytes | None
    cwd: Path | None = None
    env: Mapping[str, str] | None = None

    @property
    def script(self) -> str | None:
        """The script this call runs on the board, when it is `Remote.run_script`'s (`ssh ...
        -- target bash -s`, the script on its stdin)."""
        if self.argv[:1] != ["ssh"] or self.argv[-1] != SCRIPT_COMMAND or self.input is None:
            return None
        text = self.input.decode("utf-8", errors="replace")
        if not (text.startswith(SCRIPT_START) and text.endswith(SCRIPT_END)):
            return None
        return text.removeprefix(SCRIPT_START).removesuffix(SCRIPT_END)

    @property
    def remote(self) -> str | None:
        """The command sent to the board, when this call is `ssh ... -- target command`: for
        `Remote.run_script`'s, the script."""
        if self.argv[:1] == ["ssh"] and "--" in self.argv:
            return self.argv[-1] if self.script is None else self.script
        return None

    @property
    def text(self) -> str:
        return self.remote if self.remote is not None else shlex.join(self.argv)


@dataclass
class FakeBoard:
    """Plays the host's tools and the board; `on()` sets what a command returns.

    A call's text is the command sent to the board: for a script (`Remote.run_script`), the
    script, so rules and `remote_commands` see it like any command.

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
    if tool == "ssh" and "-G" in call.argv:
        return False  # ssh only says what its config sets
    if tool in ("ssh", "rsync"):
        return "--version" not in call.argv
    return tool == "bash" and "ssh " in call.text


@dataclass
class FakeContainer:
    """A container of the `FakeDocker`: what `docker run` was given (`arguments`, from `run`
    on) and what Docker would say of it."""

    name: str
    id: str
    labels: dict[str, str]
    arguments: list[str]
    running: bool = True
    restarts: int = 0
    image: str = "sha256:" + "0" * 64
    output: list[tuple[str, str, str]] = field(default_factory=list)  # (stream, stamp, line)
    env: dict[str, str] = field(default_factory=dict)  # `-e NAME` read from the client's env


# `docker image inspect --format` asking for one label: Go template text, key in quotes
LABEL_TEMPLATE = re.compile(r'\{\{ index \.Config\.Labels "([^"{}\\]+)" \}\}')


@dataclass
class FakeDocker:
    """Plays `docker` on the host for `HostTools`: `run -d`, `inspect`, `image inspect` (an
    id, or a label), `build`, `stop`, `rm -f`, `logs`, `info`, `save`, `load -i` and `tag`,
    with the containers it was told to run and the images it has (`images`, name to id; a test
    adds them). `calls` has every argv (without `docker`).
    `missing` plays a host without docker (exit 127); `daemon_error` one whose daemon does not
    answer; a test changes a container's `running` and `restarts` directly and gives it output
    with `say`. `save IMAGE` writes a small archive as Docker lays it out (`manifest.json`, the
    image's config with its labels as a blob, a layer) to the `stdout` it is given (the runner's
    binary standard output), `load -i` reads one (gzip or not) and
    names the image it loaded; `load_labels` makes a load give the image other labels than the
    archive's (another file under the name). Its answers and error texts are those of Docker
    29."""

    missing: bool = False
    daemon_error: str | None = None
    calls: list[list[str]] = field(default_factory=list)
    envs: list[Mapping[str, str] | None] = field(default_factory=list)  # each call's client env
    containers: dict[str, FakeContainer] = field(default_factory=dict)
    images: dict[str, str] = field(default_factory=dict)
    image_labels: dict[str, dict[str, str]] = field(default_factory=dict)  # image name to labels
    build_error: str | None = None  # `docker build` fails with this on stderr
    build_output: str = ""  # what `docker build` says on stderr (BuildKit's `#N ...` lines)
    save_error: str | None = None  # `docker save` fails with this on stderr
    load_labels: dict[str, str] | None = None  # a loaded image's labels, instead of the archive's
    _ids: itertools.count = field(default_factory=itertools.count)

    def __call__(
        self,
        argv: Sequence[str],
        *,
        input: bytes | None = None,
        cwd: Path | None = None,
        env: Mapping[str, str] | None = None,
        stdout: BinaryIO | None = None,
    ) -> Completed:
        arguments = list(argv[1:])
        self.calls.append(arguments)
        self.envs.append(env)
        if self.missing:
            return Completed(127, "", "docker: command not found\n")
        if self.daemon_error is not None:
            return Completed(1, "", f"{self.daemon_error}\n")
        match arguments:
            case ["info", *_]:
                return Completed(0, "27.0.0\n", "")
            case ["run", "-d", "--name", name, *rest]:
                return self._run(name, rest, env or {})
            case ["inspect", "--type", "container", name]:
                return self._inspect(name)
            case ["image", "inspect", "--format", "{{.Id}}", image]:
                if image not in self.images:
                    return Completed(1, "", f"Error response from daemon: No such image: {image}\n")
                return Completed(0, self.images[image] + "\n", "")
            case ["image", "inspect", "--format", template, image] if (
                label := LABEL_TEMPLATE.fullmatch(template)
            ):
                if image not in self.images:
                    return Completed(1, "", f"Error response from daemon: No such image: {image}\n")
                return Completed(0, self.image_labels.get(image, {}).get(label[1], "") + "\n", "")
            case ["build", *rest]:
                return self._build(rest)
            case ["stop", "-t", seconds, name] if seconds.isdigit():
                return self._stop(name)
            case ["rm", "-f", name]:
                return self._remove(name)
            case ["logs", "--timestamps", "--tail", count, name] if count.isdigit():
                return self._logs(name, int(count))
            case ["save", image]:
                return self._save(stdout, image)
            case ["load", "-i", path]:
                return self._load(Path(path))
            case ["tag", source, target]:
                if source not in self.images:
                    return Completed(
                        1, "", f"Error response from daemon: No such image: {source}\n"
                    )
                self.images[target] = self.images[source]
                self.image_labels[target] = dict(self.image_labels.get(source, {}))
                return Completed(0, "", "")
        return Completed(125, "", f"unknown docker command: {shlex.join(arguments)}\n")

    def _build(self, rest: list[str]) -> Completed:
        """`docker build`: the image `-t` names, with the `--label`s, is there afterwards (each
        option it is given takes one value; the last argument is the context)."""
        if self.build_error is not None:
            return Completed(1, "", f"{self.build_error}\n")
        labels, tags = {}, []
        for flag, value in zip(rest, rest[1:], strict=False):
            if flag == "--label":
                key, _, label = value.partition("=")
                labels[key] = label
            elif flag == "-t":
                tags.append(value)
        for tag in tags:
            self.images[tag] = f"sha256:{next(self._ids):064x}"
            self.image_labels[tag] = labels
        return Completed(0, "Successfully built\n", self.build_output)

    def _save(self, sink: BinaryIO | None, image: str) -> Completed:
        """`docker save`: the image's archive to `sink`, laid out as Docker's (a manifest naming
        the config blob, which holds the labels, and a layer)."""
        if sink is None:
            return Completed(
                1, "", "cowardly refusing to save to a terminal. Use the -o flag or redirect\n"
            )
        if self.save_error is not None:
            return Completed(1, "", f"{self.save_error}\n")
        if image not in self.images:
            return Completed(
                1, "", f"Error response from daemon: reference does not exist: {image}\n"
            )
        digest = self.images[image].removeprefix("sha256:")
        config = json.dumps({"config": {"Labels": self.image_labels.get(image, {})}}).encode()
        manifest = [{"Config": f"blobs/sha256/{digest}", "RepoTags": [image], "Layers": []}]
        members = {
            "blobs/sha256/" + "1" * 64: b"layer contents, not JSON",
            f"blobs/sha256/{digest}": config,
            "manifest.json": json.dumps(manifest).encode(),
        }
        with tarfile.open(fileobj=sink, mode="w|") as archive:
            for name, data in members.items():
                info = tarfile.TarInfo(name)
                info.size = len(data)
                archive.addfile(info, io.BytesIO(data))
        return Completed(0, "", "")

    def _load(self, path: Path) -> Completed:
        """`docker load -i`: the image of the archive `path` (as `_save` writes it, compressed or
        not) under its name, which it says."""
        try:
            with tarfile.open(path, "r:*") as archive:
                [entry] = json.load(archive.extractfile("manifest.json"))
                config = json.load(archive.extractfile(entry["Config"]))
        except (OSError, tarfile.TarError, KeyError, ValueError):
            return Completed(1, "", "Error response from daemon: unexpected EOF\n")
        [image] = entry["RepoTags"]
        self.images[image] = "sha256:" + entry["Config"].rsplit("/", 1)[1]
        labels = config["config"]["Labels"]
        self.image_labels[image] = dict(labels if self.load_labels is None else self.load_labels)
        return Completed(0, f"Loaded image: {image}\n", "")

    def _run(self, name: str, rest: list[str], env: Mapping[str, str]) -> Completed:
        if name in self.containers:
            return Completed(
                125,
                "",
                f'docker: Error response from daemon: Conflict. The container name "/{name}" is '
                f'already in use by container "{self.containers[name].id}". You have to remove '
                "(or rename) that container to be able to reuse that name.\n\n"
                "Run 'docker run --help' for more information\n",
            )
        labels = {}
        for flag, value in zip(rest, rest[1:], strict=False):
            if flag == "--label":
                key, _, label = value.partition("=")
                labels[key] = label
        forwarded = {}  # as the docker CLI does: NAME=value as given, NAME from its environment
        for flag, value in zip(rest, rest[1:], strict=False):
            if flag == "-e":
                key, given, literal = value.partition("=")
                if given:
                    forwarded[key] = literal
                elif key in env:
                    forwarded[key] = env[key]
        image = self._image(rest)
        self.containers[name] = FakeContainer(
            name,
            f"{next(self._ids):064x}",
            labels,
            ["run", "-d", "--name", name, *rest],
            env=forwarded,
            **({"image": self.images[image]} if image in self.images else {}),
        )
        return Completed(0, self.containers[name].id + "\n", "")

    @staticmethod
    def _image(rest: list[str]) -> str | None:
        """The image of `docker run`'s arguments after its name: the first that is neither an
        option nor an option's value (every option it is given takes one)."""
        arguments = iter(rest)
        for argument in arguments:
            if not argument.startswith("-"):
                return argument
            next(arguments, None)
        return None

    def _named(self, name_or_id: str) -> str | None:
        """The name of the container `name_or_id` names, as Docker finds it by name or id."""
        if name_or_id in self.containers:
            return name_or_id
        return next((c.name for c in self.containers.values() if c.id == name_or_id), None)

    def _stop(self, name_or_id: str) -> Completed:
        name = self._named(name_or_id)
        if name is None:
            return Completed(1, "", f"{NO_SUCH_CONTAINER}{name_or_id}\n")
        self.containers[name].running = False
        return Completed(0, name_or_id + "\n", "")

    def _remove(self, name_or_id: str) -> Completed:
        name = self._named(name_or_id)
        if name is None:  # `rm -f` says so, and succeeds
            return Completed(0, "", f"{NO_SUCH_CONTAINER}{name_or_id}\n")
        del self.containers[name]
        return Completed(0, name_or_id + "\n", "")

    def say(self, name: str, line: str, *, stream: str = "out", stamp: str | None = None) -> None:
        """The container `name` wrote `line` to `stream` (`out` or `err`); `stamp` is the
        timestamp Docker gives it (default: one second after the line before)."""
        container = self.containers[name]
        stamp = stamp or f"2026-01-01T00:00:{len(container.output):02d}.000000000Z"
        container.output.append((stream, stamp, line))

    def _inspect(self, name: str) -> Completed:
        if name not in self.containers:
            return Completed(1, "[]\n", f"{NO_SUCH_CONTAINER}{name}\n")
        container = self.containers[name]
        info = {
            "Id": container.id,
            "Image": container.image,
            "State": {"Running": container.running},
            "RestartCount": container.restarts,
            "Config": {"Labels": container.labels},
        }
        return Completed(0, json.dumps([info]), "")

    def _logs(self, name: str, count: int) -> Completed:
        """`docker logs --timestamps --tail`: the last lines of both streams, each stream on its
        own file descriptor."""
        if name not in self.containers:
            return Completed(1, "", f"{NO_SUCH_CONTAINER}{name}\n")
        shown = self.containers[name].output[-count:]
        streams = {
            stream: "".join(f"{stamp} {line}\n" for kind, stamp, line in shown if kind == stream)
            for stream in ("out", "err")
        }
        return Completed(0, streams["out"], streams["err"])


@dataclass
class HostTools:
    """The host's runner for a test: ssh, rsync and bash go to the fake board, docker to the
    fake docker, every other tool runs for real, which with `stub_executables`' PATH is its stub.
    Calls of the other tools are recorded in `calls` with their stdin. With `on_line`, a real
    tool's lines reach it as they come, the fakes' once they answered (standard output first);
    with `stdout`, a real tool's and the fake board's standard output is written to it, and the
    fake docker writes there what it would (`save`)."""

    fake: FakeBoard
    environ: Mapping[str, str]
    calls: list[Call] = field(default_factory=list)
    docker: FakeDocker = field(default_factory=FakeDocker)

    def __call__(
        self,
        argv: Sequence[str],
        *,
        input: bytes | None = None,
        cwd: Path | None = None,
        env: Mapping[str, str] | None = None,
        on_line: Callable[[str], None] | None = None,
        stdout: BinaryIO | None = None,
    ) -> Completed:
        if argv[0] not in ("ssh", "rsync", "bash", "docker"):
            self.calls.append(Call(list(argv), input, cwd, env))
            environment = self.environ if env is None else env
            streams = {} if stdout is None else {"stdout": stdout}
            return run_process(
                argv, input=input, cwd=cwd, env=environment, on_line=on_line, **streams
            )
        if argv[0] == "docker" and stdout is not None:
            result = self.docker(argv, input=input, cwd=cwd, env=env, stdout=stdout)
        else:
            fake = self.docker if argv[0] == "docker" else self.fake
            result = fake(argv, input=input, cwd=cwd, env=env)
            if stdout is not None:  # the fake board's answer, written as a real tool's would be
                stdout.write(result.stdout.encode())
                result = Completed(result.returncode, "", result.stderr)
        if on_line is not None:
            for line in [*result.stdout.splitlines(), *result.stderr.splitlines()]:
                on_line(line)
        return result


class Clock:
    """Host time that passes only when the code sleeps: `clock` for `Host.clock`, `sleep` for
    `Host.sleep`. A wait with a timeout ends after its timeout without taking real time. Every
    sleep moves it on by its length, from any thread (a lock keeps two from losing one); `slept`
    adds them up."""

    def __init__(self, now: float = 1000.0):
        self._lock = threading.Lock()
        self.now = now
        self.slept = 0.0

    def __call__(self) -> float:
        with self._lock:
            return self.now

    def sleep(self, seconds: float) -> None:
        with self._lock:
            self.now += seconds
            self.slept += seconds


@dataclass
class CheckoutRemover:
    """The host's remover for a test: deletes a path only strictly inside `checkout` (`check`,
    which raises UnsafeDelete otherwise) and records each path it deleted in `removed`."""

    checkout: Path
    removed: list[str] = field(default_factory=list)

    def check(self, path: str) -> str:
        """`path`, when it is strictly inside the checkout: absolute, without `..`, and inside
        once the folders above it are resolved (a symlink in them may lead out; the last part
        may be a symlink, which a delete removes without following)."""
        refused = UnsafeDelete(
            f"a test deletes only inside its checkout ({self.checkout}), not {path!r}"
        )
        if not (isinstance(path, str) and os.path.isabs(path)) or ".." in path.split("/"):
            raise refused
        parent, name = os.path.split(os.path.normpath(path))
        resolved = Path(os.path.realpath(parent)) / name
        root = Path(os.path.realpath(self.checkout))
        if not name or resolved == root or not resolved.is_relative_to(root):
            raise refused
        return path

    def __call__(self, path: str) -> None:
        self.check(path)
        self.removed.append(path)
        if os.path.isdir(path) and not os.path.islink(path):
            shutil.rmtree(path)
        else:
            os.unlink(path)


@dataclass
class OwnerRecorder:
    """The host's chown for a test: records each path `give_to_board` gives, with the board
    user's ids, in `given`; changes no owner."""

    given: list[tuple[str, int, int]] = field(default_factory=list)

    def __call__(self, path: str, uid: int, gid: int) -> None:
        self.given.append((path, uid, gid))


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
    fetch: Fetch | None = None,
    docker: FakeDocker | None = None,
) -> Context:
    """A `Context` for `demo`'s first role in the folder `checkout`, on `board` (by default one at
    BOARD_ADDRESS) played by `fake` (a new FakeBoard by default); no setup. The checkout and its
    `board/<module>/__main__.py` of each of its board apps (`demo.py` for a demo without one) are
    made when missing. The settings are the demo's, with `settings` overriding some.

    Host time moves only when the code sleeps (`Clock`), so a wait ends after its timeout at
    once; deletes happen only inside `checkout` (`ctx.host.remover.removed` lists them). The host
    does not run as root, so `give_to_board` changes nothing; after `ctx.host.euid = lambda: 0`
    it records what it gives in `ctx.host.chown.given` and still changes no owner. Output
    goes to `ctx.host.stdout` and `.stderr` (StringIO); `ctx.host.runner.calls` lists the host
    tools run. The board's answers are `fake`'s rules (`fake.on(...)`). `fetch(url)` plays the
    page and Insight; for a demo with `page_cert` it is called as `fetch(url, cafile=<path>)`.
    `docker` (a new FakeDocker by default) plays the host's docker: `ctx.host.runner.docker`.
    """
    checkout.mkdir(parents=True, exist_ok=True)
    for module in demo.board_apps:
        app = checkout / "board" / module / "__main__.py"
        if not app.exists():  # what makes `checkout` the demo's for `demo.run`
            app.parent.mkdir(parents=True, exist_ok=True)
            app.write_text("# the demo's board app, as make_context leaves it\n")
    marker = checkout / CHECKOUT_MARKER
    if not demo.board_apps and not marker.exists():
        marker.write_text("# the demo, as make_context leaves it\n")
    fake = fake if fake is not None else FakeBoard()
    environ = {"PATH": "/usr/bin:/bin", "HOME": str(checkout)} if environ is None else environ
    clock = Clock()

    def no_fetch(url: str, **options: str) -> str:
        raise OSError(f"no answer for {url} (give make_context a fetch)")

    host = Host(
        environ=environ,
        runner=HostTools(fake, environ, docker=docker or FakeDocker()),
        fetch=fetch or no_fetch,
        clock=clock,
        sleep=clock.sleep,
        remover=CheckoutRemover(checkout),
        euid=lambda: TEST_EUID,
        egid=lambda: TEST_EGID,
        chown=OwnerRecorder(),
        checkout=checkout,
        stdout=io.StringIO(),
        stderr=io.StringIO(),
    )
    settings = {**demo.settings, **(settings or {})}
    return Context(demo, host, {demo.roles[0]: board or Board(host=BOARD_ADDRESS)}, settings)


def make_tool_context(
    demo: Demo,
    checkout: Path,
    *,
    settings: Mapping[str, str] | None = None,
    local: LocalConfig | None = None,
    up: UpRecord | None = None,
    context: Context | None = None,
) -> ToolContext:
    """A `ToolContext` for a test of one of `demo`'s tools, in the folder `checkout` (made as
    `make_context` makes it), with no `--setup`, `--board` or `--set`. `settings` override the
    demo's, `local` is `demo.local.toml`'s content (none by default), `up` a recorded up
    (`is_up` is whether there is one). `context` is what `ctx.context()` returns, e.g. one from
    `make_context` with a `FakeBoard`; by default the one `make_context` makes. Its host is the
    context's, so output and host tools are the fakes of `make_context`."""
    if context is None:
        context = make_context(demo, checkout)
    return ToolContext(
        demo,
        context.host,
        {**demo.settings, **(settings or {})},
        local or LocalConfig(None, {}, {}),
        is_up=up is not None,
        verb_args=[],
        make_context=lambda: context,
    )
