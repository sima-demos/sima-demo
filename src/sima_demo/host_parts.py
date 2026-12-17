"""Parts on the host: a `Command` runs through the host's bash like on a board, a `Container` is a
Docker container the library names and labels.

Docker is only ever called with an argv list, never through a shell: what a demo gives (an
environment value with `;` or a newline, a mount path) stays one argument. A container is
`<demo>-<part>`; its labels say which `up` started it and with which configuration, so `up`
replaces it when the fingerprint changes and `status` and `selftest` read it back.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING

from sima_demo.context import demo_code
from sima_demo.errors import DockerUnavailable
from sima_demo.names import PART_NAME
from sima_demo.parts import (
    ENV_NAME,
    HOST_USER,
    Container,
    Part,
    check_command,
    check_image,
    check_mounts,
)
from sima_demo.remote import DEMO_NAME, CommandFailed, Completed
from sima_demo.state import check_instance
from sima_demo.steps import StepFailed

if TYPE_CHECKING:
    from sima_demo.context import Context, Host

__all__ = [
    "DEMO_LABEL",
    "FINGERPRINT_LABEL",
    "INSTANCE_LABEL",
    "ContainerState",
    "HostShell",
    "container_logs",
    "container_name",
    "container_state",
    "docker_available",
    "image_id",
    "image_label",
    "refuse_foreign",
    "rendered_container",
    "start_container",
    "stop_container",
]

DEMO_LABEL = "sima-demo.demo"  # the demo that made a container: only its own are stopped
INSTANCE_LABEL = "sima-demo.instance"
FINGERPRINT_LABEL = "sima-demo.fingerprint"
# What the docker client itself reads: a container's env cannot set these, which would change
# the client (its daemon, its libraries) instead of the container. The list is partial: the
# client reads more (a proxy, a config folder). It is a list, not a closed door, because the
# alternative, `--env-file`, cannot carry a value with a newline.
CLIENT_ENV_PREFIXES = ("DOCKER_", "LD_")
# What the client reads too but a container's env may set, since they are no secrets: their
# values go on the command line (`-e NAME=value`) and the client keeps its own.
LITERAL_ENV = ("HOME", "PATH")
NO_SUCH_IMAGE = "No such image"
NO_VALUE = "<no value>"  # what a Go template prints for a key the map does not have
LABEL_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
NO_SUCH = "No such container"  # what Docker says of a name it does not know
CONTAINER_ID = re.compile(r"[0-9a-f]{64}")


def _last_line(text: str) -> str:
    """The last line Docker said of an error, without the "Run 'docker run --help'" it adds."""
    lines = [
        line.strip()
        for line in text.splitlines()
        if line.strip() and not line.startswith("Run 'docker ")
    ]
    return lines[-1] if lines else "no output"


class HostShell:
    """This host as the `Shell` of `parts`: `run(cmd)` is `bash -c cmd` through the host's
    runner, so `start_command`, `part_pids` and `stop_part` act on the host as they do on a
    board. A failure with `check` raises CommandFailed, as `Remote.run` does."""

    def __init__(self, host: Host):
        self._host = host

    def run(self, cmd: str, *, check: bool = True, input: bytes | None = None) -> Completed:
        result = self._host.runner(["bash", "-c", cmd], input=input, env=dict(self._host.environ))
        if check and result.returncode != 0:
            raise CommandFailed(
                f"`{cmd[:80]}` on this host failed with exit status {result.returncode}: "
                f"{_last_line(result.stderr)}",
                result.returncode,
            )
        return result


# --- Docker ---------------------------------------------------------------------------------------


def _docker(
    ctx: Context,
    *args: str,
    input: bytes | None = None,
    container_env: Mapping[str, str] | None = None,
) -> Completed:
    """`docker <args>` on the host: an argv, no shell, so no argument is read as more than one.
    `container_env` is added to the docker client's environment, for `-e NAME` to forward."""
    environment = {**ctx.host.environ, **(container_env or {})}
    return ctx.host.runner(["docker", *args], input=input, env=environment)


def docker_available(ctx: Context) -> None:
    """Raise DockerUnavailable (exit 6) unless `docker` is installed and its daemon answers this
    user; the message ends with the last line Docker (or the shell) said."""
    result = _docker(ctx, "info", "--format", "{{.ServerVersion}}")
    if result.returncode != 0:
        raise DockerUnavailable(
            f"Docker is not usable on this host ({_last_line(result.stderr)}): install it, start "
            "its daemon and let this user run docker, then run this again"
        )


def container_name(demo: str, part: str) -> str:
    """The name of `part`'s container: `<demo>-<part>`. It always has a '-', so Docker never
    reads it as the start of a container id."""
    if not (isinstance(demo, str) and DEMO_NAME.fullmatch(demo)):
        raise ValueError(f"{demo!r} is not a demo name")
    if not (isinstance(part, str) and PART_NAME.fullmatch(part)):
        raise ValueError(f"{part!r} is not a part name")
    return f"{demo}-{part}"


def rendered_container(
    ctx: Context, part: Part
) -> tuple[str, tuple[str, ...], tuple[tuple[str, str, bool], ...]]:
    """The container part `part`'s image, command and mounts, rendered for this context and
    checked now that they are known."""
    run = part.run
    if not isinstance(run, Container):
        raise ValueError(f"the part {part.name} is not a container")
    with demo_code(f"part {part.name}'s image, command or mounts"):
        image = run.image(ctx) if callable(run.image) else run.image
        command = run.command(ctx) if callable(run.command) else run.command
        mounts = run.mounts(ctx) if callable(run.mounts) else run.mounts
    try:
        return check_image(image), check_command(command), check_mounts(mounts)
    except ValueError as error:
        raise StepFailed(f"the part {part.name}: {error}") from error


def image_id(ctx: Context, part: Part, image: str) -> str:
    """The id of the image `image` that `part` runs, as this host has it; StepFailed when the
    host does not have it (a demo's setup builds or pulls its images)."""
    result = _docker(ctx, "image", "inspect", "--format", "{{.Id}}", check_image(image))
    found = result.stdout.strip()
    if result.returncode != 0 or not found or not found.isprintable():
        raise StepFailed(
            f"the part {part.name}'s image {image} is not on this host "
            f"({_last_line(result.stderr)}): ./demo.py setup builds or pulls it"
        )
    return found


def image_label(ctx: Context, image: str, label: str) -> str | None:
    """The value of the label `label` of the image `image` on this host ("" when it has no such
    label), None when the host does not have the image; StepFailed when Docker fails otherwise.
    `label` is a plain label name: it goes into a Go template."""
    if not LABEL_NAME.fullmatch(label):
        raise ValueError(f"{label!r} is not a plain label name")
    template = f'{{{{ index .Config.Labels "{label}" }}}}'
    result = _docker(ctx, "image", "inspect", "--format", template, check_image(image))
    if result.returncode != 0:
        if NO_SUCH_IMAGE in result.stderr:
            return None
        raise StepFailed(f"docker could not inspect the image {image}: {_last_line(result.stderr)}")
    value = result.stdout.strip()
    return "" if value == NO_VALUE else value


def container_arguments(
    ctx: Context, part: Part, instance: str, fingerprint: str, env: Mapping[str, str]
) -> list[str]:
    """The arguments of `docker run` for the container part `part`: its image, command and
    mounts as `rendered_container` has them. The environment gets names only (`-e NAME`, the
    value in the client's environment), but `HOME` and `PATH` with their values
    (`-e NAME=value`)."""
    run = part.run
    image, command, mounts = rendered_container(ctx, part)
    name = container_name(ctx.demo.name, part.name)
    for key, value in env.items():  # no message below shows a value
        if not (isinstance(key, str) and ENV_NAME.fullmatch(key)):
            raise StepFailed(f"the part {part.name}'s env has {key!r}, which is no variable name")
        if key.startswith(CLIENT_ENV_PREFIXES):
            raise StepFailed(
                f"the part {part.name}'s env sets {key}, which the docker client reads itself: "
                "give the container this value under another name"
            )
        if not (isinstance(value, str) and "\0" not in value):
            raise StepFailed(f"the part {part.name}'s env value of {key} is not text without NUL")
    arguments = [
        "run",
        "-d",
        "--name",
        name,
        "--label",
        f"{DEMO_LABEL}={ctx.demo.name}",
        "--label",
        f"{INSTANCE_LABEL}={check_instance(instance)}",
        "--label",
        f"{FINGERPRINT_LABEL}={_label(fingerprint)}",
        "--network",
        run.network,
    ]
    if run.ipc is not None:
        arguments += ["--ipc", run.ipc]
    if run.user is not None:
        user = f"{ctx.host.euid()}:{ctx.host.egid()}" if run.user == HOST_USER else run.user
        arguments += ["--user", user]
    for source, target, read_only in mounts:
        arguments += ["-v", f"{source}:{target}{':ro' if read_only else ''}"]
    for key, value in env.items():  # the name only: the value is in the client's environment
        arguments += ["-e", f"{key}={value}" if key in LITERAL_ENV else key]
    return [*arguments, image, *command]


def _label(value: str) -> str:
    if not (isinstance(value, str) and value and value.isprintable() and "\0" not in value):
        raise ValueError(f"a label value is printable text, not {value!r}")
    return value


def start_container(
    ctx: Context, part: Part, instance: str, fingerprint: str, env: Mapping[str, str]
) -> None:
    """Start `part`'s container, detached, named `<demo>-<part>` and labelled with the demo,
    `instance` and `fingerprint`. `env` is the demo's and the part's variables: the argv has
    their names (`-e NAME`), the docker client's environment their values, so no value shows in
    `ps`; only `HOME` and `PATH`, no secrets, are given with their values. A container of that
    name must not exist (`stop_container` first); a failure of `docker run` raises StepFailed
    with the last line Docker said."""
    arguments = container_arguments(ctx, part, instance, fingerprint, env)
    forwarded = {key: value for key, value in env.items() if key not in LITERAL_ENV}
    result = _docker(ctx, *arguments, container_env=forwarded)
    if result.returncode != 0:
        raise StepFailed(
            f"docker could not start the part {part.name}: {_last_line(result.stderr)}"
        )


@dataclass(frozen=True)
class ContainerState:
    running: bool
    instance: str | None  # the up that started it (its label)
    fingerprint: str | None  # the configuration it was started with (its label)
    restarts: int  # how often Docker restarted it by itself
    id: str  # the container's id, which changes when it is made anew
    image: str  # the id of the image it runs (not its name: a tag can move)
    demo: str | None = None  # the demo that made it (its label)


def container_state(ctx: Context, part: str) -> ContainerState | None:
    """What Docker says of `part`'s container (`<demo>-<part>`), or None when there is none.
    A container of that name that this demo did not start is reported as it is (`demo`)."""
    name = container_name(ctx.demo.name, part)
    result = _docker(ctx, "inspect", "--type", "container", name)
    if result.returncode != 0:
        if NO_SUCH in result.stderr:
            return None
        raise StepFailed(f"docker inspect {name} failed: {_last_line(result.stderr)}")
    try:
        [info] = json.loads(result.stdout)
        labels = info["Config"].get("Labels") or {}
        if not CONTAINER_ID.fullmatch(str(info["Id"])):
            raise ValueError("the container's id is not 64 hex digits")
        return ContainerState(
            running=bool(info["State"]["Running"]),
            instance=labels.get(INSTANCE_LABEL),
            fingerprint=labels.get(FINGERPRINT_LABEL),
            restarts=int(info["RestartCount"]),
            id=str(info["Id"]),
            image=str(info["Image"]),
            demo=labels.get(DEMO_LABEL),
        )
    except (ValueError, KeyError, TypeError, AttributeError) as error:
        raise StepFailed(
            f"docker inspect {name} answered with something else than a container: "
            f"{result.stdout.strip()[:200]!r}"
        ) from error


def refuse_foreign(ctx: Context, part: str, state: ContainerState | None) -> None:
    """StepFailed when `state`, the container of `part`'s name, is not this demo's (it has no
    label of this demo): the library leaves it alone."""
    if state is not None and state.demo != ctx.demo.name:
        raise StepFailed(
            f"a container named {container_name(ctx.demo.name, part)} exists that this demo did "
            "not start: remove or rename it"
        )


def stop_container(ctx: Context, part: str, wait_s: float) -> None:
    """Stop `part`'s container (`docker stop -t <wait_s>`) and remove it (`docker rm -f`); one
    that is not there is fine. A container of that name that this demo did not start (it has no
    label of this demo) is left alone: StepFailed. Any other failure raises StepFailed too. Both
    act on the id the check found, so a container made under the name since is never touched."""
    if isinstance(wait_s, bool) or not isinstance(wait_s, int | float) or not 0 <= wait_s < 1e6:
        raise ValueError(f"the wait is a number of seconds, not {wait_s!r}")
    name = container_name(ctx.demo.name, part)
    state = container_state(ctx, part)
    if state is None:
        return
    refuse_foreign(ctx, part, state)
    for arguments in (("stop", "-t", str(math.ceil(wait_s)), state.id), ("rm", "-f", state.id)):
        result = _docker(ctx, *arguments)
        if result.returncode != 0 and NO_SUCH not in result.stderr:
            raise StepFailed(f"docker {arguments[0]} {name} failed: {_last_line(result.stderr)}")


# `docker logs --timestamps`: RFC 3339 with the fraction's trailing zeros dropped, then a space.
TIMESTAMP = re.compile(r"(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d)(?:\.(\d+))?Z ")


def container_logs(ctx: Context, part: str, lines: int) -> str:
    """The last `lines` lines of `part`'s container's output, its two streams in the order they
    were written: Docker hands them over apart, so they are merged by their timestamps (which
    are then dropped)."""
    if isinstance(lines, bool) or not isinstance(lines, int) or lines < 1:
        raise ValueError(f"the number of lines is a whole number above 0, not {lines!r}")
    name = container_name(ctx.demo.name, part)
    result = _docker(ctx, "logs", "--timestamps", "--tail", str(lines), name)
    if result.returncode != 0:
        raise StepFailed(f"docker logs {name} failed: {_last_line(result.stderr)}")
    entries: list[tuple[tuple[str, str], int, str]] = []
    for stream, text in enumerate((result.stdout, result.stderr)):
        key = ("", "")
        for line in text.splitlines():
            if match := TIMESTAMP.match(line):
                key, line = (match[1], (match[2] or "").ljust(9, "0")), line[match.end() :]
            entries.append((key, stream, line))  # a line without a stamp follows the one before
    return "".join(f"{line}\n" for _, _, line in sorted(entries, key=lambda e: e[:2]))
