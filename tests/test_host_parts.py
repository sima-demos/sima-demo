"""Parts on the host: commands through bash, and Docker containers (always the fake)."""

from __future__ import annotations

import pytest

from sima_demo import HOST, Command, Container, Demo, Part, StepFailed, Stop
from sima_demo.context import Host
from sima_demo.demo import DockerUnavailable
from sima_demo.host_parts import (
    DEMO_LABEL,
    FINGERPRINT_LABEL,
    INSTANCE_LABEL,
    ContainerState,
    HostShell,
    container_logs,
    container_name,
    container_state,
    docker_available,
    start_container,
    stop_container,
)
from sima_demo.parts import part_pids, start_command, stop_part
from sima_demo.remote import CommandFailed, Completed, run_process
from sima_demo.state import StateError
from sima_demo.testing import Clock, FakeDocker, make_context

INSTANCE = "1700000000-42-7"


def host_demo(run, **options) -> Demo:
    return Demo("cats", parts=[Part("web", HOST, run, **options)], steps=[])


def container_context(tmp_path, run: Container, docker: FakeDocker | None = None):
    demo = host_demo(run)
    ctx = make_context(demo, tmp_path / "checkout", docker=docker)
    return ctx, demo.parts[0], ctx.host.runner.docker


def run_arguments(docker: FakeDocker) -> list[str]:
    [arguments] = [call for call in docker.calls if call[0] == "run"]
    return arguments


# --- a Command on the host ------------------------------------------------------------------------


def test_host_command_runs_through_bash_with_the_marks(tmp_path):
    demo = host_demo(Command("echo hi"))
    ctx = make_context(demo, tmp_path / "checkout")
    part = demo.parts[0]

    text = start_command(ctx, part, INSTANCE, {}, started="2026-12-15T10:00:00+01:00")
    ctx.host_shell.run(text)

    [call] = ctx.host.runner.fake.host_commands
    assert call == ["bash", "-c", text]
    assert f"DEMO_INSTANCE={INSTANCE}" in text and "DEMO_PART=web" in text
    assert f"{tmp_path / 'checkout'}/.demo/host" in text  # the host part's state folder


def test_host_part_pids_read_the_hosts_proc(tmp_path):
    ctx = make_context(host_demo(Command("serve")), tmp_path / "checkout")
    ctx.host.runner.fake.on(
        "/proc/[0-9]*/environ",
        stdout=f"/proc/7/environ:DEMO_INSTANCE={INSTANCE}\n/proc/7/environ:DEMO_PART=web\n",
    )

    assert part_pids(ctx.host_shell, INSTANCE, "web") == [7]
    assert part_pids(ctx.host_shell, INSTANCE, "other") == []


def test_host_part_stops_through_the_host_shell(tmp_path):
    demo = host_demo(Command("serve"), stop=Stop((("TERM", 5),)))
    ctx = make_context(demo, tmp_path / "checkout")
    fake, clock = ctx.host.runner.fake, Clock()
    alive = [True]
    fake.on(
        "/proc/[0-9]*/environ",
        respond=lambda call: Completed(
            0,
            f"/proc/7/environ:DEMO_INSTANCE={INSTANCE}\n/proc/7/environ:DEMO_PART=web\n"
            if alive[0]
            else "",
            "",
        ),
    )
    fake.on("for pid in 7;", stdout="7 S 1 7 7 0\n")

    def term(call):
        alive[0] = False
        return Completed(0, "", "")

    fake.on("kill -TERM", respond=term)

    left = stop_part(ctx.host_shell, demo.parts[0], INSTANCE, clock=clock, sleep=clock.sleep)

    assert left == []
    assert any(command[2].startswith("kill -TERM -7") for command in fake.host_commands)


def test_host_shell_runs_real_bash_with_stdin_and_raises_on_failure(tmp_path):
    host = Host(runner=run_process, environ={"PATH": "/usr/bin:/bin"}, checkout=tmp_path)
    shell = HostShell(host)

    assert shell.run("cat; echo $0", input=b"in ").stdout == "in bash\n"
    assert shell.run("exit 3", check=False).returncode == 3
    with pytest.raises(CommandFailed, match="exit status 4: boom") as raised:
        shell.run("echo boom >&2; exit 4")
    assert raised.value.returncode == 4


# --- a Container ----------------------------------------------------------------------------------


def test_container_run_argv_has_labels_mounts_env_and_no_shell(tmp_path):
    run = Container(
        lambda ctx: "registry.example/app:1.0",
        lambda ctx: ["serve", "--port=80", "a b", "$(reboot)"],
        mounts=[("/data/in", "/in", True), ("/data/out", "/out", False)],
        network="cats-net",
        ipc="host",
    )
    ctx, part, docker = container_context(tmp_path, run)
    env = {"MOTTO": "a;b\nc $(x)", "PLAIN": "plain-value"}

    start_container(ctx, part, INSTANCE, "f" * 8, env)

    assert run_arguments(docker) == [
        "run",
        "-d",
        "--name",
        "cats-web",
        "--label",
        f"{DEMO_LABEL}=cats",
        "--label",
        f"{INSTANCE_LABEL}={INSTANCE}",
        "--label",
        f"{FINGERPRINT_LABEL}=ffffffff",
        "--network",
        "cats-net",
        "--ipc",
        "host",
        "-v",
        "/data/in:/in:ro",
        "-v",
        "/data/out:/out",
        "-e",
        "MOTTO",  # the name only
        "-e",
        "PLAIN",
        "registry.example/app:1.0",
        "serve",
        "--port=80",
        "a b",
        "$(reboot)",
    ]
    assert ctx.host.runner.fake.calls == []  # nothing went through bash or ssh
    assert not any(value in " ".join(run_arguments(docker)) for value in env.values())
    run_env = docker.envs[docker.calls.index(run_arguments(docker))]
    assert run_env["MOTTO"] == "a;b\nc $(x)" and run_env["PLAIN"] == "plain-value"  # one value each
    assert docker.containers["cats-web"].env == env  # and the container got them


def test_container_home_and_path_literal(tmp_path):
    """HOME and PATH are no secrets: they go on the command line as NAME=value, and the docker
    client keeps its own. Every other variable, a secret too, is passed by its name only."""
    ctx, part, docker = container_context(tmp_path, Container("img", ["x"]))
    env = {"HOME": "/tmp", "PATH": "/opt/ros/bin:/usr/bin", "API_TOKEN": "s3cret-value"}

    start_container(ctx, part, INSTANCE, "fp", env)

    arguments = run_arguments(docker)
    assert arguments[-8:] == [
        "-e",
        "HOME=/tmp",
        "-e",
        "PATH=/opt/ros/bin:/usr/bin",
        "-e",
        "API_TOKEN",
        "img",
        "x",
    ]
    assert not any("s3cret-value" in argument for argument in arguments)
    client = docker.envs[docker.calls.index(arguments)]
    assert client["API_TOKEN"] == "s3cret-value"
    assert (client["HOME"], client["PATH"]) == (ctx.host.environ["HOME"], "/usr/bin:/bin")
    assert docker.containers["cats-web"].env == env


def test_container_user_host_means_the_hosts_ids(tmp_path):
    ctx, part, docker = container_context(tmp_path, Container("img", ["x"], user="host"))
    ctx.host.euid, ctx.host.egid = lambda: 1234, lambda: 4321

    start_container(ctx, part, INSTANCE, "fp", {})

    arguments = run_arguments(docker)
    assert arguments[arguments.index("--user") + 1] == "1234:4321"


def test_container_user_and_ipc_are_left_out_when_not_given(tmp_path):
    ctx, part, docker = container_context(tmp_path, Container("img", ["x"]))

    start_container(ctx, part, INSTANCE, "fp", {})

    arguments = run_arguments(docker)
    assert "--user" not in arguments and "--ipc" not in arguments
    assert arguments[arguments.index("--network") + 1] == "host"


def test_container_state_reads_labels_and_restart_count(tmp_path):
    ctx, part, docker = container_context(tmp_path, Container("img", ["x"]))
    assert container_state(ctx, "web") is None
    start_container(ctx, part, INSTANCE, "fp1", {})
    docker.containers["cats-web"].restarts = 3

    state = container_state(ctx, "web")

    assert state == ContainerState(
        running=True,
        instance=INSTANCE,
        fingerprint="fp1",
        restarts=3,
        id=docker.containers["cats-web"].id,
        image=docker.containers["cats-web"].image,
        demo="cats",
    )
    docker.containers["cats-web"].running = False
    assert container_state(ctx, "web").running is False


def test_container_state_of_a_container_without_our_labels(tmp_path):
    ctx, _, docker = container_context(tmp_path, Container("img", ["x"]))
    docker("docker run -d --name cats-web img".split())  # not ours: no labels

    state = container_state(ctx, "web")

    assert (state.demo, state.instance, state.fingerprint) == (None, None, None)


def test_container_state_names_a_failure_that_is_no_missing_container(tmp_path):
    ctx, _, docker = container_context(tmp_path, Container("img", ["x"]))
    docker.daemon_error = "permission denied while trying to connect to the Docker daemon"

    with pytest.raises(StepFailed, match="permission denied"):
        container_state(ctx, "web")


def test_stop_container_stops_then_removes(tmp_path):
    ctx, part, docker = container_context(tmp_path, Container("img", ["x"]))
    start_container(ctx, part, INSTANCE, "fp", {})
    docker.calls.clear()

    checked = docker.containers["cats-web"].id

    stop_container(ctx, "web", 7.5)

    assert docker.calls == [
        ["inspect", "--type", "container", "cats-web"],
        ["stop", "-t", "8", checked],
        ["rm", "-f", checked],
    ]
    assert container_state(ctx, "web") is None


def test_stop_container_never_touches_a_container_made_under_the_name_after_its_check(
    tmp_path, monkeypatch
):
    ctx, part, docker = container_context(tmp_path, Container("img", ["x"]))
    start_container(ctx, part, INSTANCE, "fp", {})
    inspect = docker._inspect

    def inspect_then_another_up_replaces_it(name: str):
        answer = inspect(name)
        del docker.containers[name]
        start_container(ctx, part, "another-up", "fp", {})
        return answer

    monkeypatch.setattr(docker, "_inspect", inspect_then_another_up_replaces_it)
    stop_container(ctx, "web", 5)

    [made] = docker.containers.values()
    assert made.labels["sima-demo.instance"] == "another-up" and made.running


def test_stop_container_of_a_missing_container_is_fine(tmp_path):
    ctx, _, docker = container_context(tmp_path, Container("img", ["x"]))

    stop_container(ctx, "web", 5)

    assert docker.calls == [["inspect", "--type", "container", "cats-web"]]  # nothing to stop


def test_stop_container_with_a_daemon_that_fails_raises(tmp_path):
    ctx, _, docker = container_context(tmp_path, Container("img", ["x"]))
    docker.daemon_error = "Cannot connect to the Docker daemon"

    with pytest.raises(StepFailed, match="docker inspect cats-web failed: Cannot connect"):
        stop_container(ctx, "web", 5)


def test_container_logs_are_the_last_lines_of_both_streams_in_order(tmp_path):
    ctx, part, docker = container_context(tmp_path, Container("img", ["x"]))
    start_container(ctx, part, INSTANCE, "fp", {})
    for line, stream, stamp in (
        ("old", "out", "2026-01-01T00:00:00Z"),
        ("one", "out", "2026-01-01T00:00:01.5Z"),  # Docker drops the fraction's trailing zeros
        ("two", "err", "2026-01-01T00:00:01.123456789Z"),
        ("three", "out", "2026-01-01T00:00:02Z"),
    ):
        docker.say("cats-web", line, stream=stream, stamp=stamp)

    assert container_logs(ctx, "web", 3) == "two\none\nthree\n"  # .123 comes before .5
    assert ["logs", "--timestamps", "--tail", "3", "cats-web"] in docker.calls


def test_a_failed_start_gives_dockers_own_last_error_line(tmp_path):
    ctx, part, docker = container_context(tmp_path, Container("img", ["x"]))
    docker.daemon_error = (
        "docker: Error response from daemon: pull access denied for img\n\n"
        "Run 'docker run --help' for more information"
    )

    with pytest.raises(StepFailed, match=r"part web: docker: Error response.*pull access denied"):
        start_container(ctx, part, INSTANCE, "fp", {})


def test_a_foreign_container_of_the_same_name_is_left_alone(tmp_path):
    ctx, _, docker = container_context(tmp_path, Container("img", ["x"]))
    docker(["docker", "run", "-d", "--name", "cats-web", "img"])  # not ours: no labels
    docker.calls.clear()

    with pytest.raises(StepFailed, match="a container named cats-web exists.*did not start"):
        stop_container(ctx, "web", 5)

    assert docker.calls == [["inspect", "--type", "container", "cats-web"]]
    assert "cats-web" in docker.containers


def test_another_demos_container_is_left_alone(tmp_path):
    ctx, _, docker = container_context(tmp_path, Container("img", ["x"]))
    docker(["docker", "run", "-d", "--name", "cats-web", "--label", f"{DEMO_LABEL}=dogs", "img"])

    with pytest.raises(StepFailed, match="did not start"):
        stop_container(ctx, "web", 5)

    assert "cats-web" in docker.containers


def test_our_own_container_is_removed(tmp_path):
    ctx, part, docker = container_context(tmp_path, Container("img", ["x"]))
    start_container(ctx, part, INSTANCE, "fp", {})

    stop_container(ctx, "web", 5)

    assert docker.containers == {}


def test_a_hex_only_name_never_reaches_docker_bare(tmp_path):
    """`docker rm -f deadbeef` would remove the container whose id starts so; a part's container
    is always `<demo>-<part>`."""
    ctx, _, docker = container_context(tmp_path, Container("img", ["x"]))

    stop_container(ctx, "deadbeef", 5)
    container_state(ctx, "deadbeef")

    assert {call[-1] for call in docker.calls} == {"cats-deadbeef"}


def test_starting_a_container_twice_says_what_docker_said(tmp_path):
    ctx, part, _ = container_context(tmp_path, Container("img", ["x"]))
    start_container(ctx, part, INSTANCE, "fp", {})

    with pytest.raises(StepFailed, match="could not start the part web.*already in use"):
        start_container(ctx, part, INSTANCE, "fp", {})


# --- docker is not there --------------------------------------------------------------------------


def test_docker_missing_raises_docker_unavailable(tmp_path):
    ctx, _, docker = container_context(tmp_path, Container("img", ["x"]), FakeDocker(missing=True))

    with pytest.raises(DockerUnavailable, match="docker: command not found"):
        docker_available(ctx)


def test_docker_daemon_down_raises_docker_unavailable_with_its_last_line(tmp_path):
    docker = FakeDocker(daemon_error="first line\nCannot connect to the Docker daemon")
    ctx, _, _ = container_context(tmp_path, Container("img", ["x"]), docker)

    with pytest.raises(DockerUnavailable, match=r"\(Cannot connect to the Docker daemon\)"):
        docker_available(ctx)


def test_docker_available_when_the_daemon_answers(tmp_path):
    ctx, _, _ = container_context(tmp_path, Container("img", ["x"]))

    docker_available(ctx)


def test_no_test_context_reaches_the_real_docker(tmp_path):
    ctx, _, docker = container_context(tmp_path, Container("img", ["x"]))

    ctx.host.runner(["docker", "info"], env={})

    assert docker.calls == [["info"]]


# --- what a demo gives is checked -----------------------------------------------------------------


def test_container_name_is_demo_and_part_and_checked():
    assert container_name("cats", "web") == "cats-web"
    for demo, part in (("-x", "web"), ("cats", "Web"), ("cats", "w;b"), ("", "web")):
        with pytest.raises(ValueError):
            container_name(demo, part)


@pytest.mark.parametrize("part", ["-f x", "Web", "w;b", "", "../x", "setup "])
def test_a_part_name_that_is_none_is_refused_before_docker_runs(tmp_path, part):
    ctx, _, docker = container_context(tmp_path, Container("img", ["x"]))

    for call in (
        lambda: container_state(ctx, part),
        lambda: stop_container(ctx, part, 1),
        lambda: container_logs(ctx, part, 1),
    ):
        with pytest.raises(ValueError, match="part name"):
            call()
    assert docker.calls == []


@pytest.mark.parametrize(
    "mounts",
    [
        [("data", "/in", False)],  # relative
        [("/data", "in", False)],
        [("/data:/etc", "/in", False)],  # a colon would add an option to -v
        [("/da\nta", "/in", False)],
        [("/data", "/in\x00", False)],
        [("/data", "/in", "ro")],
        [("/data", "/in")],
        "/data:/in",
    ],
)
def test_bad_static_mounts_are_refused_at_once(mounts):
    with pytest.raises(ValueError, match="mount"):
        Container("img", ["x"], mounts=mounts)


@pytest.mark.parametrize(
    "options",
    [
        {"network": "a b"},
        {"network": "-host"},
        {"network": "host,x"},
        {"network": None},
        {"ipc": "host --privileged"},
        {"user": "root --privileged"},
        {"user": "1000:1000:1"},
    ],
)
def test_bad_container_options_are_refused(options):
    with pytest.raises(ValueError, match="network|ipc|user"):
        Container("img", ["x"], **options)


@pytest.mark.parametrize(
    "image, command",
    [("--privileged", ["x"]), ("img x", ["x"]), ("img", ["a\x00b"]), ("img", [1])],
)
def test_bad_image_and_command_are_refused_at_once(image, command):
    with pytest.raises(ValueError, match="image|command"):
        Container(image, command)


def test_good_options_pass():
    Container("reg.example:5000/a/b:1.0@sha256", ["x"], network="my-net.1", ipc="container:db")
    Container("img", ["x"], user="1000:1000")
    Container("img", ["x"], user="host")


@pytest.mark.parametrize(
    "run, message",
    [
        (Container(lambda ctx: "--privileged", ["x"]), "image"),
        (Container("img", lambda ctx: "serve --flag"), "command"),
        (Container("img", ["x"], mounts=lambda ctx: [("/a:/b", "/c", False)]), "mount"),
        (Container("img", ["x"], mounts=lambda ctx: [("a", "/c", False)]), "mount"),
    ],
)
def test_what_a_function_gives_is_checked_when_it_is_rendered(tmp_path, run, message):
    ctx, part, docker = container_context(tmp_path, run)

    with pytest.raises(StepFailed, match=message):
        start_container(ctx, part, INSTANCE, "fp", {})

    assert docker.calls == []


def test_a_function_that_raises_is_one_line(tmp_path):
    def broken(ctx):
        raise KeyError("nope")

    ctx, part, docker = container_context(tmp_path, Container("img", broken))

    with pytest.raises(StepFailed, match="KeyError"):
        start_container(ctx, part, INSTANCE, "fp", {})


@pytest.mark.parametrize(
    "env",
    [
        {"A B": "x"},
        {"1A": "x"},
        {"A": "x\x00"},
        {"A": 1},
        {"DOCKER_HOST": "tcp://x"},
        {"LD_PRELOAD": "/x.so"},
    ],
)
def test_bad_env_is_refused_before_docker_runs(tmp_path, env):
    ctx, part, docker = container_context(tmp_path, Container("img", ["x"]))

    with pytest.raises(StepFailed, match="env"):
        start_container(ctx, part, INSTANCE, "fp", env)

    assert docker.calls == []


def test_no_message_shows_an_env_value(tmp_path):
    ctx, part, _ = container_context(tmp_path, Container("img", ["x"]))
    secret = "s3cret-value"

    for env in ({"DOCKER_HOST": secret}, {"A": secret + "\x00"}, {"A B": secret}):
        with pytest.raises(StepFailed) as raised:
            start_container(ctx, part, INSTANCE, "fp", env)
        assert secret not in str(raised.value)


def test_a_bad_instance_or_fingerprint_is_refused(tmp_path):
    ctx, part, docker = container_context(tmp_path, Container("img", ["x"]))

    for instance, fingerprint in (("a;b", "fp"), (INSTANCE, ""), (INSTANCE, "a\nb")):
        with pytest.raises((ValueError, StateError)):
            start_container(ctx, part, instance, fingerprint, {})
    assert docker.calls == []


def test_a_part_that_is_no_container_is_refused(tmp_path):
    demo = host_demo(Command("serve"))
    ctx = make_context(demo, tmp_path / "checkout")

    with pytest.raises(ValueError, match="not a container"):
        start_container(ctx, demo.parts[0], INSTANCE, "fp", {})


def test_container_name_public():
    import sima_demo

    assert "container_name" in sima_demo.__all__
    assert sima_demo.container_name is container_name
    assert sima_demo.container_name("cats", "web") == "cats-web"
