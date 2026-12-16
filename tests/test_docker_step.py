"""The ready-made step `docker_image` against the FakeDocker: nothing talks to a real daemon."""

from __future__ import annotations

from pathlib import Path

import pytest

from sima_demo import Demo, StepFailed
from sima_demo.host_parts import image_label
from sima_demo.remote import Completed
from sima_demo.steps import Problem
from sima_demo.steps.docker import docker_image
from sima_demo.testing import BOARD_ADDRESS, FakeDocker, make_context

TAG = "demo/web:1"


def make(tmp_path: Path, docker: FakeDocker | None = None, **options):
    options = {"dockerfile": "web/Dockerfile", "inputs": ["web/src"], "readme": "Images"} | options
    step = docker_image("web-image", options.pop("tag", TAG), **options)
    ctx = make_context(Demo("d", "d_app", steps=[step]), tmp_path / "checkout", docker=docker)
    web = ctx.checkout / "web"
    (web / "src").mkdir(parents=True, exist_ok=True)
    (web / "Dockerfile").write_text("FROM scratch\n")
    (web / "src" / "main.py").write_text("print('hi')\n")
    return step, ctx, ctx.host.runner.docker


def build_calls(docker: FakeDocker) -> list[list[str]]:
    return [call for call in docker.calls if call[0] == "build"]


def test_image_ok_when_label_matches(tmp_path):
    step, ctx, docker = make(tmp_path)
    assert step.check(ctx) == Problem(f"the image {TAG} is not built", "Images")
    step.fix(ctx)
    assert step.check(ctx) is None
    assert len(build_calls(docker)) == 1


def test_changed_input_is_outdated(tmp_path):
    step, ctx, _ = make(tmp_path)
    step.fix(ctx)
    (ctx.checkout / "web" / "src" / "main.py").write_text("print('changed')\n")
    problem = step.check(ctx)
    assert problem is not None and problem.state == "outdated"
    assert problem.message == f"the image {TAG} was built from other inputs"


def test_changed_dockerfile_is_outdated(tmp_path):
    step, ctx, _ = make(tmp_path)
    step.fix(ctx)
    (ctx.checkout / "web" / "Dockerfile").write_text("FROM scratch\nRUN true\n")
    assert step.check(ctx).state == "outdated"


def test_image_without_the_label_is_outdated(tmp_path):
    step, ctx, docker = make(tmp_path)
    docker.images[TAG] = "sha256:" + "a" * 64
    assert step.check(ctx).state == "outdated"


def test_build_arg_change_is_outdated(tmp_path):
    args = {"MODE": "fast"}
    step, ctx, _ = make(tmp_path, build_args=lambda ctx: args)
    step.fix(ctx)
    assert step.check(ctx) is None
    args["MODE"] = "slow"
    assert step.check(ctx).state == "outdated"
    args["MODE"] = "fast"
    assert step.check(ctx) is None


def test_build_args_hash_does_not_depend_on_their_order(tmp_path):
    step, ctx, _ = make(tmp_path, build_args={"A": "1", "B": "2"})
    step.fix(ctx)
    other = _made({"build_args": {"B": "2", "A": "1"}})
    assert other.check(ctx) is None


def test_skip_folders_do_not_count(tmp_path):
    step, ctx, _ = make(tmp_path)
    step.fix(ctx)
    modules = ctx.checkout / "web" / "src" / "node_modules" / "left-pad"
    modules.mkdir(parents=True)
    (modules / "index.js").write_text("module.exports = 1\n")
    (ctx.checkout / "web" / "src" / "__pycache__").mkdir()
    (ctx.checkout / "web" / "src" / "__pycache__" / "x.pyc").write_bytes(b"\0")
    assert step.check(ctx) is None
    (ctx.checkout / "web" / "src" / "node_modules" / "left-pad" / "index.js").write_text("x")
    assert step.check(ctx) is None


def test_a_folder_not_in_skip_counts(tmp_path):
    step, ctx, _ = make(tmp_path, skip=())
    step.fix(ctx)
    (ctx.checkout / "web" / "src" / "__pycache__").mkdir()
    assert step.check(ctx).state == "outdated"


def test_a_file_input_counts_by_its_contents(tmp_path):
    step, ctx, _ = make(tmp_path, inputs=["web/requirements.txt"])
    (ctx.checkout / "web" / "requirements.txt").write_text("flask\n")
    step.fix(ctx)
    assert step.check(ctx) is None
    (ctx.checkout / "web" / "requirements.txt").write_text("flask\nrequests\n")
    assert step.check(ctx).state == "outdated"


def test_build_argv_has_label_and_args(tmp_path):
    step, ctx, docker = make(tmp_path, context="web", build_args={"B": "two words", "A": "1"})
    step.fix(ctx)
    [argv] = build_calls(docker)
    label = argv[2]
    assert label.startswith("sima-demo.inputs=") and len(label) == len("sima-demo.inputs=") + 64
    web = ctx.checkout.resolve() / "web"
    assert argv == [
        "build",
        "--label",
        label,
        "-t",
        TAG,
        "-f",
        str(web / "Dockerfile"),
        "--build-arg",
        "A=1",
        "--build-arg",
        "B=two words",
        str(web),
    ]
    assert docker.image_labels[TAG] == {"sima-demo.inputs": label.partition("=")[2]}


def test_the_tag_may_be_a_function_of_the_context(tmp_path):
    step, ctx, docker = make(tmp_path, tag=lambda ctx: "demo/web:2")
    step.fix(ctx)
    assert step.check(ctx) is None
    assert "demo/web:2" in docker.images


def test_a_failed_build_raises_step_failed(tmp_path):
    step, ctx, docker = make(tmp_path)
    docker.build_error = "ERROR: failed to solve"
    with pytest.raises(StepFailed, match="failed to solve"):
        step.fix(ctx)


@pytest.mark.parametrize("path", ["web/missing", "web/missing/deeper"])
def test_a_missing_input_is_a_problem_and_the_fix_refuses(tmp_path, path):
    step, ctx, docker = make(tmp_path, inputs=[path])
    problem = step.check(ctx)
    assert problem is not None and "missing" in problem.message and path in problem.message
    with pytest.raises(StepFailed, match="is missing"):
        step.fix(ctx)
    assert build_calls(docker) == []


def test_a_missing_dockerfile_is_a_problem(tmp_path):
    step, ctx, _ = make(tmp_path)
    (ctx.checkout / "web" / "Dockerfile").unlink()
    assert "web/Dockerfile is missing" in step.check(ctx).message


@pytest.mark.parametrize(
    "options",
    [
        {"inputs": ["/etc"]},
        {"inputs": ["../outside"]},
        {"inputs": ["web/../../outside"]},
        {"inputs": ["web/src/../../.."]},
        {"inputs": "web/src"},
        {"dockerfile": "/abs/Dockerfile"},
        {"dockerfile": "../Dockerfile"},
        {"dockerfile": ""},
        {"context": "/"},
        {"context": ".."},
        {"tag": "-rm"},
        {"tag": "Upper/case"},
        {"tag": "a b"},
        {"tag": "a:"},
        {"tag": ""},
        {"build_args": {"1X": "a"}},
        {"build_args": {"A-B": "a"}},
        {"build_args": {"A B": "a"}},
        {"build_args": {"A": 1}},
    ],
)
def test_bad_arguments_are_refused_when_the_step_is_made(options):
    with pytest.raises(ValueError):  # noqa: PT011
        _made(options)


def _made(options):
    arguments = {
        "tag": "demo/web:1",
        "dockerfile": "web/Dockerfile",
        "inputs": ["web/src"],
        "readme": "I",
    } | options
    return docker_image("web-image", arguments.pop("tag"), **arguments)


def test_a_rendered_bad_tag_or_arg_is_a_step_failure(tmp_path):
    step, ctx, _ = make(tmp_path, tag=lambda ctx: "-bad")
    with pytest.raises(StepFailed, match="not an image tag"):
        step.check(ctx)
    step, ctx, _ = make(tmp_path, build_args=lambda ctx: {"a b": "x"})
    with pytest.raises(StepFailed, match="not a build argument name"):
        step.check(ctx)


def test_a_symlink_out_of_the_checkout_is_refused(tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret").write_text("x")
    step, ctx, docker = make(tmp_path, inputs=["web/link"])
    (ctx.checkout / "web" / "link").symlink_to(outside)
    with pytest.raises(StepFailed, match="leads out of the checkout"):
        step.check(ctx)
    with pytest.raises(StepFailed, match="leads out of the checkout"):
        step.fix(ctx)
    assert build_calls(docker) == []


def test_a_symlinked_dockerfile_out_of_the_checkout_is_refused(tmp_path):
    outside = tmp_path / "Dockerfile"
    outside.write_text("FROM scratch\n")
    step, ctx, _ = make(tmp_path)
    (ctx.checkout / "web" / "Dockerfile").unlink()
    (ctx.checkout / "web" / "Dockerfile").symlink_to(outside)
    with pytest.raises(StepFailed, match="leads out of the checkout"):
        step.check(ctx)


def test_a_symlink_inside_the_checkout_counts_by_its_target(tmp_path):
    step, ctx, _ = make(tmp_path, inputs=["web/link"])
    (ctx.checkout / "web" / "link").symlink_to("src")
    step.fix(ctx)
    assert step.check(ctx) is None
    (ctx.checkout / "web" / "src" / "main.py").write_text("changed\n")
    assert step.check(ctx).state == "outdated"


def test_step_flags():
    step = _made({})
    assert (step.role, step.optional, step.in_up, step.fixable) == ("host", False, "check", True)
    assert step.name == "web-image"


def test_docker_missing_exits_6_from_setup(tmp_path):
    step, ctx, _ = make(tmp_path, FakeDocker(missing=True))
    code = ctx.demo.run(["setup", "--check", "--board", f"sima@{BOARD_ADDRESS}"], host=ctx.host)
    assert code == 6
    assert "Docker is not usable on this host" in ctx.host.stderr.getvalue()


def test_setup_builds_a_missing_image_and_lists_an_outdated_one(tmp_path):
    step, ctx, docker = make(tmp_path)
    arguments = ["--board", f"sima@{BOARD_ADDRESS}"]
    assert ctx.demo.run(["setup", "--check", *arguments], host=ctx.host) == 1
    assert "  missing   web-image: the image demo/web:1 is not built" in ctx.host.stdout.getvalue()
    assert ctx.demo.run(["setup", *arguments], host=ctx.host) == 0
    assert len(build_calls(docker)) == 1
    assert ctx.demo.run(["setup", "--check", *arguments], host=ctx.host) == 0
    (ctx.checkout / "web" / "src" / "main.py").write_text("changed\n")
    assert ctx.demo.run(["setup", "--check", *arguments], host=ctx.host) == 1
    assert "  OUTDATED  web-image:" in ctx.host.stdout.getvalue()


def test_fix_with_the_default_context_builds_the_checkout(tmp_path):
    step, ctx, docker = make(tmp_path)
    step.fix(ctx)
    assert build_calls(docker)[0][-1] == str(ctx.checkout.resolve())


def test_a_symlinked_build_context_out_of_the_checkout_is_refused(tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    step, ctx, docker = make(tmp_path, context="web/ctx")
    (ctx.checkout / "web" / "ctx").symlink_to(outside)
    with pytest.raises(StepFailed, match="leads out of the checkout"):
        step.check(ctx)
    with pytest.raises(StepFailed, match="leads out of the checkout"):
        step.fix(ctx)
    assert build_calls(docker) == []


def test_a_dockerfile_that_is_a_folder_is_a_problem(tmp_path):
    step, ctx, docker = make(tmp_path, dockerfile="web/src")
    assert step.check(ctx).message == "web/src is a folder, not a Dockerfile"
    with pytest.raises(StepFailed, match="is a folder"):
        step.fix(ctx)
    assert build_calls(docker) == []


def test_image_label_reads_a_label_and_no_value_means_empty(tmp_path):
    _, ctx, docker = make(tmp_path)
    assert image_label(ctx, TAG, "k") is None
    docker.images[TAG] = "sha256:" + "a" * 64
    docker.image_labels[TAG] = {"k": "v"}
    assert image_label(ctx, TAG, "k") == "v"
    assert image_label(ctx, TAG, "other") == ""
    # Docker prints this for an image without any labels (a nil map)
    ctx.host.runner.docker = _NoValue(images=docker.images)
    assert image_label(ctx, TAG, "k") == ""


class _NoValue(FakeDocker):
    def __call__(self, argv, **options):
        if "inspect" in argv and "--format" in argv:
            return Completed(0, "<no value>\n", "")
        return super().__call__(argv, **options)


def test_image_label_other_docker_failures_are_step_failures(tmp_path):
    _, ctx, docker = make(tmp_path)
    docker.daemon_error = "Cannot connect to the Docker daemon"
    with pytest.raises(StepFailed, match="could not inspect the image .*Cannot connect"):
        image_label(ctx, TAG, "k")


@pytest.mark.parametrize("label", ["", "a b", 'a"b', "-x", "a}}"])
def test_image_label_refuses_a_bad_label_name(tmp_path, label):
    _, ctx, _ = make(tmp_path)
    with pytest.raises(ValueError, match="plain label name"):
        image_label(ctx, TAG, label)
