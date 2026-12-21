"""The ready-made step `docker_image` against the FakeDocker: nothing talks to a real daemon."""

from __future__ import annotations

import gzip
import os
from pathlib import Path

import pytest

from sima_demo import Demo, StepFailed
from sima_demo.host_parts import image_label
from sima_demo.remote import Completed
from sima_demo.safety import remove_host_partial
from sima_demo.steps import Problem, wrapped
from sima_demo.steps.docker import docker_image, load_image, save_image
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


def test_docker_missing_exits_6_through_a_wrapped_step(tmp_path):
    """A wrapped docker_image whose check is the demo's: Docker not usable is still exit 6."""
    step, ctx, _ = make(tmp_path, FakeDocker(missing=True))
    demo = Demo("d", "d_app", steps=[wrapped(step, check=lambda ctx, step: step.check(ctx))])
    code = demo.run(["setup", "--check", "--board", f"sima@{BOARD_ADDRESS}"], host=ctx.host)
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


# --- the wanted hash, build arguments left out of it ----------------------------------------------


def test_wanted_public(tmp_path):
    step, ctx, docker = make(tmp_path)
    wanted = step.wanted(ctx)
    assert len(wanted) == 64 and int(wanted, 16) >= 0
    step.fix(ctx)
    assert docker.image_labels[TAG] == {"sima-demo.inputs": wanted}
    assert step.wanted(ctx) == wanted
    (ctx.checkout / "web" / "src" / "main.py").write_text("changed\n")
    assert step.wanted(ctx) != wanted
    (ctx.checkout / "web" / "Dockerfile").unlink()
    with pytest.raises(StepFailed, match="web/Dockerfile is missing"):
        step.wanted(ctx)


def test_unhashed_args(tmp_path):
    args = {"MODE": "fast", "WORKERS": "4"}
    step, ctx, docker = make(tmp_path, build_args=lambda ctx: args, unhashed_args=["WORKERS"])
    step.fix(ctx)
    assert step.check(ctx) is None
    assert "WORKERS=4" in build_calls(docker)[0]
    args["WORKERS"] = "16"
    assert step.check(ctx) is None
    args["MODE"] = "slow"
    assert step.check(ctx).state == "outdated"
    step.fix(ctx)
    assert "WORKERS=16" in build_calls(docker)[1]
    # Leaving an argument out of the hash is the same as not having it: the hash of the others.
    alone = _made({"build_args": {"MODE": "slow"}})
    assert alone.wanted(ctx) == step.wanted(ctx)
    assert _made({"build_args": {"MODE": "slow", "WORKERS": "1"}}).wanted(ctx) != step.wanted(ctx)


@pytest.mark.parametrize(
    "options",
    [
        {"build_args": {"A": "1"}, "unhashed_args": ["B"]},
        {"build_args": {"A": "1"}, "unhashed_args": "A"},
        {"build_args": {"A": "1"}, "unhashed_args": ["A B"]},
        {"build_args": None, "unhashed_args": ["A"]},
    ],
)
def test_unhashed_args_must_name_build_arguments(options):
    with pytest.raises(ValueError):  # noqa: PT011
        _made(options)


def test_an_unhashed_name_the_rendered_args_lack_is_a_step_failure(tmp_path):
    step, ctx, _ = make(tmp_path, build_args=lambda ctx: {"A": "1"}, unhashed_args=["WORKERS"])
    with pytest.raises(StepFailed, match="WORKERS"):
        step.check(ctx)


# --- saving and loading the image -----------------------------------------------------------------


def test_save_load_label_check(tmp_path):
    step, ctx, docker = make(tmp_path)
    saved = tmp_path / "carry" / "web.tar.gz"
    with pytest.raises(StepFailed, match=r"setup --only web-image"):
        save_image(ctx, step, saved)
    assert not saved.parent.exists() or not any(saved.parent.iterdir())
    step.fix(ctx)
    save_image(ctx, step, saved)
    assert saved.read_bytes()[:2] == b"\x1f\x8b"  # gzip
    assert sorted(path.name for path in saved.parent.iterdir()) == ["web.tar.gz"]
    assert ["save", TAG] in docker.calls  # its output streamed, no file of docker's own
    assert f"saved image {TAG} to {saved}" in ctx.host.stdout.getvalue()

    # Another machine, the same checkout: the image is loaded and carries the wanted label.
    other_step, other, other_docker = make(tmp_path / "other")
    assert other_step.check(other) is not None
    load_image(other, other_step, saved)
    assert other_step.check(other) is None
    assert ["load", "-i", str(saved)] in other_docker.calls
    assert f"loaded image {TAG} from {saved}" in other.host.stdout.getvalue()

    # Already up to date: not loaded again.
    loads = other_docker.calls.count(["load", "-i", str(saved)])
    load_image(other, other_step, saved)
    assert other_docker.calls.count(["load", "-i", str(saved)]) == loads
    assert "already up to date" in other.host.stdout.getvalue()

    # A checkout whose inputs differ refuses the file before loading it: its tag stays as it is.
    third_step, third, third_docker = make(tmp_path / "third")
    third_step.fix(third)
    before = third_docker.images[TAG]
    (third.checkout / "web" / "src" / "main.py").write_text("print('another')\n")
    with pytest.raises(StepFailed, match="built from other inputs than this checkout"):
        load_image(third, third_step, saved)
    assert not any(call[0] == "load" for call in third_docker.calls)
    assert third_docker.images[TAG] == before


def test_save_and_load_a_wrapped_image_step(tmp_path):
    """A docker_image step a demo wrapped (`steps.wrapped`) saves and loads as the step."""
    step, ctx, _ = make(tmp_path)
    step.fix(ctx)
    saved = tmp_path / "carry" / "web.tar.gz"
    save_image(ctx, wrapped(step), saved)
    assert saved.read_bytes()[:2] == b"\x1f\x8b"
    load_image(ctx, wrapped(step), saved)
    assert "already up to date" in ctx.host.stdout.getvalue()


def test_a_loaded_image_with_another_label_is_refused(tmp_path):
    """The label is checked again once docker has loaded the file (another file under the name)."""
    step, ctx, docker = make(tmp_path)
    step.fix(ctx)
    saved = tmp_path / "web.tar.gz"
    save_image(ctx, step, saved)
    other_step, other, other_docker = make(tmp_path / "other")
    other_docker.load_labels = {"sima-demo.inputs": "f" * 64}
    with pytest.raises(StepFailed, match="built from other inputs than this checkout"):
        load_image(other, other_step, saved)
    assert other_step.check(other) is not None


def test_a_failed_save_leaves_no_partial_file(tmp_path):
    step, ctx, docker = make(tmp_path)
    step.fix(ctx)
    saved = tmp_path / "web.tar.gz"
    saved.write_bytes(b"the file before")
    docker.save_error = "Error response from daemon: write failed"
    with pytest.raises(StepFailed, match="write failed"):
        save_image(ctx, step, saved)
    assert saved.read_bytes() == b"the file before"
    assert sorted(path.name for path in tmp_path.iterdir()) == ["checkout", "web.tar.gz"]


def test_a_save_that_fails_while_compressing_leaves_no_partial_file(tmp_path, monkeypatch):
    step, ctx, docker = make(tmp_path)
    step.fix(ctx)
    saved = tmp_path / "web.tar.gz"

    class DiskFull(gzip.GzipFile):
        def write(self, data):
            super().write(data[:10])
            raise OSError(28, "No space left on device")

    monkeypatch.setattr("sima_demo.steps.docker.gzip.GzipFile", DiskFull)
    with pytest.raises(StepFailed, match="No space left on device"):
        save_image(ctx, step, saved)
    assert sorted(path.name for path in tmp_path.iterdir()) == ["checkout"]


@pytest.mark.parametrize("kind", ["file", "hard link"])
def test_a_partial_file_that_is_there_is_refused_and_kept(tmp_path, kind):
    """`<path>.partial` that this save did not make (an earlier save's, or a hard link to
    another file) is neither written nor removed; docker is not asked to save."""
    step, ctx, docker = make(tmp_path)
    step.fix(ctx)
    saved = tmp_path / "web.tar.gz"
    precious = tmp_path / "precious"
    precious.write_text("keep")
    partial = tmp_path / "web.tar.gz.partial"
    if kind == "file":
        partial.write_text("keep")
    else:
        os.link(precious, partial)
    with pytest.raises(StepFailed, match=r"web.tar.gz.partial is there already .*remove it"):
        save_image(ctx, step, saved)
    assert partial.read_text() == "keep" and precious.read_text() == "keep"
    assert not saved.exists()
    assert not any(call[0] == "save" for call in docker.calls)


@pytest.mark.parametrize("where", [".demo/web.tar.gz", ".demo/image-save/web.tar.gz", ".demo"])
def test_save_refuses_a_path_in_the_checkouts_demo_folder(tmp_path, where):
    step, ctx, docker = make(tmp_path)
    step.fix(ctx)
    with pytest.raises(StepFailed, match="where sima-demo deletes"):
        save_image(ctx, step, ctx.checkout / where)
    assert not any(call[0] == "save" for call in docker.calls)


def test_save_refuses_a_path_through_a_symlink_into_the_demo_folder(tmp_path):
    step, ctx, docker = make(tmp_path)
    step.fix(ctx)
    (ctx.checkout / ".demo").mkdir(exist_ok=True)
    (tmp_path / "carry").symlink_to(ctx.checkout / ".demo")
    with pytest.raises(StepFailed, match="where sima-demo deletes"):
        save_image(ctx, step, tmp_path / "carry" / "web.tar.gz")
    (tmp_path / "file-link.tar.gz").symlink_to(ctx.checkout / ".demo" / "x.tar.gz")
    with pytest.raises(StepFailed, match="where sima-demo deletes"):
        save_image(ctx, step, tmp_path / "file-link.tar.gz")
    assert not any(call[0] == "save" for call in docker.calls)


def test_save_refuses_a_path_in_one_of_the_demos_host_folders(tmp_path):
    step = _made({})
    demo = Demo("d", "d_app", steps=[step], host_folders=("data",))
    ctx = make_context(demo, tmp_path / "checkout")
    for path in ("data/web.tar.gz", "data/deeper/web.tar.gz", "data"):
        with pytest.raises(
            StepFailed, match="lies in the checkout's data, where sima-demo deletes"
        ):
            save_image(ctx, step, ctx.checkout / path)
    assert ctx.host.runner.docker.calls == []
    (tmp_path / "elsewhere").mkdir()
    (ctx.checkout / "data").symlink_to(tmp_path / "elsewhere")  # a host folder led elsewhere
    with pytest.raises(StepFailed, match="refusing to delete under the demo's host folder"):
        save_image(ctx, step, tmp_path / "web.tar.gz")
    assert ctx.host.runner.docker.calls == []


class _Swapping(FakeDocker):
    """Plays another program that, while `docker save` runs, moves the save's partial file away
    and writes a file of its own at that name; with `fail`, the save then fails."""

    def __init__(self, partial: Path, fail: bool = False):
        super().__init__()
        self.partial, self.fail = partial, fail

    def __call__(self, argv, **options):
        result = super().__call__(argv, **options)
        if argv[1:2] == ["save"]:
            self.partial.rename(self.partial.with_name("moved"))
            self.partial.write_text("someone else's")
            if self.fail:
                return Completed(1, "", "Error response from daemon: write failed\n")
        return result


@pytest.mark.parametrize("fail", [False, True])
def test_a_partial_file_another_program_replaced_is_never_moved_or_removed(tmp_path, fail):
    saved = tmp_path / "web.tar.gz"
    partial = tmp_path / "web.tar.gz.partial"
    step, ctx, docker = make(tmp_path, _Swapping(partial, fail=fail))
    step.fix(ctx)
    expected = "write failed" if fail else "no longer the partial file this write made"
    with pytest.raises(StepFailed, match=expected):
        save_image(ctx, step, saved)
    assert not saved.exists()
    assert partial.read_text() == "someone else's"
    assert (tmp_path / "moved").exists()  # the save's own file, moved away by the other program


def test_a_failed_saves_partial_is_removed_while_its_descriptor_is_open(tmp_path, monkeypatch):
    """The descriptor keeps the partial's inode from being freed and given to another file
    before it is checked and removed; it is closed afterwards."""
    step, ctx, docker = make(tmp_path)
    step.fix(ctx)
    saved = tmp_path / "web.tar.gz"
    partial = f"{saved}.partial"
    docker.save_error = "Error response from daemon: write failed"
    open_at_removal = []

    def links() -> list[str]:
        found = []
        for fd in os.listdir("/proc/self/fd"):
            try:
                found.append(os.readlink(f"/proc/self/fd/{fd}"))
            except OSError:
                pass
        return found

    def remove(path, made, **options):
        open_at_removal.append(partial in links())
        remove_host_partial(path, made, **options)

    monkeypatch.setattr("sima_demo.safety.remove_host_partial", remove)
    with pytest.raises(StepFailed, match="write failed"):
        save_image(ctx, step, saved)
    assert open_at_removal == [True]
    assert not os.path.lexists(partial)
    assert not any(link.startswith(partial) for link in links())


# --- the build's progress -------------------------------------------------------------------------


def test_the_build_shows_the_lines_progress_matches(tmp_path):
    step, ctx, docker = make(tmp_path, progress=r"^#\d+ \[")
    docker.build_output = "#1 [internal] load build definition\n#5 [2/3] RUN make\n#5 DONE 1.0s\n"
    step.fix(ctx)
    assert ctx.host.stdout.getvalue().splitlines() == [
        f"  building image {TAG}",
        "    #1 [internal] load build definition",
        "    #5 [2/3] RUN make",
    ]
    quiet, other, other_docker = make(tmp_path / "quiet")
    other_docker.build_output = docker.build_output
    quiet.fix(other)
    assert other.host.stdout.getvalue() == f"  building image {TAG}\n"


def test_a_build_progress_that_is_no_regex_is_refused_when_the_step_is_made():
    with pytest.raises(ValueError, match=r"progress '\(' is not a regex"):
        _made({"progress": "("})


@pytest.mark.parametrize("name", ["", ".", ".."])
def test_save_refuses_a_path_that_names_no_file(tmp_path, name):
    step, ctx, docker = make(tmp_path)
    step.fix(ctx)
    with pytest.raises(StepFailed, match="names no file"):
        save_image(ctx, step, Path(name))
    assert not any(call[0] == "save" for call in docker.calls)


def test_save_refuses_a_folder(tmp_path):
    step, ctx, docker = make(tmp_path)
    step.fix(ctx)
    with pytest.raises(StepFailed, match="is a folder"):
        save_image(ctx, step, tmp_path)
    assert not any(call[0] == "save" for call in docker.calls)


def test_load_refuses_what_is_not_an_image_file(tmp_path):
    step, ctx, docker = make(tmp_path)
    with pytest.raises(StepFailed, match="is not a file"):
        load_image(ctx, step, tmp_path / "missing.tar.gz")
    junk = tmp_path / "junk.tar.gz"
    junk.write_bytes(b"not an archive")
    with pytest.raises(StepFailed, match="is not an image docker saved"):
        load_image(ctx, step, junk)
    assert not any(call[0] == "load" for call in docker.calls)
