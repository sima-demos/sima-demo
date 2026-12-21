"""A ready-made step for a Docker image on the host, built when the hash of its inputs changes.

`docker_image` is an image `tag` built from a Dockerfile in the checkout. The hash of its inputs
(`inputs_hash`) is one value over the Dockerfile, the build context's path, each input (a file,
or a tree by `tree_hash` without the `skip` names: dependency and build folders that change
nothing) and the build arguments but those named `unhashed_args`, sorted by name. The image
carries it as its label `sima-demo.inputs`; the check compares the two, the fix builds the image
with the new hash, and `step.wanted(ctx)` gives it.

`save_image` and `load_image` carry the image to a machine that cannot build it (offline): a
gzip-compressed `docker save` of it, loaded only into a checkout whose inputs hash is the label.

Every path is relative to the checkout and stays inside it: an absolute path, a `..` and a
symlink that leads out are refused. The build is one `docker build` argv, never a shell. A build
argument's value shows in `ps` while it runs and is in setup.log: pass settings, never secrets.
"""

from __future__ import annotations

import gzip
import json
import os
import posixpath
import re
import tarfile
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING

from sima_demo.context import demo_code
from sima_demo.host_parts import docker_available, image_label
from sima_demo.parts import DOCKER_IMAGE
from sima_demo.safety import (
    UnsafeDelete,
    create_host_partial,
    holds_host_partial,
    host_partial,
    remove_host_partial,
)
from sima_demo.state import HOST
from sima_demo.steps import Problem, StepFailed, in_up_value, kind_of
from sima_demo.steps.stamp import inputs_hash, tree_hash
from sima_demo.steps.trees import NAME

if TYPE_CHECKING:
    from sima_demo.context import Context

INPUTS_LABEL = "sima-demo.inputs"
TAG = re.compile(r"[a-z0-9][a-z0-9._/-]*(:[A-Za-z0-9_.-]+)?")  # Docker's reference rule, narrowed
ARG_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
DEFAULT_SKIP = ("node_modules", "dist", ".angular", "__pycache__")


def _inside(path: object, what: str) -> str:
    """`path` normalised, when it names something inside the checkout (relative, no `..`)."""
    if not (isinstance(path, str) and path and "\0" not in path and "\\" not in path):
        raise ValueError(f"the {what} {path!r} is not a path inside the checkout")
    normal = posixpath.normpath(path)
    if path.startswith("/") or normal == ".." or normal.startswith("../"):
        raise ValueError(f"the {what} {path!r} is not a path inside the checkout")
    return normal


def _real(ctx: Context, relative: str, what: str) -> Path | None:
    """The checkout's `relative` with symlinks resolved, None when it is not there; StepFailed
    when it leads out of the checkout."""
    root = Path(os.path.realpath(ctx.checkout))
    real = Path(os.path.realpath(root / relative))
    if real != root and not real.is_relative_to(root):
        raise StepFailed(f"the {what} {relative!r} leads out of the checkout (a symlink?)")
    return real if os.path.lexists(real) else None


def _tag(value: object) -> str:
    if not (isinstance(value, str) and TAG.fullmatch(value)):
        raise ValueError(
            f"{value!r} is not an image tag (lower-case a-z, 0-9, '.', '_', '-' and '/', "
            "then optionally ':' and a version)"
        )
    return value


def _args(value: object, unhashed: Sequence[str] = ()) -> dict[str, str]:
    if not isinstance(value, Mapping):
        raise ValueError(f"build_args are a mapping of names to texts, not {value!r}")
    for key, text in value.items():
        if not (isinstance(key, str) and ARG_NAME.fullmatch(key)):
            raise ValueError(f"{key!r} is not a build argument name (a-z, A-Z, 0-9, '_')")
        if not (isinstance(text, str) and "\0" not in text):
            raise ValueError(f"the build argument {key} is a text, not {text!r}")
    if unknown := [name for name in unhashed if name not in value]:
        raise ValueError(f"unhashed_args names {', '.join(unknown)}, which is no build argument")
    return dict(value)


def _names(value: object) -> tuple[str, ...]:
    if isinstance(value, str) or not isinstance(value, Sequence):
        raise ValueError(f"unhashed_args is a list of build argument names, not {value!r}")
    for name in value:
        if not (isinstance(name, str) and ARG_NAME.fullmatch(name)):
            raise ValueError(f"{name!r} is not a build argument name (a-z, A-Z, 0-9, '_')")
    return tuple(value)


class _DockerImage:
    fixable = True

    def __init__(
        self,
        name: str,
        tag: str | Callable[[Context], str],
        dockerfile: str,
        context: str,
        inputs: Sequence[str],
        build_args: Mapping[str, str] | Callable[[Context], Mapping[str, str]] | None,
        unhashed_args: Sequence[str],
        skip: Sequence[str],
        readme: str,
        optional: bool,
        in_up: str,
        progress: str | None,
    ):
        if not (isinstance(name, str) and NAME.fullmatch(name)):
            raise ValueError(f"{name!r} is not a step name")
        if isinstance(inputs, str) or not isinstance(inputs, Sequence):
            raise ValueError(f"inputs is a list of paths in the checkout, not {inputs!r}")
        if isinstance(skip, str) or not all(isinstance(entry, str) for entry in skip):
            raise ValueError(f"skip is a list of file and folder names, not {skip!r}")
        self.name = name
        self.readme = readme
        self.role = HOST
        self.optional = optional
        self.in_up = in_up_value(name, in_up)
        self.tag = tag if callable(tag) else _tag(tag)
        self.dockerfile = _inside(dockerfile, "dockerfile")
        self.context = _inside(context, "build context")
        self.inputs = tuple(dict.fromkeys(_inside(path, "input") for path in inputs))
        self.skip = tuple(skip)
        self.unhashed_args = _names(unhashed_args)
        try:
            if progress is not None:
                re.compile(progress)
        except (re.error, TypeError) as error:
            raise ValueError(f"the image {name}'s progress {progress!r} is not a regex") from error
        self.progress = progress
        self.build_args = (
            build_args if callable(build_args) else _args(build_args or {}, self.unhashed_args)
        )

    def _rendered(self, ctx: Context) -> tuple[str, dict[str, str]]:
        """The tag and the build arguments, rendered for this context and checked."""
        with demo_code(f"image {self.name}'s tag or build arguments"):
            tag = _tag(self.tag(ctx) if callable(self.tag) else self.tag)
            given = self.build_args(ctx) if callable(self.build_args) else self.build_args
            args = _args(given, self.unhashed_args)
        return tag, args

    def wanted(self, ctx: Context) -> str:
        """The hash of the image's inputs for this context: the label `sima-demo.inputs` an
        image built from this checkout carries. StepFailed when the checkout lacks an input."""
        hashed = self._hash(ctx, self._rendered(ctx)[1])
        if isinstance(hashed, Problem):
            raise StepFailed(hashed.message)
        return hashed

    def _lacks(self, path: str) -> Problem:
        return Problem(f"{path} is missing: check out the whole repository", self.readme)

    def _hash(self, ctx: Context, args: Mapping[str, str]) -> str | Problem:
        """The hash of the image's inputs (the build arguments but the unhashed ones); a Problem
        when the checkout lacks one of them."""
        hashed = sorted(
            (key, value) for key, value in args.items() if key not in self.unhashed_args
        )
        described: dict[str, str | Path] = {
            "context": self.context,
            "build_args": json.dumps(hashed),
        }
        if _real(ctx, self.context, "build context") is None:
            return self._lacks(self.context)
        for what, path in [("dockerfile", self.dockerfile)] + [("input", p) for p in self.inputs]:
            real = _real(ctx, path, what)
            if real is None:
                return self._lacks(path)
            if what == "dockerfile" and real.is_dir():
                return Problem(f"{path} is a folder, not a Dockerfile", self.readme)
            if real.is_dir():
                described[f"tree:{path}"] = tree_hash(real, skip=self.skip)
            else:
                described[f"{what}:{path}"] = real
        return inputs_hash(described)

    def check(self, ctx: Context) -> Problem | None:
        docker_available(ctx)
        tag, args = self._rendered(ctx)
        hashed = self._hash(ctx, args)
        if isinstance(hashed, Problem):
            return hashed
        found = image_label(ctx, tag, INPUTS_LABEL)
        if found is None:
            return Problem(f"the image {tag} is not built", self.readme)
        if found != hashed:
            return Problem(
                f"the image {tag} was built from other inputs", self.readme, state="outdated"
            )
        return None

    def fix(self, ctx: Context) -> None:
        docker_available(ctx)
        tag, args = self._rendered(ctx)
        hashed = self._hash(ctx, args)
        if isinstance(hashed, Problem):
            raise StepFailed(hashed.message)
        context = _real(ctx, self.context, "build context")
        dockerfile = _real(ctx, self.dockerfile, "dockerfile")
        assert context is not None and dockerfile is not None  # _hash found them
        ctx.say(f"  building image {tag}")
        argv = ["docker", "build", "--label", f"{INPUTS_LABEL}={hashed}", "-t", tag]
        argv += ["-f", str(dockerfile)]
        for key, value in sorted(args.items()):
            argv += ["--build-arg", f"{key}={value}"]
        ctx.run_logged([*argv, str(context)], progress=self.progress)


def docker_image(
    name: str,
    tag: str | Callable[[Context], str],
    *,
    dockerfile: str,
    context: str = ".",
    inputs: Sequence[str],
    build_args: Mapping[str, str] | Callable[[Context], Mapping[str, str]] | None = None,
    unhashed_args: Sequence[str] = (),
    skip: Sequence[str] = DEFAULT_SKIP,
    readme: str,
    optional: bool = False,
    in_up: str = "check",
    progress: str | None = None,
):
    """The Docker image `tag` on the host, built from `dockerfile` (in the checkout) with the
    folder `context` as its build context, built again when `inputs` (files and folders of the
    checkout; `skip` names are left out of folders), the Dockerfile or the build arguments
    change. `tag` and `build_args` may be functions of the context. The step's role is the host.
    Without Docker the check raises DockerUnavailable (exit 6).

    `unhashed_args` names build arguments that are passed to the build but left out of the hash
    (a number of parallel jobs, which changes how the image is built, not what it holds): a
    change of theirs alone does not build it again. Each must be among the build arguments.
    `step.wanted(ctx)` is the hash the image's label must carry.

    `progress` (a regex) shows a long build's progress: each line of the build's output it
    matches is printed as it comes (BuildKit prints `#<n> [<stage> <k>/<n>] <instruction>` lines
    and `#<n> DONE <s>s`, say `progress=r"^#\\d+ \\["`). One that is not a regex is a ValueError.

    The context's contents enter the hash only through `inputs`: with the default `context="."`
    the `inputs` must cover everything the Dockerfile `COPY`s. A tag takes no registry port
    (`host:5000/x`) and no digest (`@sha256:...`).

    Build arguments are settings, not secrets: their values show in `ps` and in setup.log."""
    return _DockerImage(
        name,
        tag,
        dockerfile,
        context,
        inputs,
        build_args,
        unhashed_args,
        skip,
        readme,
        optional,
        in_up,
        progress,
    )


# --- carrying the image to another machine --------------------------------------------------------

LOADED = re.compile(r"Loaded image(?: ID)?: (\S+)")  # `docker load`'s line naming what it loaded
SMALL_MEMBER = 4 * 1024 * 1024  # an archive's JSON members the label check reads stay below this


def _current(ctx: Context, step: _DockerImage) -> tuple[str, str, str | None]:
    """The image's tag, the hash its label must carry and the label the host's image carries
    (None: the host has no such image). A wrapped step is read as its inner one (`kind_of`)."""
    docker_available(ctx)
    image = kind_of(step)
    tag = image._rendered(ctx)[0]
    wanted = image.wanted(ctx)
    return tag, wanted, image_label(ctx, tag, INPUTS_LABEL)


def _save_target(ctx: Context, path: Path) -> None:
    """StepFailed unless `path` names a file save_image may write: not a folder, and in none of
    the folders the library deletes in (`ctx.host_roots`: the checkout's `.demo` and the demo's
    `host_folders`), also not through a symlink."""
    try:
        host_partial(str(path))
    except UnsafeDelete:
        raise StepFailed(
            f"{str(path)!r} names no file: name the file to save the image to"
        ) from None
    try:
        roots = ctx.host_roots
    except UnsafeDelete as error:  # a declared host folder that a symlink leads elsewhere
        raise StepFailed(str(error)) from None
    places = (Path(os.path.realpath(path.parent)) / path.name, Path(os.path.realpath(path)))
    for root in roots:
        own = Path(os.path.realpath(root))
        if any(where == own or where.is_relative_to(own) for where in places):
            raise StepFailed(
                f"{path} lies in the checkout's {root.relative_to(ctx.checkout)}, where sima-demo "
                "deletes: save the image elsewhere"
            )
    if path.is_dir():
        raise StepFailed(f"{path} is a folder: name the file to save the image to")


def save_image(ctx: Context, step: _DockerImage, path: Path) -> None:
    """Save the image of the `docker_image` step `step` to the file `path` (gzip-compressed
    `docker save`), for `load_image` on a machine that cannot build it. The image must be as
    this checkout builds it, else StepFailed with the setup command that builds it. Docker's
    output is compressed as it comes into `<path>.partial`, a new file (one that is there
    already is refused: an earlier save's, to remove by hand), moved over `path` only once whole:
    a failed save leaves `path` as it was and removes the partial file it made (checked to be
    that file, with its descriptor still open). When the partial's name no longer holds that file
    at the end (another program replaced it), it fails instead of moving it over `path`. A `path`
    in the checkout's `.demo` or a folder of the demo's `host_folders` is refused."""
    path = Path(path)
    _save_target(ctx, path)
    tag, wanted, found = _current(ctx, step)
    if found != wanted:
        raise StepFailed(
            f"the image {tag} is not built or was built from other inputs than this checkout: "
            f"run ./demo.py setup --only {step.name} first"
        )
    ctx.say(f"  saving image {tag} to {path}")
    partial = host_partial(str(path))
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, made = create_host_partial(str(path))
    except FileExistsError:
        raise StepFailed(
            f"{partial} is there already (left by an earlier save?): remove it, then save again"
        ) from None
    except OSError as error:
        raise StepFailed(f"saving the image {tag} to {path} failed: {error}") from None
    # The descriptor stays open until the partial is moved or removed, so its inode stays ours.
    try:
        with (
            open(fd, "wb", closefd=False) as out,
            gzip.GzipFile(fileobj=out, mode="wb", compresslevel=6, mtime=0) as compressed,
        ):
            ctx.run_logged(["docker", "save", tag], stdout=compressed)
        if not holds_host_partial(str(path), made):
            raise StepFailed(
                f"{partial} is no longer the file this save wrote (did another program replace "
                "it?): make sure nothing else saves to it, remove it, then save again"
            )
        os.replace(partial, path)
    except OSError as error:
        raise StepFailed(f"saving the image {tag} to {path} failed: {error}") from None
    finally:
        try:
            remove_host_partial(str(path), made)  # after the move: nothing there that is ours
        finally:
            os.close(fd)
    ctx.say(f"  saved image {tag} to {path} ({path.stat().st_size // 1_000_000} MB)")


def _saved_label(path: Path) -> str:
    """The label `sima-demo.inputs` of the one image in the archive `path` (`docker save`'s
    tar, compressed or not), read without loading it; "" when it has none. StepFailed when the
    file is no such archive."""
    found: dict[str, bytes] = {}
    try:
        with tarfile.open(path, "r|*") as archive:
            for member in archive:
                if member.isfile() and member.size <= SMALL_MEMBER:
                    data = archive.extractfile(member).read()
                    if data[:1] in (b"{", b"["):  # JSON: the manifest and image configs
                        found[member.name] = data
        [entry] = json.loads(found["manifest.json"])
        config = json.loads(found[entry["Config"]])
        labels = config.get("config", {}).get("Labels") or {}
    except (OSError, EOFError, tarfile.TarError, KeyError, ValueError, TypeError, AttributeError):
        raise StepFailed(
            f"{path} is not an image docker saved (a docker save of one image, gzip or not)"
        ) from None
    label = labels.get(INPUTS_LABEL, "") if isinstance(labels, dict) else ""
    return label if isinstance(label, str) else ""


def load_image(ctx: Context, step: _DockerImage, path: Path) -> None:
    """Load the image of the `docker_image` step `step` from the file `path` (`save_image`'s)
    and tag it as the step's tag. The archive's label is checked before it is loaded, so an
    image from other inputs never replaces the tag (StepFailed: check out the commit it was saved
    from, or build it), and checked again once docker has loaded it. When the host's image is
    already as this checkout builds it, nothing is loaded."""
    path = Path(path)
    if not path.is_file():
        raise StepFailed(f"{path} is not a file: name the file save_image wrote")
    tag, wanted, found = _current(ctx, step)
    if found == wanted:
        ctx.say(f"  the image {tag} is already up to date: {path} not loaded")
        return
    other = (
        f"the image in {path} was built from other inputs than this checkout: check out the "
        f"commit it was saved from, or build it with ./demo.py setup --only {step.name}"
    )
    ctx.say(f"  checking {path}")
    if _saved_label(path) != wanted:
        raise StepFailed(other)
    ctx.say(f"  loading {path}")
    result = ctx.run_logged(["docker", "load", "-i", str(path)])
    named = next((m[1] for m in map(LOADED.fullmatch, result.stdout.splitlines()) if m), None)
    if named is None or not DOCKER_IMAGE.fullmatch(named):
        raise StepFailed(f"docker load of {path} did not name an image")
    if image_label(ctx, named, INPUTS_LABEL) != wanted:
        raise StepFailed(other)
    if named != tag:
        ctx.run_logged(["docker", "tag", named, tag])
    ctx.say(f"  loaded image {tag} from {path}")
