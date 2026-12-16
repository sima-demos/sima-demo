"""A ready-made step for a Docker image on the host, built when the hash of its inputs changes.

`docker_image` is an image `tag` built from a Dockerfile in the checkout. The hash of its inputs
(`inputs_hash`) is one value over the Dockerfile, the build context's path, each input (a file,
or a tree by `tree_hash` without the `skip` names: dependency and build folders that change
nothing) and the build arguments, sorted by name. The image carries it as its label
`sima-demo.inputs`; the check compares the two, the fix builds the image with the new hash.

Every path is relative to the checkout and stays inside it: an absolute path, a `..` and a
symlink that leads out are refused. The build is one `docker build` argv, never a shell. A build
argument's value shows in `ps` while it runs and is in setup.log: pass settings, never secrets.
"""

from __future__ import annotations

import json
import os
import posixpath
import re
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING

from sima_demo.context import demo_code
from sima_demo.host_parts import docker_available, image_label
from sima_demo.state import HOST
from sima_demo.steps import IN_UP, Problem, StepFailed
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


def _args(value: object) -> dict[str, str]:
    if not isinstance(value, Mapping):
        raise ValueError(f"build_args are a mapping of names to texts, not {value!r}")
    for key, text in value.items():
        if not (isinstance(key, str) and ARG_NAME.fullmatch(key)):
            raise ValueError(f"{key!r} is not a build argument name (a-z, A-Z, 0-9, '_')")
        if not (isinstance(text, str) and "\0" not in text):
            raise ValueError(f"the build argument {key} is a text, not {text!r}")
    return dict(value)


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
        skip: Sequence[str],
        readme: str,
        optional: bool,
        in_up: str,
    ):
        if not (isinstance(name, str) and NAME.fullmatch(name)):
            raise ValueError(f"{name!r} is not a step name")
        if in_up not in IN_UP:
            raise ValueError(f"the step {name!r}: in_up is 'fix' or 'check', not {in_up!r}")
        if isinstance(inputs, str) or not isinstance(inputs, Sequence):
            raise ValueError(f"inputs is a list of paths in the checkout, not {inputs!r}")
        if isinstance(skip, str) or not all(isinstance(entry, str) for entry in skip):
            raise ValueError(f"skip is a list of file and folder names, not {skip!r}")
        self.name = name
        self.readme = readme
        self.role = HOST
        self.optional = optional
        self.in_up = in_up
        self.tag = tag if callable(tag) else _tag(tag)
        self.dockerfile = _inside(dockerfile, "dockerfile")
        self.context = _inside(context, "build context")
        self.inputs = tuple(dict.fromkeys(_inside(path, "input") for path in inputs))
        self.skip = tuple(skip)
        self.build_args = build_args if callable(build_args) else _args(build_args or {})

    def _rendered(self, ctx: Context) -> tuple[str, dict[str, str]]:
        """The tag and the build arguments, rendered for this context and checked."""
        with demo_code(f"image {self.name}'s tag or build arguments"):
            tag = _tag(self.tag(ctx) if callable(self.tag) else self.tag)
            args = _args(self.build_args(ctx) if callable(self.build_args) else self.build_args)
        return tag, args

    def _lacks(self, path: str) -> Problem:
        return Problem(f"{path} is missing: check out the whole repository", self.readme)

    def _hash(self, ctx: Context, args: Mapping[str, str]) -> str | Problem:
        """The hash of the image's inputs; a Problem when the checkout lacks one of them."""
        described: dict[str, str | Path] = {
            "context": self.context,
            "build_args": json.dumps(sorted(args.items())),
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
        ctx.run_logged([*argv, str(context)])


def docker_image(
    name: str,
    tag: str | Callable[[Context], str],
    *,
    dockerfile: str,
    context: str = ".",
    inputs: Sequence[str],
    build_args: Mapping[str, str] | Callable[[Context], Mapping[str, str]] | None = None,
    skip: Sequence[str] = DEFAULT_SKIP,
    readme: str,
    optional: bool = False,
    in_up: str = "check",
):
    """The Docker image `tag` on the host, built from `dockerfile` (in the checkout) with the
    folder `context` as its build context, built again when `inputs` (files and folders of the
    checkout; `skip` names are left out of folders), the Dockerfile or the build arguments
    change. `tag` and `build_args` may be functions of the context. The step's role is the host.
    Without Docker the check raises DockerUnavailable (exit 6).

    The context's contents enter the hash only through `inputs`: with the default `context="."`
    the `inputs` must cover everything the Dockerfile `COPY`s. A tag takes no registry port
    (`host:5000/x`) and no digest (`@sha256:...`).

    Build arguments are settings, not secrets: their values show in `ps` and in setup.log."""
    return _DockerImage(
        name, tag, dockerfile, context, inputs, build_args, skip, readme, optional, in_up
    )
