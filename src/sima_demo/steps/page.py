"""Ready-made steps for the demo's page: a Node to build it with, and its build.

Node: the container's when it is new enough for the page's build, else the demo's own, pinned by
version and sha256, in the checkout's `.demo/tools`. The page: `npm ci` when its packages changed,
`npm run build` when its inputs changed, each decided by a hash kept in the checkout's `.demo`.
"""

from __future__ import annotations

import hashlib
import os
import platform
import re
import shutil
from collections.abc import Iterable
from pathlib import Path
from typing import TYPE_CHECKING

from sima_demo.steps import Problem, StepFailed
from sima_demo.steps._files import SHA256, checkout_file, sha256_of

if TYPE_CHECKING:
    from sima_demo.context import Context

NODE_VERSION = re.compile(r"\d+\.\d+\.\d+")
NODE_ARCHES = {"x86_64": "x64", "amd64": "x64", "aarch64": "arm64", "arm64": "arm64"}
# What the page's build (Angular) takes: Node 22.22 or later 22, or 24.15 or later.
NEEDED_NODE = "Node 22.22 or 24.15 or newer"
TOOLS = "tools"  # in the checkout's .demo
NPM_HASH = "npm.hash"  # in the checkout's .demo: the packages `npm ci` installed
PAGE_HASH = "page.hash"  # in the checkout's .demo: the inputs of the last good build


def new_enough(version: str) -> bool:
    """`version` (as `node -p process.versions.node` prints it) can build the page."""
    match = re.fullmatch(r"v?(\d+)\.(\d+)\.\d+", version.strip())
    if match is None:
        return False
    major, minor = int(match[1]), int(match[2])
    return (major == 22 and minor >= 22) or (major == 24 and minor >= 15) or major > 24


def container_node(ctx: Context) -> Path | None:
    """The folder of the `node` on the host's PATH, when it is new enough for the page."""
    found = shutil.which("node", path=ctx.host.environ.get("PATH", os.defpath))
    if found is None:
        return None
    result = ctx.host.runner([found, "-p", "process.versions.node"])
    if result.returncode == 0 and new_enough(result.stdout):
        return Path(found).parent
    return None


class _Node:
    name = "node"
    readme = "Page"
    fixable = True

    def __init__(self, version: str, sha256: dict[str, str]):
        if not isinstance(version, str) or not NODE_VERSION.fullmatch(version):
            raise ValueError(f"{version!r} is not a Node version (like 24.22.2)")
        if (
            not isinstance(sha256, dict)
            or not sha256
            or not set(sha256) <= set(NODE_ARCHES.values())
            or not all(
                isinstance(value, str) and SHA256.fullmatch(value) for value in sha256.values()
            )
        ):
            arches = ", ".join(sorted(set(NODE_ARCHES.values())))
            raise ValueError(
                f"sha256 is not a table of Node's architectures ({arches}) to the sha256 of "
                "their tarballs"
            )
        self.version = version
        self.sha256 = dict(sha256)

    def own(self, ctx: Context) -> Path:
        return ctx.host_state / TOOLS / f"node-v{self.version}"

    def bin(self, ctx: Context) -> Path | None:
        """The folder of the Node the page builds with: the demo's own when it is there, else
        the container's when it is new enough; None when there is neither."""
        own = self.own(ctx) / "bin"
        if (own / "node").is_file() and os.access(own / "node", os.X_OK):
            return own
        return container_node(ctx)

    def check(self, ctx: Context) -> Problem | None:
        if self.bin(ctx) is not None:
            return None
        return Problem(f"no {NEEDED_NODE} for the page's build", self.readme)

    def fix(self, ctx: Context) -> None:
        machine = platform.machine()
        arch = NODE_ARCHES.get(machine)
        if arch is None:
            raise StepFailed(f"Node has no download for this machine ({machine})")
        sha256 = self.sha256.get(arch)
        if sha256 is None:
            raise StepFailed(f"the demo pins no sha256 for Node {self.version} on {arch}")
        tools = ctx.host_state / TOOLS
        stem = f"node-v{self.version}-linux-{arch}"
        tarball, unpacked, own = tools / f"{stem}.tar.xz", tools / "unpacked", self.own(ctx)
        for leftover in (tarball, unpacked, own):
            ctx.delete_host_if_present(leftover)
        tools.mkdir(parents=True, exist_ok=True)
        ctx.say(f"  downloading Node {self.version} for the page's build")
        try:
            url = f"https://nodejs.org/dist/v{self.version}/{tarball.name}"
            ctx.run_logged(["curl", "-fsSL", "--max-time", "300", "-o", str(tarball), url])
            if sha256_of(tarball) != sha256:
                raise StepFailed(
                    f"the download {tarball.name} does not have the sha256 the demo pins"
                )
            unpacked.mkdir()
            ctx.run_logged(["tar", "-xJf", str(tarball), "-C", str(unpacked)])
            if not (unpacked / stem).is_dir():
                raise StepFailed(f"{tarball.name} has no {stem}")
            os.rename(unpacked / stem, own)
        finally:
            for leftover in (tarball, unpacked):
                ctx.delete_host_if_present(leftover)


def node(version: str, sha256: dict[str, str]):
    """A Node for the page's build: the container's when it is new enough, else Node `version`
    from nodejs.org, checked against `sha256` (architecture, `x64` or `arm64`, to the sha256 of
    its `linux` tarball), in the checkout's `.demo/tools`."""
    return _Node(version, sha256)


def _hash_files(folder: Path, paths: Iterable[Path]) -> str:
    """One hash of the files' paths (inside `folder`) and contents; missing files are left out."""
    digest = hashlib.sha256()
    for path in sorted({path for path in paths if path.is_file()}):
        entry = f"{path.relative_to(folder).as_posix()}\0{sha256_of(path)}\n"
        digest.update(entry.encode("utf-8", errors="surrogateescape"))
    return digest.hexdigest()


def deps_hash(ui: Path) -> str:
    """What the page's packages depend on: a change means `npm ci` again. The kit may come as a
    tarball in vendor/ or from a registry."""
    return _hash_files(ui, [ui / "package-lock.json", *ui.glob("vendor/*.tgz")])


def inputs_hash(ui: Path) -> str:
    """What the page's build depends on: a change means building again."""
    sources = [path for folder in ("src", "public") for path in (ui / folder).rglob("*")]
    configs = [ui / "package.json", ui / "package-lock.json", ui / "angular.json"]
    return _hash_files(
        ui, [*sources, *configs, *ui.glob("tsconfig*.json"), *ui.glob("vendor/*.tgz")]
    )


def _read(path: Path) -> str | None:
    return path.read_text().strip() if path.is_file() else None


def _write(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(value + "\n")


class _Page:
    name = "page"
    readme = "Page"
    fixable = True

    def __init__(self, build_dir: str):
        self.build_dir = checkout_file(build_dir, "page folder")

    def _missing(self) -> str:
        return f"{self.build_dir} is missing: check out the whole repository"

    def check(self, ctx: Context) -> Problem | None:
        ui = ctx.checkout / self.build_dir
        if not ui.is_dir():
            return Problem(self._missing(), self.readme)
        dist = ui / "dist"
        built = dist.is_dir() and any(dist.rglob("index.html"))
        if built and _read(ctx.host_state / PAGE_HASH) == inputs_hash(ui):
            return None
        return Problem("the page is not built, or its sources changed since", self.readme)

    def fix(self, ctx: Context) -> None:
        ui = ctx.checkout / self.build_dir
        if not ui.is_dir():
            raise StepFailed(self._missing())
        nodes = [step for step in ctx.demo.steps if isinstance(step, _Node)]
        bin = nodes[0].bin(ctx) if nodes else container_node(ctx)
        if bin is None:
            raise StepFailed(f"no {NEEDED_NODE} for the page's build")
        deps, inputs = deps_hash(ui), inputs_hash(ui)
        npm_hash, page_hash = ctx.host_state / NPM_HASH, ctx.host_state / PAGE_HASH
        env = {"PATH": f"{bin}{os.pathsep}{ctx.host.environ.get('PATH', os.defpath)}"}
        ctx.say("  building the page")
        if _read(npm_hash) != deps or not (ui / "node_modules").is_dir():
            ctx.delete_host_if_present(npm_hash)  # a failed install installs again
            ctx.run_logged(["npm", "ci", "--no-audit", "--no-fund"], cwd=ui, env=env)
            _write(npm_hash, deps)
        ctx.delete_host_if_present(page_hash)  # a failed build builds again
        ctx.run_logged(["npm", "run", "build"], cwd=ui, env=env)
        _write(page_hash, inputs)


def page(build_dir: str = "ui"):
    """The page in `build_dir` (a folder of the checkout) is built: `npm ci` when its packages
    changed, `npm run build` when its sources, packages or build settings changed. Its Node is
    the demo's node step's, else the container's."""
    return _Page(build_dir)
