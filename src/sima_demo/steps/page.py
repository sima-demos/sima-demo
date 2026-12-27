"""Ready-made steps for the demo's page: a Node to build it with, and its build.

Node: the container's when it is new enough for the page's build, else the demo's own, pinned by
version and sha256, in the checkout's `.demo/tools`. The page: `npm ci` when its packages changed,
`npm run build` when its inputs changed, each decided by a hash kept in the checkout's `.demo`.
"""

from __future__ import annotations

import os
import platform
import re
import shutil
import tarfile
from pathlib import Path
from typing import TYPE_CHECKING

from sima_demo.steps import Problem, StepFailed, kind_of, own_identity
from sima_demo.steps._files import SHA256, checkout_file
from sima_demo.steps.stamp import HostStamp, hash_files, sha256_of

if TYPE_CHECKING:
    from collections.abc import Sequence

    from sima_demo.context import Context
    from sima_demo.steps import Step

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


def unpack_xz(tarball: Path, into: Path) -> None:
    """Unpack the .tar.xz `tarball` into the folder `into` with Python's own xz support, so the
    host needs no `xz` program (the SDK container has none). tarfile's `data` filter refuses a
    member that would land outside `into` or link out of it, and device files."""
    try:
        with tarfile.open(tarball, "r:xz") as archive:
            archive.extractall(into, filter="data")
    except (OSError, EOFError, tarfile.TarError) as error:
        raise StepFailed(f"{tarball.name} could not be unpacked: {error}") from None


class _Node:
    name = "node"
    readme = "Page"
    fixable = True

    def __init__(self, version: str, sha256: dict[str, str], name: str | None, readme: str | None):
        self.name, self.readme = own_identity(self.name, self.readme, name, readme)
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
            unpack_xz(tarball, unpacked)
            if not (unpacked / stem).is_dir():
                raise StepFailed(f"{tarball.name} has no {stem}")
            os.rename(unpacked / stem, own)
        finally:
            for leftover in (tarball, unpacked):
                ctx.delete_host_if_present(leftover)


def node(
    version: str,
    sha256: dict[str, str],
    *,
    name: str | None = None,
    readme: str | None = None,
):
    """A Node for the page's build: the container's when it is new enough, else Node `version`
    from nodejs.org, checked against `sha256` (architecture, `x64` or `arm64`, to the sha256 of
    its `linux` tarball), in the checkout's `.demo/tools`. `name` and `readme` (default `node` and
    `Page`) name the step and the README section its problems point to."""
    return _Node(version, sha256, name, readme)


def check_one_page(steps: Sequence[Step]) -> None:
    """ValueError when two `page` steps are among `steps`: they would share the page's stamps
    (`.demo/npm.hash`, `.demo/page.hash`), so each build would make the other's step outdated and
    `setup` would never settle."""
    pages = [step.name for step in steps if isinstance(kind_of(step), _Page)]
    if len(pages) > 1:
        raise ValueError(
            f"the steps {pages[0]!r} and {pages[1]!r} are both page steps: a demo builds one page, "
            f"and two share its stamps ({NPM_HASH}, {PAGE_HASH}), each making the other's build "
            "outdated, so setup would never settle"
        )


def deps_hash(ui: Path) -> str:
    """What the page's packages depend on: a change means `npm ci` again. The kit may come as a
    tarball in vendor/ or from a registry."""
    return hash_files(ui, [ui / "package-lock.json", *ui.glob("vendor/*.tgz")])


def build_inputs(ui: Path) -> str:
    """What the page's build depends on: a change means building again."""
    sources = [path for folder in ("src", "public") for path in (ui / folder).rglob("*")]
    configs = [ui / "package.json", ui / "package-lock.json", ui / "angular.json"]
    return hash_files(
        ui, [*sources, *configs, *ui.glob("tsconfig*.json"), *ui.glob("vendor/*.tgz")]
    )


class _Page:
    name = "page"
    readme = "Page"
    fixable = True

    def __init__(self, build_dir: str, name: str | None, readme: str | None):
        self.name, self.readme = own_identity(self.name, self.readme, name, readme)
        self.build_dir = checkout_file(build_dir, "page folder")

    def _missing(self) -> str:
        return f"{self.build_dir} is missing: check out the whole repository"

    def check(self, ctx: Context) -> Problem | None:
        ui = ctx.checkout / self.build_dir
        if not ui.is_dir():
            return Problem(self._missing(), self.readme)
        dist = ui / "dist"
        built = dist.is_dir() and any(dist.rglob("index.html"))
        if built and HostStamp(ctx.host_state / PAGE_HASH).read() == build_inputs(ui):
            return None
        return Problem("the page is not built, or its sources changed since", self.readme)

    def fix(self, ctx: Context) -> None:
        ui = ctx.checkout / self.build_dir
        if not ui.is_dir():
            raise StepFailed(self._missing())
        nodes = [step for step in map(kind_of, ctx.demo.steps) if isinstance(step, _Node)]
        bin = nodes[0].bin(ctx) if nodes else container_node(ctx)
        if bin is None:
            raise StepFailed(f"no {NEEDED_NODE} for the page's build")
        deps, inputs = deps_hash(ui), build_inputs(ui)
        npm_stamp, page_stamp = (
            HostStamp(ctx.host_state / NPM_HASH),
            HostStamp(ctx.host_state / PAGE_HASH),
        )
        env = {"PATH": f"{bin}{os.pathsep}{ctx.host.environ.get('PATH', os.defpath)}"}
        ctx.say("  building the page")
        if npm_stamp.read() != deps or not (ui / "node_modules").is_dir():
            npm_stamp.clear(ctx)  # a failed install installs again
            ctx.run_logged(["npm", "ci", "--no-audit", "--no-fund"], cwd=ui, env=env)
            npm_stamp.write(deps)
        page_stamp.clear(ctx)  # a failed build builds again
        ctx.run_logged(["npm", "run", "build"], cwd=ui, env=env)
        page_stamp.write(inputs)


def page(build_dir: str = "ui", *, name: str | None = None, readme: str | None = None):
    """The page in `build_dir` (a folder of the checkout) is built: `npm ci` when its packages
    changed, `npm run build` when its sources, packages or build settings changed. Its Node is
    the demo's node step's, else the container's. `name` and `readme` (default `page` and `Page`)
    name the step and the README section its problems point to."""
    return _Page(build_dir, name, readme)
