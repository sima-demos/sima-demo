"""A ready-made step for a demo's C++ program: built with CMake on the host for the board.

The build runs where `./demo.py` runs, in the Neat SDK container, whose login shell (`bash -l`)
sets the cross compiler and its flags (`CXX`, `CXXFLAGS`, `LDFLAGS`, `SYSROOT`, pkg-config's
variables); CMake takes them from the environment, or from a toolchain file the demo names. The
build tree is the checkout's `.demo/cmake/trees/<target>`, made afresh for every build, so a changed
environment always reaches the compiler; the program is then put into the checkout's
`<build_dir>/<target>`, where the board runs it (straight from the checkout, or from its copy).
"""

from __future__ import annotations

import hashlib
import os
import re
import shlex
import shutil
import stat
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING

from sima_demo.context import HOST_STATE
from sima_demo.safety import write_replacing
from sima_demo.steps import Problem, StepFailed, kind_of, own_identity
from sima_demo.steps._files import checkout_file
from sima_demo.steps.stamp import HostStamp, hash_files

if TYPE_CHECKING:
    from collections.abc import Sequence

    from sima_demo.context import Context
    from sima_demo.steps import Step

CMAKE = "cmake"  # in the checkout's .demo: the hashes of the builds' inputs and their trees
TREES = "trees"  # in CMAKE: one build tree per target, apart from the hash files
DEFAULT_COMPILER = "aarch64-linux-gnu-g++"  # what the SDK's login shell sets as $CXX
TARGET = re.compile(r"[A-Za-z0-9_+-][A-Za-z0-9_.+-]*")  # a CMake target that is a file name
# What the SDK's login shell sets for a cross build and CMake (or pkg-config under it) reads: a
# change to any of them means building again. (PATH is hashed too, as is the compiler's version.)
BUILD_ENV = (
    "PATH",
    "CC",
    "CXX",
    "CFLAGS",
    "CXXFLAGS",
    "CPPFLAGS",
    "LDFLAGS",
    "SYSROOT",
    "PKG_CONFIG_PATH",
    "PKG_CONFIG_LIBDIR",
    "PKG_CONFIG_SYSROOT_DIR",
)


class _CMakeCross:
    readme = "Build"
    fixable = True

    def __init__(
        self,
        source: str,
        target: str,
        build_dir: str,
        toolchain: str | None,
        name: str | None,
        readme: str | None,
    ):
        self.source = checkout_file(source, "source folder")
        if not isinstance(target, str) or not TARGET.fullmatch(target):
            raise ValueError(f"the target {target!r} is not a CMake target that is a file name")
        self.build_dir = checkout_file(build_dir, "build folder")
        source_parts = PurePosixPath(self.source).parts
        if PurePosixPath(self.build_dir).parts[: len(source_parts)] == source_parts:
            raise ValueError(
                f"the build folder {build_dir!r} is inside the source folder {source!r}, whose "
                "every file the build depends on"
            )
        if PurePosixPath(self.build_dir).parts[:1] == (HOST_STATE,):
            raise ValueError(
                f"the build folder {build_dir!r} is inside {HOST_STATE}, which the library "
                "empties and which a copy of the checkout leaves out"
            )
        self.toolchain = None if toolchain is None else checkout_file(toolchain, "toolchain file")
        self.target = target
        self.name, self.readme = own_identity(target, self.readme, name, readme)

    def _tree(self, ctx: Context) -> Path:
        return ctx.host_state / CMAKE / TREES / self.target

    def _stamp(self, ctx: Context) -> HostStamp:
        return HostStamp(ctx.host_state / CMAKE / f"{self.target}.hash")

    def _program(self, ctx: Context) -> Path:
        return ctx.checkout / self.build_dir / self.target

    def _missing(self, ctx: Context) -> str | None:
        """What the build needs from the checkout and is not there."""
        needed = [f"{self.source}/CMakeLists.txt", *([self.toolchain] if self.toolchain else [])]
        for path in needed:
            if not (ctx.checkout / path).is_file():
                return f"{path} is missing: check out the whole repository"
        return None

    def _compiler_version(self, ctx: Context) -> str:
        """What the compiler (`$CXX`, else the SDK's default) says to `--version`; empty when it
        does not run, which the fix reports as no cross compiler or a failed build."""
        compiler = shlex.split(ctx.host.environ.get("CXX") or DEFAULT_COMPILER)
        result = ctx.host.runner([*compiler, "--version"], env=ctx.host.environ)
        return result.stdout if result.returncode == 0 else ""

    def _build_inputs(self, ctx: Context) -> str:
        """What the program depends on: the source folder's files, the toolchain file, the build
        environment and the compiler's version. Not covered: the sysroot's contents (a changed
        `SYSROOT` path is)."""
        files = list((ctx.checkout / self.source).rglob("*"))
        if self.toolchain:
            files.append(ctx.checkout / self.toolchain)
        digest = hashlib.sha256(hash_files(ctx.checkout, files).encode())
        for name in BUILD_ENV:
            digest.update(f"{name}={ctx.host.environ.get(name, '')}\0".encode())
        digest.update(f"compiler={self._compiler_version(ctx)}\0".encode())
        return digest.hexdigest()

    def check(self, ctx: Context) -> Problem | None:
        if missing := self._missing(ctx):
            return Problem(missing, self.readme)
        program = self._program(ctx)
        built = program.is_file() and os.access(program, os.X_OK)
        if built and self._stamp(ctx).read() == self._build_inputs(ctx):
            return None
        return Problem(
            f"{self.target} is not built, or its sources or build environment changed since",
            self.readme,
        )

    def fix(self, ctx: Context) -> None:
        if missing := self._missing(ctx):
            raise StepFailed(missing)
        if not self.toolchain and not ctx.host.environ.get("CXX"):
            raise StepFailed(
                "no cross compiler: $CXX is not set and the demo names no toolchain file (run "
                "./demo.py in a login shell of the Neat SDK container: bash -l)"
            )
        cmake = shutil.which("cmake", path=ctx.host.environ.get("PATH", os.defpath))
        if cmake is None:
            raise StepFailed("cmake is not on the PATH (the Neat SDK container has it)")
        tree, stamp, program = self._tree(ctx), self._stamp(ctx), self._program(ctx)
        inputs = self._build_inputs(ctx)
        stamp.clear(ctx)  # a failed build builds again
        ctx.delete_host_if_present(tree)  # CMake keeps the environment of its first configure
        ctx.say(f"  building {self.target}")
        configure = ["cmake", "-S", str(ctx.checkout / self.source), "-B", str(tree)]
        if self.toolchain:
            configure.append(f"-DCMAKE_TOOLCHAIN_FILE={ctx.checkout / self.toolchain}")
        configure.append(f"-DCMAKE_RUNTIME_OUTPUT_DIRECTORY={tree / 'bin'}")
        ctx.run_logged(configure)
        build = ["cmake", "--build", str(tree), "--target", self.target]
        ctx.run_logged([*build, "--parallel", str(os.cpu_count() or 1)])
        built = tree / "bin" / self.target
        if not built.is_file():
            raise StepFailed(
                f"the build made no {self.target} in {built.parent} (does the CMakeLists.txt "
                "set its own output folder?)"
            )
        # Replaced, not overwritten: a program the board runs from an nfs checkout keeps running.
        program.parent.mkdir(parents=True, exist_ok=True)
        with built.open("rb") as copied:
            write_replacing(program, copied, mode=stat.S_IMODE(built.stat().st_mode))
        stamp.write(inputs)


def check_cmake_targets(steps: Sequence[Step]) -> None:
    """ValueError when two `cmake_cross` steps among `steps` build one target: they would share
    its build tree and stamp (in `.demo/cmake`), so each build would make the other's outdated and
    `setup` would never settle."""
    seen: dict[str, str] = {}
    for step in steps:
        if isinstance(own := kind_of(step), _CMakeCross):
            if own.target in seen:
                raise ValueError(
                    f"the cmake_cross steps {seen[own.target]!r} and {step.name!r} both build the "
                    f"target {own.target!r}: they would share its build tree and stamp, each "
                    "making the other's build outdated, so setup would never settle; give each "
                    "its own target"
                )
            seen[own.target] = step.name


def cmake_cross(
    source: str,
    target: str,
    *,
    build_dir: str = "board/build",
    toolchain: str | None = None,
    name: str | None = None,
    readme: str | None = None,
):
    """The C++ program `target`, built with CMake from the checkout's folder `source` (with its
    CMakeLists.txt) for the board, is in the checkout's `<build_dir>/<target>`; built again when
    a file in `source`, the toolchain file or the build environment (`BUILD_ENV`) changed.

    The compiler is the environment's (`$CXX`, as the SDK's login shell sets it), or the one the
    checkout's `toolchain` file names (passed as CMAKE_TOOLCHAIN_FILE). The step is named after
    the target and points to the README section "Build" unless `name` and `readme` say otherwise.
    """
    return _CMakeCross(source, target, build_dir, toolchain, name, readme)
