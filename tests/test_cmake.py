"""The ready-made C++ build `cmake_cross` against a stubbed cmake, and once with the real one.

The stub plays cmake as the step uses it: a configure (`-S <source> -B <tree> ...`) that records
its arguments and the compiler environment in the tree, and a build (`--build <tree> --target
<target>`) that writes the target into the configure's runtime output folder. Deletes happen only
inside the test's checkout (the remover refuses anything else).
"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest

from sima_demo import Demo, StepFailed
from sima_demo.safety import UnsafeDelete
from sima_demo.steps.cmake import cmake_cross
from sima_demo.testing import BOARD_ADDRESS, make_context, stub_executables

TARGET = "gestures"
SOURCE = "board/inference"
CROSS_ENV = {"CXX": "aarch64-linux-gnu-g++", "CXXFLAGS": "-O2", "SYSROOT": "/opt/sysroot"}

CMAKE = r"""#!/usr/bin/env python3
import json, os, sys
stub = os.environ["STUB"]
args = sys.argv[1:]
with open(f"{stub}/calls", "a") as calls:
    calls.write("cmake " + " ".join(args) + "\n")
if os.path.exists(f"{stub}/cmake-fails"):
    print("CMake Error: the build failed", file=sys.stderr)
    sys.exit(1)
if args[0] == "--build":
    tree = args[1]
    with open(f"{tree}/configured.json") as file:
        configured = json.load(file)
    if os.path.exists(f"{stub}/cmake-makes-nothing"):
        sys.exit(0)
    out = configured["runtime"]
    os.makedirs(out, exist_ok=True)
    binary = f"{out}/{args[args.index('--target') + 1]}"
    with open(binary, "w") as file:
        file.write(f"#!/bin/sh\necho built by {configured['CXX']} {configured['CXXFLAGS']}\n")
    os.chmod(binary, 0o755)
    sys.exit(0)
source, tree = args[args.index("-S") + 1], args[args.index("-B") + 1]
assert os.path.isfile(f"{source}/CMakeLists.txt"), "no CMakeLists.txt"
assert not os.path.exists(f"{tree}/configured.json"), "configured on top of an old tree"
os.makedirs(tree, exist_ok=True)
option = "-DCMAKE_RUNTIME_OUTPUT_DIRECTORY="
runtime = next(a.removeprefix(option) for a in args if a.startswith(option))
with open(f"{tree}/configured.json", "w") as file:
    json.dump({"runtime": runtime, "CXX": os.environ.get("CXX", ""),
               "CXXFLAGS": os.environ.get("CXXFLAGS", "")}, file)
"""


COMPILER = """#!/bin/sh
cat "$STUB/compiler-version" 2>/dev/null || echo "g++ 12.2"
"""


class Rig:
    """A checkout with a C++ source folder and a stubbed cmake on the host's PATH."""

    def __init__(self, root: Path, step=None):
        self.root = root
        self.checkout = root / "checkout"
        source = self.checkout / SOURCE
        source.mkdir(parents=True)
        (source / "CMakeLists.txt").write_text("project(gestures CXX)\n")
        (source / "main.cpp").write_text("int main() { return 0; }\n")
        self.stub = root / "stub"
        self.base_environ = {
            **stub_executables(self.stub, {"cmake": CMAKE, "aarch64-linux-gnu-g++": COMPILER}),
            "STUB": str(self.stub),
        }
        self.step = step or cmake_cross(SOURCE, TARGET)
        self.demo = Demo("gestures", "gestures_demo", steps=[self.step])
        self.ctx = self.context()

    def context(self, environ: dict[str, str] | None = None):
        """A context for the checkout; `environ` replaces the cross environment."""
        environ = {**self.base_environ, **(CROSS_ENV if environ is None else environ)}
        return make_context(self.demo, self.checkout, environ=environ)

    def calls(self) -> list[str]:
        path = self.stub / "calls"
        return path.read_text().splitlines() if path.exists() else []

    def clear_calls(self) -> None:
        (self.stub / "calls").unlink(missing_ok=True)

    def set(self, name: str) -> None:
        (self.stub / name).touch()

    def unset(self, name: str) -> None:
        (self.stub / name).unlink(missing_ok=True)

    @property
    def binary(self) -> Path:
        return self.checkout / "board" / "build" / TARGET

    @property
    def tree(self) -> Path:
        return self.checkout / ".demo" / "cmake" / "trees" / TARGET


@pytest.fixture
def rig(tmp_path: Path) -> Rig:
    return Rig(tmp_path)


def build(rig: Rig, ctx=None) -> None:
    ctx = ctx or rig.ctx
    assert rig.step.check(ctx) is not None
    rig.step.fix(ctx)
    assert rig.step.check(ctx) is None


def test_the_build_is_missing_until_the_fix_configures_and_builds_it(rig: Rig):
    problem = rig.step.check(rig.ctx)
    assert problem.message == (
        f"{TARGET} is not built, or its sources or build environment changed since"
    )
    assert problem.readme == "Build"
    assert rig.calls() == []  # a check runs nothing
    rig.step.fix(rig.ctx)
    assert rig.calls() == [
        f"cmake -S {rig.checkout / SOURCE} -B {rig.tree} "
        f"-DCMAKE_RUNTIME_OUTPUT_DIRECTORY={rig.tree / 'bin'}",
        f"cmake --build {rig.tree} --target {TARGET} --parallel {os.cpu_count() or 1}",
    ]
    assert rig.binary.read_text().endswith("built by aarch64-linux-gnu-g++ -O2\n")
    assert rig.binary.stat().st_mode & 0o111
    assert rig.step.check(rig.ctx) is None
    log = (rig.checkout / ".demo" / "logs" / "setup.log").read_text()
    assert f"$ cmake -S {rig.checkout / SOURCE}" in log and "$ cmake --build" in log


def test_an_unchanged_build_is_not_built_again(rig: Rig):
    build(rig)
    rig.clear_calls()
    assert rig.step.check(rig.context()) is None
    assert rig.calls() == []


def test_a_changed_source_builds_again_from_a_fresh_tree(rig: Rig):
    build(rig)
    (rig.checkout / SOURCE / "main.cpp").write_text("int main() { return 1; }\n")
    rig.clear_calls()
    build(rig)  # the stub refuses to configure on top of an old tree
    assert [call.split()[1] for call in rig.calls()] == ["-S", "--build"]
    assert str(rig.tree) in rig.ctx.host.remover.removed


def test_a_new_file_in_the_source_builds_again(rig: Rig):
    build(rig)
    (rig.checkout / SOURCE / "gesture").mkdir()
    (rig.checkout / SOURCE / "gesture" / "app.h").write_text("#pragma once\n")
    assert rig.step.check(rig.ctx) is not None


@pytest.mark.parametrize(
    "changed",
    [
        {**CROSS_ENV, "CXXFLAGS": "-O3"},
        {**CROSS_ENV, "SYSROOT": "/opt/other-sysroot"},
        {**CROSS_ENV, "LDFLAGS": "-Wl,--as-needed"},
        {**CROSS_ENV, "PKG_CONFIG_SYSROOT_DIR": "/opt/sysroot"},
    ],
)
def test_a_changed_build_environment_builds_again(rig: Rig, changed: dict[str, str]):
    build(rig)
    ctx = rig.context(changed)
    build(rig, ctx)
    if "CXXFLAGS" in changed:
        assert rig.binary.read_text().endswith(f"{changed['CXXFLAGS']}\n")


def test_a_changed_compiler_builds_again(rig: Rig):
    build(rig)
    (rig.stub / "compiler-version").write_text("g++ 13.1\n")
    assert rig.step.check(rig.ctx) is not None
    build(rig)


def test_a_changed_path_builds_again(rig: Rig):
    build(rig)
    other = rig.base_environ["PATH"] + ":/opt/tools"
    assert rig.step.check(rig.context({**CROSS_ENV, "PATH": other})) is not None


def test_a_compiler_that_is_not_there_does_not_fail_the_check(rig: Rig):
    ctx = rig.context({**CROSS_ENV, "CXX": "no-such-g++"})
    build(rig, ctx)


def test_the_default_compiler_is_asked_for_its_version_when_cxx_is_unset(tmp_path: Path):
    rig = Rig(tmp_path, cmake_cross(SOURCE, TARGET, toolchain="cmake/aarch64.cmake"))
    toolchain = rig.checkout / "cmake" / "aarch64.cmake"
    toolchain.parent.mkdir()
    toolchain.write_text("set(CMAKE_SYSTEM_NAME Linux)\n")
    ctx = rig.context({})
    build(rig, ctx)
    (rig.stub / "compiler-version").write_text("g++ 13.1\n")
    assert rig.step.check(ctx) is not None


def test_the_build_is_run_with_as_many_jobs_as_the_host_has_cpus(rig: Rig, monkeypatch):
    monkeypatch.setattr("os.cpu_count", lambda: 6)
    rig.step.fix(rig.ctx)
    assert rig.calls()[1].endswith("--parallel 6")
    monkeypatch.setattr("os.cpu_count", lambda: None)
    rig.clear_calls()
    rig.step.fix(rig.ctx)
    assert rig.calls()[1].endswith("--parallel 1")


def test_a_target_named_like_another_targets_hash_file_does_not_collide(tmp_path: Path):
    first = Rig(tmp_path, cmake_cross(SOURCE, "x"))
    build(first)
    other = cmake_cross(SOURCE, "x.hash")
    other_demo = Demo("gestures", "gestures_demo", steps=[other])
    ctx = make_context(other_demo, first.checkout, environ=first.ctx.host.environ)
    assert other.check(ctx) is not None
    other.fix(ctx)
    assert other.check(ctx) is None
    assert first.step.check(first.ctx) is None


def test_an_unrelated_variable_does_not_build_again(rig: Rig):
    build(rig)
    assert rig.step.check(rig.context({**CROSS_ENV, "TERM": "dumb"})) is None


def test_without_a_cross_compiler_the_fix_says_how_to_get_one(rig: Rig):
    ctx = rig.context({})
    with pytest.raises(StepFailed, match=r"no cross compiler: \$CXX is not set.*bash -l"):
        rig.step.fix(ctx)
    assert rig.calls() == []


def test_a_toolchain_file_is_passed_and_is_part_of_the_build(tmp_path: Path):
    rig = Rig(tmp_path, cmake_cross(SOURCE, TARGET, toolchain="cmake/aarch64.cmake"))
    toolchain = rig.checkout / "cmake" / "aarch64.cmake"
    toolchain.parent.mkdir()
    toolchain.write_text("set(CMAKE_SYSTEM_NAME Linux)\n")
    ctx = rig.context({})  # the toolchain file names the compiler: no $CXX needed
    build(rig, ctx)
    assert f"-DCMAKE_TOOLCHAIN_FILE={toolchain}" in rig.calls()[0]
    toolchain.write_text("set(CMAKE_SYSTEM_NAME Linux)\nset(CMAKE_SYSTEM_PROCESSOR aarch64)\n")
    assert rig.step.check(ctx) is not None


def test_a_missing_toolchain_file_or_source_folder_is_reported(tmp_path: Path):
    rig = Rig(tmp_path, cmake_cross(SOURCE, TARGET, toolchain="cmake/aarch64.cmake"))
    assert rig.step.check(rig.ctx).message == (
        "cmake/aarch64.cmake is missing: check out the whole repository"
    )
    with pytest.raises(StepFailed, match="cmake/aarch64.cmake is missing"):
        rig.step.fix(rig.ctx)
    shutil.rmtree(rig.checkout / SOURCE)
    assert rig.step.check(rig.ctx).message == (
        f"{SOURCE}/CMakeLists.txt is missing: check out the whole repository"
    )


def test_a_failed_build_is_built_again(rig: Rig):
    build(rig)
    (rig.checkout / SOURCE / "main.cpp").write_text("int main() { broken }\n")
    rig.set("cmake-fails")
    with pytest.raises(StepFailed, match="cmake failed with exit status 1: CMake Error"):
        rig.step.fix(rig.ctx)
    assert rig.step.check(rig.ctx) is not None
    rig.unset("cmake-fails")
    (rig.checkout / SOURCE / "main.cpp").write_text("int main() { return 0; }\n")
    # back to the sources of the last good build: built again all the same
    assert rig.step.check(rig.ctx) is not None
    build(rig)


def test_a_build_that_makes_no_target_says_so(rig: Rig):
    rig.set("cmake-makes-nothing")
    with pytest.raises(StepFailed, match=f"the build made no {TARGET}"):
        rig.step.fix(rig.ctx)
    assert not rig.binary.exists()


def test_without_cmake_the_fix_says_so(rig: Rig):
    ctx = rig.context({**CROSS_ENV, "PATH": str(rig.root / "empty")})
    with pytest.raises(StepFailed, match="cmake is not on the PATH"):
        rig.step.fix(ctx)


def test_the_build_deletes_only_inside_the_checkouts_demo_folder(rig: Rig):
    build(rig)
    (rig.checkout / SOURCE / "main.cpp").write_text("// changed\n")
    build(rig)
    demo_folder = rig.checkout / ".demo"
    removed = rig.ctx.host.remover.removed
    assert removed and all(Path(path).is_relative_to(demo_folder) for path in removed)


def test_setup_lists_the_build_under_its_target(rig: Rig):
    rig.ctx.demo.run(["setup", "--check", "--board", BOARD_ADDRESS], host=rig.ctx.host)
    assert (
        f"  missing   {TARGET}: {TARGET} is not built, or its sources or build environment "
        "changed since [README.md, Requirements: Build]"
    ) in rig.ctx.host.stdout.getvalue()


@pytest.mark.parametrize(
    ("args", "options"),
    [
        (("../inference", TARGET), {}),
        (("/abs/inference", TARGET), {}),
        ((SOURCE, "a/b"), {}),
        ((SOURCE, ""), {}),
        ((SOURCE, ".hidden"), {}),
        ((SOURCE, TARGET), {"build_dir": "../build"}),
        ((SOURCE, TARGET), {"build_dir": f"{SOURCE}/build"}),
        ((SOURCE, TARGET), {"build_dir": SOURCE}),
        ((SOURCE, TARGET), {"build_dir": ".demo/build"}),
        ((SOURCE, TARGET), {"build_dir": ".demo"}),
        ((SOURCE, TARGET), {"toolchain": "/opt/toolchain.cmake"}),
    ],
)
def test_cmake_cross_refuses_arguments_it_cannot_use(args, options):
    with pytest.raises(ValueError):
        cmake_cross(*args, **options)


@pytest.mark.skipif(
    not (shutil.which("cmake") and shutil.which("c++")), reason="needs cmake and a C++ compiler"
)
def test_a_real_cmake_build_with_the_compiler_the_environment_names(tmp_path: Path):
    checkout = tmp_path / "checkout"
    source = checkout / SOURCE
    source.mkdir(parents=True)
    (source / "CMakeLists.txt").write_text(
        "cmake_minimum_required(VERSION 3.16)\n"
        "project(gestures CXX)\n"
        f"add_executable({TARGET} main.cpp)\n"
    )
    (source / "main.cpp").write_text(
        '#include <cstdio>\nint main() { std::printf("hello %d\\n", GREETING); }\n'
    )
    step = cmake_cross(SOURCE, TARGET)
    demo = Demo("gestures", "gestures_demo", steps=[step])
    environ = {
        "PATH": f"{Path(shutil.which('cmake')).parent}:/usr/bin:/bin",
        "HOME": str(tmp_path),
        "CXX": shutil.which("c++"),
        "CXXFLAGS": "-DGREETING=42",
    }
    ctx = make_context(demo, checkout, environ=environ)
    step.fix(ctx)
    assert step.check(ctx) is None
    binary = checkout / "board" / "build" / TARGET
    ran = subprocess.run([binary], capture_output=True, text=True, check=True)
    assert ran.stdout == "hello 42\n"


def old_inputs_hash(rig: Rig) -> str:
    """The inputs hash as the code before the stamps computed it, written out again here."""
    import hashlib

    from sima_demo.steps.cmake import BUILD_ENV

    folder = rig.checkout
    files = sorted(p for p in (folder / SOURCE).rglob("*") if p.is_file())
    inner = hashlib.sha256()
    for path in files:
        content = hashlib.sha256(path.read_bytes()).hexdigest()
        inner.update(f"{path.relative_to(folder).as_posix()}\0{content}\n".encode())
    digest = hashlib.sha256(inner.hexdigest().encode())
    environ = {**rig.base_environ, **CROSS_ENV}
    for name in BUILD_ENV:
        digest.update(f"{name}={environ.get(name, '')}\0".encode())
    digest.update(b"compiler=g++ 12.2\n\0")
    return digest.hexdigest()


def test_a_checkout_converged_by_the_old_code_does_not_build_again(rig: Rig):
    build(rig)
    stamp = rig.checkout / ".demo" / "cmake" / f"{TARGET}.hash"
    stamp.write_text(old_inputs_hash(rig) + "\n")  # as the code before the stamps wrote it
    rig.clear_calls()
    assert rig.step.check(rig.context()) is None
    assert rig.calls() == []
    (rig.checkout / SOURCE / "main.cpp").write_text("int main() { return 1; }\n")
    assert rig.step.check(rig.context()) is not None


def test_the_fix_writes_the_hash_the_old_code_wrote(rig: Rig):
    build(rig)
    stamp = rig.checkout / ".demo" / "cmake" / f"{TARGET}.hash"
    assert stamp.read_text() == old_inputs_hash(rig) + "\n"


def test_a_stale_partial_stamp_is_removed_by_the_next_build(rig: Rig):
    """A setup killed while it wrote the stamp leaves its partial file: the next build removes
    it (inside the checkout's .demo) and writes the stamp."""
    stamp = rig.checkout / ".demo" / "cmake" / f"{TARGET}.hash"
    stamp.parent.mkdir(parents=True)
    partial = stamp.with_name(f"{stamp.name}.partial")
    partial.write_text("a cut-off write's")
    build(rig)
    assert not os.path.lexists(partial)
    assert stamp.is_file()


def test_a_stale_partial_program_is_taken_over_by_the_next_build(rig: Rig):
    """A setup killed while it copied the program leaves `<program>.partial` in the build folder,
    where the library deletes nothing: the next build writes it anew and moves it in place."""
    rig.binary.parent.mkdir(parents=True)
    partial = rig.binary.with_name(f"{TARGET}.partial")
    partial.write_text("a cut-off copy, longer than the program would ever be " * 10)
    build(rig)
    assert not os.path.lexists(partial)
    assert rig.binary.read_text() == "#!/bin/sh\necho built by aarch64-linux-gnu-g++ -O2\n"
    assert os.access(rig.binary, os.X_OK)


def test_the_program_is_never_written_through_a_symlinked_partial(rig: Rig):
    (rig.root / "elsewhere").mkdir()
    sentinel = rig.root / "elsewhere" / "sentinel"
    sentinel.write_text("keep")
    rig.binary.parent.mkdir(parents=True)
    partial = rig.binary.with_name(f"{TARGET}.partial")
    partial.symlink_to(sentinel)
    with pytest.raises(UnsafeDelete, match=f"{TARGET}.partial is a symlink"):
        rig.step.fix(rig.ctx)
    assert sentinel.read_text() == "keep"
    assert partial.is_symlink()
    assert not os.path.lexists(rig.binary)


def test_the_program_keeps_the_built_files_mode(rig: Rig):
    build(rig)
    assert rig.binary.stat().st_mode & 0o777 == 0o755
    assert rig.binary.read_text().startswith("#!/bin/sh\necho built by aarch64-linux-gnu-g++")
