"""The ready-made steps against a board played by a FakeBoard and host tools played by stubs.

As in today's `tests/demo_sh/test_demo_sh.py` (demo-template), the host's tools (`sima-cli`,
`curl`, `npm`, `node`, `tar`) are scripts on a temporary PATH that record their calls and answer
from files in the test's folder; a test that replaces one of today's cases has that case's name.
Nothing runs on a real board or reaches the network, and deletes happen only inside the test's
temporary folder (the remover refuses anything else).
"""

from __future__ import annotations

import hashlib
import inspect
import io
import json
import os
import platform
import shutil
import subprocess
import sys
import tarfile
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path

import pytest
from fakes import Call, FakeBoard, HostTools

from sima_demo import Command, Context, Demo, Host, Part, StepFailed
from sima_demo.boards import Board, describe
from sima_demo.errors import ConfigurationError, DockerUnavailable
from sima_demo.remote import BoardUnreachable, CommandFailed, Completed, _make_folder
from sima_demo.safety import UnsafeDelete
from sima_demo.state import StateError
from sima_demo.steps import Problem, kind_of, wrapped
from sima_demo.steps.board import baseline, checkout, key_values, neat, pairing
from sima_demo.steps.cmake import cmake_cross
from sima_demo.steps.insight import INSIGHT_URL, insight, insight_slot, slot_codec, source
from sima_demo.steps.llima import llima_models
from sima_demo.steps.models import ModelFile, hf_models, model_browser, release_models
from sima_demo.steps.page import node, page
from sima_demo.steps.tls import page_certificate
from sima_demo.testing import make_context, stub_executables

BOARD_IP = "192.0.2.68"  # documentation addresses (RFC 5737)
BOARD_FOLDER = "/home/sima/sima-demo/demo-template"
NODE_VERSION = "24.22.2"
ARCH = {"x86_64": "x64", "aarch64": "arm64", "arm64": "arm64"}[platform.machine()]
NODE_STEM = f"node-v{NODE_VERSION}-linux-{ARCH}"
TOKEN = "test-token-0123456789"  # a stand-in: no real token goes near a test
REPO, TAG = "example-org/example-demo", "models-example-v1"
MODEL_FILE = "models/yolo26n_w8a8_mpk.tar.gz"

STUBS = {
    "sima-cli": r"""#!/usr/bin/env python3
# The Model Browser's download: a zip with the package and its licence, as sima-cli makes it.
import io, json, os, sys, tarfile, zipfile
stub = os.environ["STUB"]
with open(f"{stub}/calls", "a") as calls:
    calls.write("sima-cli " + " ".join(sys.argv[1:]) + "\n")
if os.path.exists(f"{stub}/sima-cli-fails"):
    print(json.dumps({"error": {"code": "not_found", "message": "no such model variant"}}))
    sys.exit(1)
package = io.BytesIO()
with tarfile.open(fileobj=package, mode="w:gz") as tar:
    data = b"package"
    info = tarfile.TarInfo("yolo26n_w8a8_mpk.txt")
    info.size = len(data)
    tar.addfile(info, io.BytesIO(data))
os.makedirs("yolo26n/w8a8")
with zipfile.ZipFile("yolo26n/w8a8/yolo26n_w8a8_default.zip", "w") as archive:
    archive.writestr("yolo26n_w8a8_mpk.tar.gz", package.getvalue())
    archive.writestr("licenses/LICENSE", "AGPL\n")
print(json.dumps({"path": "yolo26n/w8a8/yolo26n_w8a8_default.zip"}))
""",
    "curl": r"""#!/usr/bin/env python3
# Serves $STUB/nodejs/<file>, the release's API answer and assets (only with the token on stdin)
# and its public downloads ($STUB/public/<file>), and Hugging Face's downloads of the commit
# $STUB/hf-commit ($STUB/hf/<file>); anything else is curl's 404 (exit 22).
import os, shutil, sys
stub = os.environ["STUB"]
args = sys.argv[1:]
with open(f"{stub}/calls", "a") as calls:
    calls.write("curl " + " ".join(args) + "\n")
headers = sys.stdin.read() if "@-" in args else ""
if headers:
    with open(f"{stub}/curl-stdin", "a") as seen:
        seen.write(headers)
url, out = args[-1], args[args.index("-o") + 1] if "-o" in args else None
authorized = f"Authorization: Bearer {os.environ['STUB_TOKEN']}\n" in headers

def serve(path):
    if not os.path.isfile(path):
        print("curl: (22) The requested URL returned error: 404", file=sys.stderr)
        sys.exit(22)
    if out:
        shutil.copyfile(path, out)
    else:
        sys.stdout.write(open(path).read())

name = url.rsplit("/", 1)[1]
if url.startswith("https://nodejs.org/dist/"):
    serve(f"{stub}/nodejs/{name}")
elif url.startswith("https://api.github.com/") and authorized:
    serve(f"{stub}/release.json" if "/releases/tags/" in url else f"{stub}/assets/{name}")
elif url.startswith("https://github.com/"):
    serve(f"{stub}/public/{name}")
elif url.startswith("https://huggingface.co/") and os.path.isfile(f"{stub}/hf-commit") and \
        f"/resolve/{open(f'{stub}/hf-commit').read()}/" in url:
    serve(f"{stub}/hf/" + url.split(f"/resolve/{open(f'{stub}/hf-commit').read()}/", 1)[1])
else:
    serve("/nonexistent")
""",
    "npm": r"""#!/usr/bin/env bash
printf 'npm %s\n' "$*" >>"$STUB/calls"
printf '%s\n' "${PATH%%:*}" >>"$STUB/npm-path"
[ -f "$STUB/npm-fails" ] && { echo "npm ERR! build failed" >&2; exit 1; }
# npm-fails-late: npm does part of its work (node_modules, a dist without its index), then fails.
if [ -f "$STUB/npm-fails-late" ]; then
  mkdir -p node_modules dist/tracker/browser; echo "npm ERR! failed late" >&2; exit 1
fi
case $1 in
  ci) mkdir -p node_modules ;;
  run) mkdir -p dist/tracker/browser && echo '<html>' >dist/tracker/browser/index.html ;;
esac
""",
    "node": r"""#!/usr/bin/env bash
printf 'node %s\n' "$*" >>"$STUB/calls"
[ -f "$STUB/node-version" ] || exit 1
cat "$STUB/node-version"
""",
    "tar": r"""#!/usr/bin/env bash
# The SDK container's tar has no xz to call: the library must not need it.
printf 'tar %s\n' "$*" >>"$STUB/calls"
echo "tar (child): xz: Cannot exec: No such file or directory" >&2
exit 2
""",
}


@dataclass
class Result:
    code: int
    out: str
    err: str


@dataclass
class Rig:
    """A checkout with a page's sources, stubbed host tools, Insight and a board that sees the
    checkout (nfs) and has Neat 0.6.2."""

    root: Path
    fake: FakeBoard = field(default_factory=FakeBoard)
    insight_up: bool = True
    channels: int = 48
    slots: list[dict] = field(default_factory=lambda: [{"n": 1, "state": "live"}])

    def __post_init__(self):
        self.checkout = self.root / "workspace" / "demo-template"
        (self.checkout / "board" / "tracker_demo").mkdir(parents=True)
        (self.checkout / "board" / "tracker_demo" / "__main__.py").write_text("# the app\n")
        ui = self.checkout / "ui"
        (ui / "src").mkdir(parents=True)
        (ui / "vendor").mkdir()
        for name in ("package.json", "package-lock.json", "angular.json", "tsconfig.json"):
            (ui / name).write_text("{}")
        (ui / "vendor" / "kit.tgz").write_text("kit")
        (ui / "src" / "main.ts").write_text("// page")
        self.stub = self.root / "stub"
        self.home = self.root / "home"
        self.home.mkdir()
        self.environ = {
            **stub_executables(self.stub, STUBS),
            "HOME": str(self.home),
            "STUB": str(self.stub),
            "STUB_TOKEN": TOKEN,
        }
        self.set("node-version", "24.15.0")
        self._base = make_context(
            make_demo(),
            self.checkout,
            board=Board(host=BOARD_IP),
            fake=self.fake,
            environ=self.environ,
            fetch=self.fetch,
        )
        self.fake.on("import pyneat", stdout="neat=0.6.2\n")

    @property
    def tools(self) -> HostTools:
        """The host's tools, shared by every context and run of this rig."""
        return self._base.host.runner

    @property
    def removed(self) -> list[str]:
        """Every host delete, in order (only inside the checkout)."""
        return self._base.host.remover.removed

    # --- the stubs' state ---

    def set(self, name: str, value: str | bytes = "1") -> Path:
        path = self.stub / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(value if isinstance(value, bytes) else value.encode())
        return path

    def unset(self, name: str) -> None:
        (self.stub / name).unlink(missing_ok=True)

    def calls(self, prefix: str = "") -> list[str]:
        path = self.stub / "calls"
        lines = path.read_text().splitlines() if path.exists() else []
        return [line for line in lines if line.startswith(prefix)]

    def clear_calls(self) -> None:
        (self.stub / "calls").unlink(missing_ok=True)
        self.tools.calls.clear()
        self.fake.calls.clear()

    # --- the host ---

    def fetch(self, url: str) -> str:
        if not self.insight_up:
            raise OSError("connection refused")
        if url == f"{INSIGHT_URL}/api/viewer-url":
            return json.dumps({"max_video_channels": self.channels})
        if url == f"{INSIGHT_URL}/api/slots":
            return json.dumps({"slots": self.slots})
        raise OSError("nothing answers")

    def host(self) -> Host:
        """The rig's host with output of its own."""
        return replace(self._base.host, stdout=io.StringIO(), stderr=io.StringIO())

    def ctx(self, demo: Demo | None = None) -> Context:
        return Context(demo or make_demo(), self.host(), {"board": Board(host=BOARD_IP)}, {})

    def run(self, demo: Demo, *args: str) -> Result:
        host = self.host()
        pairing_file = self.home / ".devkit-sync.rc"
        pairing_file.write_text(f"export DEVKIT_SYNC_DEVKIT_IP={BOARD_IP}\n")
        code = demo.run(list(args), host=host)
        return Result(code, host.stdout.getvalue(), host.stderr.getvalue())

    def setup_log(self) -> str:
        path = self.checkout / ".demo" / "logs" / "setup.log"
        return path.read_text() if path.exists() else ""


def node_tarball(rig: Rig, extra: tuple[tarfile.TarInfo, ...] = ()) -> str:
    """Serve a Node tarball for this machine, a real .tar.xz with an executable bin/node (and
    `extra` members); returns its sha256."""
    script = f"#!/bin/sh\necho {NODE_VERSION}\n".encode()
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:xz") as archive:
        for folder in (NODE_STEM, f"{NODE_STEM}/bin"):
            info = tarfile.TarInfo(folder)
            info.type, info.mode = tarfile.DIRTYPE, 0o755
            archive.addfile(info)
        info = tarfile.TarInfo(f"{NODE_STEM}/bin/node")
        info.size, info.mode = len(script), 0o755
        archive.addfile(info, io.BytesIO(script))
        for member in extra:
            archive.addfile(member, io.BytesIO(b"x" * member.size) if member.isfile() else None)
    data = buffer.getvalue()
    rig.set(f"nodejs/{NODE_STEM}.tar.xz", data)
    return hashlib.sha256(data).hexdigest()


def make_demo(*extra, node_sha256: str = "0" * 64) -> Demo:
    return Demo(
        "demo-template",
        "tracker_demo",
        steps=[
            pairing(),
            checkout(),
            neat("0.6.2"),
            insight(0),
            source(1),
            model_browser("yolo26n", "w8a8", MODEL_FILE),
            node(NODE_VERSION, {ARCH: node_sha256}),
            page(),
            *extra,
        ],
    )


def copy_mode(rig: Rig, *, folder: str = "missing") -> None:
    """The board does not see the checkout; its board folder is `folder` (missing, ready or
    unusable) until setup makes it."""
    state = {"folder": folder}

    def answer(call: Call) -> Completed:
        return Completed(0, state["folder"] + "\n", "")

    def make(call: Call) -> Completed:
        if state["folder"] == "unusable":
            return Completed(1, "", "sima-demo: the board folder is a symlink or inside one\n")
        state["folder"] = "ready"
        return Completed(0, "", "")

    rig.fake.on("test -f", returncode=1)
    rig.fake.on("then echo missing", respond=answer)
    rig.fake.on(_make_folder(BOARD_FOLDER), respond=make)


def tree(folder: Path) -> list[str]:
    return sorted(str(path.relative_to(folder)) for path in folder.rglob("*"))


@pytest.fixture
def rig(tmp_path: Path) -> Rig:
    return Rig(tmp_path)


def ready(rig: Rig, demo: Demo) -> None:
    result = rig.run(demo, "setup")
    assert result.code == 0, result.out + result.err
    rig.clear_calls()


# --- setup with the ready-made steps --------------------------------------------------------------


def test_check_lists_what_is_missing_and_changes_nothing(rig: Rig):
    before = tree(rig.checkout)
    result = rig.run(make_demo(), "setup", "--check")
    assert result.code == 1
    for step in ("pairing", "neat", "insight", "source", "node"):
        assert f"  ok        {step}\n" in result.out
    assert "  ok        checkout (nfs)\n" in result.out
    assert (
        f"  missing   model: {MODEL_FILE} is missing [README.md, Requirements: Models]"
        in result.out
    )
    assert (
        "  missing   page: the page is not built, or its sources changed since "
        "[README.md, Requirements: Page]" in result.out
    )
    assert rig.calls("sima-cli") == rig.calls("npm") == rig.calls("curl") == []
    assert tree(rig.checkout) == before


def test_setup_makes_what_is_missing_once(rig: Rig):
    demo = make_demo()
    result = rig.run(demo, "setup")
    assert result.code == 0, result.out + result.err
    with tarfile.open(rig.checkout / MODEL_FILE) as package:
        assert package.getnames() == ["yolo26n_w8a8_mpk.txt"]
    assert (rig.checkout / "models" / "LICENSE.yolo26n").read_text() == "AGPL\n"
    assert not (rig.checkout / ".demo" / "download").exists()
    assert rig.calls("sima-cli") == [
        "sima-cli models download --id yolo26n --variant w8a8 -o . --json"
    ]
    assert rig.calls("npm") == ["npm ci --no-audit --no-fund", "npm run build"]
    assert "$ sima-cli models download" in rig.setup_log()
    assert "$ npm run build (in " in rig.setup_log()
    rig.clear_calls()
    assert rig.run(demo, "setup").code == 0
    assert rig.calls("sima-cli") == rig.calls("npm") == []
    assert rig.run(demo, "setup", "--check").out.endswith("ready\n")


def test_a_changed_page_source_builds_again_without_reinstalling(rig: Rig):
    demo = make_demo()
    ready(rig, demo)
    (rig.checkout / "ui" / "src" / "main.ts").write_text("// changed")
    assert rig.run(demo, "setup").code == 0
    assert rig.calls("npm") == ["npm run build"]


def test_changed_packages_install_again_and_a_removed_build_builds_again(rig: Rig):
    demo = make_demo()
    ready(rig, demo)
    (rig.checkout / "ui" / "package-lock.json").write_text('{"lockfileVersion": 3}')
    assert rig.run(demo, "setup").code == 0
    assert rig.calls("npm") == ["npm ci --no-audit --no-fund", "npm run build"]
    rig.clear_calls()
    shutil.rmtree(rig.checkout / "ui" / "dist")
    assert rig.run(demo, "setup").code == 0
    assert rig.calls("npm") == ["npm run build"]
    rig.clear_calls()
    shutil.rmtree(rig.checkout / "ui" / "node_modules")
    assert rig.run(demo, "setup").code == 0  # the build is there and its inputs are the same
    assert rig.calls("npm") == []
    (rig.checkout / "ui" / "src" / "main.ts").write_text("// changed")
    assert rig.run(demo, "setup").code == 0
    assert rig.calls("npm") == ["npm ci --no-audit --no-fund", "npm run build"]


def test_setup_reports_what_it_cannot_fix(rig: Rig):
    rig.fake.unreachable = True
    rig.insight_up = False
    result = rig.run(make_demo(), "setup")
    assert result.code == 4
    assert (
        f"  missing   pairing: the board does not answer at sima@{BOARD_IP}:22: pair the SDK "
        "with it (sima-cli sdk setup --devkit <address>), name another board with --board, or "
        "install this machine's key with its factory login (--install-key-with-default-login) "
        "[README.md, Requirements: Pairing]" in result.out
    )
    assert (
        f"  missing   insight: Insight does not answer at {INSIGHT_URL}: is the SDK container's "
        "Insight running? (insight-admin status) [README.md, Requirements: Insight]" in result.out
    )
    assert (
        "  missing   source: Insight's source src1 is unknown: put a camera or a clip on it and "
        "start it (Insight, Streaming) [README.md, Requirements: Video source]" in result.out
    )
    assert "NOT RUN" not in result.out


def test_wrong_neat_and_a_stopped_source(rig: Rig):
    rig.fake.on("import pyneat", stdout="neat=0.5.0\n")
    result = rig.run(make_demo(), "setup", "--check", "--board", f"sima@{BOARD_IP}")
    assert (
        "  missing   neat: the board's pyneat (~/pyneat/bin/python) is 0.5.0, the demo is made "
        "for 0.6.2 [README.md, Requirements: Neat]" in result.out
    )
    assert any(
        command.startswith("~/pyneat/bin/python -c ") and "import pyneat" in command
        for command in rig.fake.remote_commands
    )
    rig.slots = [{"n": 1, "state": "stopped"}]
    assert "  missing   source: Insight's source src1 is stopped" in (
        rig.run(make_demo(), "setup", "--check").out
    )


def test_a_board_without_pyneat_and_a_demo_with_its_own_python(rig: Rig):
    rig.fake.on("import pyneat", returncode=1, stderr="ModuleNotFoundError: pyneat\n")
    problem = neat("0.6.2").check(rig.ctx())
    assert problem.message == (
        "the board's pyneat (~/pyneat/bin/python) is none, the demo is made for 0.6.2"
    )
    demo = Demo("demo-template", "tracker_demo", steps=[], python="/opt/neat/bin/python")
    neat("0.6.2").check(rig.ctx(demo))
    assert rig.fake.remote_commands[-1].startswith("/opt/neat/bin/python -c ")
    neat("0.6.2", python="~/other/bin/python").check(rig.ctx(demo))
    assert rig.fake.remote_commands[-1].startswith("~/other/bin/python -c ")
    for python in ("pyneat/bin/python", "~/../x/python", "/opt/x; rm -r y"):
        with pytest.raises(ValueError):
            neat("0.6.2", python=python)
    with pytest.raises(ValueError):
        neat("0.6 .2")


def test_a_camera_that_publishes_to_the_source_is_a_source(rig: Rig):
    rig.slots = [{"n": 1, "state": "external"}]
    assert "  ok        source\n" in rig.run(make_demo(), "setup", "--check").out


def test_insight_without_the_demos_channel(rig: Rig):
    rig.channels = 2
    problem = insight(5).check(rig.ctx())
    assert problem.message == "Insight has channels 0..1, the demo shows on channel 5"
    assert problem.readme == "Insight"
    assert insight(1).check(rig.ctx()) is None


@pytest.mark.parametrize(
    "answer", ["not json", "[]", '{"max_video_channels": "48"}', '{"max_video_channels": true}']
)
def test_an_insight_answer_without_channels_is_insight_down(rig: Rig, answer: str):
    ctx = rig.ctx()
    ctx.host.fetch = lambda url: answer
    assert insight(0).check(ctx).message.startswith("Insight does not answer at")
    assert source(1).check(ctx).message.startswith("Insight's source src1 is unknown")


def test_insight_and_the_source_report_their_status(rig: Rig):
    ctx = rig.ctx()
    assert (insight(0).status(ctx), source(1).status(ctx)) == ("OK", "OK")
    assert source(2).status(ctx) == "DOWN (src2 not live)"
    assert source(2).check(ctx).message.startswith("Insight's source src2 is missing:")
    rig.insight_up = False
    assert (insight(0).status(ctx), source(1).status(ctx)) == ("DOWN", "DOWN (src1 not live)")
    demo = make_demo()
    assert [part.name for part in demo.status_parts] == ["insight", "source"]


def test_the_steps_point_to_their_readme_sections():
    steps = make_demo(release_models("models/manifest", REPO, TAG)).steps
    assert {step.name: step.readme for step in steps} == {
        "pairing": "Pairing",
        "checkout": "Checkout",
        "neat": "Neat",
        "insight": "Insight",
        "source": "Video source",
        "model": "Models",
        "node": "Page",
        "page": "Page",
        "models": "Models",
    }
    fixable = {step.name for step in steps if step.fixable}
    assert fixable == {"checkout", "model", "models", "node", "page"}


# --- the checkout: nfs or copy --------------------------------------------------------------------


def test_a_checkout_outside_the_workspace(rig: Rig):
    """Today an error; now the board gets a copy in its board folder, which setup makes."""
    copy_mode(rig)
    demo = make_demo()
    check = rig.run(demo, "setup", "--check")
    assert (
        "  missing   checkout: the board does not see this checkout, and the folder it is copied "
        f"to, {BOARD_FOLDER}, does not exist yet [README.md, Requirements: Checkout]" in check.out
    )
    assert not [command for command in rig.fake.remote_commands if "mkdir" in command]
    rig.clear_calls()
    result = rig.run(demo, "setup")
    assert result.code == 0, result.out + result.err
    made = [command for command in rig.fake.remote_commands if "mkdir" in command]
    assert made == [_make_folder(BOARD_FOLDER)]
    assert not [argv for argv in rig.fake.host_commands if argv[0] in ("rsync", "bash")]
    assert f"  ok        checkout (copy to {BOARD_FOLDER})\n" in (
        rig.run(demo, "setup", "--check").out
    )


def test_a_board_folder_that_is_not_a_real_folder_is_reported(rig: Rig):
    copy_mode(rig, folder="unusable")
    demo = make_demo()
    check = rig.run(demo, "setup", "--check")
    assert (
        "  missing   checkout: the board does not see this checkout, and the folder it is copied "
        f"to, {BOARD_FOLDER}, is not a folder this user can write to (or a symlink, or inside "
        "one): set another folder for this board in the boards file" in check.out
    )
    result = rig.run(demo, "setup")
    assert result.code == 1
    assert (
        f"  missing   checkout: checkout could not be made ready: `: make "
        f"{BOARD_FOLDER}" in result.out  # the error quotes the command's start: it names it
    )
    assert "sima-demo: the board folder is a symlink or inside one" in result.out


def test_a_board_folder_under_the_sdks_mirror_is_a_checkout_problem(rig: Rig):
    copy_mode(rig)
    board = Board(host=BOARD_IP, folder="/workspace-rsync/x")
    ctx = Context(make_demo(), rig.host(), {"board": board}, {})
    problem = checkout().check(ctx)
    assert "/workspace-rsync" in problem.message and problem.readme == "Checkout"


def test_without_the_checkout_on_the_board_the_step_makes_the_demos_board_folder(rig: Rig):
    copy_mode(rig)
    demo = Demo(
        "demo-template",
        parts=[Part("stack", "board", Command("run-the-stack"))],
        checkout=False,
        steps=[checkout()],
    )
    ctx = Context(demo, rig.host(), {"board": Board(host=BOARD_IP)}, {})
    step = demo.steps[0]
    problem = step.check(ctx)
    assert problem.message == f"the demo's board folder, {BOARD_FOLDER}, does not exist yet"
    step.fix(ctx)
    assert step.check(ctx) is None
    assert step.detail(ctx) == f"not on the board, folder {BOARD_FOLDER}"
    assert not [text for text in rig.fake.remote_commands if text.startswith("test -f")]


def test_pairing_answers(rig: Rig):
    assert pairing().check(rig.ctx()) is None
    assert rig.fake.remote_commands == ["true"]


def test_pairing_names_an_ipv6_board_with_its_port_after_brackets(tmp_path: Path):
    board = Board(host="2001:db8::7", port=2222)
    ctx = make_context(make_demo(), tmp_path, board=board, fake=FakeBoard(unreachable=True))
    assert (
        pairing()
        .check(ctx)
        .message.startswith("the board does not answer at sima@[2001:db8::7]:2222: pair the SDK")
    )


# --- the model from the Model Browser -------------------------------------------------------------


def test_a_failed_model_download_says_why_and_leaves_no_download(rig: Rig):
    rig.set("sima-cli-fails")
    result = rig.run(make_demo(), "setup")
    assert result.code == 1
    assert (
        "  missing   model: model could not be made ready: sima-cli could not download yolo26n "
        "w8a8: no such model variant (./demo.py logs setup)" in result.out
    )
    assert not (rig.checkout / ".demo" / "download").exists()
    assert not (rig.checkout / MODEL_FILE).exists()
    assert '"no such model variant"' in rig.setup_log()


def test_a_damaged_model_package_is_downloaded_again(rig: Rig):
    (rig.checkout / "models").mkdir()
    (rig.checkout / MODEL_FILE).write_bytes(b"\x1f\x8b not a whole archive")
    step = model_browser("yolo26n", "w8a8", MODEL_FILE)
    ctx = rig.ctx()
    assert step.check(ctx).message == f"{MODEL_FILE} is missing"
    step.fix(ctx)
    assert step.check(ctx) is None


def test_a_leftover_download_folder_is_replaced(rig: Rig):
    leftover = rig.checkout / ".demo" / "download"
    leftover.mkdir(parents=True)
    (leftover / "half.zip").write_text("half")
    model_browser("yolo26n", "w8a8", MODEL_FILE).fix(rig.ctx())
    assert str(leftover) in rig.removed and not leftover.exists()


@pytest.mark.parametrize(
    "arguments",
    [
        ("", "w8a8", MODEL_FILE),
        ("yolo26n", "w8 a8", MODEL_FILE),
        ("yolo26n", "w8a8", "/models/m.tar.gz"),
        ("yolo26n", "w8a8", "models/../../m.tar.gz"),
        ("yolo26n", "w8a8", ""),
    ],
)
def test_model_browser_refuses_arguments_it_cannot_use(arguments):
    with pytest.raises(ValueError):
        model_browser(*arguments)


# --- models from a release ------------------------------------------------------------------------

PACKAGES = {"palm_mpk.tar.gz": b"palm package", "LICENSE.palm": b"licence text"}


def release(rig: Rig, packages: Mapping[str, bytes] = PACKAGES, *, served=None) -> None:
    """A manifest pinning `packages`, and a release that serves `served` (default the same)."""
    lines = ["# name, size in bytes, sha256", ""]
    for name, data in packages.items():
        lines.append(f"{name} {len(data)} {hashlib.sha256(data).hexdigest()}  # pinned")
    (rig.checkout / "models").mkdir(exist_ok=True)
    (rig.checkout / "models" / "manifest").write_text("\n".join(lines) + "\n")
    assets = []
    for name, data in (served or packages).items():
        rig.set(f"assets/{name}", data)
        rig.set(f"public/{name}", data)
        url = f"https://api.github.com/repos/{REPO}/releases/assets/{name}"
        assets.append({"name": name, "url": url})
    rig.set("release.json", json.dumps({"tag_name": TAG, "assets": assets}))


def all_argv(rig: Rig) -> list[str]:
    return [" ".join(call.argv) for call in [*rig.tools.calls, *rig.fake.calls]]


def test_release_models_download_with_the_token_on_stdin(rig: Rig):
    release(rig)
    rig.environ["GH_TOKEN"] = TOKEN
    step = release_models("models/manifest", REPO, TAG)
    ctx = rig.ctx()
    assert step.check(ctx).message == (
        "missing or not as models/manifest pins it: palm_mpk.tar.gz LICENSE.palm"
    )
    step.fix(ctx)
    assert step.check(ctx) is None
    for name, data in PACKAGES.items():
        assert (rig.checkout / "models" / name).read_bytes() == data
    assert not any(TOKEN in argv for argv in all_argv(rig))
    assert TOKEN not in rig.setup_log() and TOKEN not in ctx.host.stdout.getvalue()
    curls = [call for call in rig.tools.calls if call.argv[0] == "curl"]
    assert len(curls) == 3  # the release once, then each asset
    assert all(call.input == f"Authorization: Bearer {TOKEN}\n".encode() for call in curls)
    assert curls[0].argv[-1] == f"https://api.github.com/repos/{REPO}/releases/tags/{TAG}"
    assert (
        curls[1].argv[-1] == f"https://api.github.com/repos/{REPO}/releases/assets/palm_mpk.tar.gz"
    )
    assert "Accept: application/octet-stream" in curls[1].argv
    assert not (rig.checkout / ".demo" / "download").exists()


def test_release_models_without_a_token_use_the_public_download(rig: Rig):
    release(rig)
    step = release_models("models/manifest", REPO, TAG)
    ctx = rig.ctx()
    step.fix(ctx)
    assert step.check(ctx) is None
    assert rig.calls("curl") == [
        f"curl -fsSL -g --max-time 1800 -o {rig.checkout}/.demo/download/{name} "
        f"https://github.com/{REPO}/releases/download/{TAG}/{name}"
        for name in PACKAGES
    ]


def test_a_private_release_without_a_token_names_gh_token(rig: Rig):
    release(rig)
    rig.unset("public/palm_mpk.tar.gz")
    with pytest.raises(StepFailed) as failed:
        release_models("models/manifest", REPO, TAG).fix(rig.ctx())
    assert "curl failed with exit status 22" in str(failed.value)
    assert "while example-org/example-demo is private, the download needs GH_TOKEN" in str(
        failed.value
    )


def test_only_the_packages_that_are_not_as_pinned_are_downloaded(rig: Rig):
    release(rig)
    (rig.checkout / "models" / "palm_mpk.tar.gz").write_bytes(PACKAGES["palm_mpk.tar.gz"])
    (rig.checkout / "models" / "LICENSE.palm").write_bytes(b"licence texT")  # same size
    step = release_models("models/manifest", REPO, TAG)
    assert step.check(rig.ctx()).message.endswith("pins it: LICENSE.palm")
    step.fix(rig.ctx())
    assert [line.rsplit("/", 1)[1] for line in rig.calls("curl")] == ["LICENSE.palm"]


def test_a_release_model_that_is_not_as_pinned_is_refused(rig: Rig):
    release(rig, served={**PACKAGES, "palm_mpk.tar.gz": b"another package"})
    with pytest.raises(StepFailed, match="palm_mpk.tar.gz is not as models/manifest pins it"):
        release_models("models/manifest", REPO, TAG).fix(rig.ctx())
    assert not (rig.checkout / "models" / "palm_mpk.tar.gz").exists()
    assert not (rig.checkout / ".demo" / "download").exists()


def test_a_release_without_the_package_says_so(rig: Rig):
    release(rig, served={"LICENSE.palm": PACKAGES["LICENSE.palm"]})
    rig.environ["GH_TOKEN"] = TOKEN
    with pytest.raises(StepFailed, match=f"the release {TAG} of {REPO} has no palm_mpk.tar.gz"):
        release_models("models/manifest", REPO, TAG).fix(rig.ctx())


def test_release_models_need_their_manifest(rig: Rig):
    step = release_models("models/manifest", REPO, TAG)
    assert step.check(rig.ctx()).message == (
        "models/manifest is missing: check out the whole repository"
    )
    (rig.checkout / "models").mkdir()
    (rig.checkout / "models" / "manifest").write_text("palm_mpk.tar.gz big abc\n")
    assert step.check(rig.ctx()).message.startswith("models/manifest is damaged: line 1:")
    for line in ("../palm 1 " + "0" * 64, "a/b 1 " + "0" * 64):
        (rig.checkout / "models" / "manifest").write_text(line + "\n")
        assert "is damaged" in step.check(rig.ctx()).message


def test_a_token_with_a_line_break_is_refused(rig: Rig):
    release(rig)
    rig.environ["GH_TOKEN"] = TOKEN + "\nX-Other: 1"
    with pytest.raises(StepFailed, match="GH_TOKEN"):
        release_models("models/manifest", REPO, TAG).fix(rig.ctx())
    assert rig.calls("curl") == []


# --- models from Hugging Face ---------------------------------------------------------------------

HF_REPO = "example-user/example-models"
COMMIT = "0123456789abcdef0123456789abcdef01234567"


def hugging_face(rig: Rig, packages: Mapping[str, bytes] = PACKAGES, *, served=None) -> None:
    """A manifest pinning `packages`, and the model repository's commit COMMIT serving `served`
    (default the same)."""
    release(rig, packages)  # the manifest; the release's files are not used
    rig.set("hf-commit", COMMIT)
    for name, data in (served or packages).items():
        rig.set(f"hf/{name}", data)


def test_hf_models_download_the_pinned_commit(rig: Rig):
    hugging_face(rig)
    rig.environ["GH_TOKEN"] = TOKEN  # a GitHub token in the environment goes nowhere
    step = hf_models("models/manifest", HF_REPO, COMMIT)
    ctx = rig.ctx()
    assert (step.name, step.readme, step.fixable) == ("models", "Models", True)
    assert step.check(ctx).message == (
        "missing or not as models/manifest pins it: palm_mpk.tar.gz LICENSE.palm"
    )
    step.fix(ctx)
    assert step.check(ctx) is None
    for name, data in PACKAGES.items():
        assert (rig.checkout / "models" / name).read_bytes() == data
    assert rig.calls("curl") == [
        f"curl -fsSL -g --max-time 1800 -o {rig.checkout}/.demo/download/{name} "
        f"https://huggingface.co/{HF_REPO}/resolve/{COMMIT}/{name}"
        for name in PACKAGES
    ]
    assert not (rig.stub / "curl-stdin").exists()
    assert not (rig.checkout / ".demo" / "download").exists()


def test_hf_models_refuse_a_file_that_is_not_as_pinned(rig: Rig):
    hugging_face(rig, served={**PACKAGES, "palm_mpk.tar.gz": b"another package"})
    with pytest.raises(StepFailed, match="palm_mpk.tar.gz is not as models/manifest pins it"):
        hf_models("models/manifest", HF_REPO, COMMIT).fix(rig.ctx())
    assert not (rig.checkout / "models" / "palm_mpk.tar.gz").exists()
    assert not (rig.checkout / ".demo" / "download").exists()


def test_hf_models_say_when_the_commit_lacks_a_file(rig: Rig):
    hugging_face(rig, served={"LICENSE.palm": PACKAGES["LICENSE.palm"]})
    with pytest.raises(StepFailed) as failed:
        hf_models("models/manifest", HF_REPO, COMMIT).fix(rig.ctx())
    assert str(failed.value).startswith(f"palm_mpk.tar.gz from {HF_REPO} at {COMMIT[:12]}: ")
    assert "curl failed with exit status 22" in str(failed.value)
    assert "GH_TOKEN" not in str(failed.value)


@pytest.mark.parametrize(
    "arguments",
    [
        ("/models/manifest", HF_REPO, COMMIT),
        ("models/manifest", "no-owner", COMMIT),
        ("models/manifest", "owner/repo/extra", COMMIT),
        ("models/manifest", HF_REPO, "main"),
        ("models/manifest", HF_REPO, COMMIT[:12]),
        ("models/manifest", HF_REPO, COMMIT.upper()),
        ("models/manifest", HF_REPO, "../" + COMMIT[3:]),
    ],
)
def test_hf_models_refuse_arguments_they_cannot_use(arguments):
    with pytest.raises(ValueError):
        hf_models(*arguments)


def test_hf_models_download_from_a_dataset_repository(rig: Rig):
    hugging_face(rig)
    step = hf_models("models/manifest", HF_REPO, COMMIT, kind="dataset")
    ctx = rig.ctx()
    assert (step.name, step.readme, step.fixable) == ("models", "Models", True)
    step.fix(ctx)
    assert step.check(ctx) is None
    for name, data in PACKAGES.items():
        assert (rig.checkout / "models" / name).read_bytes() == data
    assert rig.calls("curl") == [
        f"curl -fsSL -g --max-time 1800 -o {rig.checkout}/.demo/download/{name} "
        f"https://huggingface.co/datasets/{HF_REPO}/resolve/{COMMIT}/{name}"
        for name in PACKAGES
    ]


def test_hf_models_kind_model_is_the_default(rig: Rig):
    hugging_face(rig)
    hf_models("models/manifest", HF_REPO, COMMIT, kind="model").fix(rig.ctx())
    assert rig.calls("curl") == [
        f"curl -fsSL -g --max-time 1800 -o {rig.checkout}/.demo/download/{name} "
        f"https://huggingface.co/{HF_REPO}/resolve/{COMMIT}/{name}"
        for name in PACKAGES
    ]


@pytest.mark.parametrize("kind", ["model", "dataset"])
def test_hf_models_say_which_kind_of_repository_is_not_one(kind):
    with pytest.raises(ValueError, match=f"is not a Hugging Face {kind} repository"):
        hf_models("models/manifest", "no-owner", COMMIT, kind=kind)


@pytest.mark.parametrize("kind", ["datasets", "Model", "space", "", None])
def test_hf_models_refuse_a_kind_they_cannot_use(kind):
    with pytest.raises(
        ValueError, match=r"is not a kind of Hugging Face repository.*model.*dataset"
    ):
        hf_models("models/manifest", HF_REPO, COMMIT, kind=kind)


# --- model files in folders, from the demo's own list ---------------------------------------------

FOLDERED = {
    "detector/model.tar.gz": b"detector package",
    "tracker/v2/model.tar.gz": b"tracker package",
}


def model_files(files: Mapping[str, bytes] = FOLDERED) -> list[ModelFile]:
    return [
        ModelFile(path, len(data), hashlib.sha256(data).hexdigest()) for path, data in files.items()
    ]


def serve_from_hugging_face(rig: Rig, files: Mapping[str, bytes] = FOLDERED) -> None:
    rig.set("hf-commit", COMMIT)
    for path, data in files.items():
        rig.set(f"hf/{path}", data)


def test_hf_models_callable_with_folders(rig: Rig):
    serve_from_hugging_face(rig)
    seen = []

    def files(ctx: Context) -> list[ModelFile]:
        seen.append(ctx)
        return model_files()

    step = hf_models(files, HF_REPO, COMMIT, into="models/packages")
    ctx = rig.ctx()
    packages = rig.checkout / "models" / "packages"
    packages.mkdir(parents=True)
    (packages / "detector").mkdir()
    (packages / "detector" / "model.tar.gz").write_bytes(b"an older package")
    assert step.check(ctx).message == (
        "missing or not as the demo's list of model files pins it: detector/model.tar.gz "
        "tracker/v2/model.tar.gz"
    )
    assert seen == [ctx]
    step.fix(ctx)
    assert step.check(ctx) is None
    for path, data in FOLDERED.items():
        assert (packages / path).read_bytes() == data
    assert rig.calls("curl") == [
        f"curl -fsSL -g --max-time 1800 -o {rig.checkout}/.demo/download/{path} "
        f"https://huggingface.co/{HF_REPO}/resolve/{COMMIT}/{path}"
        for path in FOLDERED
    ]
    assert "  downloading tracker/v2/model.tar.gz (0 MB)" in ctx.host.stdout.getvalue()
    assert not (rig.checkout / ".demo" / "download").exists()


def test_hf_models_manifest_files_may_go_into_another_folder(rig: Rig):
    hugging_face(rig)
    step = hf_models("models/manifest", HF_REPO, COMMIT, into="models/packages")
    step.fix(rig.ctx())
    assert step.check(rig.ctx()) is None
    for name, data in PACKAGES.items():
        assert (rig.checkout / "models" / "packages" / name).read_bytes() == data
        assert not (rig.checkout / "models" / name).exists()


@pytest.mark.parametrize(
    "path",
    [
        "",
        "/abs/model",
        "../model",
        "a/../../model",
        "a/..",
        "..",
        ".",
        "./a",
        "a/./b",
        "a//b",
        "a/",
        "a\\b",
        "a\0b",
        "-a",
        "a/.hidden",
        "a b",
    ],
)
def test_a_model_file_path_that_is_no_relative_path_of_names_is_refused(path):
    with pytest.raises(ValueError, match="not a relative path of names"):
        ModelFile(path, 1, "0" * 64)


@pytest.mark.parametrize(
    ("size", "sha256"), [(-1, "0" * 64), (True, "0" * 64), ("1", "0" * 64), (1, "0" * 63)]
)
def test_a_model_file_with_a_bad_size_or_sum_is_refused(size, sha256):
    with pytest.raises(ValueError):  # noqa: PT011
        ModelFile("a/b", size, sha256)


@pytest.mark.parametrize(
    "files",
    [
        lambda ctx: [ModelFile("/abs", 1, "0" * 64)],
        lambda ctx: ["detector/model.tar.gz"],
        lambda ctx: model_files() + model_files(),
        lambda ctx: 1 / 0,
    ],
)
def test_hf_models_path_escape_refused(rig: Rig, files):
    """A list the demo's code gets wrong fails the step in one line, before any download."""
    step = hf_models(files, HF_REPO, COMMIT, into="models/packages")
    for run in (step.check, step.fix):
        with pytest.raises(StepFailed) as failed:
            run(rig.ctx())
        assert str(failed.value).startswith("the demo's list of model files (models): ")
        assert "\n" not in str(failed.value)
    assert rig.calls("curl") == []
    assert not (rig.checkout / "models").exists()


def test_hf_models_broken_manifest_is_problem(rig: Rig):
    """The demo's manifest function raising: `setup --check` lists the step's problem and checks
    the steps after it; `setup` stops there, the fix failing with the same line."""

    def broken(ctx: Context) -> list[ModelFile]:
        raise ValueError("line 3 is not 'path size sha256'")

    steps = make_demo().steps
    steps.insert(5, hf_models(broken, HF_REPO, COMMIT, into="models/packages"))
    demo = Demo("demo-template", "tracker_demo", steps=steps)
    why = "the demo's list of model files (models): ValueError: line 3 is not 'path size sha256'"
    checked = rig.run(demo, "setup", "--check")
    assert checked.code == 1, checked.out + checked.err
    lines = checked.out.splitlines()
    assert lines[6:9] == [
        f"  missing   models: models could not be checked: {why} [README.md, Requirements: Models]",
        f"  missing   model: {MODEL_FILE} is missing [README.md, Requirements: Models]",
        "  ok        node",
    ]
    fixed = rig.run(demo, "setup")
    assert fixed.code == 1
    assert (
        f"  missing   models: models could not be made ready: {why} (./demo.py logs setup) "
        "[README.md, Requirements: Models]\nsetup stopped at models: " in fixed.out
    )
    assert rig.calls("curl") == []


@pytest.mark.parametrize(
    ("files", "nested"),
    [
        ({"a": b"1", "a/b": b"2"}, ("a", "a/b")),
        ({"x/a/b/c": b"1", "x/a": b"2", "y": b"3"}, ("x/a", "x/a/b/c")),
    ],
)
def test_hf_models_refuses_a_file_that_is_the_folder_of_another(rig: Rig, files, nested):
    """`a` and `a/b` cannot both be files: refused in one line before anything is downloaded
    (Hugging Face serves nothing here: nothing may be asked)."""
    step = hf_models(lambda ctx: model_files(files), HF_REPO, COMMIT, into="models/packages")
    folder, path = nested
    for run in (step.check, step.fix):
        with pytest.raises(StepFailed) as failed:
            run(rig.ctx())
        assert str(failed.value) == (
            "the demo's list of model files (models): ValueError: "
            f"{folder!r} is a file and the folder of {path!r} at once"
        )
    assert rig.calls("curl") == []
    assert not (rig.checkout / "models").exists()


def test_a_model_file_through_a_symlink_out_of_its_folder_is_refused(rig: Rig):
    serve_from_hugging_face(rig)
    outside = rig.root / "outside"
    outside.mkdir()
    (outside / "keep").write_text("keep")
    packages = rig.checkout / "models" / "packages"
    packages.mkdir(parents=True)
    (packages / "tracker").symlink_to(outside)
    step = hf_models(lambda ctx: model_files(), HF_REPO, COMMIT, into="models/packages")
    for run in (step.check, step.fix):
        with pytest.raises(
            StepFailed, match="tracker/v2/model.tar.gz leads out of models/packages"
        ):
            run(rig.ctx())
    assert rig.calls("curl") == []
    assert sorted(path.name for path in outside.iterdir()) == ["keep"]
    assert not (packages / "detector").exists()


@pytest.mark.parametrize(
    ("manifest", "into"),
    [
        (lambda ctx: [], None),
        (lambda ctx: [], "/models"),
        (lambda ctx: [], "../models"),
        (lambda ctx: [], ""),
        ("models/manifest", "models/../../x"),
    ],
)
def test_hf_models_refuse_a_folder_they_cannot_use(manifest, into):
    with pytest.raises(ValueError):  # noqa: PT011
        hf_models(manifest, HF_REPO, COMMIT, into=into)


@pytest.mark.parametrize("kind", ["model", "dataset"])
def test_hf_models_name_their_files_and_folder_by_the_kind_of_repository(rig: Rig, kind):
    """The messages a step's files and folder cause say "dataset" for a dataset repository and
    "model" for a model repository."""
    with pytest.raises(ValueError, match=f"the {kind} folder '/models' is not a path"):
        hf_models(lambda ctx: [], HF_REPO, COMMIT, into="/models", kind=kind)
    with pytest.raises(ValueError, match=f"{kind} files a function gives need the folder"):
        hf_models(lambda ctx: [], HF_REPO, COMMIT, kind=kind)
    step = hf_models(lambda ctx: 1 / 0, HF_REPO, COMMIT, into="models/packages", kind=kind)
    with pytest.raises(StepFailed, match=f"^the demo's list of {kind} files \\(models\\): "):
        step.check(rig.ctx())
    outside = rig.root / "outside"
    outside.mkdir()
    packages = rig.checkout / "models" / "packages"
    packages.mkdir(parents=True)
    (packages / "tracker").symlink_to(outside)
    step = hf_models(lambda ctx: model_files(), HF_REPO, COMMIT, into="models/packages", kind=kind)
    with pytest.raises(StepFailed, match=f"^the {kind} file tracker/v2/model.tar.gz leads out of "):
        step.check(rig.ctx())
    present = hf_models(lambda ctx: model_files(), HF_REPO, COMMIT, into="models/other", kind=kind)
    assert present.check(rig.ctx()).message == (
        f"missing or not as the demo's list of {kind} files pins it: "
        "detector/model.tar.gz tracker/v2/model.tar.gz"
    )


@pytest.mark.parametrize(
    "arguments",
    [
        ("/models/manifest", REPO, TAG),
        ("models/manifest", "no-owner", TAG),
        ("models/manifest", "owner/repo/extra", TAG),
        ("models/manifest", REPO, "tag with space"),
        ("models/manifest", REPO, "../tag"),
    ],
)
def test_release_models_refuse_arguments_they_cannot_use(arguments):
    with pytest.raises(ValueError):
        release_models(*arguments)


# --- Node and the page ----------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("version", "enough"),
    [
        ("v24.15.0", True),
        ("24.22.2", True),
        ("22.22.0", True),
        ("25.0.1", True),
        ("22.21.9", False),
        ("23.11.0", False),
        ("24.14.1", False),
        ("20.19.0", False),
        ("garbage", False),
    ],
)
def test_the_containers_node_when_it_is_new_enough(rig: Rig, version: str, enough: bool):
    rig.set("node-version", version + "\n")
    problem = node(NODE_VERSION, {ARCH: "0" * 64}).check(rig.ctx())
    if enough:
        assert problem is None
    else:
        assert problem.message == "no Node 22.22 or 24.15 or newer for the page's build"
    assert rig.calls("node") == ["node -p process.versions.node"]


def test_an_old_node_is_replaced_by_demo_shs_own(rig: Rig):
    rig.set("node-version", "20.19.0")
    result = rig.run(make_demo(), "setup")
    assert result.code == 1  # the stubbed download fails
    assert "  missing   node: node could not be made ready: curl failed with exit status 22" in (
        result.out
    )
    assert rig.calls("curl -fsSL --max-time 300 -o")[0].endswith(
        f"https://nodejs.org/dist/v{NODE_VERSION}/{NODE_STEM}.tar.xz"
    )
    assert "  NOT RUN   page\n" in result.out and not rig.calls("npm")
    assert not (rig.checkout / ".demo" / "tools" / f"{NODE_STEM}.tar.xz").exists()


def test_an_old_node_is_replaced_by_the_demos_own_and_builds_the_page(rig: Rig):
    rig.set("node-version", "20.19.0")
    demo = make_demo(node_sha256=node_tarball(rig))
    result = rig.run(demo, "setup")
    assert result.code == 0, result.out + result.err
    own = rig.checkout / ".demo" / "tools" / f"node-v{NODE_VERSION}"
    assert os.access(own / "bin" / "node", os.X_OK)
    assert tree(rig.checkout / ".demo" / "tools") == [
        f"node-v{NODE_VERSION}",
        f"node-v{NODE_VERSION}/bin",
        f"node-v{NODE_VERSION}/bin/node",
    ]
    assert (rig.stub / "npm-path").read_text().splitlines() == [str(own / "bin")] * 2
    assert f"  downloading Node {NODE_VERSION} for the page's build" in result.out
    rig.clear_calls()
    assert rig.run(demo, "setup", "--check").out.endswith("ready\n")
    assert rig.calls("node") == []  # its own Node is there: the container's is not asked


def test_node_is_unpacked_without_the_hosts_tar_or_xz(rig: Rig):
    rig.set("node-version", "20.19.0")
    node(NODE_VERSION, {ARCH: node_tarball(rig)}).fix(rig.ctx())
    own = rig.checkout / ".demo" / "tools" / f"node-v{NODE_VERSION}"
    assert os.access(own / "bin" / "node", os.X_OK)
    assert rig.calls("tar") == []


@pytest.mark.parametrize(
    "member",
    [
        (tarfile.REGTYPE, "../outside", ""),
        (tarfile.SYMTYPE, f"{NODE_STEM}/bin/escape", "/etc/passwd"),
    ],
    ids=["a member outside the folder", "a link out of it"],
)
def test_a_node_tarball_that_would_write_outside_its_folder_is_refused(rig: Rig, member):
    kind, name, target = member
    info = tarfile.TarInfo(name)
    info.type, info.linkname, info.size = kind, target, 1 if kind == tarfile.REGTYPE else 0
    step = node(NODE_VERSION, {ARCH: node_tarball(rig, (info,))})
    with pytest.raises(StepFailed, match=f"{NODE_STEM}.tar.xz could not be unpacked"):
        step.fix(rig.ctx())
    assert tree(rig.checkout / ".demo" / "tools") == []  # nothing unpacked, inside or out


def test_a_node_download_with_another_checksum_is_refused(rig: Rig):
    rig.set("node-version", "20.19.0")
    node_tarball(rig)
    step = node(NODE_VERSION, {ARCH: "f" * 64})
    with pytest.raises(StepFailed, match="does not have the sha256 the demo pins"):
        step.fix(rig.ctx())
    assert tree(rig.checkout / ".demo" / "tools") == []
    assert rig.calls("tar") == []


def test_a_node_the_demo_pins_no_checksum_for(rig: Rig):
    other = "arm64" if ARCH == "x64" else "x64"
    with pytest.raises(StepFailed, match=f"no sha256 for Node {NODE_VERSION} on {ARCH}"):
        node(NODE_VERSION, {other: "0" * 64}).fix(rig.ctx())
    assert rig.calls("curl") == []


@pytest.mark.parametrize(
    "arguments",
    [
        ("24.22", {"x64": "0" * 64}),
        ("v24.22.2", {"x64": "0" * 64}),
        (NODE_VERSION, {"x86": "0" * 64}),
        (NODE_VERSION, {"x64": "0" * 63}),
        (NODE_VERSION, {}),
    ],
)
def test_node_refuses_arguments_it_cannot_use(arguments):
    with pytest.raises(ValueError):
        node(*arguments)


def test_the_page_builds_with_the_containers_node_without_a_node_step(rig: Rig):
    demo = Demo("demo-template", "tracker_demo", steps=[page()])
    step = demo.steps[0]
    ctx = rig.ctx(demo)
    step.fix(ctx)
    assert step.check(ctx) is None
    assert (rig.stub / "npm-path").read_text().splitlines() == [str(rig.stub / "bin")] * 2


def test_a_failed_page_build_is_built_again(rig: Rig):
    rig.set("npm-fails")
    demo = make_demo()
    result = rig.run(demo, "setup")
    assert (
        "  missing   page: page could not be made ready: npm failed with exit status 1: npm ERR! "
        "build failed (./demo.py logs setup)" in result.out
    )
    rig.unset("npm-fails")
    rig.clear_calls()
    assert rig.run(demo, "setup").code == 0
    assert rig.calls("npm") == ["npm ci --no-audit --no-fund", "npm run build"]


def test_stale_partial_page_stamps_are_removed_by_the_next_build(rig: Rig):
    """A setup killed while it wrote a page stamp leaves its partial file: the next build removes
    it and writes the stamp."""
    demo = make_demo()
    state = rig.checkout / ".demo"
    state.mkdir(parents=True, exist_ok=True)
    partials = [state / "npm.hash.partial", state / "page.hash.partial"]
    for partial in partials:
        partial.write_text("a cut-off write's")
    assert rig.run(demo, "setup").code == 0
    assert not any(os.path.lexists(partial) for partial in partials)
    assert (state / "npm.hash").is_file() and (state / "page.hash").is_file()


def test_an_install_or_build_that_fails_part_way_runs_again(rig: Rig):
    demo = make_demo()
    ready(rig, demo)
    main = rig.checkout / "ui" / "src" / "main.ts"
    main.write_text("// changed")
    rig.set("npm-fails-late")  # the build fails, the last build's index.html still there
    assert rig.run(demo, "setup").code == 1
    rig.unset("npm-fails-late")
    main.write_text("// page")  # back to the sources of the last good build
    rig.clear_calls()
    assert rig.run(demo, "setup").code == 0
    assert rig.calls("npm") == ["npm run build"]
    shutil.rmtree(rig.checkout / "ui" / "node_modules")
    main.write_text("// changed again")
    rig.set("npm-fails-late")  # npm ci makes node_modules, then fails
    assert rig.run(demo, "setup").code == 1
    rig.unset("npm-fails-late")
    rig.clear_calls()
    assert rig.run(demo, "setup").code == 0
    assert rig.calls("npm") == ["npm ci --no-audit --no-fund", "npm run build"]


def test_a_missing_page_folder(rig: Rig):
    step = page("web")
    assert step.check(rig.ctx()).message == "web is missing: check out the whole repository"
    with pytest.raises(StepFailed, match="web is missing"):
        step.fix(rig.ctx())
    with pytest.raises(ValueError):
        page("../ui")


# --- setup's deletes ------------------------------------------------------------------------------


def test_setup_deletes_only_inside_the_checkouts_demo_folder(rig: Rig):
    release(rig)
    rig.set("node-version", "20.19.0")
    (rig.checkout / ".demo" / "download").mkdir(parents=True)
    result = rig.run(
        make_demo(release_models("models/manifest", REPO, TAG), node_sha256=node_tarball(rig)),
        "setup",
    )
    assert result.code == 0, result.out + result.err
    demo_folder = rig.checkout / ".demo"
    assert rig.removed
    assert all(Path(path).is_relative_to(demo_folder) for path in rig.removed)
    assert str(demo_folder) not in rig.removed


def test_the_zip_from_the_model_browser_stays_in_the_download_folder(rig: Rig):
    """A zip whose entries point outside is unpacked inside the download folder anyway."""
    script = rig.stub / "bin" / "sima-cli"
    script.write_text(
        "#!/usr/bin/env python3\nimport json, zipfile\n"
        "with zipfile.ZipFile('m.zip', 'w') as z:\n"
        "    z.writestr('../../escaped', 'x')\n"
        "print(json.dumps({'path': 'm.zip'}))\n"
    )
    with pytest.raises(StepFailed, match="has no yolo26n_w8a8_mpk.tar.gz"):
        model_browser("yolo26n", "w8a8", MODEL_FILE).fix(rig.ctx())
    assert not (rig.checkout / ".demo" / "escaped").exists()
    assert not (rig.checkout / "escaped").exists()


def test_a_download_path_outside_the_download_folder_is_refused(rig: Rig):
    (rig.checkout / "models").mkdir()
    (rig.checkout / "models" / "elsewhere.zip").write_bytes(b"x")
    script = rig.stub / "bin" / "sima-cli"
    script.write_text(
        "#!/usr/bin/env python3\nimport json\n"
        "print(json.dumps({'path': '../../models/elsewhere.zip'}))\n"
    )
    with pytest.raises(StepFailed, match="not a file in the download folder"):
        model_browser("yolo26n", "w8a8", MODEL_FILE).fix(rig.ctx())
    assert (rig.checkout / "models" / "elsewhere.zip").read_bytes() == b"x"


def test_a_symlinked_download_folder_is_refused_and_listed(rig: Rig):
    elsewhere = rig.root / "elsewhere"
    elsewhere.mkdir()
    (elsewhere / "keep").write_text("keep")
    (rig.checkout / ".demo").mkdir()
    (rig.checkout / ".demo" / "download").symlink_to(elsewhere)
    result = rig.run(make_demo(), "setup")
    assert result.code == 1
    assert "  missing   model: model could not be made ready: refusing to delete " in result.out
    assert "is a symlink" in result.out
    assert rig.removed == [] and (elsewhere / "keep").read_text() == "keep"


def test_setup_log_has_the_release_assets_not_githubs_answer(rig: Rig):
    release(rig)
    rig.environ["GH_TOKEN"] = TOKEN
    release_models("models/manifest", REPO, TAG).fix(rig.ctx())
    log = rig.setup_log()
    assert f"releases/tags/{TAG}" in log
    assert "the release's assets: palm_mpk.tar.gz LICENSE.palm" in log
    assert '"tag_name"' not in log and '"assets"' not in log
    assert TOKEN not in log


# --- No tool waits for a prompt ---------------------------------------------------------------

ASKS = r"""#!/usr/bin/env python3
# A tool that asks a question as sima-cli does when it is outdated, unless told not to.
import os, sys
if os.environ.get("SIMA_CLI_CHECK_FOR_UPDATE") != "0":
    print("Do you want to update now? [Y/n]: Aborted!", file=sys.stderr)
    sys.exit(1)
with open(os.environ["STUB"] + "/stdin", "w") as seen:
    seen.write(os.readlink("/proc/self/fd/0"))
"""


def test_model_browser_runs_sima_cli_without_update_prompts(rig: Rig):
    ok = (rig.stub / "bin" / "sima-cli").read_text()
    (rig.stub / "bin" / "sima-cli").write_text(
        ok.replace(
            "stub = os.environ",
            'assert os.environ["SIMA_CLI_CHECK_FOR_UPDATE"] == "0"\n'
            'assert os.readlink("/proc/self/fd/0") == "/dev/null"\nstub = os.environ',
            1,
        )
    )
    model_browser("yolo26n", "w8a8", MODEL_FILE).fix(rig.ctx())
    assert (rig.checkout / MODEL_FILE).is_file()


def test_every_tool_of_a_fix_runs_without_a_prompt_to_answer(rig: Rig):
    (rig.stub / "bin" / "asks").write_text(ASKS)
    (rig.stub / "bin" / "asks").chmod(0o755)
    rig.ctx().run_logged(["asks"])
    assert (rig.stub / "stdin").read_text() == "/dev/null"


def test_a_fix_can_set_the_variable_itself_and_give_a_tool_input(rig: Rig):
    (rig.stub / "bin" / "asks").write_text(ASKS)
    (rig.stub / "bin" / "asks").chmod(0o755)
    with pytest.raises(StepFailed, match="asks failed"):
        rig.ctx().run_logged(["asks"], env={"SIMA_CLI_CHECK_FOR_UPDATE": "1"})
    rig.ctx().run_logged(["asks"], input=b"answer")
    assert not (rig.stub / "stdin").read_text() == "/dev/null"


PROGRESS = r"""#!/usr/bin/env python3
import sys
print("starting")
print("step 1 of 2", flush=True)
print("a warning", file=sys.stderr)
print("step 2 of 2")
"""


def test_run_logged_progress(rig: Rig):
    (rig.stub / "bin" / "long").write_text(PROGRESS)
    (rig.stub / "bin" / "long").chmod(0o755)
    ctx = rig.ctx()
    result = ctx.run_logged(["long"], progress=r"^step \d")
    assert ctx.host.stdout.getvalue() == "    step 1 of 2\n    step 2 of 2\n"
    assert result.stdout == "starting\nstep 1 of 2\nstep 2 of 2\n"
    assert result.stderr == "a warning\n"
    assert "starting\nstep 1 of 2\nstep 2 of 2\na warning\n[exit status 0]" in rig.setup_log()
    ctx.run_logged(["long"])
    assert ctx.host.stdout.getvalue() == "    step 1 of 2\n    step 2 of 2\n"  # no progress: quiet


def test_run_logged_refuses_a_bad_progress_regex_before_it_runs(rig: Rig):
    (rig.stub / "bin" / "long").write_text(PROGRESS)
    (rig.stub / "bin" / "long").chmod(0o755)
    with pytest.raises(ValueError, match=r"progress '\(' is not a regex"):
        rig.ctx().run_logged(["long"], progress="(")
    assert rig.tools.calls == []


# --- A board that does not answer ---------------------------------------------------------------


def test_setup_asks_a_dead_board_once_and_reports_the_other_board_steps_as_not_checked(rig: Rig):
    rig.fake.unreachable = True
    for args in (("setup", "--check"), ("setup",)):
        rig.clear_calls()
        result = rig.run(make_demo(), *args)
        assert result.code == 4
        assert rig.fake.remote_commands == ["true"]
        assert "  missing   pairing: the board does not answer at " in result.out
        for step in ("checkout", "neat"):
            assert f"  missing   {step}: not checked: the board does not answer [README.md" in (
                result.out
            )


def test_neat_checks_the_python_of_the_context_of_a_demo_without_one_of_its_own(rig: Rig):
    rig.fake.home = "/home/demo-user"
    demo = Demo(
        "demo-template",
        "tracker_demo",
        steps=[],
        python=lambda ctx: f"{ctx.remote.home()}/v/python",
    )
    neat("0.6.2").check(rig.ctx(demo))
    assert rig.fake.remote_commands[-1].startswith("/home/demo-user/v/python -c ")
    neat("0.6.2", python="~/other/bin/python").check(rig.ctx(demo))
    assert rig.fake.remote_commands[-1].startswith("~/other/bin/python -c ")


@pytest.mark.parametrize(
    ("slot", "codec"),
    [
        ({"codec": "h264", "publisher": {"codec": "h265"}}, "h265"),
        ({"codec": "h264", "publisher": {}}, "h264"),
        ({"codec": "h264", "publisher": "not an object"}, "h264"),
        ({"codec": "h265"}, "h265"),
        ({"publisher": {"codec": "mjpeg"}}, "mjpeg"),
        ({}, "unknown"),
        (None, "unknown"),
        ({"codec": 264}, "unknown"),
        ({"publisher": {"codec": {"name": "h264"}}}, "unknown"),
        ({"codec": ""}, "unknown"),
        ({"codec": "h2\n64"}, "unknown"),
    ],
)
def test_slot_codec_is_the_publishers_else_the_slots_else_unknown(slot, codec):
    assert slot_codec(slot) == codec


def test_insight_slot_is_one_slot_of_insights_answer(rig: Rig):
    rig.slots = [{"n": 0, "state": "idle"}, {"n": 1, "state": "live", "codec": "h264"}]
    ctx = rig.ctx()
    assert insight_slot(ctx, 1) == {"n": 1, "state": "live", "codec": "h264"}
    assert insight_slot(ctx, 7) == {}  # Insight answers, it has no such source
    rig.insight_up = False
    assert insight_slot(ctx, 1) is None


@pytest.mark.parametrize("answer", ["not json", "[]", '{"slots": 7}', '{"slots": {"n": 1}}'])
def test_insight_slot_is_none_when_insight_gives_no_list_of_slots(rig: Rig, answer: str):
    ctx = rig.ctx()
    ctx.host.fetch = lambda url: answer
    assert insight_slot(ctx, 1) is None


def test_insight_slot_skips_entries_that_are_no_objects(rig: Rig):
    rig.slots = [7, None, {"n": 1, "state": "live"}]
    assert insight_slot(rig.ctx(), 1) == {"n": 1, "state": "live"}


def test_a_source_with_codecs_refuses_another_codec(rig: Rig):
    rig.slots = [{"n": 1, "state": "live", "publisher": {"codec": "mjpeg"}}]
    ctx = rig.ctx()
    step = source(1, codecs=("h264", "h265"))
    problem = step.check(ctx)
    assert problem.message == "Insight's source src1 is mjpeg video: the demo takes h264 or h265"
    assert problem.readme == "Video source"
    assert step.status(ctx) == "DOWN (src1 is mjpeg video, not h264 or h265)"


@pytest.mark.parametrize(
    "slot",
    [
        {"n": 1, "state": "live", "codec": "h264", "publisher": {"codec": "h264"}},
        {"n": 1, "state": "external", "publisher": {"codec": "h265"}},
        {"n": 1, "state": "live", "codec": "h265"},
    ],
)
def test_a_source_in_an_accepted_codec_is_ready(rig: Rig, slot: dict):
    rig.slots = [slot]
    ctx = rig.ctx()
    step = source(1, codecs=("h264", "h265"))
    assert step.check(ctx) is None
    assert step.status(ctx) == "OK"


def test_a_source_with_codecs_and_an_unreported_codec_is_unknown(rig: Rig):
    rig.slots = [{"n": 1, "state": "live", "publisher": "h264"}]
    ctx = rig.ctx()
    step = source(1, codecs=["h264"])
    assert step.check(ctx).message == "Insight's source src1 is unknown video: the demo takes h264"
    assert step.status(ctx) == "DOWN (src1 is unknown video, not h264)"


def test_a_source_that_does_not_stream_is_reported_before_its_codec(rig: Rig):
    rig.slots = [{"n": 1, "state": "idle", "codec": "mjpeg"}]
    ctx = rig.ctx()
    step = source(1, codecs=("h264",))
    assert step.check(ctx).message.startswith("Insight's source src1 is idle:")
    assert step.status(ctx) == "DOWN (src1 not live)"


def test_a_source_without_codecs_takes_any_codec(rig: Rig):
    rig.slots = [{"n": 1, "state": "live", "codec": "mjpeg"}]
    assert source(1).check(rig.ctx()) is None


def test_a_source_asks_insight_once_for_each_check_and_status(rig: Rig):
    asked = []
    ctx = rig.ctx()
    fetch = ctx.host.fetch
    ctx.host.fetch = lambda url: (asked.append(url), fetch(url))[1]
    for codecs in (None, ("h264",)):
        step = source(1, codecs=codecs)
        for ask in (step.check, step.status):
            asked.clear()
            ask(ctx)
            assert len(asked) == 1


@pytest.mark.parametrize("codecs", [(), [], "h264", ("h264", 265), (" ",), ("h2 64",)])
def test_a_source_refuses_codecs_that_are_no_codec_names(codecs):
    with pytest.raises(ValueError):
        source(1, codecs=codecs)


def test_a_step_without_the_new_attributes_keeps_todays_defaults():
    from sima_demo.steps import FunctionStep, Problem

    step = FunctionStep("cats", "Cats", True)
    assert (step.in_up, step.optional, step.role) == ("fix", False, None)
    assert Problem("m", "R").state == "missing"
    with pytest.raises(ValueError, match="in_up"):
        FunctionStep("cats", "Cats", True, in_up="never")


FACTS = (
    "release=3.0.1\npython=3.11\nneat=0.6.2\ndeb:sima-tools=1.2-3\ndeb:libfoo=2\n"
    "free_mb.0=5000\nclock=2026-12-01\n"
)


def full_baseline(**changes):
    arguments = {
        "release": "3.0.1",
        "python": "3.11",
        "neat": ["0.6.2"],
        "debs": {"sima-tools": "1.2-3"},
        "present_debs": ["libfoo"],
        "min_free_mb": 1000,
        "clock_floor": "2026-01-01",
    }
    return baseline(**{**arguments, **changes})


def test_baseline_all_ok(rig: Rig):
    rig.fake.on("DISTRO_VERSION", stdout=FACTS)
    step = full_baseline()
    assert step.check(rig.ctx()) is None
    assert (step.name, step.readme, step.fixable) == ("baseline", "Board", False)
    commands = [c for c in rig.fake.remote_commands if "DISTRO_VERSION" in c]
    assert len(commands) == 1
    for part in ("/etc/buildinfo", "dpkg-query", "sima-tools libfoo", "df -Pm /", "date +%F"):
        assert part in commands[0]


def test_baseline_lists_every_mismatch(rig: Rig):
    rig.fake.on(
        "DISTRO_VERSION",
        stdout="release=2.1.0\npython=3.10\nneat=0.6.1\ndeb:sima-tools=1.0\nfree_mb.0=5000\n",
    )
    problem = full_baseline().check(rig.ctx())
    assert problem.readme == "Board"
    assert problem.message == (
        "firmware 2.1.0, wanted 3.0.1; python 3.10, wanted 3.11; "
        "pyneat 0.6.1, wanted one of 0.6.2; libfoo not installed; "
        "sima-tools 1.0, wanted 1.2-3; clock unknown, wanted 2026-01-01 or later"
    )


def test_baseline_missing_facts_are_mismatches_not_crashes(rig: Rig):
    rig.fake.on("DISTRO_VERSION", returncode=1)
    assert full_baseline().check(rig.ctx()).message == (
        "firmware unknown, wanted 3.0.1; python unknown, wanted 3.11; "
        "pyneat not installed, wanted one of 0.6.2; libfoo not installed; "
        "sima-tools not installed, wanted 1.2-3; "
        "free space on / unknown, wanted 1000 MB; clock unknown, wanted 2026-01-01 or later"
    )


def test_accepted_neat_versions_list(rig: Rig):
    step = baseline(neat=["0.6.2", "0.7.0-dev1"])
    rig.fake.on("import pyneat", stdout="neat=0.7.0-dev1\n")
    assert step.check(rig.ctx()) is None
    rig.fake.on("import pyneat", stdout="neat=0.6.1\n")
    assert step.check(rig.ctx()).message == "pyneat 0.6.1, wanted one of 0.6.2, 0.7.0-dev1"
    command = rig.fake.remote_commands[-1]
    assert command.startswith("~/pyneat/bin/python -c ")
    baseline(neat=["1"], neat_python="~/other/bin/python").check(rig.ctx())
    assert rig.fake.remote_commands[-1].startswith("~/other/bin/python -c ")


def test_clock_before_the_floor(rig: Rig):
    step = baseline(clock_floor="2026-12-15")
    rig.fake.on("date +%F", stdout="clock=1970-01-01\n")
    assert step.check(rig.ctx()).message == "clock 1970-01-01, wanted 2026-12-15 or later"
    rig.fake.on("date +%F", stdout="clock=2026-12-15\n")
    assert step.check(rig.ctx()) is None


def test_free_space_below_minimum(rig: Rig):
    step = baseline(min_free_mb=2000, free_path="/media/nvme")
    rig.fake.on("df -Pm", stdout="free_mb.0=1500\n")
    assert step.check(rig.ctx()).message == "1500 MB free on /media/nvme, wanted at least 2000"
    assert "df -Pm /media/nvme " in rig.fake.remote_commands[-1]
    rig.fake.on("df -Pm", stdout="free_mb.0=2000\n")
    assert step.check(rig.ctx()) is None


def test_baseline_free_space_per_path(rig: Rig):
    step = baseline(min_free_mb={"/": 2048, "/media/nvme/a b": 12000, "/data": 10})
    rig.fake.on("df -Pm", stdout="free_mb.0=3000\nfree_mb.1=9000\nfree_mb.2=\n")
    problem = step.check(rig.ctx())
    assert problem.message == (
        "9000 MB free on /media/nvme/a b, wanted at least 12000; "
        "free space on /data unknown, wanted 10 MB"
    )
    commands = [c for c in rig.fake.remote_commands if "df -Pm" in c]
    assert len(commands) == 1  # one board call for every folder
    assert commands[0].count("df -Pm") == 3
    rig.fake.on("df -Pm", stdout="free_mb.0=3000\nfree_mb.1=12000\nfree_mb.2=10\n")
    assert step.check(rig.ctx()) is None


def test_baseline_free_path_reaches_the_board_intact(tmp_path: Path):
    """Paths with a space or a quote go through bash as one argument each."""
    seen = tmp_path / "seen"
    env = stub_executables(
        tmp_path / "stub",
        {
            "df": f"#!/bin/sh\nprintf '%s\\n' \"$2\" >> {seen}\n"
            "echo 'Filesystem 1M-blocks Used Available Capacity Mounted on'\n"
            "echo 'x 100 1 99 1% /'\n"
        },
    )
    paths = ["/a b", "/it's", '/q"x', "/$(echo hi)"]
    step = baseline(min_free_mb=dict.fromkeys(paths, 1))
    ctx = type("Ctx", (), {"python": sys.executable})()
    done = subprocess.run(
        ["bash", "-c", step._command(ctx)], env=env, capture_output=True, text=True, check=True
    )
    assert seen.read_text().splitlines() == paths
    assert key_values(done.stdout) == {f"free_mb.{i}": "99" for i in range(len(paths))}


def test_baseline_mapping_with_free_path_refused():
    with pytest.raises(ValueError, match="free_path"):
        baseline(min_free_mb={"/": 1}, free_path="/media")
    for bad in ({}, {"rel": 1}, {"/": -1}, {"/": "5"}, {"/": True}):
        with pytest.raises(ValueError):
            baseline(min_free_mb=bad)


IP_OUT = "addr:127.0.0.1=1\naddr:192.168.1.5=1\naddr:fe80::1=1\n"


def test_baseline_address_present(rig: Rig):
    step = baseline(addresses=["192.168.1.5", "fe80:0:0:0:0:0:0:1"])
    rig.fake.on("ip -o addr show", stdout=IP_OUT)
    assert step.check(rig.ctx()) is None
    assert len([c for c in rig.fake.remote_commands if "ip -o addr show" in c]) == 1
    by_function = baseline(addresses=lambda ctx: ["192.168.1.5"])
    assert by_function.check(rig.ctx()) is None


def test_baseline_address_missing(rig: Rig):
    rig.fake.on("ip -o addr show", stdout=IP_OUT)
    problem = baseline(addresses=["192.168.1.5", "10.0.0.2"]).check(rig.ctx())
    assert problem.message == (
        f"the board {describe(rig.ctx().board)} has no address 10.0.0.2: give the board that "
        "address (or change the address the demo expects)"
    )
    rig.fake.on("ip -o addr show", returncode=1)
    assert baseline(addresses=["10.0.0.2"]).check(rig.ctx()) is not None


def test_baseline_addresses_are_validated_and_a_mistake_in_the_function_is_one_line(rig: Rig):
    for bad in ("10.0.0.2", ["10.0.0.2; rm x"], [1], ["host"]):
        with pytest.raises(ValueError):
            baseline(addresses=bad)

    def broken(ctx):
        raise KeyError("x")

    with pytest.raises(StepFailed, match="the demo's addresses of baseline: KeyError"):
        baseline(addresses=broken).check(rig.ctx())
    with pytest.raises(StepFailed, match="addresses of baseline: 'nope' is not an IP address"):
        baseline(addresses=lambda ctx: ["nope"]).check(rig.ctx())


def test_neat_accepts_a_list(rig: Rig):
    step = neat(["0.6.2", "0.7.0"])
    rig.fake.on("import pyneat", stdout="neat=0.7.0\n")
    assert step.check(rig.ctx()) is None
    rig.fake.on("import pyneat", stdout="neat=0.5.0\n")
    assert step.check(rig.ctx()).message == (
        "the board's pyneat (~/pyneat/bin/python) is 0.5.0, the demo is made for 0.6.2 or 0.7.0"
    )
    with pytest.raises(ValueError):
        neat([])


def test_baseline_quotes_and_validates_what_reaches_the_board(rig: Rig):
    baseline(min_free_mb=1, free_path="/a b").check(rig.ctx())
    assert "df -Pm '/a b' " in rig.fake.remote_commands[-1]
    for arguments in (
        {"debs": {"Bad Name": "1"}},
        {"debs": {"x; rm -r /": "1"}},
        {"debs": {"libfoo": "1 2"}},
        {"present_debs": ["a"]},
        {"release": "3.0 .1"},
        {"neat": "0.6.2"},
        {"neat": []},
        {"min_free_mb": "5"},
        {"free_path": "relative"},
        {"clock_floor": "yesterday"},
        {"neat_python": "bin/python"},
    ):
        with pytest.raises(ValueError):
            baseline(**arguments)


def test_baseline_takes_a_role():
    assert baseline().role is None
    assert baseline(role="board").role == "board"


def test_neat_shorthand_keeps_its_name_and_message(rig: Rig):
    step = neat("0.6.2", python="~/other/bin/python")
    assert (step.name, step.readme, step.fixable) == ("neat", "Neat", False)
    assert isinstance(step, type(baseline()))
    assert (step.neat, step.neat_python) == (("0.6.2",), "~/other/bin/python")
    # what 0.2's step had, and a published demo's test reads: the version and the Python's path
    assert (step.version, step.python) == ("0.6.2", "~/other/bin/python")
    assert neat("0.6.2").python is None
    rig.fake.on("import pyneat", stdout="neat=0.5.0\n")
    assert step.check(rig.ctx()).message == (
        "the board's pyneat (~/other/bin/python) is 0.5.0, the demo is made for 0.6.2"
    )


def test_the_baseline_script_runs_for_real(tmp_path: Path):
    """The command, run by bash against stubbed dpkg-query, df and date and a buildinfo copy."""
    work = tmp_path / "cwd"
    work.mkdir()
    (work / "release=glob").touch()  # what an unquoted `*` would expand to
    buildinfo = tmp_path / "buildinfo"
    buildinfo.write_text("OTHER = 1\nDISTRO_VERSION = \"3.0.1 *  'x'\"\n")
    env = stub_executables(
        tmp_path / "stub",
        {
            "dpkg-query": (
                "#!/bin/sh\n"
                'case "$3" in\n'
                "  sima-tools) printf 'ii  1.2-3\\n' ;;\n"
                "  old-tools) printf 'rc  0.9\\n' ;;\n"
                "  held-tools) printf 'hi  4.1\\n' ;;\n"
                "  multi) printf 'ii  2.0\\nii  2.0\\n' ;;\n"
                "  *) exit 1 ;;\n"
                "esac\n"
            ),
            "df": "#!/bin/sh\necho 'Filesystem 1M-blocks Used Available Capacity Mounted on'\n"
            "echo 'overlay 18240 11873 5593 68% /'\n",
            "date": "#!/bin/sh\necho 2026-12-16\n",
        },
    )
    step = baseline(
        release="x",
        python="3.13",
        debs={"sima-tools": "1.2-3", "old-tools": "0.9", "held-tools": "4.1"},
        present_debs=["multi", "absent"],
        min_free_mb=1,
        clock_floor="2026-01-01",
    )
    step.buildinfo = str(buildinfo)
    ctx = type("Ctx", (), {"python": os.path.realpath(sys.executable)})()
    done = subprocess.run(
        ["bash", "-c", step._command(ctx)],
        cwd=work,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    facts = dict(line.split("=", 1) for line in done.stdout.splitlines())
    assert facts["release"] == "3.0.1 *  x"
    assert facts["python"] == f"{sys.version_info[0]}.{sys.version_info[1]}"
    assert facts["deb:sima-tools"] == "1.2-3"
    assert facts["deb:multi"] == "2.0"
    assert facts["deb:held-tools"] == "4.1"
    assert "deb:old-tools" not in facts
    assert "deb:absent" not in facts
    assert (facts["free_mb.0"], facts["clock"]) == ("5593", "2026-12-16")
    assert not any(key.startswith("release=") for key in facts)


def test_an_empty_baseline_does_not_ask_the_board(rig: Rig):
    assert baseline().check(rig.ctx()) is None
    assert not [c for c in rig.fake.remote_commands if c != 'printf %s "$HOME"']


def test_every_step_checks_in_up_with_the_same_rule():
    """One validator (`steps.in_up_value`) for every step that takes `in_up`."""
    from sima_demo.steps import FunctionStep
    from sima_demo.steps.debs import debs_installed, debs_unpacked
    from sima_demo.steps.docker import docker_image
    from sima_demo.steps.downloads import Pinned
    from sima_demo.steps.ros import colcon_build
    from sima_demo.steps.trees import board_tree

    pins = [Pinned("https://x.example/a.deb", "a" * 64)]
    makers = [
        lambda in_up: FunctionStep("s", "S", True, in_up=in_up),
        lambda in_up: board_tree("s", "data", "d", readme="S", in_up=in_up),
        lambda in_up: debs_installed("s", pins, packages={"ros-x": "1"}, readme="S", in_up=in_up),
        lambda in_up: debs_unpacked("s", pins, "sysroot", readme="S", in_up=in_up),
        lambda in_up: colcon_build("s", "src", "ws", sources=(), readme="S", in_up=in_up),
        lambda in_up: docker_image(
            "s", "x:1", dockerfile="Dockerfile", inputs=[], readme="S", in_up=in_up
        ),
    ]
    for make in makers:
        assert [make(value).in_up for value in ("fix", "check")] == ["fix", "check"]
        with pytest.raises(ValueError) as refused:
            make("sometimes")
        assert str(refused.value) == "the step 's': in_up is 'fix' or 'check', not 'sometimes'"


# --- wrapped steps: a demo's check or fix around a library step ----------------------------------

TOOLCHAIN = Problem("the host has no toolchain: run ./bootstrap.sh", "Toolchain")
CTX = object()  # what a wrapped step hands on: a step of these tests never reads it


class Recorded:
    """A step that records its check and fix, the check finding `problem`; `raises` is raised
    by its fix. It has only what every step has, and `attributes`."""

    def __init__(
        self, problem: Problem | None = None, raises: Exception | None = None, **attributes
    ):
        self.name, self.fixable = "inner", True
        self.problem, self.raises = problem, raises
        self.calls: list[str] = []
        for key, value in attributes.items():
            setattr(self, key, value)

    def check(self, ctx) -> Problem | None:
        self.calls.append("check")
        return self.problem

    def fix(self, ctx) -> None:
        self.calls.append("fix")
        if self.raises is not None:
            raise self.raises


def host_check(found: list[Problem]):
    """The check-before pattern's two callables: the host's problem (the first of `found`, when
    there is one) refuses the inner step's check and fix."""

    def check(ctx, step):
        return found[0] if found else step.check(ctx)

    def fix(ctx, step):
        if found:
            raise StepFailed(found[0].message)
        step.fix(ctx)

    return check, fix


def test_wrapped_check_before_refuses(rig: Rig):
    inner = Recorded(Problem("the folder is not on the board", "Inner"), readme="Inner")
    check, fix = host_check([TOOLCHAIN])
    step = wrapped(inner, check=check, fix=fix)
    assert step.check(CTX) is TOOLCHAIN
    with pytest.raises(StepFailed) as raised:
        step.fix(CTX)
    assert str(raised.value) == TOOLCHAIN.message
    assert inner.calls == []
    after = Recorded(readme="After", name="after")
    result = rig.run(Demo("demo-template", "tracker_demo", steps=[step, after]), "setup")
    assert result.code == 1
    assert result.out.splitlines()[-3:] == [
        f"  missing   inner: inner could not be made ready: {TOOLCHAIN.message} "
        "(./demo.py logs setup) [README.md, Requirements: Toolchain]",
        "setup stopped at inner: the steps after it did not run",
        "  NOT RUN   after",
    ]
    assert inner.calls == after.calls == []
    check, fix = host_check([])  # the host is ready: the inner step's own check and fix
    step = wrapped(inner, check=check, fix=fix)
    assert step.check(CTX) == inner.problem
    step.fix(CTX)
    assert inner.calls == ["check", "fix"]


def test_wrapped_check_after():
    inner = Recorded(readme="Inner")
    left = Problem("/opt/app/lib is missing: run ./demo.py setup --only inner", "Inner")
    step = wrapped(inner, check=lambda ctx, step: step.check(ctx) or left)
    assert step.check(CTX) is left
    assert inner.calls == ["check"]
    step.fix(CTX)  # no fix callable: the inner step's own
    assert inner.calls == ["check", "fix"]
    inner.problem = Problem("not installed", "Inner")
    assert step.check(CTX) is inner.problem  # the inner step's problem comes first


def test_wrapped_fix_refusal():
    inner = Recorded(Problem("app is not installed", "Inner"), readme="Inner")

    def offline(ctx, step):
        raise StepFailed("the board is offline: install app on the board by hand")

    step = wrapped(inner, fix=offline)
    assert step.check(CTX) is inner.problem  # no check callable: the inner step's own
    with pytest.raises(StepFailed, match="^the board is offline: install app"):
        step.fix(CTX)
    assert inner.calls == ["check"]


def test_wrapped_passes_through(rig: Rig):
    problem = Problem("not ready", "Inner", state="outdated")
    error = OSError("disk full")
    inner = Recorded(problem, error, readme="Inner")
    step = wrapped(inner)
    assert step.check(CTX) is problem
    with pytest.raises(OSError) as raised:
        step.fix(CTX)
    assert raised.value is error and inner.calls == ["check", "fix"]

    def setup(step, *args: str) -> Result:
        return rig.run(Demo("demo-template", "tracker_demo", steps=[step]), "setup", *args)

    for args in ((), ("--check",)):
        bare = setup(Recorded(problem, error, readme="Inner"), *args)
        assert setup(wrapped(Recorded(problem, error, readme="Inner")), *args) == bare


def test_wrapped_callables_are_demo_code():
    """A callable's own mistake is one line naming it; what a step may raise passes unchanged,
    also when the inner step raised it in the callable."""
    inner = Recorded(raises=OSError("disk full"))

    def mistaken(ctx, step):
        return {}["rate"]

    with pytest.raises(StepFailed) as raised:
        wrapped(inner, check=mistaken).check(CTX)
    assert str(raised.value) == "the demo's check of inner: KeyError: 'rate'"
    with pytest.raises(StepFailed, match="^the demo's fix of inner: KeyError: 'rate'$"):
        wrapped(inner, fix=mistaken).fix(CTX)
    with pytest.raises(OSError, match="disk full"):
        wrapped(inner, fix=lambda ctx, step: step.fix(ctx)).fix(CTX)
    with pytest.raises(StepFailed) as raised:
        wrapped(inner, check=lambda ctx, step: "missing").check(CTX)
    assert str(raised.value) == "the demo's check of inner gave 'missing', not a Problem or None"
    with pytest.raises(ValueError, match="the check of the wrapped step 'inner' is a function"):
        wrapped(inner, check="step.check")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="the fix of the wrapped step 'inner' is a function"):
        wrapped(inner, fix=3)  # type: ignore[arg-type]


def test_a_fix_around_a_step_that_only_reports_is_refused():
    """setup never fixes a step that only reports, so a fix given for one would never run."""
    with pytest.raises(ValueError, match="^the step 'pairing' only reports: it takes no fix$"):
        wrapped(pairing(), fix=lambda ctx, step: None)
    assert wrapped(pairing(), check=lambda ctx, step: step.check(ctx)).fixable is False


def test_a_wrapped_check_that_fails_is_the_steps_problem(rig: Rig):
    """`setup --check` lists a wrapped check's own mistake as the step's problem and checks the
    step after it."""

    def mistaken(ctx, step):
        return {}["rate"]

    after = Recorded(readme="After", name="after")
    steps = [wrapped(Recorded(readme="Inner"), check=mistaken), after]
    result = rig.run(Demo("demo-template", "tracker_demo", steps=steps), "setup", "--check")
    assert result.code == 1
    assert result.out.splitlines()[1:] == [
        "  missing   inner: inner could not be checked: the demo's check of inner: KeyError: "
        "'rate' [README.md, Requirements: Inner]",
        "  ok        after",
    ]
    assert after.calls == ["check"]


@pytest.mark.parametrize(
    "error",
    [
        DockerUnavailable("Docker is not usable on this host"),
        StateError("the board's clock is no epoch second"),
        ConfigurationError("no board"),
        BoardUnreachable("the board does not answer"),
        CommandFailed("make failed", 2),
        UnsafeDelete("/ is no folder of the demo"),
        StepFailed("not ready"),
    ],
)
def test_wrapped_passes_the_librarys_errors(error: Exception):
    """What a step's check or fix may raise that the verbs know (each its exit code) passes a
    demo's callable unchanged, also when the inner step raised it there."""
    inner = Recorded(raises=error)
    with pytest.raises(type(error)) as raised:
        wrapped(inner, check=lambda ctx, step: step.fix(ctx)).check(CTX)
    assert raised.value is error
    with pytest.raises(type(error)) as raised:
        wrapped(inner, fix=lambda ctx, step: step.fix(ctx)).fix(CTX)
    assert raised.value is error


def test_wrapped_board_error_in_a_callable_is_exit_4(rig: Rig):
    inner = Recorded(raises=BoardUnreachable("the board does not answer"), readme="Inner")
    step = wrapped(inner, check=lambda ctx, step: step.fix(ctx))
    result = rig.run(Demo("demo-template", "tracker_demo", steps=[step]), "setup", "--check")
    assert result.code == 4
    assert "  missing   inner: the board does not answer [README.md, Requirements: Pairing]" in (
        result.out
    )


def test_wrapped_board_tree_still_a_board_step(tmp_path: Path):
    from sima_demo.steps.debs import debs_unpacked
    from sima_demo.steps.files import board_files
    from sima_demo.steps.ros import colcon_build
    from sima_demo.steps.trees import BoardFolder, board_tree

    def demo_of(*steps) -> Demo:
        return Demo("d", parts=[Part("stack", "board", Command("run"))], steps=list(steps))

    def tree(name: str = "one", board_path: str = "maps"):
        return wrapped(board_tree(name, "data", board_path, readme="Maps"), check=check)

    check, _ = host_check([])
    assert isinstance(kind_of(tree()), BoardFolder)
    with pytest.raises(ValueError, match="the board_tree steps 'one' and 'two' use the same"):
        demo_of(tree(), board_tree("two", "other", "maps/v1", readme="Maps"))
    with pytest.raises(ValueError, match="the board_tree steps 'one' and 'two' use the same"):
        demo_of(tree(), tree("two", "maps.new"))
    with pytest.raises(ValueError, match="the board_files step 'env' and the board_tree step"):
        demo_of(tree(), wrapped(board_files("env", "maps/env", lambda ctx: {}, readme="Env")))
    with pytest.raises(ValueError, match="runs a long board command named 'stack'"):
        demo_of(wrapped(debs_unpacked("stack", lambda ctx: [], "sysroot", readme="Sysroot")))

    def build():
        ws = colcon_build("ws", "one/src", "ws", sources=[], depends_on=["one"], readme="W")
        return wrapped(ws)

    demo_of(tree(), build())  # it depends on a board folder step, listed before it
    with pytest.raises(ValueError, match="depends on 'one', which comes after it"):
        demo_of(build(), tree())

    step = tree()  # the inner step's own refusal of a checkout the board sees over nfs
    ctx = make_context(Demo("d", "d_app", steps=[step]), tmp_path / "checkout")
    assert ctx.mode == "nfs"
    with pytest.raises(StepFailed, match="^board_tree needs the demo's folder on the board"):
        step.check(ctx)


def test_wrapped_steps_keep_their_detail_status_and_node(rig: Rig):
    """What the library reads from a step's type (a detail, a status, the page's Node) it reads
    from a wrapped step's inner one."""
    rig.set("node-version", "20.19.0")
    own_node = wrapped(node(NODE_VERSION, {ARCH: node_tarball(rig)}))
    steps = [pairing(), wrapped(checkout()), wrapped(insight(0)), own_node, page()]
    demo = Demo("demo-template", "tracker_demo", steps=steps)
    assert [part.name for part in demo.status_parts] == ["insight"]
    result = rig.run(demo, "setup")
    assert result.code == 0, result.out + result.err
    own = rig.checkout / ".demo" / "tools" / f"node-v{NODE_VERSION}"
    assert (rig.stub / "npm-path").read_text().splitlines() == [str(own / "bin")] * 2
    assert "  ok        checkout (nfs)\n" in rig.run(demo, "setup", "--check").out


def test_wrapped_function_step_is_still_the_demos_own():
    from sima_demo.steps import FunctionStep

    inner = FunctionStep("cats", "Cats", True)
    demo = Demo("d", "d_app", steps=[wrapped(inner)])
    with pytest.raises(ValueError, match="the step 'cats' has no check"):
        demo.run(["setup", "--check"], host=Host(environ={}, stdout=io.StringIO()))
    demo.step("cats").check(lambda ctx: None)
    assert inner.check_function is not None


def test_wrapped_keeps_attributes():
    from sima_demo.steps.debs import debs_unpacked
    from sima_demo.steps.trees import board_tree

    tree = board_tree("maps", "data", "maps", readme="Maps", role="car", in_up="check")
    step = wrapped(tree)
    assert (step.inner, kind_of(step)) == (tree, tree)
    names = ("name", "readme", "fixable", "in_up", "optional", "role", "long_command", "gate")

    def seen(step) -> tuple:
        return tuple(getattr(step, name) for name in names)

    assert seen(step) == ("maps", "Maps", True, "check", False, "car", None, False)
    debs = debs_unpacked("sysroot", lambda ctx: [], "sysroot", readme="Sysroot")
    assert seen(wrapped(debs))[names.index("long_command")] == "sysroot"
    assert wrapped(pairing()).gate is True
    # A step without the optional attributes: the library's defaults, as it reads them.
    assert seen(wrapped(Recorded())) == ("inner", None, True, "fix", False, None, None, False)
    inner = Recorded(optional=True, in_up="check")
    assert (wrapped(inner).optional, wrapped(inner).in_up) == (True, "check")
    assert kind_of(inner) is inner


def test_wrapped_nested():
    from sima_demo.steps.trees import board_tree

    tree = board_tree("maps", "data", "maps", readme="Maps")
    order: list[str] = []

    def around(label: str):
        def check(ctx, step):
            order.append(f"{label} {type(step).__name__}")
            return None

        return check

    middle = wrapped(tree, check=around("middle"))
    outer = wrapped(middle, check=lambda ctx, step: around("outer")(ctx, step) or step.check(ctx))
    assert outer.inner is middle and kind_of(outer) is tree
    assert (outer.name, outer.readme, outer.in_up) == ("maps", "Maps", "fix")
    assert outer.check(CTX) is None
    assert order == ["outer _Wrapped", "middle _BoardTree"]
    with pytest.raises(ValueError, match="the board_tree steps 'maps' and 'two' use the same"):
        Demo(
            "d",
            parts=[Part("stack", "board", Command("run"))],
            steps=[outer, board_tree("two", "other", "maps", readme="Maps")],
        )


# --- --install-key-with-default-login ------------------------------------------------------------

DENIED = Completed(255, "", "sima@board: Permission denied (publickey,password).\n")
PUBLIC_KEY = "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIK0test sima-demo-test"


def keyless_board(rig: Rig, *, password_works: bool = True) -> list[Call]:
    """A board that takes no key until the factory login appends this machine's: `true` (the
    pairing check) is denied before; the factory login (its call) succeeds unless told not to."""
    logins: list[Call] = []

    def login(call: Call) -> Completed:
        logins.append(call)
        return Completed(0, "", "") if password_works else DENIED

    def key_login(call: Call) -> Completed:
        return Completed(0, "", "") if logins and password_works else DENIED

    rig.fake.on("true", respond=key_login)
    rig.fake.on("authorized_keys", respond=login)
    return logins


def with_key(rig: Rig) -> None:
    ssh = rig.home / ".ssh"
    ssh.mkdir(exist_ok=True)
    (ssh / "id_ed25519").write_text("private\n")
    (ssh / "id_ed25519.pub").write_text(PUBLIC_KEY + "\n")


def test_install_key_with_default_login_installs_the_key_once(rig: Rig):
    with_key(rig)
    logins = keyless_board(rig)
    result = rig.run(make_demo(), "setup", "--only", "pairing", "--install-key-with-default-login")
    assert result.code == 0, result.out + result.err
    assert f"installed this machine's ssh key on sima@{BOARD_IP} with the factory login" in (
        result.out
    )
    [login] = logins
    assert login.input == (PUBLIC_KEY + "\n").encode()
    for option in ("BatchMode=no", "PubkeyAuthentication=no", "StrictHostKeyChecking=accept-new"):
        assert option in login.argv
    assert login.env["SSH_ASKPASS_REQUIRE"] == "force"
    assert login.env["SIMA_DEMO_FACTORY_PASSWORD"] == "edgeai"
    assert "edgeai" not in rig.setup_log()
    assert not list((rig.checkout / ".demo").glob("askpass-*"))  # the script went again


def test_without_the_flag_a_board_without_the_key_is_not_logged_in_to(rig: Rig):
    with_key(rig)
    logins = keyless_board(rig)
    result = rig.run(make_demo(), "setup", "--only", "pairing")
    assert result.code == 4
    assert "(--install-key-with-default-login)" in result.out
    assert logins == []


def test_a_factory_login_that_is_refused_says_so(rig: Rig):
    with_key(rig)
    keyless_board(rig, password_works=False)
    result = rig.run(make_demo(), "setup", "--only", "pairing", "--install-key-with-default-login")
    assert result.code != 0
    assert f"the factory login to sima@{BOARD_IP} failed (sima@board: Permission denied" in (
        result.out
    )
    assert "ssh-copy-id" in result.out


def test_the_factory_login_is_only_sima_s(rig: Rig):
    with_key(rig)
    ctx = Context(make_demo(), rig.host(), {"board": Board(host=BOARD_IP, user="root")}, {})
    with pytest.raises(
        StepFailed, match="logs in as sima, the factory user, but the board's user is root"
    ):
        pairing().fix(ctx)


def test_a_machine_without_a_key_gets_one(rig: Rig):
    logins = keyless_board(rig)
    result = rig.run(make_demo(), "setup", "--only", "pairing", "--install-key-with-default-login")
    assert result.code == 0, result.out + result.err
    made = (rig.home / ".ssh" / "id_ed25519.pub").read_text().strip()
    assert made.startswith("ssh-ed25519 ") and logins[0].input == (made + "\n").encode()


@pytest.mark.parametrize(
    "argv",
    [
        ["logs", "--install-key-with-default-login"],
        ["status", "--install-key-with-default-login"],
        ["setup", "--check", "--install-key-with-default-login"],
        ["setup", "--stop", "--install-key-with-default-login"],
    ],
)
def test_install_key_with_default_login_is_setup_s_and_up_s(rig: Rig, argv: list[str]):
    assert rig.run(make_demo(), *argv).code == 2


# --- a step kind twice: name= and readme= --------------------------------------------------------

# Every ready-made step that has no name argument of its own: how to make it, and its name and
# README section when the demo gives none.
NAMED_KINDS = {
    "pairing": (lambda **given: pairing(**given), "pairing", "Pairing"),
    "checkout": (lambda **given: checkout(**given), "checkout", "Checkout"),
    "baseline": (lambda **given: baseline(**given), "baseline", "Board"),
    "neat": (lambda **given: neat("0.6.2", **given), "neat", "Neat"),
    "insight": (lambda **given: insight(0, **given), "insight", "Insight"),
    "source": (lambda **given: source(1, **given), "source", "Video source"),
    "model_browser": (
        lambda **given: model_browser("yolo26n", "w8a8", MODEL_FILE, **given),
        "model",
        "Models",
    ),
    "release_models": (
        lambda **given: release_models("models/manifest", REPO, TAG, **given),
        "models",
        "Models",
    ),
    "hf_models": (
        lambda **given: hf_models("models/manifest", HF_REPO, COMMIT, **given),
        "models",
        "Models",
    ),
    "llima_models": (
        lambda **given: llima_models("models/llima.json", **given),
        "llima",
        "Models",
    ),
    "node": (lambda **given: node(NODE_VERSION, {ARCH: "0" * 64}, **given), "node", "Page"),
    "page": (lambda **given: page(**given), "page", "Page"),
    "page_certificate": (lambda **given: page_certificate(**given), "tls", "Page"),
    "cmake_cross": (lambda **given: cmake_cross("board/src", "prog", **given), "prog", "Build"),
}
kinds = pytest.mark.parametrize("kind", NAMED_KINDS)


@kinds
def test_a_step_without_name_and_readme_keeps_its_kinds(kind: str):
    make, name, readme = NAMED_KINDS[kind]
    step = make()
    assert (step.name, step.readme) == (name, readme)


@kinds
def test_a_step_takes_the_name_and_readme_the_demo_gives(kind: str):
    make, name, readme = NAMED_KINDS[kind]
    step = make(name="second-one", readme="Second")
    assert (step.name, step.readme) == ("second-one", "Second")
    assert make(name="second_one").readme == readme  # each alone
    assert make(readme="Second").name == name


@kinds
@pytest.mark.parametrize(
    "name", ["", "Bad Name", "a,b", "UPPER", "a/b", " x", "x\n", "-x", "--only", 7, b"x"]
)
def test_a_bad_step_name_is_refused_with_a_sentence(kind: str, name):
    make, default, _ = NAMED_KINDS[kind]
    with pytest.raises(ValueError, match=rf"is not a name for the {default} step"):
        make(name=name)


@kinds
@pytest.mark.parametrize(
    "readme", ["", "  ", "Two\nlines", " Models", "Models ", "Models\n", 7, b"Models"]
)
def test_a_bad_readme_section_is_refused_with_a_sentence(kind: str, readme):
    make, default, _ = NAMED_KINDS[kind]
    with pytest.raises(ValueError, match=rf"is not a README section for the {default} step"):
        make(readme=readme)


@pytest.mark.parametrize(
    "factory",
    [
        pairing,
        checkout,
        baseline,
        neat,
        insight,
        source,
        model_browser,
        release_models,
        hf_models,
        llima_models,
        node,
        page,
        page_certificate,
        cmake_cross,
    ],
)
def test_name_and_readme_are_keyword_only_and_default_to_none(factory):
    for argument in ("name", "readme"):
        parameter = inspect.signature(factory).parameters[argument]
        assert parameter.kind is inspect.Parameter.KEYWORD_ONLY
        assert parameter.default is None


def test_a_demo_can_use_insight_and_hf_models_twice(rig: Rig):
    hugging_face(rig)
    demo = make_demo(
        insight(1, name="insight_side", readme="Insight side"),
        hf_models("models/manifest", HF_REPO, COMMIT),
        hf_models(
            "models/manifest", HF_REPO, COMMIT, into="models2", name="models2", readme="Models 2"
        ),
    )
    result = rig.run(demo, "setup")
    assert result.code == 0, result.out + result.err
    for name, data in PACKAGES.items():
        assert (rig.checkout / "models" / name).read_bytes() == data
        assert (rig.checkout / "models2" / name).read_bytes() == data
    checked = rig.run(demo, "setup", "--check")
    assert checked.code == 0, checked.out + checked.err
    for step in ("insight", "insight_side", "models", "models2"):
        assert f"  ok        {step}\n" in checked.out
    rig.channels = 1
    problem = rig.run(demo, "setup", "--check").out
    assert (
        "Insight has channels 0..0, the demo shows on channel 1 "
        "[README.md, Requirements: Insight side]" in problem
    )


def test_two_steps_of_one_kind_need_two_names(rig: Rig):
    with pytest.raises(ValueError, match="a step named 'insight' already"):
        make_demo(insight(1))


def test_only_reaches_a_renamed_step(rig: Rig):
    hugging_face(rig)
    demo = make_demo(
        hf_models("models/manifest", HF_REPO, COMMIT, into="models2", name="models2"),
    )
    result = rig.run(demo, "setup", "--only", "models2")
    assert result.code == 0, result.out + result.err
    assert (rig.checkout / "models2" / "palm_mpk.tar.gz").is_file()
    assert not (rig.checkout / "models" / "palm_mpk.tar.gz").exists()
    assert not (rig.checkout / MODEL_FILE).exists()
    refused = rig.run(demo, "setup", "--only", "models")
    assert refused.code != 0
    assert "--only names no step models" in refused.err


# --- kinds a demo cannot hold twice ---------------------------------------------------------------


def test_two_page_steps_are_refused_when_the_demo_is_defined():
    with pytest.raises(ValueError, match=r"'page' and 'page2' are both page steps.*never settle"):
        make_demo(page("ui2", name="page2"))


def test_two_page_steps_are_refused_even_when_one_is_wrapped():
    with pytest.raises(ValueError, match="both page steps"):
        make_demo(wrapped(page("ui2", name="page2"), check=lambda ctx, step: step.check(ctx)))


def test_two_cmake_cross_steps_with_one_target_are_refused_when_the_demo_is_defined():
    first = cmake_cross("board/one", "prog")
    second = cmake_cross("board/two", "prog", name="prog2")
    with pytest.raises(ValueError, match=r"'prog' and 'prog2' both build the target 'prog'"):
        make_demo(first, second)


def test_two_cmake_cross_steps_with_two_targets_are_fine():
    demo = make_demo(cmake_cross("board/one", "prog"), cmake_cross("board/two", "other"))
    assert [step.name for step in demo.steps[-2:]] == ["prog", "other"]
