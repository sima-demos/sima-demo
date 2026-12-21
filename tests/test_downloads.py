"""Pinned downloads on the board: fetched by the board, or staged by the host for an offline one.

The board is a FakeBoard: its commands are checked as text. Where they run for real, they run in
`tmp_path` only, through `run_board_command` (every `rm` replaced by one that records its
arguments), against a board folder made there; the board's curl is a shell function that copies
from a folder in `tmp_path`, the host's a stub script that does the same. Nothing reaches a
network.
"""

from __future__ import annotations

import hashlib
import os
import posixpath
import shlex
import subprocess
from pathlib import Path

import pytest
from test_safety import run_board_command

from sima_demo import Command, Demo, Part
from sima_demo.boards import Board
from sima_demo.remote import Completed
from sima_demo.safety import UnsafeBoardPath, folder_made
from sima_demo.steps import StepFailed
from sima_demo.steps.downloads import Pinned, read_pins
from sima_demo.testing import BOARD_ADDRESS, Call, FakeBoard, make_context, stub_executables

HOME = "/home/sima"
ROOT = f"{HOME}/sima-demo/d"  # the demo's board folder (no checkout on the board)
FOLDER = f"{ROOT}/downloads"
ASK_HOME = 'printf %s "$HOME"'
PROBE = '"$(cat -- '  # what only the command that asks which files are there holds
ORIGIN = "https://downloads.example.com/pool"
CONTENT = {"a.deb": b"package a\n", "b.deb": b"package b\n", "c.deb": b"package c\n"}
TAR_ABSOLUTE = ("-P", "--absolute-names")
# the board's own, for a live run (and stat for the curl stub's --max-filesize)
BOARD_TOOLS = ("mkdir", "cat", "mv", "sha256sum", "tar", "sync", "stat")


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sidecar(data: bytes) -> str:
    """What the board's sidecar of a verified file holds: its sum and size."""
    return f"{sha(data)} {len(data)}\n"


def at(file: Pinned, folder: str = FOLDER) -> str:
    """Where a pinned file lies on the board: in a folder of its sha256."""
    return f"{folder}/{file.sha256}/{file.name}"


def pin(name: str, **options) -> Pinned:
    return Pinned(f"{ORIGIN}/{name}", sha(CONTENT[name]), **options)


A, B, C = pin("a.deb"), pin("b.deb", size=len(CONTENT["b.deb"])), pin("c.deb")
ALL = {pin.name: at(pin) for pin in (A, B, C)}


def origin(tmp_path: Path, content: dict[str, bytes] = CONTENT) -> Path:
    """The files the URLs serve, by name, in tmp_path."""
    folder = tmp_path / "origin"
    folder.mkdir(exist_ok=True)
    for name, data in content.items():
        (folder / name).write_bytes(data)
    return folder


def host_curl(tmp_path: Path, served: Path) -> dict[str, str]:
    """The host's environment with a curl that copies `<served>/<last part of the URL>` to its
    `-o` file (and fails when there is none, or, as curl does, when it is bigger than its
    `--max-filesize`)."""
    file = f'{shlex.quote(str(served))}/"${{url##*/}}"'
    script = (
        "#!/bin/sh\n"
        'max=; while [ $# -gt 0 ]; do case "$1" in -o) out="$2"; shift;; '
        '--max-filesize) max="$2"; shift;; https://*) url="$1";; esac; shift; done\n'
        f'if [ -n "$max" ] && [ "$(stat -c %s -- {file})" -gt "$max" ]; then '
        'echo "curl: (63) Maximum file size exceeded" >&2; exit 63; fi\n'
        f'exec cat -- {file} > "$out"\n'
    )
    return stub_executables(tmp_path / "stub", {"curl": script})


def context(
    tmp_path: Path,
    fake: FakeBoard,
    *,
    offline: bool = False,
    environ: dict[str, str] | None = None,
    **demo_options,
):
    demo = Demo("d", parts=[Part("stack", "board", Command("run"))], steps=[], **demo_options)
    board = Board(host=BOARD_ADDRESS, offline=offline)
    return make_context(demo, tmp_path / "checkout", board=board, fake=fake, environ=environ)


def no_demo_checkout(tmp_path: Path, fake: FakeBoard, **options):
    return context(tmp_path, fake, checkout=False, **options)


def present(*names: str) -> str:
    return "".join(f"{name}\n" for name in names)


def streams(fake: FakeBoard) -> list[Call]:
    return [call for call in fake.calls if call.argv[0] == "bash"]


def curls(ctx) -> list[list[str]]:
    return [call.argv for call in ctx.host.runner.calls if call.argv[0] == "curl"]


def split_stream(call: Call) -> tuple[list[str], str]:
    """The host's tar and the board's command of a stream (`bash -c "tar ... | ssh ... -- cmd"`)."""
    host, board = call.argv[-1].split(" | ", 1)
    return shlex.split(host), shlex.split(board)[-1]


# --- pins -----------------------------------------------------------------------------------------


def test_read_pins_comments_and_sizes(tmp_path: Path):
    pins = tmp_path / "debs.pins"
    pins.write_text(
        "# the packages the demo installs\n"
        "\n"
        f"{ORIGIN}/a.deb {A.sha256}\n"
        f"   {ORIGIN}/libfoo_1.2%2Bdfsg_arm64.deb  {'F' * 64}  4096   # with its size\n"
    )
    assert read_pins(pins) == [
        Pinned(f"{ORIGIN}/a.deb", A.sha256, name="a.deb"),
        Pinned(
            f"{ORIGIN}/libfoo_1.2%2Bdfsg_arm64.deb",
            "f" * 64,
            size=4096,
            name="libfoo_1.2+dfsg_arm64.deb",
        ),
    ]


@pytest.mark.parametrize(
    ("line", "message"),
    [
        (f"{ORIGIN}/a.deb", "expected 'url sha256 \\[size\\]'"),
        (f"{ORIGIN}/a.deb {'a' * 64} 12 13", "expected 'url sha256 \\[size\\]'"),
        (f"{ORIGIN}/a.deb {'a' * 64} -1", "size"),
        (f"{ORIGIN}/a.deb {'a' * 63}", "sha256"),
        (f"http://example.com/a.deb {'a' * 64}", "https://"),
    ],
)
def test_read_pins_names_the_line_it_cannot_read(tmp_path: Path, line: str, message: str):
    pins = tmp_path / "debs.pins"
    pins.write_text(f"# ok\n{line}\n")
    with pytest.raises(ValueError, match=f"{pins}:2: .*{message}"):
        read_pins(pins)


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        (("http://example.com/a.deb", "a" * 64), "https://"),
        (("https:///a.deb", "a" * 64), "https://"),
        (("https://example.com/a b.deb", "a" * 64), "https://"),
        ((f"{ORIGIN}/a.deb", "g" * 64), "64 hex"),
        ((f"{ORIGIN}/a.deb", "a" * 64, -1), "size"),
        ((f"{ORIGIN}/a.deb", "a" * 64, True), "size"),
        ((f"{ORIGIN}/", "a" * 64), "give it a name"),
        ((f"{ORIGIN}/-a.deb", "a" * 64), "give it a name"),
        ((f"{ORIGIN}/a.deb", "a" * 64, None, "../a.deb"), "not a file name"),
        ((f"{ORIGIN}/a.deb", "a" * 64, None, "a.deb.part"), "ends in"),
        ((f"{ORIGIN}/a.deb", "a" * 64, None, "a.deb.sha256"), "ends in"),
    ],
)
def test_a_pin_checks_what_it_is_given(arguments, message):
    with pytest.raises(ValueError, match=message):
        Pinned(*arguments)


def test_a_pins_name_is_the_urls_last_part():
    assert Pinned(f"{ORIGIN}/x_1.0%2Bb1_arm64.deb?raw=1", "A" * 64).name == "x_1.0+b1_arm64.deb"
    assert Pinned(f"{ORIGIN}/a.deb", "A" * 64).sha256 == "a" * 64


# --- the folder -----------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("folder", "error"),
    [
        ("/etc/downloads", UnsafeBoardPath),
        (HOME, UnsafeBoardPath),
        (ROOT, StepFailed),  # the demo's board folder itself
        (".", StepFailed),
        ("../x", StepFailed),
        ("", StepFailed),
        ("checkout", StepFailed),  # a push replaces it
        ("lib/x", StepFailed),
        ("checkout.partial", StepFailed),
        ("state", StepFailed),  # the app's
        ("trees/x", StepFailed),  # board_tree's
        (".stamps", StepFailed),
        (f"{ROOT}/lib", StepFailed),
    ],
)
def test_a_folder_outside_the_roots_or_in_the_demos_own_folders_is_refused(
    tmp_path: Path, folder: str, error: type[Exception]
):
    fake = FakeBoard()
    ctx = no_demo_checkout(tmp_path, fake)
    with pytest.raises(error):
        ctx.fetch_to_board([A], folder)
    assert set(fake.remote_commands) <= {ASK_HOME}  # nothing was made, asked or fetched


@pytest.mark.parametrize("folder", [".", "./", ROOT, f"{ROOT}/", f"{ROOT}/."])
def test_the_demos_board_folder_itself_is_no_download_folder(tmp_path: Path, folder: str):
    fake = FakeBoard()
    with pytest.raises(StepFailed) as refused:
        no_demo_checkout(tmp_path, fake).fetch_to_board([A], folder)
    assert str(refused.value) == (
        f"the download folder {folder!r} is the demo's board folder {ROOT} itself: give a folder "
        "inside it (default: downloads)"
    )
    assert set(fake.remote_commands) <= {ASK_HOME}


def test_a_folder_in_a_declared_board_folder(tmp_path: Path):
    fake = FakeBoard()
    fake.on(PROBE, stdout=present("a.deb"))
    ctx = no_demo_checkout(tmp_path, fake, board_folders=lambda ctx: ["/media/nvme/debs"])
    assert ctx.fetch_to_board([A], "/media/nvme/debs/v1") == {"a.deb": at(A, "/media/nvme/debs/v1")}
    (probe,) = [text for text in fake.remote_commands if PROBE in text]
    assert "/media/nvme/debs does not exist on the board: create it, or mount the drive" in probe
    assert "mkdir -- /media/nvme/debs/v1" in probe


def test_a_relative_folder_needs_the_demos_folder_on_the_board(tmp_path: Path):
    fake = FakeBoard()
    fake.on("test -f", returncode=0)  # the board sees the checkout: nfs
    ctx = context(tmp_path, fake)
    with pytest.raises(StepFailed, match="nfs"):
        ctx.fetch_to_board([A])
    assert not [text for text in fake.remote_commands if PROBE in text]


@pytest.mark.parametrize(
    ("files", "message"),
    [
        ([A, Pinned(f"{ORIGIN}/other/a.deb", "0" * 64)], "two pinned files named 'a.deb'"),
        ([A, Pinned(f"{ORIGIN}/x.deb", A.sha256)], "the same sha256"),
        ([f"{ORIGIN}/a.deb"], "not a Pinned"),
    ],
)
def test_files_are_checked_before_the_board_is_asked(tmp_path: Path, files, message):
    fake = FakeBoard()
    with pytest.raises(StepFailed, match=message):
        no_demo_checkout(tmp_path, fake).fetch_to_board(files)
    assert fake.calls == []


def test_the_same_pin_twice_is_one_file(tmp_path: Path):
    fake = FakeBoard()
    fake.on(PROBE, stdout=present("a.deb"))
    assert no_demo_checkout(tmp_path, fake).fetch_to_board([A, A]) == {"a.deb": at(A)}


# --- what is there --------------------------------------------------------------------------------


def test_present_and_verified_files_are_not_fetched(tmp_path: Path):
    fake = FakeBoard()
    fake.on(PROBE, stdout=present("a.deb", "b.deb"))
    ctx = no_demo_checkout(tmp_path, fake)
    paths = ctx.fetch_to_board([A, B])
    assert paths == {"a.deb": at(A), "b.deb": at(B)}
    (probe,) = [text for text in fake.remote_commands if text != ASK_HOME]
    # the folder is made below the demo's folder, which must exist; then each file counts when
    # it and its sidecar are files (no symlinks) and the sidecar holds the pinned sum
    assert f"{ROOT} does not exist on the board: run ./demo.py setup" in probe
    assert folder_made(FOLDER) in probe
    for file in (A, B):
        assert folder_made(f"{FOLDER}/{file.sha256}") in probe  # each sum's own folder
        path, sidecar = at(file), f"{at(file)}.sha256"
        assert (
            f"if [ -f {path} ] && [ ! -L {path} ] && [ -f {sidecar} ] && [ ! -L {sidecar} ] "
            f'&& [ "$(cat -- {sidecar})" = "{file.sha256} $(stat -c %s -- {path})" ]; '
            f"then printf '%s\\n' {file.name}; fi"
        ) in probe
    assert "curl" not in probe and streams(fake) == [] and curls(ctx) == []


def test_no_files_asks_nothing(tmp_path: Path):
    fake = FakeBoard()
    assert no_demo_checkout(tmp_path, fake).fetch_to_board([]) == {}
    assert fake.calls == []


# --- a board with internet ------------------------------------------------------------------------


def installed(file: Pinned, path: str) -> list[str]:
    """What the board runs, in this order, to put a verified `.part` in place: the file is on
    the disk before the sidecar is written, and the sidecar before the command ends."""
    return [
        f"printf '%s  %s\\n' {file.sha256} {path}.part | sha256sum -c --status",
        f"mv -f -T -- {path}.part {path}",
        f"sync -- {path}",
        f"printf '%s %s\\n' {file.sha256} \"$(stat -c %s -- {path})\" > {path}.sha256",
        f"sync -- {path}.sha256 {posixpath.dirname(path)}",
    ]


def test_online_board_downloads_missing_ones_in_one_script(tmp_path: Path):
    fake = FakeBoard()
    fake.on(PROBE, stdout=present("a.deb"))
    ctx = no_demo_checkout(tmp_path, fake)
    paths = ctx.fetch_to_board([A, B, C])
    assert paths == ALL
    (script,) = [text for text in fake.remote_commands if "curl" in text]
    assert script.startswith(f'{{ [ "$(CDPATH= cd -P {FOLDER} 2>/dev/null && pwd -P)" = {FOLDER}')
    assert "command -v curl" in script and "curl is not on the board" in script
    assert f"{ORIGIN}/a.deb" not in script
    for file, limit in ((B, f"--max-filesize {B.size} "), (C, "")):
        path = at(file)
        steps = [
            f"rm -f -- {path}.sha256 {path}.part",  # no sidecar while the file is replaced
            f"curl -fL --retry 3 -sS -g {limit}-o {path}.part {file.url}",
            *installed(file, path),
        ]
        assert [script.index(step) for step in steps] == sorted(script.index(s) for s in steps)
    assert script.count("rm -f -- ") == 2 + 2 + 2  # stale, failed curl, wrong sum; per file
    assert "rm -r" not in script
    assert streams(fake) == [] and curls(ctx) == []
    assert f"  downloading 2 files (at least 0 MB) into {FOLDER} on the board\n" in (
        ctx.host.stdout.getvalue()
    )


@pytest.mark.parametrize(
    ("sizes", "said"),
    [
        ((1_500_000, 2_000_000, 600_000), "3 files (4 MB)"),
        ((1_500_000, None, 600_000), "3 files (at least 2 MB)"),
        ((None, None, None), "3 files"),
    ],
)
def test_download_line_counts(tmp_path: Path, sizes, said):
    """One line says how many files and how big; the names go to setup's log, one per line."""
    fake = FakeBoard()
    fake.on(PROBE, stdout="")
    ctx = no_demo_checkout(tmp_path, fake)
    pins = [pin(name, size=size) for name, size in zip(CONTENT, sizes, strict=True)]
    ctx.fetch_to_board(pins)
    lines = [line for line in ctx.host.stdout.getvalue().splitlines() if "downloading" in line]
    assert lines == [f"  downloading {said} into {FOLDER} on the board"]
    log = ctx.log_path("setup").read_text().splitlines()
    start = log.index(f"downloading into {FOLDER} on the board:")
    assert log[start + 1 : start + 4] == ["  a.deb", "  b.deb", "  c.deb"]


# --- an offline board -----------------------------------------------------------------------------


def test_offline_board_never_runs_curl_on_the_board(tmp_path: Path):
    fake = FakeBoard()
    environ = host_curl(tmp_path, origin(tmp_path))
    ctx = no_demo_checkout(tmp_path, fake, offline=True, environ=environ)
    fake.on(PROBE, stdout=present("a.deb"))
    paths = ctx.fetch_to_board([A, B, C])
    assert paths == ALL
    assert not [text for text in fake.remote_commands if "curl" in text]
    cache = tmp_path / "checkout" / ".demo" / "board-downloads"
    assert [argv[-1] for argv in curls(ctx)] == [B.url, C.url]  # the host downloads them
    assert sorted(os.listdir(cache)) == sorted([B.sha256, C.sha256])  # a folder a sum
    assert os.listdir(cache / B.sha256) == ["b.deb"]  # verified, kept
    assert (cache / B.sha256 / "b.deb").read_bytes() == CONTENT["b.deb"]
    (stream,) = streams(fake)
    create, board = split_stream(stream)
    assert create == [
        "tar",
        "-c",
        "-f",
        "-",
        "-C",
        str(cache),
        "--no-wildcards",
        "--null",
        "--verbatim-files-from",
        "--files-from=-",  # the members' names, from its stdin
        "--transform=s|$|.part|",
    ]
    assert stream.input == f"{B.sha256}/b.deb\0{C.sha256}/c.deb\0".encode()
    real = f'{{ [ "$(CDPATH= cd -P {FOLDER} 2>/dev/null && pwd -P)" = {FOLDER}'
    assert board.startswith(real) and board.endswith(f"&& tar -x -f - -C {FOLDER}")
    # before the stream, a script clears the stale sidecars and parts; after it, one verifies
    # and installs each file: their texts grow with the files, so they go to bash's stdin
    before, after = fake.calls[fake.calls.index(stream) - 1], fake.calls[-1]
    assert after == fake.calls[fake.calls.index(stream) + 1]
    clear, install = before.script, after.script
    assert clear is not None and install is not None
    assert clear.startswith(real) and install.startswith(real)
    for file in (B, C):
        assert f"rm -f -- {at(file)}.sha256 {at(file)}.part" in clear
        steps = installed(file, at(file))
        assert [install.index(step) for step in steps] == sorted(install.index(s) for s in steps)
    assert install.index(installed(B, at(B))[-1]) < install.index(installed(C, at(C))[0])
    assert not [text for text in (clear, board, install) if "curl" in text]
    assert not [word for word in [*create, *shlex.split(board)] if word in TAR_ABSOLUTE]
    assert stream.argv[:4] == ["bash", "-o", "pipefail", "-c"]


def test_offline_host_cache_is_reused(tmp_path: Path):
    environ = host_curl(tmp_path, origin(tmp_path))
    first = no_demo_checkout(tmp_path, FakeBoard(), offline=True, environ=environ)
    first.fetch_to_board([A, B])
    assert len(curls(first)) == 2
    fake = FakeBoard()  # the next board, which has none of them
    ctx = no_demo_checkout(tmp_path, fake, offline=True, environ=environ)
    ctx.fetch_to_board([A, B])
    assert curls(ctx) == []
    assert len(streams(fake)) == 1


def test_a_damaged_cached_file_is_downloaded_again(tmp_path: Path):
    environ = host_curl(tmp_path, origin(tmp_path))
    cache = tmp_path / "checkout" / ".demo" / "board-downloads"
    (cache / A.sha256).mkdir(parents=True)
    (cache / B.sha256).mkdir()
    (cache / A.sha256 / "a.deb").write_bytes(b"package")  # cut short
    (cache / B.sha256 / "b.deb.part").write_bytes(b"left by a stopped download")
    ctx = no_demo_checkout(tmp_path, FakeBoard(), offline=True, environ=environ)
    ctx.fetch_to_board([A, B])
    assert [argv[-1] for argv in curls(ctx)] == [A.url, B.url]
    assert sorted(os.listdir(cache)) == sorted([A.sha256, B.sha256])
    assert (cache / A.sha256 / "a.deb").read_bytes() == CONTENT["a.deb"]
    assert os.listdir(cache / B.sha256) == ["b.deb"]
    assert str(cache / A.sha256 / "a.deb") in ctx.host.remover.removed
    assert str(cache / B.sha256 / "b.deb.part") in ctx.host.remover.removed


@pytest.mark.parametrize(
    ("served", "message"),
    [
        (b"package B\n", f"with sha256 {sha(b'package B\n')}"),  # the size, another sum
        (b"package\n", "with 8 bytes, not the pinned 10"),
    ],
)
def test_wrong_sum_on_the_host_fails_and_keeps_nothing(tmp_path: Path, served: bytes, message: str):
    environ = host_curl(tmp_path, origin(tmp_path, {**CONTENT, "b.deb": served}))
    fake = FakeBoard()
    ctx = no_demo_checkout(tmp_path, fake, offline=True, environ=environ)
    with pytest.raises(StepFailed, match=f"{B.url} gave b.deb {message}"):
        ctx.fetch_to_board([A, B])
    cache = tmp_path / "checkout" / ".demo" / "board-downloads"
    assert os.listdir(cache / A.sha256) == ["a.deb"]  # a's, verified; nothing of b's
    assert os.listdir(cache / B.sha256) == []
    assert str(cache / B.sha256 / "b.deb.part") in ctx.host.remover.removed
    assert streams(fake) == []  # the board got nothing


def test_a_failed_host_download_names_the_file(tmp_path: Path):
    environ = host_curl(tmp_path, origin(tmp_path, {"a.deb": CONTENT["a.deb"]}))
    fake = FakeBoard()
    ctx = no_demo_checkout(tmp_path, fake, offline=True, environ=environ)
    with pytest.raises(StepFailed, match=f"downloading b.deb from {B.url} on this host: curl"):
        ctx.fetch_to_board([A, B])
    cache = tmp_path / "checkout" / ".demo" / "board-downloads"
    assert os.listdir(cache / A.sha256) == ["a.deb"] and os.listdir(cache / B.sha256) == []
    assert streams(fake) == []


def test_a_failed_stream_fails_the_fetch(tmp_path: Path):
    environ = host_curl(tmp_path, origin(tmp_path))
    fake = FakeBoard()
    fake.on("tar -c", returncode=2, stderr="tar: Unexpected EOF in archive\n")
    ctx = no_demo_checkout(tmp_path, fake, offline=True, environ=environ)
    with pytest.raises(StepFailed) as failed:
        ctx.fetch_to_board([B])
    assert str(failed.value) == (
        "the copy of b.deb to the board broke off (tar: Unexpected EOF in archive): "
        "run ./demo.py setup again"
    )
    assert "tar: Unexpected EOF in archive" in ctx.log_path("setup").read_text()


# --- run for real, in tmp_path --------------------------------------------------------------------


def board_curl(served: Path, log: Path) -> str:
    """Shell text: a `curl` function for the board's commands that logs the URL and copies
    `<served>/<last part of the URL>` to its `-o` file, or, as curl does, fails when that is
    bigger than its `--max-filesize`."""
    file = f'{shlex.quote(str(served))}/"${{sima_url##*/}}"'
    return (
        'curl() { sima_url=; sima_out=; sima_max=; while [ $# -gt 0 ]; do case "$1" in '
        '-o) sima_out="$2"; shift;; --max-filesize) sima_max="$2"; shift;; '
        'https://*) sima_url="$1";; esac; shift; done; '
        f"printf '%s\\n' \"$sima_url\" >> {shlex.quote(str(log))}; "
        f'if [ -n "$sima_max" ] && [ "$(stat -c %s -- {file})" -gt "$sima_max" ]; then '
        'echo "curl: (63) Maximum file size exceeded" >&2; return 63; fi; '
        f'cat -- {file} > "$sima_out"; }}; '
    )


def slot(folder: Path, file: Pinned) -> Path:
    """The folder of a pinned file's sha256 in the download folder `folder`."""
    return folder / file.sha256


def made(folder: Path, file: Pinned) -> Path:
    """`slot`, made."""
    (path := slot(folder, file)).mkdir(parents=True)
    return path


class LiveBoard:
    """A FakeBoard whose commands run in tmp_path: the board's through `run_board_command` (its
    `rm` recorded, not run), a stream's host tar on this host into a file the board's command
    then reads. `cut_stream` cuts the next stream's file to that many bytes, as a connection
    that broke off would."""

    cut_stream: int | None = None

    def __init__(self, tmp_path: Path, served: Path, *, curl: bool = True):
        self.tmp_path = tmp_path
        self.home = Path(os.path.realpath(tmp_path)) / "board" / "home" / "sima"
        self.root = self.home / "sima-demo" / "d"
        self.root.mkdir(parents=True)
        self.curl_log = tmp_path / "board-curl.log"
        self.prelude = board_curl(served, self.curl_log) if curl else ""
        self.removed: list[str] = []
        self.runs = 0
        self.fake = FakeBoard(home=str(self.home))
        self.fake.on("", respond=self.respond)

    def respond(self, call: Call) -> Completed:
        if call.text == ASK_HOME:
            return Completed(0, str(self.home), "")
        self.runs += 1
        out = self.tmp_path / f"run-{self.runs}.out"
        prelude = self.prelude
        command = call.text
        if call.argv[0] == "bash":
            create, command = split_stream(call)
            stream = self.tmp_path / f"run-{self.runs}.tar"
            with stream.open("wb") as file:
                subprocess.run(create, input=call.input, stdout=file, check=True)
            if self.cut_stream is not None:
                os.truncate(stream, self.cut_stream)
                self.cut_stream = None
            prelude += f"exec < {shlex.quote(str(stream))}; "
        status, removed, stderr = run_board_command(
            self.tmp_path,
            command,
            str(self.home),
            self.tmp_path,
            deletes=0,
            tools=BOARD_TOOLS,
            prelude=f"{prelude}exec > {shlex.quote(str(out))}; ",
        )
        self.removed += removed
        return Completed(status, out.read_text(), stderr)

    def board_curls(self) -> list[str]:
        return self.curl_log.read_text().split() if self.curl_log.exists() else []


@pytest.mark.parametrize("offline", [False, True])
def test_truncated_board_file_without_sidecar_is_replaced(tmp_path: Path, offline: bool):
    """Review focus: a file cut short with no sidecar, one with a sidecar of another sum and a
    `.part` left behind are replaced and verified before fetch_to_board returns; a file whose
    sidecar holds its pinned sum stays."""
    served = origin(tmp_path)
    board = LiveBoard(tmp_path, served)
    folder = board.root / "downloads"
    folder.mkdir()
    a, b, c = (made(folder, file) for file in (A, B, C))
    (a / "a.deb").write_bytes(CONTENT["a.deb"][:4])  # cut short, no sidecar
    (a / "a.deb.part").write_bytes(b"left by a stopped download")
    (b / "b.deb").write_bytes(b"another package\n")
    (b / "b.deb.sha256").write_text(sidecar(b"another package\n"))
    (c / "c.deb").write_bytes(CONTENT["c.deb"])
    (c / "c.deb.sha256").write_text(sidecar(CONTENT["c.deb"]))
    environ = host_curl(tmp_path, served)
    ctx = no_demo_checkout(tmp_path, board.fake, offline=offline, environ=environ)
    paths = ctx.fetch_to_board([A, B, C])
    assert paths == {file.name: str(slot(folder, file) / file.name) for file in (A, B, C)}
    for file in (A, B, C):
        assert (slot(folder, file) / file.name).read_bytes() == CONTENT[file.name]
        assert (slot(folder, file) / f"{file.name}.sha256").read_text() == sidecar(
            CONTENT[file.name]
        )
        assert sorted(os.listdir(slot(folder, file))) == [file.name, f"{file.name}.sha256"]
    fetched = [f"{ORIGIN}/a.deb", f"{ORIGIN}/b.deb"]
    assert (board.board_curls(), [argv[-1] for argv in curls(ctx)]) == (
        ([], fetched) if offline else (fetched, [])
    )
    # the board removes only the stale sidecars and parts, file by file, before the copy
    assert board.removed == [
        f"PATH rm -f -- {a}/a.deb.sha256 {a}/a.deb.part",
        f"PATH rm -f -- {b}/b.deb.sha256 {b}/b.deb.part",
    ]
    # and the next fetch finds them all there
    assert ctx.fetch_to_board([A, B, C]) == paths
    assert len(board.board_curls()) == (0 if offline else 2)


def test_a_download_with_another_sum_on_the_board_is_not_kept(tmp_path: Path):
    served = origin(tmp_path, {**CONTENT, "b.deb": b"package B\n"})  # its size, another sum
    board = LiveBoard(tmp_path, served)
    ctx = no_demo_checkout(tmp_path, board.fake)
    with pytest.raises(StepFailed, match=f"b.deb from {B.url} does not have the pinned sha256"):
        ctx.fetch_to_board([A, B])
    folder = board.root / "downloads"
    assert (slot(folder, A) / "a.deb").read_bytes() == CONTENT["a.deb"]  # downloaded before b
    b = slot(folder, B)
    assert not (b / "b.deb").exists() and not (b / "b.deb.sha256").exists()
    assert board.removed[-1] == f"PATH rm -f -- {b}/b.deb.part"  # the bad download


def test_an_online_board_without_curl_says_so(tmp_path: Path):
    board = LiveBoard(tmp_path, origin(tmp_path), curl=False)
    ctx = no_demo_checkout(tmp_path, board.fake)
    with pytest.raises(StepFailed, match="curl is not on the board"):
        ctx.fetch_to_board([A])
    assert board.removed == []


def test_a_download_folder_under_a_symlink_gets_nothing(tmp_path: Path):
    board = LiveBoard(tmp_path, origin(tmp_path))
    elsewhere = Path(os.path.realpath(tmp_path)) / "elsewhere"
    elsewhere.mkdir()
    (board.root / "downloads").symlink_to(elsewhere)
    ctx = no_demo_checkout(tmp_path, board.fake)
    with pytest.raises(StepFailed, match="is a symlink or inside one"):
        ctx.fetch_to_board([A])
    assert os.listdir(elsewhere) == [] and board.removed == []


@pytest.mark.parametrize("offline", [False, True])
def test_a_sidecar_with_the_sum_but_another_size_is_replaced(tmp_path: Path, offline: bool):
    """A file cut short after its sidecar was written (a power cut before the disk had it)
    keeps a sidecar with the right sum: its size tells, without hashing the file again."""
    served = origin(tmp_path)
    board = LiveBoard(tmp_path, served)
    folder = board.root / "downloads"
    folder.mkdir()
    a = made(folder, A)
    (a / "a.deb").write_bytes(CONTENT["a.deb"][:4])
    (a / "a.deb.sha256").write_text(sidecar(CONTENT["a.deb"]))
    ctx = no_demo_checkout(
        tmp_path, board.fake, offline=offline, environ=host_curl(tmp_path, served)
    )
    assert ctx.fetch_to_board([A]) == {"a.deb": str(a / "a.deb")}
    assert (a / "a.deb").read_bytes() == CONTENT["a.deb"]
    assert (a / "a.deb.sha256").read_text() == sidecar(CONTENT["a.deb"])
    assert board.removed == [f"PATH rm -f -- {a}/a.deb.sha256 {a}/a.deb.part"]


def test_an_interrupted_stream_is_copied_again_by_the_next_fetch(tmp_path: Path):
    """The stream breaks off within the second file: the fetch fails in one line saying what
    to do, no file gets a sidecar, and the next fetch copies both and verifies them."""
    served = origin(tmp_path)
    board = LiveBoard(tmp_path, served)
    environ = host_curl(tmp_path, served)
    ctx = no_demo_checkout(tmp_path, board.fake, offline=True, environ=environ)
    board.cut_stream = 1024 + 512 + 4  # a's header and block, b's header, 4 bytes of b
    with pytest.raises(StepFailed) as failed:
        ctx.fetch_to_board([A, B])
    assert str(failed.value).startswith("the copy of a.deb, b.deb to the board broke off (")
    assert str(failed.value).endswith("): run ./demo.py setup again")
    folder = board.root / "downloads"
    assert not [
        name
        for file in (A, B)
        for name in os.listdir(slot(folder, file))
        if name.endswith(".sha256")
    ]
    ctx = no_demo_checkout(tmp_path, board.fake, offline=True, environ=environ)
    assert ctx.fetch_to_board([A, B]) == {
        "a.deb": str(slot(folder, A) / "a.deb"),
        "b.deb": str(slot(folder, B) / "b.deb"),
    }
    for file in (A, B):
        assert (slot(folder, file) / file.name).read_bytes() == CONTENT[file.name]
        assert (slot(folder, file) / f"{file.name}.sha256").read_text() == sidecar(
            CONTENT[file.name]
        )
    assert curls(ctx) == []  # from the host's cache


@pytest.mark.parametrize("offline", [False, True])
def test_a_download_bigger_than_its_pinned_size_is_stopped(tmp_path: Path, offline: bool):
    """curl gets the pinned size as --max-filesize, on the board and on the host, and stops
    there; nothing of the file is kept."""
    served = origin(tmp_path, {**CONTENT, "b.deb": b"package b, and much more\n"})
    board = LiveBoard(tmp_path, served)
    ctx = no_demo_checkout(
        tmp_path, board.fake, offline=offline, environ=host_curl(tmp_path, served)
    )
    where = "this host: curl failed with exit status 63" if offline else "the board failed"
    with pytest.raises(StepFailed, match=f"downloading b.deb from {B.url} on {where}"):
        ctx.fetch_to_board([B])
    folder = board.root / "downloads"
    b = slot(folder, B)
    assert not (b / "b.deb").exists() and not (b / "b.deb.sha256").exists()
    if offline:
        (argv,) = curls(ctx)
        assert argv[argv.index("--max-filesize") + 1] == str(B.size) and "-g" in argv
        assert os.listdir(tmp_path / "checkout" / ".demo" / "board-downloads" / B.sha256) == []
    else:
        (script,) = [text for text in board.fake.remote_commands if "curl -fL" in text]
        assert f"--max-filesize {B.size} " in script
        assert board.removed[-1] == f"PATH rm -f -- {b}/b.deb.part"


# --- a folder per sha256 --------------------------------------------------------------------------


def test_fetch_paths_are_per_sum(tmp_path: Path):
    fake = FakeBoard()
    fake.on(PROBE, stdout=present("a.deb"))
    paths = no_demo_checkout(tmp_path, fake).fetch_to_board([A])
    assert paths == {"a.deb": f"{FOLDER}/{A.sha256}/a.deb"}
    (probe,) = [text for text in fake.remote_commands if PROBE in text]
    assert folder_made(f"{FOLDER}/{A.sha256}") in probe
    assert f"{FOLDER}/a.deb" not in probe  # nothing at the flat path


@pytest.mark.parametrize("offline", [False, True])
def test_two_sums_same_name_both_stay(tmp_path: Path, offline: bool):
    """Two checkouts pinning one name with different sums into one absolute folder do not
    replace each other's file, and each sidecar holds its own sum."""
    mine, other = b"package, as one checkout pins it\n", b"package, as another pins it\n"
    served = tmp_path / "served"
    served.mkdir()
    board = LiveBoard(tmp_path, served)
    folder = board.root / "downloads"
    pins = []
    for number, data in enumerate((mine, other)):
        (served / "x.deb").write_bytes(data)
        pins.append(Pinned(f"{ORIGIN}/x.deb", sha(data)))
        ctx = no_demo_checkout(
            tmp_path / f"checkout{number}",
            board.fake,
            offline=offline,
            environ=host_curl(tmp_path, served),
        )
        assert ctx.fetch_to_board([pins[-1]]) == {"x.deb": str(slot(folder, pins[-1]) / "x.deb")}
    for pinned, data in zip(pins, (mine, other), strict=True):
        assert (slot(folder, pinned) / "x.deb").read_bytes() == data
        assert (slot(folder, pinned) / "x.deb.sha256").read_text() == sidecar(data)
    assert sorted(os.listdir(folder)) == sorted(pinned.sha256 for pinned in pins)
    # each fetch removed (stale sidecar and part) only in its own sum's folder
    assert board.removed == [
        f"PATH rm -f -- {slot(folder, pinned)}/x.deb.sha256 {slot(folder, pinned)}/x.deb.part"
        for pinned in pins
    ]


def test_offline_stage_uses_per_sum_cache(tmp_path: Path):
    ctx = no_demo_checkout(
        tmp_path, FakeBoard(), offline=True, environ=host_curl(tmp_path, origin(tmp_path))
    )
    ctx.fetch_to_board([A])
    cache = tmp_path / "checkout" / ".demo" / "board-downloads"
    assert (cache / A.sha256 / "a.deb").read_bytes() == CONTENT["a.deb"]
    assert os.listdir(cache) == [A.sha256]


def test_a_flat_cache_file_of_v0_3_0_makes_way_for_the_folder(tmp_path: Path):
    """v0.3.0 kept `<cache>/<sha256>` as a file: the folder of that name replaces it."""
    cache = tmp_path / "checkout" / ".demo" / "board-downloads"
    cache.mkdir(parents=True)
    (cache / A.sha256).write_bytes(CONTENT["a.deb"])
    ctx = no_demo_checkout(
        tmp_path, FakeBoard(), offline=True, environ=host_curl(tmp_path, origin(tmp_path))
    )
    ctx.fetch_to_board([A])
    assert (cache / A.sha256 / "a.deb").read_bytes() == CONTENT["a.deb"]
    assert str(cache / A.sha256) in ctx.host.remover.removed


# --- many pins, and names a shell must not read ---------------------------------------------------

ARGUMENT_LIMIT = 128 * 1024  # Linux's limit on one argument of a program (MAX_ARG_STRLEN)


def many(count: int) -> dict[str, bytes]:
    """`count` files of realistic names, by name."""
    names = (
        f"libexample{number:03d}-dev_2.1.13-stable-1+b{number}_arm64.deb" for number in range(count)
    )
    return {name: f"package {name}\n".encode() for name in names}


@pytest.mark.parametrize("offline", [False, True])
def test_fetch_400_pins_one_script(tmp_path: Path, offline: bool):
    """400 pins, none on the board: one presence script, one download script (or, offline, one
    stream with the members' names on its stdin), and no argument of any program, on the host
    or the board, over the limit of one."""
    content = many(400)
    pins = [Pinned(f"{ORIGIN}/{name}", sha(data)) for name, data in content.items()]
    cache = tmp_path / "checkout" / ".demo" / "board-downloads"
    for pinned in pins:  # the host has them all, verified: no downloads here
        (cache / pinned.sha256).mkdir(parents=True)
        (cache / pinned.sha256 / pinned.name).write_bytes(content[pinned.name])
    fake = FakeBoard()
    ctx = no_demo_checkout(tmp_path, fake, offline=offline)

    paths = ctx.fetch_to_board(pins)

    assert paths == {pinned.name: at(pinned) for pinned in pins}
    (probe,) = [call for call in fake.calls if PROBE in call.text]
    assert probe.script is not None and len(probe.script) > ARGUMENT_LIMIT  # once too long
    assert max(len(argument) for call in fake.calls for argument in call.argv) < ARGUMENT_LIMIT
    if offline:
        (stream,) = streams(fake)
        members = b"".join(f"{p.sha256}/{p.name}\0".encode() for p in pins)
        assert stream.input == members and curls(ctx) == []
        assert not [text for text in fake.remote_commands if "curl" in text]
    else:
        (download,) = [call for call in fake.calls if "curl -fL" in call.text]
        assert download.script is not None and streams(fake) == []


TILDE = "libevent-dev_2.1.13-stable-1~deb13u1_arm64.deb"
TILDE_URL = f"{ORIGIN}/libevent-dev_2.1.13-stable-1%7edeb13u1_arm64.deb"


def unquoted(text: str) -> str:
    """The shell text `text` without what it quotes (single or double quotes, a backslash):
    what the shell would expand."""
    kept, quote, index = [], None, 0
    while index < len(text):
        char = text[index]
        if quote == "'":
            quote = None if char == "'" else quote
        elif quote == '"':
            if char == "\\":
                index += 1
            elif char == '"':
                quote = None
        elif char == "\\":
            index += 1
        elif char in "'\"":
            quote = char
        else:
            kept.append(char)
        index += 1
    return "".join(kept)


def test_unquoted_leaves_out_what_the_shell_takes_as_it_is():
    assert unquoted("""a 'b c' "d \\" e" f\\ g 'h'"'"'i' j""") == "a   fg  j"


@pytest.mark.parametrize("offline", [False, True])
def test_pin_name_with_tilde(tmp_path: Path, offline: bool):
    """A URL name with `%7e` is a name with `~` (Debian's versions hold one): read from a pins
    file too, quoted in every command, and fetched for real."""
    data = b"libevent\n"
    pins_file = tmp_path / "pins.txt"
    pins_file.write_text(f"{TILDE_URL} {sha(data)} {len(data)}\n")
    (pinned,) = read_pins(pins_file)
    assert pinned == Pinned(TILDE_URL, sha(data), len(data)) and pinned.name == TILDE
    served = origin(tmp_path, {TILDE_URL.rsplit("/", 1)[-1]: data})
    board = LiveBoard(tmp_path, served)
    ctx = no_demo_checkout(
        tmp_path, board.fake, offline=offline, environ=host_curl(tmp_path, served)
    )

    paths = ctx.fetch_to_board([pinned])

    folder = slot(board.root / "downloads", pinned)
    assert paths == {TILDE: str(folder / TILDE)}
    assert (folder / TILDE).read_bytes() == data
    assert (folder / f"{TILDE}.sha256").read_text() == sidecar(data)
    texts = [call.text for call in board.fake.calls if call.text != ASK_HOME]
    assert len(texts) == (4 if offline else 2)  # the probe, then the download, or offline
    # the stream's preparation, the stream (the names on its stdin) and the installation
    assert shlex.quote(str(folder / TILDE)) in texts[0]
    assert not [text for text in texts if "~" in unquoted(text)]
