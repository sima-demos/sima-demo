"""Remote: ssh to the board, the checkout's mode and the copy. The runner is a FakeBoard that
records argv and stdin and serves canned results; only the tests of scripts run one, in this
machine's bash, as the board would."""

import io
import os
import shlex
import stat
import subprocess
import sys
from pathlib import Path

import pytest
from fakes import FakeBoard
from test_safety import SHELLS

from sima_demo.boards import Board, BoardError
from sima_demo.remote import (
    COPY_EXCLUDES,
    BoardUnreachable,
    CommandFailed,
    Completed,
    Remote,
    RsyncTransfer,
    TarTransfer,
    _make_folder,
    board_folder,
    choose_transfer,
    copy_fingerprint,
    make_board_folder,
    probe_checkout,
    run_process,
)
from sima_demo.safety import board_delete_command

BOARD = Board(host="board.local", user="sima", port=2222)
HOME = "/home/sima"
ROOT = "/home/sima/sima-demo/demo-template"
DEST = f"{ROOT}/checkout"
SRC = Path("/workspace/demo-template")
SSH_OPTIONS = (
    "-T -o BatchMode=yes -o ConnectTimeout=8 -o ServerAliveInterval=5 -o ServerAliveCountMax=3"
)
SSH = ["ssh", *SSH_OPTIONS.split(), "-p", "2222"]


def remote_with(fake: FakeBoard) -> Remote:
    return Remote(BOARD, fake)


# --- Remote ---------------------------------------------------------------------------------------


def test_run_sends_the_command_over_ssh_with_todays_options_and_stdin():
    fake = FakeBoard()
    fake.on("echo hi", stdout="hi\n")
    result = remote_with(fake).run("echo hi", input=b"secret")
    assert result.stdout == "hi\n"
    assert fake.calls[0].argv == [*SSH, "--", "sima@board.local", "echo hi"]
    assert fake.calls[0].input == b"secret"


def test_run_raises_when_the_command_fails_unless_asked_not_to():
    fake = FakeBoard()
    fake.on("false", returncode=3, stderr="first\nwhy it failed\n")
    remote = remote_with(fake)
    with pytest.raises(CommandFailed, match="exit status 3.*why it failed") as failed:
        remote.run("false")
    assert failed.value.returncode == 3
    assert remote.run("false", check=False).returncode == 3


@pytest.mark.parametrize("check", [True, False])
def test_exit_255_is_an_unreachable_board(check):
    remote = remote_with(FakeBoard(unreachable=True))
    with pytest.raises(BoardUnreachable, match="sima@board.local.*No route to host"):
        remote.run("true", check=check)


@pytest.mark.parametrize(
    "stderr",
    [
        "ssh: connect to host board.local port 2222: Connection refused",
        "ssh: Could not resolve hostname board.local: Name or service not known",
        "sima@board.local: Permission denied (publickey,password).",
        "Host key verification failed.",
        "Connection timed out during banner exchange",
        "Connection closed by 10.0.0.5 port 2222",
        "kex_exchange_identification: read: Connection reset by peer",
        "partial output of the command\nTimeout, server board.local not responding.",
        "client_loop: send disconnect: Broken pipe",
    ],
)
def test_exit_255_with_one_of_ssh_s_own_messages_is_an_unreachable_board(stderr):
    fake = FakeBoard()
    fake.on("work", returncode=255, stderr=stderr + "\n")
    with pytest.raises(BoardUnreachable):
        remote_with(fake).run("work", check=False)


@pytest.mark.parametrize(
    ("stderr", "hinted"),
    [
        ("sima@board.local: Permission denied (publickey,password).", True),
        ("sima@board.local: Permission denied (publickey).", True),
        ("ssh: connect to host board.local port 2222: Connection refused", False),
        ("Host key verification failed.", False),
    ],
)
def test_a_refused_key_names_the_flag_that_installs_one(stderr, hinted):
    fake = FakeBoard()
    fake.on("work", returncode=255, stderr=stderr + "\n")
    with pytest.raises(BoardUnreachable) as raised:
        remote_with(fake).run("work", check=False)
    assert (
        "./demo.py setup --install-key-with-default-login installs it" in str(raised.value)
    ) == (hinted)


def test_exit_255_from_the_command_itself_is_the_command_s_failure():
    fake = FakeBoard()
    fake.on("work", returncode=255, stderr="work: gave up\n")
    remote = remote_with(fake)
    with pytest.raises(CommandFailed, match="exit status 255: work: gave up"):
        remote.run("work")
    assert remote.run("work", check=False).returncode == 255


def test_run_script_sends_stdin():
    """A script of any size travels on ssh's stdin to `bash -s`: no argument holds it, so the
    board's limit on one argument (128 KiB) does not apply."""
    fake = FakeBoard()
    fake.on("echo end", stdout="end\n")
    script = "echo start\n" + f": {'x' * 500_000}\n" + "echo end"
    result = remote_with(fake).run_script(script)
    assert result.stdout == "end\n"
    [call] = fake.calls
    assert call.argv == [*SSH, "--", "sima@board.local", "bash -s"]
    assert max(len(argument) for argument in call.argv) <= 4096
    assert call.input is not None and script.encode() in call.input
    assert call.script == script  # what the board runs, as the fake records it
    assert fake.remote_commands == [script]


def test_run_script_fails_and_reaches_the_board_as_run_does():
    fake = FakeBoard()
    fake.on("work", returncode=3, stderr="work: gave up\n")
    remote = remote_with(fake)
    with pytest.raises(CommandFailed, match="`work` on sima@board.local failed .*3: work: gave"):
        remote.run_script("work")
    assert remote.run_script("work", check=False).returncode == 3
    with pytest.raises(BoardUnreachable, match="No route to host"):
        remote_with(FakeBoard(unreachable=True)).run_script("true", check=False)


def run_as_the_board(argv, *, input=None, cwd=None, env=None) -> Completed:
    """A Runner that runs the command an ssh call sends, with its stdin, in this machine's sh:
    what sshd does with it on the board."""
    assert argv[0] == "ssh"
    done = subprocess.run(["sh", "-c", argv[-1]], input=input, capture_output=True, timeout=60)
    return Completed(done.returncode, done.stdout.decode(), done.stderr.decode())


def test_a_script_runs_whole_in_bash_with_no_stdin_of_its_own(tmp_path):
    """A real bash runs the script it reads from stdin: long, with a here-document, its exit
    status kept; its commands read nothing from that stdin (it is /dev/null for them)."""
    remote = Remote(BOARD, run_as_the_board)
    script = (
        f": {'x' * 300_000}\n"
        "cat <<'END'\nhere\nEND\n"
        'printf "stdin: [%s]\\n" "$(cat)"\n'
        "echo last; exit 7"
    )
    result = remote.run_script(script, check=False)
    assert (result.returncode, result.stdout) == (7, "here\nstdin: []\nlast\n")


def test_a_script_cut_short_runs_nothing(tmp_path):
    """bash parses the script whole before it runs any of it: a script that broke off on its
    way (here: its end missing) runs none of its commands."""
    marker = tmp_path / "ran"

    def cut_short(argv, *, input=None, cwd=None, env=None) -> Completed:
        return run_as_the_board(argv, input=input[: input.index(b"echo second")])

    script = f"touch {shlex.quote(str(marker))}\necho second"
    result = Remote(BOARD, cut_short).run_script(script, check=False)
    assert result.returncode != 0 and not marker.exists()
    Remote(BOARD, run_as_the_board).run_script(script)
    assert marker.exists()


def test_answers():
    assert remote_with(FakeBoard()).answers() is True
    assert remote_with(FakeBoard(unreachable=True)).answers() is False


@pytest.mark.parametrize(
    "board",
    [
        Board(host="-oProxyCommand=x"),
        Board(host="board", user="a b"),
        Board(host="board", port=0),
        Board(host="board", port=70000),
    ],
)
def test_a_board_that_ssh_could_misread_is_refused(board):
    # A Board can be built directly (e.g. from a saved record), past resolve_board's checks.
    with pytest.raises(BoardError):
        Remote(board, FakeBoard())


def test_home_is_read_once_and_normalised():
    fake = FakeBoard(home="/home//sima/")
    remote = remote_with(fake)
    assert remote.home() == HOME
    assert remote.home() == HOME
    assert fake.remote_commands == ['printf %s "$HOME"']


@pytest.mark.parametrize("home", ["", "sima", "~", "/home/../root", "/home/sima\0"])
def test_a_home_the_safety_checks_refuse_is_a_board_error(home):
    with pytest.raises(BoardError, match="home"):
        remote_with(FakeBoard(home=home)).home()


def test_run_process_passes_stdin_and_captures_output():
    # A harmless local process: the real Runner, not a board command.
    echo = "import sys; data = sys.stdin.read(); print(data.upper()); sys.exit(4)"
    result = run_process([sys.executable, "-c", echo], input=b"token")
    assert (result.returncode, result.stdout) == (4, "TOKEN\n")
    assert (
        run_process([sys.executable, "-c", "import sys; print(sys.stdin.read() == '')"]).stdout
        == "True\n"
    )


def test_run_process_without_input_gives_the_program_no_stdin_to_wait_on():
    # stdin is /dev/null, not an open pipe or the terminal: a tool that asks a question gets EOF.
    probe = "import os; print(os.path.samestat(os.fstat(0), os.stat(os.devnull)))"
    assert run_process([sys.executable, "-c", probe]).stdout == "True\n"
    assert run_process([sys.executable, "-c", probe], input=b"x").stdout == "False\n"


def test_run_process_passes_each_line_as_it_comes(tmp_path):
    """The program prints a line, then waits until `on_line` has seen it: it ends only when
    lines arrive while it runs."""
    seen = tmp_path / "seen"
    program = (
        "import os, sys, time\n"
        "print('first', flush=True)\n"
        "for _ in range(1000):\n"
        f"    if os.path.exists({str(seen)!r}): break\n"
        "    time.sleep(0.01)\n"
        "else:\n"
        "    sys.exit(3)\n"
        "print('to stderr\\r', file=sys.stderr)\n"
        "sys.stdout.write(sys.stdin.read() + '\\nno line end')\n"
    )
    lines = []

    def on_line(line):
        lines.append(line)
        if line == "first":
            seen.touch()

    result = run_process([sys.executable, "-c", program], input=b"given", on_line=on_line)
    assert result == Completed(0, "first\ngiven\nno line end", "to stderr\r\n")
    assert lines[0] == "first"
    assert sorted(lines[1:]) == ["given", "no line end", "to stderr"]


def test_run_process_writes_standard_output_to_a_binary_file(tmp_path):
    """Bytes that are no text go to `stdout` as they are; standard error is kept, and its lines
    reach `on_line`."""
    program = (
        "import sys\n"
        "sys.stdout.buffer.write(bytes(range(256)) * 1000)\n"
        "print('a warning', file=sys.stderr)\n"
        "sys.exit(2)\n"
    )
    sink = io.BytesIO()
    lines = []
    result = run_process([sys.executable, "-c", program], stdout=sink, on_line=lines.append)
    assert result == Completed(2, "", "a warning\n")
    assert sink.getvalue() == bytes(range(256)) * 1000
    assert lines == ["a warning"]
    plain = io.BytesIO()
    assert run_process([sys.executable, "-c", "print('x')"], stdout=plain).stdout == ""
    assert plain.getvalue() == b"x\n"


def test_run_process_with_on_line_reports_a_missing_program_as_a_shell_would():
    result = run_process(["/nonexistent/sima-demo-tool"], on_line=print)
    assert result == Completed(127, "", "/nonexistent/sima-demo-tool: command not found\n")


def test_run_process_reports_a_missing_program_as_a_shell_would():
    result = run_process(["sima-demo-no-such-program"])
    assert result.returncode == 127
    assert "not found" in result.stderr


# --- The checkout's mode --------------------------------------------------------------------------


def test_nfs_when_the_board_sees_the_app_at_the_same_path():
    fake = FakeBoard()
    fake.on("test -f", returncode=0)
    assert probe_checkout(remote_with(fake), Path("/workspace/my demo"), "app") == "nfs"
    assert fake.remote_commands == [
        "test -f " + shlex.quote("/workspace/my demo/board/app/__main__.py")
    ]


def test_copy_when_the_board_does_not_see_it():
    fake = FakeBoard()
    fake.on("test -f", returncode=1)
    assert probe_checkout(remote_with(fake), SRC, "app") == "copy"


def test_probing_an_unreachable_board_raises():
    with pytest.raises(BoardUnreachable):
        probe_checkout(remote_with(FakeBoard(unreachable=True)), SRC, "app")


@pytest.mark.parametrize("app", ["", ".", "..", "a/b", "-x"])
def test_probe_refuses_an_app_that_is_not_one_module_name(app):
    with pytest.raises(ValueError):
        probe_checkout(remote_with(FakeBoard()), SRC, app)


# --- The board folder -----------------------------------------------------------------------------


def test_board_folder_defaults_to_the_board_users_home():
    assert board_folder(BOARD, "demo-template", home=HOME) == ROOT


def test_board_folder_of_a_named_board():
    board = Board(host="b", folder="/data/demos")
    assert board_folder(board, "demo-template", home=HOME) == "/data/demos/demo-template"


@pytest.mark.parametrize("name", ["", ".", "..", "a/b", "-x", "a b", "~"])
def test_board_folder_refuses_a_demo_name_that_is_not_one_folder(name):
    with pytest.raises(ValueError):
        board_folder(BOARD, name, home=HOME)


@pytest.mark.parametrize(
    "folder", ["/workspace-rsync", "/workspace-rsync/demos", "/workspace-rsync/../x"]
)
def test_board_folder_is_never_under_the_sdks_rsync_mirror(folder):
    with pytest.raises(BoardError):
        board_folder(Board(host="b", folder=folder), "demo-template", home=HOME)


@pytest.mark.parametrize(
    ("folder", "home"),
    [(None, ""), (None, "relative"), ("/", HOME), ("/home/sima/..", HOME), ("/", "/x")],
)
def test_board_folder_must_pass_the_delete_root_check(folder, home):
    with pytest.raises(BoardError):
        board_folder(Board(host="b", folder=folder), "demo-template", home=home)


# --- Choosing the transfer ------------------------------------------------------------------------


def test_rsync_when_both_ends_have_it():
    fake = FakeBoard()
    transfer = choose_transfer(remote_with(fake), fake)
    assert isinstance(transfer, RsyncTransfer)
    assert transfer.name == "rsync"
    assert ["rsync", "--version"] in fake.host_commands
    assert "command -v rsync" in fake.remote_commands


@pytest.mark.parametrize("missing", ["rsync --version", "command -v rsync"])
def test_tar_when_one_end_lacks_rsync(missing):
    fake = FakeBoard()
    fake.on(missing, returncode=127)
    transfer = choose_transfer(remote_with(fake), fake)
    assert isinstance(transfer, TarTransfer)
    assert transfer.name == "tar"


def test_choosing_on_an_unreachable_board_raises():
    fake = FakeBoard(unreachable=True)
    with pytest.raises(BoardUnreachable):
        choose_transfer(remote_with(fake), fake)


def test_a_remote_that_gave_up_asks_the_board_no_more():
    fake = FakeBoard(unreachable=True)
    remote = remote_with(fake)
    assert remote.answers() is False
    with pytest.raises(BoardUnreachable, match="not checked: the board does not answer"):
        remote.run("true")
    assert remote.answers() is False
    assert len(fake.calls) == 1


def test_a_remote_keeps_asking_when_the_board_answered_with_a_failure():
    fake = FakeBoard()
    fake.on("true", returncode=1)
    remote = remote_with(fake)
    assert remote.answers() is False
    assert remote.answers() is False
    assert len(fake.calls) == 2


def test_the_board_folder_is_made_with_its_parents(tmp_path: Path):
    # The command really runs, on a folder in a temporary home: only `mkdir` and tests.
    home = tmp_path / "home"
    home.mkdir()
    folder = f"{home}/sima-demo/demo-template"

    def local(argv, **_):
        command = argv[-1]
        if command == 'printf %s "$HOME"':
            return Completed(0, str(home), "")
        done = subprocess.run(["sh", "-c", command], capture_output=True, text=True, check=False)
        return Completed(done.returncode, done.stdout, done.stderr)

    make_board_folder(Remote(BOARD, local), folder)
    assert stat.S_ISDIR(os.stat(folder).st_mode)


def run_make_folder(root: Path, shell: str = "dash") -> subprocess.CompletedProcess:
    """`_make_folder(root)` run for real in `shell`: it only tests and makes folders, here in
    a test's tmp_path."""
    return subprocess.run(
        [*SHELLS[shell], "-c", _make_folder(str(root))], capture_output=True, text=True, check=False
    )


def tmp_home(tmp_path: Path) -> Path:
    home = Path(os.path.realpath(tmp_path)) / "home"
    home.mkdir()
    return home


SYMLINKED = "is a symlink or inside one: set its real path as this board's folder"


@pytest.mark.parametrize("shell", SHELLS)
@pytest.mark.parametrize("below", ["demo", "a/demo"])
def test_make_folder_makes_nothing_under_a_symlinked_parent(tmp_path: Path, shell, below):
    home = tmp_home(tmp_path)
    (home / "real").mkdir()
    (home / "link").symlink_to(home / "real")
    done = run_make_folder(home / "link" / below, shell)
    assert done.returncode != 0
    assert done.stderr.splitlines()[-1] == (
        f"sima-demo: the board folder {home}/link/{below} {SYMLINKED} in the boards file"
    )
    assert os.listdir(home / "real") == []  # nothing made through the link


@pytest.mark.parametrize("shell", SHELLS)
def test_make_folder_makes_missing_parents(tmp_path: Path, shell):
    home = tmp_home(tmp_path)
    done = run_make_folder(home / "a" / "b" / "demo", shell)
    assert (done.returncode, done.stderr) == (0, "")
    assert (home / "a" / "b" / "demo").is_dir()


@pytest.mark.parametrize("shell", SHELLS)
def test_make_folder_existing_real_folder(tmp_path: Path, shell):
    home = tmp_home(tmp_path)
    (home / "demo" / "checkout").mkdir(parents=True)
    before = os.stat(home / "demo")
    done = run_make_folder(home / "demo", shell)
    assert (done.returncode, done.stderr) == (0, "")
    assert os.listdir(home / "demo") == ["checkout"]
    assert os.stat(home / "demo").st_mtime_ns == before.st_mtime_ns


@pytest.mark.parametrize("shell", SHELLS)
@pytest.mark.parametrize("at", ["a", "a/demo"])
def test_make_folder_refuses_a_file_in_the_way(tmp_path: Path, shell, at):
    home = tmp_home(tmp_path)
    (home / at).parent.mkdir(parents=True, exist_ok=True)
    (home / at).write_text("a file\n")
    done = run_make_folder(home / "a" / "demo", shell)
    assert done.returncode != 0
    assert done.stderr.splitlines()[-1] == (
        f"sima-demo: {home}/{at} on the board is not a folder: remove it, or choose another "
        "folder for this board in the boards file"
    )
    assert "mkdir:" not in done.stderr
    assert (home / at).read_text() == "a file\n"


@pytest.mark.skipif(os.geteuid() == 0, reason="root may make folders in a read-only folder")
def test_make_folder_says_why_mkdir_failed(tmp_path: Path):
    home = tmp_home(tmp_path)
    (home / "locked").mkdir(mode=0o555)
    try:
        done = run_make_folder(home / "locked" / "a" / "demo")
    finally:
        (home / "locked").chmod(0o755)  # the test's own folder, so pytest can clean up
    assert done.returncode != 0
    assert "mkdir:" in done.stderr and "Permission denied" in done.stderr
    assert "not a folder" not in done.stderr and not (home / "locked" / "a").exists()


@pytest.mark.skipif(os.geteuid() == 0, reason="root may search any folder")
def test_make_folder_in_a_parent_it_cannot_search_says_so(tmp_path: Path):
    """No symlink is blamed: mkdir says why, and nothing is made."""
    home = tmp_home(tmp_path)
    (home / "closed").mkdir(mode=0o600)
    try:
        done = run_make_folder(home / "closed" / "demo")
    finally:
        (home / "closed").chmod(0o755)  # the test's own folder, so pytest can clean up
    assert done.returncode != 0
    assert "mkdir:" in done.stderr and "Permission denied" in done.stderr
    assert "symlink" not in done.stderr and os.listdir(home / "closed") == []


def test_make_folder_names_the_folder_first():
    """An error quotes a command's start: it names the folder."""
    assert _make_folder("/home/sima/my demo").startswith(": make '/home/sima/my demo' && ")


# --- The copy -------------------------------------------------------------------------------------

TRANSFERS = [RsyncTransfer, TarTransfer]
PARTIAL = f"{DEST}.partial"
OLD = f"{DEST}.old"


def push(fake: FakeBoard, transfer_type, *, folder=ROOT, excludes=COPY_EXCLUDES):
    remote = remote_with(fake)
    transfer_type(remote, fake).push(SRC, list(excludes), board_folder=folder)


def copy_call(fake: FakeBoard):
    (call,) = [c for c in fake.calls if c.argv[0] in ("rsync", "bash")]
    return call


def test_the_excludes_for_a_demo_checkout():
    # The host's .demo (lock, up record, logs, tools) never goes to the board.
    assert COPY_EXCLUDES == (".git", ".demo", "ui/node_modules", "ui/.angular")


@pytest.mark.parametrize("transfer_type", TRANSFERS)
def test_push_copies_into_a_fresh_partial_then_swaps(transfer_type):
    fake = FakeBoard()
    push(fake, transfer_type)
    del_partial = board_delete_command(PARTIAL, ROOT, home=HOME)
    del_old = board_delete_command(OLD, ROOT, home=HOME)
    home, prepare, swap = fake.remote_commands[:3]
    assert home == 'printf %s "$HOME"'
    # Before the copy: the root exists and is its real path, any stale .partial is gone (through
    # the guarded board delete) and a new, empty one is made.
    assert prepare.startswith(f"{_make_folder(ROOT)} && ")
    assert f"&& {del_partial} && mkdir -- {PARTIAL}" in prepare
    assert f'pwd -P)" = {ROOT} ]' in prepare
    # The copy goes into .partial only.
    assert fake.calls.index(copy_call(fake)) == 2
    # After the copy, only while the root is its real path: the old folder aside, .partial in
    # place, the old folder deleted, every delete through the guarded board delete.
    refused = shlex.quote(
        f"sima-demo: refusing to swap {PARTIAL} in for {DEST} on the board: a folder above them "
        "is a symlink: nothing moved"
    )
    linked = shlex.quote(
        f"sima-demo: refusing to swap {PARTIAL} in for {DEST} on the board: {DEST} is a "
        "symlink: nothing moved"
    )
    assert swap == (
        f'if [ "$(CDPATH= cd -P {ROOT} 2>/dev/null && pwd -P)" = {ROOT} ]; then '
        f"if [ -L {DEST} ]; then printf '%s\\n' {linked} >&2; false; "
        f"else {del_old} && if [ -e {DEST} ]; then mv -- {DEST} {OLD}; fi "
        f"&& mv -- {PARTIAL} {DEST} && {del_old}; fi; "
        f"else printf '%s\\n' {refused} >&2; false; fi"
    )
    assert len(fake.calls) == 4


def test_rsync_pushes_into_partial_without_delete_and_links_unchanged_files():
    fake = FakeBoard()
    push(fake, RsyncTransfer)
    argv = copy_call(fake).argv
    assert argv[:3] == ["rsync", "-a", "-s"]
    assert not [arg for arg in argv if arg.startswith("--delete")]
    assert f"--link-dest={DEST}" in argv
    assert argv[argv.index("-e") + 1] == f"ssh {SSH_OPTIONS} -p 2222"
    assert [arg for arg in argv if arg.startswith("--exclude")] == [
        f"--exclude=/{path}" for path in COPY_EXCLUDES
    ]
    assert argv[-3:] == ["--", f"{SRC}/", f"sima@board.local:{PARTIAL}/"]


IPV6_BOARD = Board(host="fe80::2%eth0", user="sima", port=2222)


def test_ssh_gets_an_ipv6_board_bare_with_its_port_apart():
    fake = FakeBoard()
    Remote(IPV6_BOARD, fake).run("true")
    assert fake.calls[0].argv == [*SSH, "--", "sima@fe80::2%eth0", "true"]


def test_rsync_puts_an_ipv6_board_in_brackets_before_the_path():
    fake = FakeBoard()
    RsyncTransfer(Remote(IPV6_BOARD, fake), fake).push(SRC, [], board_folder=ROOT)
    argv = copy_call(fake).argv
    assert argv[argv.index("-e") + 1] == f"ssh {SSH_OPTIONS} -p 2222"
    assert argv[-1] == f"sima@[fe80::2%eth0]:{PARTIAL}/"


def test_tar_streams_into_partial_over_ssh():
    fake = FakeBoard()
    push(fake, TarTransfer)
    argv = copy_call(fake).argv
    assert argv[:4] == ["bash", "-o", "pipefail", "-c"]
    create, extract = argv[4].split(" | ")
    assert shlex.split(create) == [
        "tar",
        "-c",
        "-f",
        "-",
        "-C",
        str(SRC),
        "--anchored",
        *[f"--exclude=./{path}" for path in COPY_EXCLUDES],
        "--",
        ".",
    ]
    assert shlex.split(extract) == [
        *SSH,
        "--",
        "sima@board.local",
        f"tar -x -f - -C {PARTIAL}",
    ]


@pytest.mark.parametrize("transfer_type", TRANSFERS)
@pytest.mark.parametrize("returncode", [1, 23])
def test_a_failed_copy_leaves_the_old_folder_and_never_swaps(transfer_type, returncode):
    # Review Focus 3: the app never starts from a half copy, the old folder stays.
    fake = FakeBoard()
    fake.on("rsync -a" if transfer_type is RsyncTransfer else "tar -x", returncode=returncode)
    with pytest.raises(CommandFailed):
        push(fake, transfer_type)
    assert copy_call(fake)
    assert not [cmd for cmd in fake.remote_commands if "mv --" in cmd or OLD in cmd]


@pytest.mark.parametrize("transfer_type", TRANSFERS)
def test_an_interrupted_copy_never_swaps_and_the_next_push_starts_afresh(transfer_type):
    fake = FakeBoard()
    fake.on(f"{SRC}", raises=KeyboardInterrupt())
    with pytest.raises(KeyboardInterrupt):
        push(fake, transfer_type)
    assert not [cmd for cmd in fake.remote_commands if "mv --" in cmd]

    again = FakeBoard()
    push(again, transfer_type)
    prepare = again.remote_commands[1]
    assert board_delete_command(PARTIAL, ROOT, home=HOME) in prepare


@pytest.mark.parametrize("transfer_type", TRANSFERS)
def test_a_copy_to_an_unreachable_board_raises(transfer_type):
    fake = FakeBoard()
    fake.on(f"{SRC}", returncode=255, stderr="ssh: connect to host board.local: timed out\n")
    with pytest.raises(BoardUnreachable):
        push(fake, transfer_type)
    assert not [cmd for cmd in fake.remote_commands if "mv --" in cmd]


@pytest.mark.parametrize("transfer_type", TRANSFERS)
def test_a_failed_preparation_stops_before_the_copy(transfer_type):
    fake = FakeBoard()
    fake.on(_make_folder(ROOT), returncode=1, stderr="sima-demo: refusing to delete ...\n")
    with pytest.raises(CommandFailed, match="refusing"):
        push(fake, transfer_type)
    assert [c for c in fake.calls if c.argv[0] in ("rsync", "bash")] == []


@pytest.mark.parametrize("transfer_type", TRANSFERS)
@pytest.mark.parametrize(
    "folder",
    ["", "relative", "/", "/x", HOME, "/home", f"{ROOT}/../x", "/workspace-rsync/demo-template"],
)
def test_a_board_folder_board_folder_would_refuse_is_refused_before_anything_runs(
    transfer_type, folder
):
    fake = FakeBoard()
    with pytest.raises(BoardError):
        push(fake, transfer_type, folder=folder)
    assert fake.remote_commands == ['printf %s "$HOME"']
    assert fake.host_commands == []


@pytest.mark.parametrize("transfer_type", TRANSFERS)
@pytest.mark.parametrize("excludes", [["/abs"], [""], ["../up"], ["a/../../b"]])
def test_excludes_are_paths_inside_the_checkout(transfer_type, excludes):
    fake = FakeBoard()
    with pytest.raises(ValueError):
        push(fake, transfer_type, excludes=excludes)
    assert fake.host_commands == []


@pytest.mark.parametrize("transfer_type", TRANSFERS)
def test_a_relative_source_is_refused(transfer_type):
    fake = FakeBoard()
    with pytest.raises(ValueError):
        transfer_type(remote_with(fake), fake).push(Path("demo"), [], board_folder=ROOT)
    assert fake.calls == []


@pytest.mark.parametrize("transfer_type", TRANSFERS)
def test_the_board_folder_is_normalised(transfer_type):
    plain, untidy = FakeBoard(), FakeBoard()
    push(plain, transfer_type)
    push(untidy, transfer_type, folder=f"{ROOT}//./")
    assert [c.argv for c in untidy.calls] == [c.argv for c in plain.calls]


@pytest.mark.parametrize("transfer_type", TRANSFERS)
@pytest.mark.parametrize(
    "stderr",
    [
        f"sima-demo: refusing to delete {OLD} on the board: it or a folder above it is a symlink",
        f"mv: cannot move '{PARTIAL}' to '{DEST}': Permission denied",
    ],
)
def test_a_failing_swap_is_a_command_failure_and_the_last_step(transfer_type, stderr):
    fake = FakeBoard()
    fake.on("mv --", returncode=1, stderr=stderr + "\n")
    with pytest.raises(CommandFailed, match="exit status 1"):
        push(fake, transfer_type)
    assert "mv --" in fake.calls[-1].text
    assert len(fake.calls) == 4


def test_the_fingerprint_follows_files_not_folders_or_python_caches(tmp_path: Path):
    (tmp_path / "board" / "app").mkdir(parents=True)
    (tmp_path / "board" / "app" / "__main__.py").write_text("main")
    (tmp_path / ".demo").mkdir()
    fingerprint = copy_fingerprint(tmp_path, COPY_EXCLUDES)
    (tmp_path / "board" / "app" / "__pycache__").mkdir()
    (tmp_path / "board" / "app" / "__pycache__" / "x.cpython-313.pyc").write_bytes(b"c")
    (tmp_path / "board" / "x.pyc").write_bytes(b"c")
    (tmp_path / "board" / "empty").mkdir()
    (tmp_path / ".demo" / "up.json").write_text("{}")
    assert copy_fingerprint(tmp_path, COPY_EXCLUDES) == fingerprint
    (tmp_path / "board" / "empty" / "new.py").write_text("new")
    added = copy_fingerprint(tmp_path, COPY_EXCLUDES)
    assert added != fingerprint
    (tmp_path / "board" / "empty" / "new.py").unlink()
    assert copy_fingerprint(tmp_path, COPY_EXCLUDES) == fingerprint
    (tmp_path / "board" / "app" / "__main__.py").write_text("changed")
    assert copy_fingerprint(tmp_path, COPY_EXCLUDES) != fingerprint


# --- What the copy says ---------------------------------------------------------------------------


@pytest.mark.parametrize("transfer_type", TRANSFERS)
@pytest.mark.parametrize("returncode", [0, 23])
def test_what_the_copy_says_goes_to_the_log_even_when_it_worked(transfer_type, returncode):
    fake = FakeBoard()
    fake.on(
        "rsync -a" if transfer_type is RsyncTransfer else "tar -x",
        returncode=returncode,
        stderr="rsync: --link-dest arg does not exist\n",
    )
    logged: list[str] = []
    transfer = transfer_type(remote_with(fake), fake, log=logged.append)
    if returncode:
        with pytest.raises(CommandFailed):
            transfer.push(SRC, [], board_folder=ROOT)
    else:
        transfer.push(SRC, [], board_folder=ROOT)
    assert logged == [f"{transfer.name}: rsync: --link-dest arg does not exist"]


@pytest.mark.parametrize("transfer_type", TRANSFERS)
def test_a_quiet_copy_logs_nothing(transfer_type):
    logged: list[str] = []
    transfer_type(remote_with(FakeBoard()), FakeBoard(), log=logged.append)
    fake = FakeBoard()
    transfer_type(remote_with(fake), fake, log=logged.append).push(SRC, [], board_folder=ROOT)
    assert logged == []
