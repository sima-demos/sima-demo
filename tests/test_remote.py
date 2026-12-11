"""Remote: ssh to the board, the checkout's mode and the copy. Nothing here runs a command: the
runner is a FakeBoard that records argv and stdin and serves canned results."""

import shlex
import sys
from pathlib import Path

import pytest
from fakes import FakeBoard

from sima_demo.boards import Board, BoardError
from sima_demo.remote import (
    COPY_EXCLUDES,
    BoardUnreachable,
    CommandFailed,
    Remote,
    RsyncTransfer,
    TarTransfer,
    board_folder,
    choose_transfer,
    probe_checkout,
    run_process,
)
from sima_demo.safety import UnsafeDelete, board_delete_command

BOARD = Board(host="board.local", user="sima", port=2222)
HOME = "/home/sima"
ROOT = "/home/sima/sima-demo/demo-template"
DEST = f"{ROOT}/checkout"
SRC = Path("/workspace/demo-template")
SSH = ["ssh", "-T", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8", "-p", "2222"]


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


# --- The copy -------------------------------------------------------------------------------------

TRANSFERS = [RsyncTransfer, TarTransfer]
PARTIAL = f"{DEST}.partial"
OLD = f"{DEST}.old"


def push(fake: FakeBoard, transfer_type, *, dest=DEST, root=ROOT, excludes=COPY_EXCLUDES):
    remote = remote_with(fake)
    transfer_type(remote, fake).push(SRC, dest, list(excludes), root=root)


def copy_call(fake: FakeBoard):
    (call,) = [c for c in fake.calls if c.argv[0] in ("rsync", "bash")]
    return call


def test_the_excludes_for_a_demo_checkout():
    assert COPY_EXCLUDES == (
        ".git",
        "ui/node_modules",
        "ui/.angular",
        ".demo/tools",
        ".demo/download",
        ".demo/venv",
    )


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
    assert prepare.startswith(f"mkdir -p -- {ROOT} && ")
    assert f"&& {del_partial} && mkdir -- {PARTIAL}" in prepare
    assert f'pwd -P)" = {ROOT} ]' in prepare
    # The copy goes into .partial only.
    assert fake.calls.index(copy_call(fake)) == 2
    # After the copy: the old folder aside, .partial in place, the old folder deleted, every
    # delete through the guarded board delete.
    assert swap == (
        f"{del_old} && if [ -e {DEST} ] || [ -L {DEST} ]; then mv -- {DEST} {OLD}; fi "
        f"&& mv -- {PARTIAL} {DEST} && {del_old}"
    )
    assert len(fake.calls) == 4


def test_rsync_pushes_into_partial_without_delete_and_links_unchanged_files():
    fake = FakeBoard()
    push(fake, RsyncTransfer)
    argv = copy_call(fake).argv
    assert argv[:3] == ["rsync", "-a", "-s"]
    assert not [arg for arg in argv if arg.startswith("--delete")]
    assert f"--link-dest={DEST}" in argv
    assert argv[argv.index("-e") + 1] == "ssh -T -o BatchMode=yes -o ConnectTimeout=8 -p 2222"
    assert [arg for arg in argv if arg.startswith("--exclude")] == [
        f"--exclude=/{path}" for path in COPY_EXCLUDES
    ]
    assert argv[-3:] == ["--", f"{SRC}/", f"sima@board.local:{PARTIAL}/"]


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
    fake.on("mkdir -p", returncode=1, stderr="sima-demo: refusing to delete ...\n")
    with pytest.raises(CommandFailed, match="refusing"):
        push(fake, transfer_type)
    assert [c for c in fake.calls if c.argv[0] in ("rsync", "bash")] == []


@pytest.mark.parametrize("transfer_type", TRANSFERS)
@pytest.mark.parametrize(
    ("dest", "root"),
    [
        (ROOT, ROOT),  # .old and .partial would be beside the root, not in it
        ("/home/sima/other", ROOT),
        (f"{ROOT}/../x", ROOT),
        ("", ROOT),
        ("checkout", ROOT),
        (f"{HOME}/x", HOME),  # the home is never a root
        ("/x/y", "/x"),  # too shallow a root
    ],
)
def test_a_dest_outside_its_root_is_refused_before_anything_runs_on_the_board(
    transfer_type, dest, root
):
    fake = FakeBoard()
    with pytest.raises(UnsafeDelete):
        push(fake, transfer_type, dest=dest, root=root)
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
        transfer_type(remote_with(fake), fake).push(Path("demo"), DEST, [], root=ROOT)
    assert fake.calls == []


@pytest.mark.parametrize("transfer_type", TRANSFERS)
def test_dest_is_normalised_so_partial_and_old_are_its_siblings(transfer_type):
    # A trailing slash must not put .partial inside dest, where the swap would move it with dest.
    plain, untidy = FakeBoard(), FakeBoard()
    push(plain, transfer_type)
    push(untidy, transfer_type, dest=f"{ROOT}//./checkout/")
    assert [c.argv for c in untidy.calls] == [c.argv for c in plain.calls]
