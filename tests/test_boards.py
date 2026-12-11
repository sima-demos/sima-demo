from pathlib import Path

import pytest

from sima_demo.boards import (
    Board,
    BoardError,
    check_board,
    container_host_ip,
    default_boards_file,
    read_pairing,
    resolve_board,
)


def write(path: Path, text: str) -> Path:
    path.write_text(text)
    return path


def resolve(arg, tmp_path, *, pairing_text=None, boards_text=None, env=None):
    pairing = tmp_path / "pairing.rc"
    if pairing_text is not None:
        write(pairing, pairing_text)
    boards = tmp_path / "boards.toml"
    if boards_text is not None:
        write(boards, boards_text)
    return resolve_board(arg, pairing=pairing, boards_file=boards, env=env or {})


def test_read_pairing_never_executes(tmp_path):
    marker = tmp_path / "x"
    pairing = write(
        tmp_path / "p.rc",
        f"$(touch {marker})\nexport DEVKIT_SYNC_DEVKIT_IP=10.0.0.5\n"
        f"export OTHER=1\nexport DEVKIT_SYNC_DEVKIT_USER=$(touch {marker})\n",
    )
    values = read_pairing(pairing)
    assert not marker.exists()
    assert values["DEVKIT_SYNC_DEVKIT_IP"] == "10.0.0.5"
    assert "OTHER" not in values


def test_read_pairing_strips_quotes_and_last_line_wins(tmp_path):
    pairing = write(
        tmp_path / "p.rc",
        "export DEVKIT_SYNC_DEVKIT_IP=\"1.1.1.1\"\nexport DEVKIT_SYNC_DEVKIT_IP='2.2.2.2'\n"
        "export CONTAINER_HOST_IP=3.3.3.3\n",
    )
    assert read_pairing(pairing) == {
        "DEVKIT_SYNC_DEVKIT_IP": "2.2.2.2",
        "CONTAINER_HOST_IP": "3.3.3.3",
    }


def test_read_pairing_missing_file_is_empty(tmp_path):
    assert read_pairing(tmp_path / "none") == {}


def test_pairing_file_wins_over_stale_env(tmp_path):
    board = resolve(
        None,
        tmp_path,
        pairing_text="export DEVKIT_SYNC_DEVKIT_IP=10.0.0.5\n",
        env={"DEVKIT_SYNC_DEVKIT_IP": "10.9.9.9", "DEVKIT_SYNC_DEVKIT_USER": "envuser"},
    )
    assert board.host == "10.0.0.5"
    assert board.user == "envuser"  # not in the file, so the environment fills in


def test_pairing_defaults_user_and_port(tmp_path):
    board = resolve(None, tmp_path, pairing_text="export DEVKIT_SYNC_DEVKIT_IP=10.0.0.5\n")
    assert (board.user, board.port, board.ssh_target) == ("sima", 22, "sima@10.0.0.5")


def test_pairing_user_and_port(tmp_path):
    board = resolve(
        None,
        tmp_path,
        pairing_text="export DEVKIT_SYNC_DEVKIT_IP=h\nexport DEVKIT_SYNC_DEVKIT_USER=ann\n"
        "export DEVKIT_SYNC_DEVKIT_PORT=2222\n",
    )
    assert board == Board(host="h", user="ann", port=2222)


def test_pairing_from_env_alone(tmp_path):
    board = resolve(None, tmp_path, env={"DEVKIT_SYNC_DEVKIT_IP": "10.0.0.7"})
    assert board.host == "10.0.0.7"


def test_no_pairing_and_no_arg_is_an_error(tmp_path):
    with pytest.raises(BoardError) as error:
        resolve(None, tmp_path)
    assert "--board" in str(error.value)
    assert "pair" in str(error.value)


def test_bad_pairing_port(tmp_path):
    with pytest.raises(BoardError, match="port"):
        resolve(
            None,
            tmp_path,
            pairing_text="export DEVKIT_SYNC_DEVKIT_IP=h\nexport DEVKIT_SYNC_DEVKIT_PORT=abc\n",
        )


def test_host_alone_gets_default_user(tmp_path):
    assert resolve("devkit", tmp_path) == Board(host="devkit")


def test_user_host_port(tmp_path):
    assert resolve("ann@10.0.0.9:2200", tmp_path) == Board(host="10.0.0.9", user="ann", port=2200)


def test_host_port_without_user(tmp_path):
    assert resolve("10.0.0.9:2200", tmp_path) == Board(host="10.0.0.9", port=2200)


def test_user_host(tmp_path):
    assert resolve("ann@host", tmp_path).ssh_target == "ann@host"


@pytest.mark.parametrize("arg", ["", "@host", "ann@", "host:", "host:abc", "host:0", "host:70000"])
def test_malformed_board_strings(tmp_path, arg):
    with pytest.raises(BoardError, match="--board"):
        resolve(arg, tmp_path)


def test_ipv6_is_refused_with_a_reason(tmp_path):
    with pytest.raises(BoardError, match="IPv6"):
        resolve("fe80::1", tmp_path)
    with pytest.raises(BoardError, match="IPv6"):
        resolve("ann@[fe80::1]:22", tmp_path)


BOARDS = """
[boards.lab]
address = "ann@10.1.2.3"
port = 2022
folder = "/mnt/demos"

[boards.plain]
address = "10.1.2.4"
"""


def test_named_board(tmp_path):
    board = resolve("lab", tmp_path, boards_text=BOARDS)
    assert board == Board(host="10.1.2.3", user="ann", port=2022, folder="/mnt/demos", name="lab")
    assert resolve("plain", tmp_path, boards_text=BOARDS) == Board(host="10.1.2.4", name="plain")


def test_named_board_wins_over_a_host_of_that_name(tmp_path):
    assert resolve("lab", tmp_path, boards_text=BOARDS).host == "10.1.2.3"


def test_unknown_name_is_taken_as_host(tmp_path):
    assert resolve("other", tmp_path, boards_text=BOARDS) == Board(host="other")


def test_named_board_without_address(tmp_path):
    with pytest.raises(BoardError, match="lab.*address"):
        resolve("lab", tmp_path, boards_text="[boards.lab]\nport = 1\n")


def test_broken_boards_file(tmp_path):
    with pytest.raises(BoardError, match="boards"):
        resolve("lab", tmp_path, boards_text="[boards\n")


def test_container_host_ip_file_wins(tmp_path):
    pairing = write(tmp_path / "p.rc", "export CONTAINER_HOST_IP=172.17.0.1\n")
    assert container_host_ip(pairing, {"CONTAINER_HOST_IP": "1.2.3.4"}) == "172.17.0.1"
    assert container_host_ip(tmp_path / "none", {"CONTAINER_HOST_IP": "1.2.3.4"}) == "1.2.3.4"
    assert container_host_ip(tmp_path / "none", {}) is None


@pytest.mark.parametrize(
    "value", ["-oProxyCommand=x", "1.2.3.4;id", "$(id)", "a b", "host:22", "[::1]"]
)
def test_container_host_ip_must_be_an_address_or_host_name(tmp_path, value):
    # It reaches commands (URLs the board fetches, ssh): refused where it is read.
    pairing = write(tmp_path / "p.rc", f"export CONTAINER_HOST_IP={value}\n")
    with pytest.raises(BoardError, match="CONTAINER_HOST_IP"):
        container_host_ip(pairing, {})
    with pytest.raises(BoardError, match="CONTAINER_HOST_IP"):
        container_host_ip(tmp_path / "none", {"CONTAINER_HOST_IP": value})


def test_default_boards_file():
    assert default_boards_file({"XDG_CONFIG_HOME": "/x"}) == Path("/x/sima-demo/boards.toml")
    assert default_boards_file({"XDG_CONFIG_HOME": ""}) == (
        Path.home() / ".config/sima-demo/boards.toml"
    )
    assert default_boards_file({}) == Path.home() / ".config/sima-demo/boards.toml"


@pytest.mark.parametrize(
    "arg",
    [
        "-oProxyCommand=x",
        "-oProxyCommand=x@host",
        "ann@-host",
        "an n@host",
        "host\tx",
        "ann@ho;st",
        "ann@$(touch x)",
        "a`id`@host",
        "ann@host|x",
        "ann'@host",
        "ann@ho*st",
        "ann@host\n",
        "hö@host",
        "ann@h/x",
    ],
)
def test_board_strings_that_ssh_would_take_as_options_or_words(tmp_path, arg):
    with pytest.raises(BoardError, match="--board.*not a valid"):
        resolve(arg, tmp_path)


def test_named_board_address_that_ssh_would_take_as_an_option(tmp_path):
    with pytest.raises(BoardError, match="lab.*not a valid host"):
        resolve("lab", tmp_path, boards_text='[boards.lab]\naddress = "-oProxyCommand=x"\n')


@pytest.mark.parametrize(
    "pairing_text",
    [
        "export DEVKIT_SYNC_DEVKIT_IP=-oProxyCommand=x\n",
        "export DEVKIT_SYNC_DEVKIT_IP=h\nexport DEVKIT_SYNC_DEVKIT_USER=-lroot\n",
        "export DEVKIT_SYNC_DEVKIT_IP='h x'\n",
    ],
)
def test_pairing_values_that_ssh_would_take_as_options_or_words(tmp_path, pairing_text):
    with pytest.raises(BoardError, match="pairing.rc.*not a valid"):
        resolve(None, tmp_path, pairing_text=pairing_text)


def test_board_users_and_hosts_with_safe_characters(tmp_path):
    board = resolve("a_b.c-1@my-board.local:2200", tmp_path)
    assert board == Board(host="my-board.local", user="a_b.c-1", port=2200)


@pytest.mark.parametrize(
    "folder", ['""', '"demos"', '"~/demos"', '"/"', '"/data"', '"/data/../x"', '"//data/"']
)
def test_named_board_folder_must_be_a_deep_absolute_path(tmp_path, folder):
    boards_text = f'[boards.lab]\naddress = "10.1.2.3"\nfolder = {folder}\n'
    with pytest.raises(BoardError, match="lab.*folder .* cannot hold demos: refusing"):
        resolve("lab", tmp_path, boards_text=boards_text)


def test_named_board_folder_must_be_a_string(tmp_path):
    boards_text = '[boards.lab]\naddress = "10.1.2.3"\nfolder = 3\n'
    with pytest.raises(BoardError, match="lab.*folder must be a path"):
        resolve("lab", tmp_path, boards_text=boards_text)


def test_named_board_folder_is_normalised(tmp_path):
    boards_text = '[boards.lab]\naddress = "10.1.2.3"\nfolder = "/mnt//demos/./"\n'
    assert resolve("lab", tmp_path, boards_text=boards_text).folder == "/mnt/demos"


def test_undecodable_pairing_file(tmp_path):
    (tmp_path / "pairing.rc").write_bytes(b"export DEVKIT_SYNC_DEVKIT_IP=\xff\n")
    with pytest.raises(BoardError, match="pairing file"):
        resolve(None, tmp_path)


def test_undecodable_boards_file(tmp_path):
    (tmp_path / "boards.toml").write_bytes(b'[boards.lab]\naddress = "\xff"\n')
    with pytest.raises(BoardError, match="boards file"):
        resolve("lab", tmp_path)


def test_check_board_accepts_what_resolve_board_makes(tmp_path):
    board = resolve("sima@10.0.0.5:2222", tmp_path)
    assert check_board(board) is board


@pytest.mark.parametrize(
    "board",
    [
        Board(host="-oProxyCommand=x"),
        Board(host="board", user="a b"),
        Board(host="board", port=0),
        Board(host="board", port=70000),
        Board(host="board", port=True),
        Board(host="board", port="22"),
    ],
)
def test_check_board_refuses_a_board_built_past_resolve_board(board):
    with pytest.raises(BoardError):
        check_board(board)
