from pathlib import Path

import pytest

from sima_demo.boards import (
    Board,
    BoardError,
    boards_files,
    check_address,
    check_board,
    container_host_ip,
    default_boards_file,
    describe,
    read_pairing,
    resolve_board,
    rsync_host,
    same_address,
    url_host,
)
from sima_demo.remote import Completed

LOCAL_USER = "localuser"  # ssh's user without a config: the one who runs it


def ssh_config(configured: dict[str, str] | None = None, *, fails: str | None = None):
    """A runner that answers `ssh -G NAME` as ssh does with a config that sets `configured` for
    every name, and `ssh -F /dev/null -G NAME` as ssh does without one; it records the calls."""
    calls: list[list[str]] = []

    def run(argv, *, input=None, cwd=None, env=None):
        calls.append(list(argv))
        assert argv[0] == "ssh" and argv[-2] == "-G", argv
        if fails is not None:
            return Completed(255, "", fails)
        values = {"user": LOCAL_USER, "hostname": argv[-1].lower(), "port": "22"}
        if "-F" not in argv:
            values.update(configured or {})
        values["identityfile"] = "~/.ssh/id_ed25519"
        return Completed(0, "".join(f"{key} {value}\n" for key, value in values.items()), "")

    run.calls = calls
    return run


def write(path: Path, text: str) -> Path:
    path.write_text(text)
    return path


def resolve(
    arg, tmp_path, *, pairing_text=None, boards_text=None, repo_text=None, env=None, runner=None
):
    pairing = tmp_path / "pairing.rc"
    if pairing_text is not None:
        write(pairing, pairing_text)
    boards = tmp_path / "boards.toml"
    if boards_text is not None:
        write(boards, boards_text)
    repo = tmp_path / "repo-boards.toml"
    if repo_text is not None:
        write(repo, repo_text)
    return resolve_board(
        arg,
        pairing=pairing,
        boards_files=[boards, repo],
        env=env or {},
        runner=runner or ssh_config(),
    )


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


@pytest.mark.parametrize("address", ["2001:db8::7", "::1", "fe80::2%eth0"])
def test_check_address_accepts_ipv6(address):
    assert check_address(address, "here") == address


@pytest.mark.parametrize("address", ["2001:db8:::7", "[::1]", "::1%", "fe80::1%e/th", "-x"])
def test_check_address_refuses(address):
    with pytest.raises(BoardError, match="here"):
        check_address(address, "here")


def test_url_host():
    assert url_host("2001:db8::7") == "[2001:db8::7]"
    assert url_host("fe80::2%eth0") == "[fe80::2%25eth0]"
    assert url_host("devkit") == "devkit"
    assert url_host("192.0.2.10") == "192.0.2.10"


def test_rsync_host():
    assert rsync_host("fe80::2%eth0") == "[fe80::2%eth0]"
    assert rsync_host("2001:db8::7") == "[2001:db8::7]"
    assert rsync_host("devkit") == "devkit"


def test_an_ipv6_board_string_is_the_host_without_a_port(tmp_path):
    # Every colon belongs to the address: a port comes from the boards file or the ssh config.
    assert resolve("2001:db8::7", tmp_path) == Board(host="2001:db8::7")
    assert resolve("ann@fe80::2%eth0", tmp_path) == Board(host="fe80::2%eth0", user="ann")
    assert resolve("fe80::1:22", tmp_path) == Board(host="fe80::1:22")


def test_an_ipv6_board_string_in_brackets_may_take_a_port(tmp_path):
    assert resolve("ann@[fe80::1]:2222", tmp_path) == Board(host="fe80::1", user="ann", port=2222)
    assert resolve("[2001:db8::7]:22", tmp_path) == Board(host="2001:db8::7")
    assert resolve("[fe80::2%eth0]", tmp_path) == Board(host="fe80::2%eth0")
    assert resolve("ann@[2001:db8::7]", tmp_path) == Board(host="2001:db8::7", user="ann")


@pytest.mark.parametrize(
    "arg",
    ["[devkit]:22", "[192.0.2.10]", "ann@[::1", "[::1]x", "[::1]]:22", "x[::1]:22", "[[::1]]"],
)
def test_anything_but_an_ipv6_address_in_brackets_is_refused(tmp_path, arg):
    with pytest.raises(BoardError, match="--board.*brackets hold an IPv6 address"):
        resolve(arg, tmp_path)


@pytest.mark.parametrize("arg", ["[::1]:", "[::1]:abc", "[::1]:0", "ann@[::1]:70000"])
def test_a_bracketed_ipv6_board_with_a_bad_port_is_refused(tmp_path, arg):
    with pytest.raises(BoardError, match="--board.*not a port"):
        resolve(arg, tmp_path)


@pytest.mark.parametrize("arg", ["host:22:33", "ann@a:b:c", "2001:db8:::7", "::1%"])
def test_a_host_with_several_colons_that_is_no_ipv6_address_is_refused(tmp_path, arg):
    with pytest.raises(BoardError, match=r"--board.*not a valid board \(expected user@host"):
        resolve(arg, tmp_path)


def test_a_named_boards_address_may_be_bracketed_with_its_port(tmp_path):
    text = '[boards.lab]\naddress = "ann@[2001:db8::7]:2022"\n'
    assert resolve("lab", tmp_path, boards_text=text) == Board(
        host="2001:db8::7", user="ann", port=2022, name="lab"
    )


def test_same_address_compares_ip_addresses_as_addresses():
    assert same_address("2001:DB8::7", "2001:db8:0::7")
    assert same_address("fe80::2%eth0", "FE80::2%eth0")
    assert not same_address("fe80::2%eth0", "fe80::2%eth1")
    assert not same_address("fe80::2%eth0", "fe80::2")
    assert same_address("192.0.2.10", "192.0.2.10")
    assert same_address("devkit", "devkit") and not same_address("devkit", "Devkit")
    assert not same_address("devkit", "192.0.2.10")


def test_a_named_board_at_an_ipv6_address_takes_its_port_from_the_boards_file(tmp_path):
    text = '[boards.lab]\naddress = "ann@2001:db8::7"\nport = 2022\nlink_address = "fd00::2"\n'
    board = resolve("lab", tmp_path, boards_text=text)
    assert board == Board(
        host="2001:db8::7", user="ann", port=2022, name="lab", link_address="fd00::2"
    )
    assert (board.ssh_target, board.address, board.data_address) == (
        "ann@2001:db8::7",
        "2001:db8::7",
        "fd00::2",
    )


def test_an_ipv6_pairing_and_container_host_ip(tmp_path):
    pairing = "export DEVKIT_SYNC_DEVKIT_IP=fe80::2%eth0\nexport CONTAINER_HOST_IP=fe80::1%eth0\n"
    assert resolve(None, tmp_path, pairing_text=pairing) == Board(host="fe80::2%eth0")
    assert container_host_ip(tmp_path / "pairing.rc", {}) == "fe80::1%eth0"


def test_an_ssh_host_whose_config_names_an_ipv6_hostname(tmp_path):
    board = resolve("devkit", tmp_path, runner=ssh_config({"hostname": "2001:db8::7"}))
    assert board == Board(host="devkit", hostname="2001:db8::7")
    assert check_board(board) is board


def test_check_board_accepts_ipv6_hosts():
    for board in (Board(host="2001:db8::7"), Board(host="devkit", hostname="fe80::2%eth0")):
        assert check_board(board) is board
    with pytest.raises(BoardError):
        check_board(Board(host="[::1]"))


def test_ssh_gets_an_ipv6_host_bare_and_rsync_in_brackets():
    board = Board(host="fe80::2%eth0")
    assert (board.ssh_target, board.rsync_target) == ("sima@fe80::2%eth0", "sima@[fe80::2%eth0]")
    assert Board(host="devkit").rsync_target == "sima@devkit"


def test_describe_puts_an_ipv6_host_in_brackets_before_the_port():
    assert describe(Board(host="2001:db8::7", port=2222)) == "sima@[2001:db8::7]:2222"
    assert describe(Board(host="fe80::2%eth0", name="lab")) == "lab (sima@[fe80::2%eth0]:22)"
    assert describe(Board(host="devkit")) == "sima@devkit:22"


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


def test_repo_boards_file_names_a_board(tmp_path):
    repo = '[boards.stage]\naddress = "ann@10.1.2.9"\n'
    assert resolve("stage", tmp_path, boards_text=BOARDS, repo_text=repo) == Board(
        host="10.1.2.9", user="ann", name="stage"
    )


def test_user_entry_wins_over_the_repos(tmp_path):
    repo = '[boards.lab]\naddress = "10.9.9.9"\n'
    assert resolve("lab", tmp_path, boards_text=BOARDS, repo_text=repo).host == "10.1.2.3"


def test_offline_and_link_address_are_read(tmp_path):
    text = '[boards.x]\naddress = "10.1.2.3"\noffline = true\nlink_address = "10.5.0.2"\n'
    board = resolve("x", tmp_path, boards_text=text)
    assert (board.offline, board.link_address) == (True, "10.5.0.2")
    assert board.data_address == "10.5.0.2"
    plain = resolve("plain", tmp_path, boards_text=BOARDS)
    assert (plain.offline, plain.link_address, plain.data_address) == (False, None, "10.1.2.4")


def test_unknown_board_key_is_refused_naming_the_file(tmp_path):
    repo = '[boards.x]\naddress = "10.1.2.3"\nofline = true\n'
    with pytest.raises(BoardError, match=r"repo-boards\.toml.*ofline"):
        resolve("x", tmp_path, repo_text=repo)


def test_link_address_with_a_space_is_refused(tmp_path):
    text = '[boards.x]\naddress = "10.1.2.3"\nlink_address = "10.5.0.2 x"\n'
    with pytest.raises(BoardError, match="link_address"):
        resolve("x", tmp_path, boards_text=text)


def test_offline_must_be_true_or_false(tmp_path):
    with pytest.raises(BoardError, match="offline"):
        resolve("x", tmp_path, boards_text='[boards.x]\naddress = "h"\noffline = "yes"\n')


def test_boards_files_are_the_users_then_the_repos(tmp_path):
    assert boards_files({"XDG_CONFIG_HOME": "/x"}, tmp_path) == (
        Path("/x/sima-demo/boards.toml"),
        tmp_path / "boards.toml",
    )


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


ALIAS = {"hostname": "192.0.2.10", "user": "ann", "port": "2222"}


def test_an_ssh_host_takes_its_hostname_user_and_port_from_the_ssh_config(tmp_path):
    runner = ssh_config(ALIAS)
    board = resolve("devkit", tmp_path, runner=runner)
    # ssh goes to the name, so the rest of its config (keys, jumps) still applies; the page is
    # at the address ssh resolves it to.
    assert board == Board(host="devkit", user="ann", port=2222, hostname="192.0.2.10")
    assert (board.ssh_target, board.address) == ("ann@devkit", "192.0.2.10")
    assert runner.calls == [["ssh", "-G", "devkit"], ["ssh", "-F", "/dev/null", "-G", "devkit"]]


def test_a_host_the_ssh_config_does_not_name_keeps_sima_and_22(tmp_path):
    for name in ("192.0.2.10", "Devkit"):
        board = resolve(name, tmp_path)
        assert board == Board(host=name) and board.address == name


def test_the_user_and_port_given_win_over_the_ssh_config(tmp_path):
    board = resolve("bob@devkit:2200", tmp_path, runner=ssh_config(ALIAS))
    assert board == Board(host="devkit", user="bob", port=2200, hostname="192.0.2.10")


def test_a_named_boards_address_is_resolved_with_the_ssh_config_too(tmp_path):
    boards_text = '[boards.lab]\naddress = "devkit"\nport = 2300\n'
    board = resolve("lab", tmp_path, boards_text=boards_text, runner=ssh_config(ALIAS))
    assert board == Board(host="devkit", user="ann", port=2300, hostname="192.0.2.10", name="lab")


def test_the_pairing_is_used_as_it_is(tmp_path):
    runner = ssh_config(ALIAS)
    board = resolve(
        None, tmp_path, pairing_text="export DEVKIT_SYNC_DEVKIT_IP=10.0.0.5\n", runner=runner
    )
    assert board == Board(host="10.0.0.5") and runner.calls == []


def test_an_ssh_config_ssh_cannot_read_is_a_board_error(tmp_path):
    runner = ssh_config(fails="/home/me/.ssh/config: line 3: Bad configuration option: x\n")
    with pytest.raises(BoardError, match="ssh -G devkit failed .*Bad configuration option"):
        resolve("devkit", tmp_path, runner=runner)


@pytest.mark.parametrize(
    "configured",
    [{"hostname": "-oProxyCommand=x"}, {"hostname": "a;b"}, {"user": "-lroot"}, {"port": "0"}],
)
def test_what_the_ssh_config_says_is_checked_like_the_command_line(tmp_path, configured):
    with pytest.raises(BoardError, match="ssh's config for devkit"):
        resolve("devkit", tmp_path, runner=ssh_config(configured))


def test_check_board_checks_the_hostname():
    assert check_board(Board(host="devkit", hostname="192.0.2.10")).address == "192.0.2.10"
    with pytest.raises(BoardError):
        check_board(Board(host="devkit", hostname="-oProxyCommand=x"))
