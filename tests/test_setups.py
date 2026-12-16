"""A demo's roles and its setups.toml: which board each role runs on."""

from pathlib import Path

import pytest

from sima_demo import Demo
from sima_demo.boards import Board
from sima_demo.cli import UsageError, parse
from sima_demo.setups import Setup, SetupsFile, load_setups, resolve_roles

PAIRED = Board(host="192.0.2.10")

SETUPS = """\
default = "devkit-all"

[setups.devkit-all]
label = "Modalix DevKit, the whole chain"
host_address = ""
roles = { stage0 = "devkit", stage1 = "devkit" }
options = { host_label = "Laptop" }

[setups.cards]
label = "Two PCIe cards"
host_address = "10.0.0.1"
roles = { stage0 = "pcie-card0", stage1 = "sima@10.0.0.3:2222" }
"""


def write(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "setups.toml"
    path.write_text(text)
    return path


def board_for(text: str | None) -> Board:
    """The resolver `resolve_roles` gets: the pairing for None, else a board named `text`."""
    return PAIRED if text is None else Board(host=text.rpartition("@")[2], name=text)


def resolve(roles, setups=None, *, setup_arg=None, boards=(), local_setup=None):
    return resolve_roles(
        roles,
        setup_arg=setup_arg,
        board_args=boards,
        local_setup=local_setup,
        setups=setups,
        resolve=board_for,
    )


def two_setups(tmp_path: Path) -> SetupsFile:
    return load_setups(write(tmp_path, SETUPS), ("stage0", "stage1"))


def test_load_setups_reads_every_setup(tmp_path: Path):
    setups = two_setups(tmp_path)
    assert setups.default == "devkit-all"
    assert setups.setups["devkit-all"] == Setup(
        name="devkit-all",
        label="Modalix DevKit, the whole chain",
        host_address=None,
        roles={"stage0": "devkit", "stage1": "devkit"},
        options={"host_label": "Laptop"},
    )
    assert setups.setups["cards"].host_address == "10.0.0.1"
    assert setups.setups["cards"].options == {}


def test_a_setups_host_address_may_be_ipv6(tmp_path: Path):
    text = '[setups.one]\nlabel = "x"\nhost_address = "fe80::1%eth0"\nroles = { board = "a" }\n'
    assert load_setups(write(tmp_path, text), ("board",)).setups["one"].host_address == (
        "fe80::1%eth0"
    )


def test_no_setups_file_is_none(tmp_path: Path):
    assert load_setups(tmp_path / "setups.toml", ("board",)) is None


def test_setup_must_map_every_role(tmp_path: Path):
    path = write(tmp_path, '[setups.one]\nlabel = "x"\nroles = { stage0 = "devkit" }\n')
    with pytest.raises(UsageError, match="setup one maps the roles stage0, not the demo's"):
        load_setups(path, ("stage0", "stage1"))
    extra = '[setups.one]\nlabel = "x"\nroles = { stage0 = "a", stage1 = "b", other = "c" }\n'
    with pytest.raises(UsageError, match="setup one maps the roles"):
        load_setups(write(tmp_path, extra), ("stage0", "stage1"))


@pytest.mark.parametrize("key", ["hosts", "links", "colour"])
def test_hosts_table_is_not_supported_yet(tmp_path: Path, key: str):
    path = write(
        tmp_path, f'[setups.one]\nlabel = "x"\nroles = {{ board = "devkit" }}\n{key} = {{}}\n'
    )
    with pytest.raises(UsageError, match=f"{key} .*not supported by this sima-demo version"):
        load_setups(path, ("board",))


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ('[setups.one]\nroles = { board = "a" }\n', "setup one needs a label"),
        ('[setups.one]\nlabel = 3\nroles = { board = "a" }\n', "setup one needs a label"),
        ('[setups.one]\nlabel = "x"\n', "setup one maps the roles"),
        ('[setups.one]\nlabel = "x"\nroles = { board = 3 }\n', "role board"),
        ('[setups.one]\nlabel = "x"\nroles = { board = "" }\n', "role board"),
        (
            '[setups.one]\nlabel = "x"\nroles = { board = "a" }\noptions = { n = 1 }\n',
            "option n is not text",
        ),
        (
            '[setups.one]\nlabel = "x"\nhost_address = "a b"\nroles = { board = "a" }\n',
            "host_address",
        ),
        ("setups = 3\n", "setups is not a table"),
        ("[setups]\none = 3\n", "setup one is not a table"),
        ("[setups\n", "not valid TOML"),
        ('other = "x"\n', "other .*not supported by this sima-demo version"),
    ],
)
def test_a_bad_setups_file_is_a_usage_error(tmp_path: Path, text: str, message: str):
    with pytest.raises(UsageError, match=message):
        load_setups(write(tmp_path, text), ("board",))


def test_default_names_a_setup(tmp_path: Path):
    path = write(tmp_path, 'default = "nope"\n' + SETUPS.split("\n", 1)[1])
    with pytest.raises(
        UsageError, match="default nope is not one of its setups: cards, devkit-all"
    ):
        load_setups(path, ("stage0", "stage1"))
    with pytest.raises(UsageError, match="default"):
        load_setups(write(tmp_path, "default = 3\n"), ("board",))


def test_setup_arg_beats_local_beats_default(tmp_path: Path):
    setups = two_setups(tmp_path)
    roles = ("stage0", "stage1")
    assert resolve(roles, setups).setup.name == "devkit-all"
    assert resolve(roles, setups, local_setup="cards").setup.name == "cards"
    chosen = resolve(roles, setups, setup_arg="devkit-all", local_setup="cards")
    assert chosen.setup.name == "devkit-all"
    assert chosen.boards == {"stage0": board_for("devkit"), "stage1": board_for("devkit")}
    with pytest.raises(UsageError, match="no setup nope.*cards, devkit-all"):
        resolve(roles, setups, setup_arg="nope")
    with pytest.raises(UsageError, match="no setup gone.*cards, devkit-all"):
        resolve(roles, setups, local_setup="gone")


def test_a_setup_without_a_setups_file_is_a_usage_error():
    with pytest.raises(UsageError, match="--setup .*no setups.toml"):
        resolve(("board",), setup_arg="devkit-all")
    with pytest.raises(UsageError, match="demo.local.toml .*no setups.toml"):
        resolve(("board",), local_setup="devkit-all")


def test_board_arg_overrides_the_setups_mapping(tmp_path: Path):
    resolved = resolve(
        ("stage0", "stage1"), two_setups(tmp_path), setup_arg="cards", boards=[("stage1", "lab")]
    )
    assert resolved.setup.name == "cards"
    assert resolved.boards == {"stage0": board_for("pcie-card0"), "stage1": board_for("lab")}
    assert list(resolved.boards) == ["stage0", "stage1"]


def test_board_arg_of_an_unknown_role_is_a_usage_error(tmp_path: Path):
    with pytest.raises(UsageError, match="--board stage9=lab: the demo has no role stage9"):
        resolve(("stage0", "stage1"), two_setups(tmp_path), boards=[("stage9", "lab")])


def test_a_role_given_twice_is_a_usage_error():
    with pytest.raises(UsageError, match="--board gives the role board twice"):
        resolve(("board",), boards=[(None, "a"), ("board", "b")])


def test_role_less_board_needs_one_role(tmp_path: Path):
    assert resolve(("board",), boards=[(None, "lab")]).boards == {"board": board_for("lab")}
    with pytest.raises(UsageError, match="the demo has the roles stage0, stage1: --board ROLE="):
        resolve(("stage0", "stage1"), two_setups(tmp_path), boards=[(None, "lab")])


def test_one_role_without_setup_uses_the_pairing():
    assert resolve(("board",)) == resolve(("board",), SetupsFile(None, {}))
    resolved = resolve(("board",))
    assert resolved.setup is None and resolved.boards == {"board": PAIRED}


def test_two_roles_without_setup_need_both_boards():
    with pytest.raises(UsageError, match="no board for stage1: .*--setup NAME or --board stage1="):
        resolve(("stage0", "stage1"), boards=[("stage0", "a")])
    both = resolve(("stage0", "stage1"), boards=[("stage1", "b"), ("stage0", "a")])
    assert both.boards == {"stage0": board_for("a"), "stage1": board_for("b")}
    assert list(both.boards) == ["stage0", "stage1"]


@pytest.mark.parametrize(
    ("arg", "expected"),
    [
        ("sima@192.0.2.10:2222", (None, "sima@192.0.2.10:2222")),
        ("lab", (None, "lab")),
        ("stage1=sima@192.0.2.10", ("stage1", "sima@192.0.2.10")),
        ("stage1=lab=x", ("stage1", "lab=x")),
        ("user@host=x", (None, "user@host=x")),
        ("Stage=lab", (None, "Stage=lab")),
    ],
)
def test_board_arg_user_at_host_is_not_split_as_a_role(arg: str, expected):
    assert parse(["up", "--board", arg]).boards == (expected,)


def test_board_may_repeat_and_setup_is_taken_by_setup_and_up():
    args = parse(["setup", "--setup", "cards", "--board", "a=x", "--board=b=y"])
    assert (args.setup, args.boards) == ("cards", (("a", "x"), ("b", "y")))
    assert parse(["up", "--setup=cards"]).setup == "cards"
    for verb in ("down", "status", "logs"):
        with pytest.raises(UsageError, match=f"{verb} takes no --setup"):
            parse([verb, "--setup", "cards"])
    with pytest.raises(UsageError, match="--board stage0= names no board"):
        parse(["up", "--board", "stage0="])


def test_a_demos_roles_are_role_names_given_once():
    assert Demo("d", "app", steps=[]).roles == ("board",)
    assert Demo("d", "app", steps=[], roles=["stage0", "stage1"]).roles == ("stage0", "stage1")
    for roles in [("a", "a"), ("Stage",), ("host",), ("a-b",), (), "board"]:
        with pytest.raises(ValueError):
            Demo("d", "app", steps=[], roles=roles)
