"""Which board a demo runs on: the SDK pairing, a named board or the command line's string."""

from __future__ import annotations

import ipaddress
import re
import tomllib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING

from sima_demo.safety import UnsafeDelete, check_delete_root

if TYPE_CHECKING:
    from sima_demo.remote import Runner

DEFAULT_USER = "sima"
DEFAULT_PORT = 22

REPO_BOARDS = "boards.toml"  # a demo's own boards file, in its checkout
BOARD_KEYS = ("address", "port", "folder", "offline", "link_address")

PAIRING_IP = "DEVKIT_SYNC_DEVKIT_IP"
PAIRING_USER = "DEVKIT_SYNC_DEVKIT_USER"
PAIRING_PORT = "DEVKIT_SYNC_DEVKIT_PORT"
PAIRING_CONTAINER_HOST = "CONTAINER_HOST_IP"
PAIRING_NAMES = (PAIRING_IP, PAIRING_USER, PAIRING_PORT, PAIRING_CONTAINER_HOST)

# Users and hosts as ssh, rsync and scp pass them on without a shell or option parser misreading
# them: letters, digits, `.`, `_` and `-`, not starting with `-`.
SSH_WORD = re.compile(r"[A-Za-z0-9._][A-Za-z0-9._-]*")
# An IPv6 address's scope id (`fe80::2%eth0`): an interface name or number.
SCOPE_ID = re.compile(r"[A-Za-z0-9._-]+")
HOST_RULE = (
    "letters, digits, '.', '_' and '-' only, not starting with '-'; "
    "or an IPv6 address without brackets"
)
SSH_CONFIG_KEYS = ("hostname", "user", "port")  # what `ssh -G` says that a board takes


class BoardError(Exception):
    """The board could not be determined; the message says what to do."""


@dataclass(frozen=True)
class Board:
    host: str  # as ssh is given it: an address, or a name its config may resolve
    user: str = DEFAULT_USER
    port: int = DEFAULT_PORT
    folder: str | None = None  # the board folder for a copy, when a named board sets one
    name: str | None = None
    hostname: str | None = None  # the ssh config's HostName for `host`, when it has another
    offline: bool = False  # the board has no internet: downloads are staged from the host
    link_address: str | None = None  # where other machines reach it for data, when not `address`

    @property
    def ssh_target(self) -> str:
        """`user@host` as ssh takes it: an IPv6 host bare, its port given apart (`-p`)."""
        return f"{self.user}@{self.host}"

    @property
    def rsync_target(self) -> str:
        """`user@host` before a `:` (rsync's `:path`, a message's `:port`): an IPv6 host in
        brackets."""
        return f"{self.user}@{rsync_host(self.host)}"

    @property
    def address(self) -> str:
        """The board's address for anything but ssh (its page): `host` as ssh resolves it."""
        return self.hostname or self.host

    @property
    def data_address(self) -> str:
        """The address other machines use for data traffic with the board."""
        return self.link_address or self.address


def _is_ipv6(address: str) -> bool:
    """Whether `address` is an IPv6 literal without brackets, with an optional scope id of
    letters, digits, `.`, `_` and `-`."""
    literal, percent, scope = address.partition("%")
    if percent and not SCOPE_ID.fullmatch(scope):
        return False
    try:
        ipaddress.IPv6Address(literal)
    except ValueError:
        return False
    return True


def without_scope_id(address: str) -> str:
    """`address` as a certificate names it: an IPv6 address without its scope id (`fe80::2%eth0`
    is `fe80::2`), anything else as it is. The scope only picks the interface the connection
    goes out on."""
    literal, percent, _ = address.partition("%")
    return literal if percent and ":" in literal else address


def url_host(address: str) -> str:
    """`address` as a URL's host: an IPv6 literal in brackets, its scope id's `%` as `%25`
    (RFC 6874), anything else as it is."""
    return f"[{address.replace('%', '%25')}]" if _is_ipv6(address) else address


def rsync_host(address: str) -> str:
    """`address` before a `:` that follows it (rsync's `host:path`, a message's `host:port`): an
    IPv6 literal in brackets, its scope id as it is, anything else as it is."""
    return f"[{address}]" if _is_ipv6(address) else address


def same_address(one: str, other: str) -> bool:
    """Whether two hosts or addresses are the same: IP addresses compared as addresses
    (`2001:DB8::7` is `2001:db8::7`; a scope id as written), anything else as written."""
    return _address_key(one) == _address_key(other)


def _address_key(address: str) -> object:
    try:
        return ipaddress.ip_address(address)
    except ValueError:
        return address


def describe(board: Board) -> str:
    """The board as messages and logs name it: its name and ssh target, or the target alone."""
    target = f"{board.rsync_target}:{board.port}"
    return f"{board.name} ({target})" if board.name else target


def default_boards_file(env: Mapping[str, str]) -> Path:
    config_home = env.get("XDG_CONFIG_HOME")
    base = Path(config_home) if config_home else Path.home() / ".config"
    return base / "sima-demo" / "boards.toml"


def boards_files(env: Mapping[str, str], checkout: Path) -> tuple[Path, Path]:
    """The boards files in the order they are read: the user's, then the demo's own."""
    return default_boards_file(env), checkout / REPO_BOARDS


def _unquote(value: str) -> str:
    if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
        return value[1:-1]
    return value


def read_pairing(path: Path) -> dict[str, str]:
    """The SDK pairing file's values, read as `export NAME=value` lines and never executed."""
    try:
        text = path.read_text()
    except OSError:
        return {}
    except UnicodeDecodeError as error:
        raise BoardError(f"cannot read the pairing file {path}: {error}") from error
    values: dict[str, str] = {}
    for line in text.splitlines():
        name, separator, value = line.strip().removeprefix("export ").partition("=")
        if separator and line.strip().startswith("export ") and name in PAIRING_NAMES:
            values[name] = _unquote(value.strip())
    return values


def _pairing_values(pairing: Path, env: Mapping[str, str]) -> dict[str, str]:
    """Each pairing name from the file, else from the environment; empty values count as unset."""
    values = {name: env[name] for name in PAIRING_NAMES if env.get(name)}
    values.update({name: value for name, value in read_pairing(pairing).items() if value})
    return values


def container_host_ip(pairing: Path, env: Mapping[str, str]) -> str | None:
    """The host's address as the board reaches it; it ends up in commands, so it is checked."""
    value = _pairing_values(pairing, env).get(PAIRING_CONTAINER_HOST)
    if value is None:
        return None
    return check_address(value, f"{PAIRING_CONTAINER_HOST} in {pairing} or the environment")


def check_address(value: str, where: str) -> str:
    """`value`, when it is a host name, an IPv4 address or an IPv6 address without brackets
    (`url_host` and `rsync_host` put it in a URL or before a `:`); commands can carry it as it
    is."""
    return _check_host(value, "address or host name", where)


def _port(text: str, where: str) -> int:
    if text.isascii() and text.isdigit() and 0 < int(text) < 65536:
        return int(text)
    raise BoardError(f"{where}: {text!r} is not a port (1-65535)")


def _check_ssh_word(value: str, what: str, where: str) -> str:
    if not SSH_WORD.fullmatch(value):
        raise BoardError(
            f"{where}: {value!r} is not a valid {what} "
            "(letters, digits, '.', '_' and '-' only, not starting with '-')"
        )
    return value


def _check_host(value: str, what: str, where: str) -> str:
    """`value`, when it is a host name or address ssh, rsync and scp take as it is: an ssh word
    or an IPv6 address without brackets."""
    if not (SSH_WORD.fullmatch(value) or _is_ipv6(value)):
        raise BoardError(f"{where}: {value!r} is not a valid {what} ({HOST_RULE})")
    return value


def check_board(board: Board, where: str = "board") -> Board:
    """`board`, when its user, host and port pass the checks `resolve_board` makes.

    For a Board built elsewhere, such as from a saved record, before it reaches a command.
    """
    _check_host(board.host, "host", where)
    _check_ssh_word(board.user, "user", where)
    if board.hostname is not None:
        _check_host(board.hostname, "host", where)
    if board.link_address is not None:
        check_address(board.link_address, f"{where}: link_address")
    if not isinstance(board.offline, bool):
        raise BoardError(f"{where}: offline must be true or false")
    if isinstance(board.port, bool) or not isinstance(board.port, int):
        raise BoardError(f"{where}: {board.port!r} is not a port (1-65535)")
    _port(str(board.port), where)
    return board


def _split_host_port(text: str, host_part: str, where: str) -> tuple[str, str, str]:
    """`host_part` of a board string as (host, ":" or "", port text): `[IPv6]:port` and `[IPv6]`
    in brackets, a bare IPv6 address (more than one `:`) without a port, else `host[:port]`."""
    if "[" in host_part:
        address, bracket, rest = host_part.removeprefix("[").partition("]")
        if not (host_part.startswith("[") and bracket and _is_ipv6(address)) or (
            rest and not rest.startswith(":")
        ):
            raise BoardError(
                f"{where}: {text!r}: brackets hold an IPv6 address, as in sima@[2001:db8::7]:2222"
            )
        return address, rest[:1], rest[1:]
    if host_part.count(":") > 1:
        if not _is_ipv6(host_part):
            raise BoardError(
                f"{where}: {text!r} is not a valid board (expected user@host[:port], "
                "user@IPv6-address or user@[IPv6-address]:port)"
            )
        return host_part, "", ""
    return host_part.partition(":")


def _parse_board_string(text: str, *, where: str) -> tuple[str, str | None, int | None]:
    """The host, user and port in `user@host[:port]`, `user@[IPv6]:port` or `host`, the user
    and the port optional; None for what it leaves out. A bare IPv6 address takes no `:port`."""
    user_part, at, host_part = text.rpartition("@")
    if at and not user_part:
        raise BoardError(f"{where}: {text!r} has no user before the '@'")
    host, colon, port_text = _split_host_port(text, host_part, where)
    port = _port(port_text, where) if colon else None
    if not host:
        raise BoardError(f"{where}: {text!r} has no host (expected user@host[:port] or host)")
    host = _check_host(host, "host", where)
    user = _check_ssh_word(user_part, "user", where) if user_part else None
    return host, user, port


def _ssh_says(host: str, options: list[str], runner: Runner) -> dict[str, str]:
    """`ssh -G host`'s hostname, user and port (with `options` before `-G`)."""
    argv = ["ssh", *options, "-G", host]
    result = runner(argv)
    if result.returncode != 0:
        lines = [line.strip() for line in result.stderr.splitlines() if line.strip()]
        why = f": {lines[-1]}" if lines else ""
        raise BoardError(f"{' '.join(argv)} failed with exit status {result.returncode}{why}")
    said = {}
    for line in result.stdout.splitlines():
        key, _, value = line.partition(" ")
        if key in SSH_CONFIG_KEYS:
            said[key] = value.strip()
    return said


def _ssh_config(host: str, runner: Runner) -> dict[str, str]:
    """The hostname, user and port the host's ssh config sets for `host`: what `ssh -G` says
    where it differs from its answer without a config (`-F /dev/null`), which is `host` itself,
    the local user and 22."""
    configured = _ssh_says(host, [], runner)
    plain = _ssh_says(host, ["-F", "/dev/null"], runner)
    return {key: value for key, value in configured.items() if plain.get(key) != value}


def _board_from_string(text: str, *, where: str, runner: Runner, port: int | None = None) -> Board:
    """The board `text` names (`user@host[:port]` or `host`), as ssh reaches it: a user or port
    not given (`port` wins over one in `text`) is the ssh config's for the host, else sima and
    22; the config's HostName becomes the board's `hostname`. ssh keeps getting `host`, so the
    rest of its config for it (keys, jumps) still applies."""
    host, user, written_port = _parse_board_string(text, where=where)
    config = _ssh_config(host, runner)
    from_config = f"{where}: ssh's config for {host}"
    if port is None:
        port = written_port
    if port is None:
        port = _port(config["port"], from_config) if "port" in config else DEFAULT_PORT
    if user is None:
        user = _check_ssh_word(config.get("user", DEFAULT_USER), "user", from_config)
    hostname = config.get("hostname")
    if hostname is not None:
        hostname = _check_host(hostname, "host", from_config)
    return Board(host=host, user=user, port=port, hostname=hostname)


def _named_boards(boards_file: Path) -> dict[str, dict]:
    try:
        with boards_file.open("rb") as file:
            data = tomllib.load(file)
    except FileNotFoundError:
        return {}
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError) as error:
        raise BoardError(f"cannot read the boards file {boards_file}: {error}") from error
    boards = data.get("boards", {})
    return boards if isinstance(boards, dict) else {}


def _named_board(name: str, entry: object, boards_file: Path, runner: Runner) -> Board:
    where = f"board {name!r} in {boards_file}"
    if not isinstance(entry, dict) or not isinstance(entry.get("address"), str):
        raise BoardError(f'{where} needs an address = "user@host"')
    port = entry.get("port")
    port = None if port is None else _port(str(port), where)
    board = _board_from_string(entry["address"], where=where, runner=runner, port=port)
    folder = entry.get("folder")
    if folder is not None:
        if not isinstance(folder, str):
            raise BoardError(f"{where}: folder must be a path on the board, like /data/demos")
        try:
            folder = check_delete_root(folder, homes=())
        except UnsafeDelete as error:
            raise BoardError(f"{where}: folder {folder!r} cannot hold demos: {error}") from error
    unknown = sorted(set(entry) - set(BOARD_KEYS))
    if unknown:
        raise BoardError(
            f"{where}: unknown key {', '.join(map(repr, unknown))} "
            f"(a board takes {', '.join(BOARD_KEYS)})"
        )
    offline = entry.get("offline", False)
    if not isinstance(offline, bool):
        raise BoardError(f"{where}: offline must be true or false")
    link = entry.get("link_address")
    if link is not None:
        if not isinstance(link, str):
            raise BoardError(f"{where}: link_address must be an address or host name")
        link = check_address(link, f"{where}: link_address")
    return replace(board, folder=folder, name=name, offline=offline, link_address=link)


def paired_board(pairing: Path, env: Mapping[str, str]) -> Board | None:
    """The board the SDK is paired with, None when it is paired with none. The pairing names its
    address, user and port, so the ssh config is not asked."""
    values = _pairing_values(pairing, env)
    host = values.get(PAIRING_IP)
    if not host:
        return None
    where = str(pairing)
    port = _port(values[PAIRING_PORT], where) if PAIRING_PORT in values else DEFAULT_PORT
    return Board(
        host=_check_host(host, "host", where),
        user=_check_ssh_word(values.get(PAIRING_USER, DEFAULT_USER), "user", where),
        port=port,
    )


def resolve_board(
    arg: str | None,
    *,
    pairing: Path,
    boards_files: Sequence[Path],
    env: Mapping[str, str],
    runner: Runner,
) -> Board:
    """The board for `--board arg` (a name, `user@host[:port]` or `host`); None: the pairing.
    A name is looked up in `boards_files` in order; the first file naming it wins.
    `runner` runs `ssh -G` for a board named by its host."""
    if arg is None:
        board = paired_board(pairing, env)
        if board is None:
            raise BoardError(
                f"no board: {PAIRING_IP} is not set in {pairing} or the environment. Pair the "
                "SDK with the board, or pass --board <name | user@host[:port] | host>."
            )
        return board
    for boards_file in boards_files:
        named = _named_boards(boards_file)
        if arg in named:
            return _named_board(arg, named[arg], boards_file, runner)
    return _board_from_string(arg, where="--board", runner=runner)
