"""Which board a demo runs on: the SDK pairing, a named board or the command line's string."""

from __future__ import annotations

import re
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path

from sima_demo.safety import UnsafeDelete, check_delete_root

DEFAULT_USER = "sima"
DEFAULT_PORT = 22

PAIRING_IP = "DEVKIT_SYNC_DEVKIT_IP"
PAIRING_USER = "DEVKIT_SYNC_DEVKIT_USER"
PAIRING_PORT = "DEVKIT_SYNC_DEVKIT_PORT"
PAIRING_CONTAINER_HOST = "CONTAINER_HOST_IP"
PAIRING_NAMES = (PAIRING_IP, PAIRING_USER, PAIRING_PORT, PAIRING_CONTAINER_HOST)

# Users and hosts as ssh, rsync and scp pass them on without a shell or option parser misreading
# them: letters, digits, `.`, `_` and `-`, not starting with `-`.
SSH_WORD = re.compile(r"[A-Za-z0-9._][A-Za-z0-9._-]*")


class BoardError(Exception):
    """The board could not be determined; the message says what to do."""


@dataclass(frozen=True)
class Board:
    host: str
    user: str = DEFAULT_USER
    port: int = DEFAULT_PORT
    folder: str | None = None  # the board folder for a copy, when a named board sets one
    name: str | None = None

    @property
    def ssh_target(self) -> str:
        return f"{self.user}@{self.host}"


def default_boards_file(env: Mapping[str, str]) -> Path:
    config_home = env.get("XDG_CONFIG_HOME")
    base = Path(config_home) if config_home else Path.home() / ".config"
    return base / "sima-demo" / "boards.toml"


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
    where = f"{PAIRING_CONTAINER_HOST} in {pairing} or the environment"
    return _check_ssh_word(value, "address or host name", where)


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


def check_board(board: Board, where: str = "board") -> Board:
    """`board`, when its user, host and port pass the checks `resolve_board` makes.

    For a Board built elsewhere, such as from a saved record, before it reaches a command.
    """
    _check_ssh_word(board.host, "host", where)
    _check_ssh_word(board.user, "user", where)
    if isinstance(board.port, bool) or not isinstance(board.port, int):
        raise BoardError(f"{where}: {board.port!r} is not a port (1-65535)")
    _port(str(board.port), where)
    return board


def _parse_board_string(text: str, *, where: str, user: str, port: int) -> Board:
    user_part, at, host_part = text.rpartition("@")
    if at and not user_part:
        raise BoardError(f"{where}: {text!r} has no user before the '@'")
    host, colon, port_text = host_part.partition(":")
    if "[" in host_part or ":" in port_text:
        raise BoardError(f"{where}: {text!r}: IPv6 addresses are not supported yet, use a name")
    if colon:
        port = _port(port_text, where)
    if not host:
        raise BoardError(f"{where}: {text!r} has no host (expected user@host[:port] or host)")
    return Board(
        host=_check_ssh_word(host, "host", where),
        user=_check_ssh_word(user_part or user, "user", where),
        port=port,
    )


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


def _named_board(name: str, entry: object, boards_file: Path) -> Board:
    where = f"board {name!r} in {boards_file}"
    if not isinstance(entry, dict) or not isinstance(entry.get("address"), str):
        raise BoardError(f'{where} needs an address = "user@host"')
    board = _parse_board_string(entry["address"], where=where, user=DEFAULT_USER, port=DEFAULT_PORT)
    port = entry.get("port")
    if port is not None:
        board = replace(board, port=_port(str(port), where))
    folder = entry.get("folder")
    if folder is not None:
        if not isinstance(folder, str):
            raise BoardError(f"{where}: folder must be a path on the board, like /data/demos")
        try:
            folder = check_delete_root(folder, homes=())
        except UnsafeDelete as error:
            raise BoardError(f"{where}: folder {folder!r} cannot hold demos: {error}") from error
    return replace(board, folder=folder, name=name)


def resolve_board(
    arg: str | None, *, pairing: Path, boards_file: Path, env: Mapping[str, str]
) -> Board:
    """The board for `--board arg` (a name, `user@host[:port]` or `host`); None: the pairing."""
    if arg is None:
        values = _pairing_values(pairing, env)
        host = values.get(PAIRING_IP)
        if not host:
            raise BoardError(
                f"no board: {PAIRING_IP} is not set in {pairing} or the environment. Pair the "
                "SDK with the board, or pass --board <name | user@host[:port] | host>."
            )
        where = str(pairing)
        port = _port(values[PAIRING_PORT], where) if PAIRING_PORT in values else DEFAULT_PORT
        return Board(
            host=_check_ssh_word(host, "host", where),
            user=_check_ssh_word(values.get(PAIRING_USER, DEFAULT_USER), "user", where),
            port=port,
        )
    named = _named_boards(boards_file)
    if arg in named:
        return _named_board(arg, named[arg], boards_file)
    return _parse_board_string(arg, where="--board", user=DEFAULT_USER, port=DEFAULT_PORT)
