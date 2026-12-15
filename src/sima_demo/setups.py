"""A demo's setups (`setups.toml`, committed in its repo) and which board each of its roles runs
on: `resolve_roles` combines `--setup`, `--board`, `demo.local.toml`'s setup and the file's
default."""

from __future__ import annotations

import tomllib
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from sima_demo.boards import Board, BoardError, check_address
from sima_demo.cli import UsageError
from sima_demo.settings import LOCAL_FILE

SETUPS_FILE = "setups.toml"
SETUP_KEYS = ("label", "host_address", "roles", "options")
FILE_KEYS = ("default", "setups")


@dataclass(frozen=True)
class Setup:
    """One setup: a board for each of the demo's roles (a board name or `user@host[:port]`), the
    host's address as the boards reach it (None: from the pairing or the board's route) and the
    demo's own options, which the library does not read."""

    name: str
    label: str
    host_address: str | None
    roles: dict[str, str]
    options: dict[str, str]


@dataclass(frozen=True)
class SetupsFile:
    default: str | None
    setups: dict[str, Setup]


@dataclass(frozen=True)
class Resolved:
    """The setup a run uses (None without one) and each role's board, in the demo's role order."""

    setup: Setup | None
    boards: dict[str, Board]


def _not_supported(key: str, where: str) -> UsageError:
    return UsageError(f"{SETUPS_FILE}: {where}{key} is not supported by this sima-demo version")


def load_setups(path: Path, roles: Sequence[str]) -> SetupsFile | None:
    """The setups file at `path` (None when there is none); each setup must map exactly `roles`.
    Anything else in it is a usage error naming the setup and the key."""
    try:
        with path.open("rb") as file:
            data = tomllib.load(file)
    except FileNotFoundError:
        return None
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError) as error:
        raise UsageError(f"{SETUPS_FILE} is not valid TOML: {error}") from error
    for key in data:
        if key not in FILE_KEYS:
            raise _not_supported(key, "")
    tables = data.get("setups", {})
    if not isinstance(tables, dict):
        raise UsageError(f"{SETUPS_FILE}: setups is not a table")
    setups = {name: _setup(name, table, roles) for name, table in tables.items()}
    default = data.get("default")
    if default is not None and (not isinstance(default, str) or default not in setups):
        raise UsageError(
            f"{SETUPS_FILE}: default {default} is not one of its setups: {_names(setups)}"
        )
    return SetupsFile(default, setups)


def _names(setups: dict[str, Setup]) -> str:
    return ", ".join(sorted(setups)) or "none"


def _setup(name: str, table: object, roles: Sequence[str]) -> Setup:
    where = f"{SETUPS_FILE}: setup {name}"
    if not isinstance(table, dict):
        raise UsageError(f"{where} is not a table")
    for key in table:
        if key not in SETUP_KEYS:
            raise _not_supported(key, f"setup {name}: ")
    label = table.get("label")
    if not isinstance(label, str) or not label:
        raise UsageError(f"{where} needs a label (text)")
    mapping = table.get("roles", {})
    if not isinstance(mapping, dict) or sorted(mapping) != sorted(roles):
        mapped = ", ".join(sorted(mapping)) if isinstance(mapping, dict) else "none"
        raise UsageError(
            f"{where} maps the roles {mapped or 'none'}, not the demo's: {', '.join(roles)}"
        )
    for role, board in mapping.items():
        if not isinstance(board, str) or not board:
            raise UsageError(f"{where}: role {role} is not a board name or user@host[:port]")
    options = table.get("options", {})
    if not isinstance(options, dict):
        raise UsageError(f"{where}: options is not a table")
    for option, value in options.items():
        if not isinstance(value, str):
            raise UsageError(f"{where}: option {option} is not text")
    return Setup(name, label, _host_address(table.get("host_address", ""), where), mapping, options)


def _host_address(value: object, where: str) -> str | None:
    """A setup's host address, checked since it ends up in commands and URLs; "" is None."""
    if not isinstance(value, str):
        raise UsageError(f"{where}: host_address is not text")
    if not value:
        return None
    try:
        return check_address(value, f"{where}: host_address")
    except BoardError as error:
        raise UsageError(str(error)) from error


def resolve_roles(
    roles: Sequence[str],
    *,
    setup_arg: str | None,
    board_args: Sequence[tuple[str | None, str]],
    local_setup: str | None,
    setups: SetupsFile | None,
    resolve: Callable[[str | None], Board],
) -> Resolved:
    """The setup and each role's board for a run. The setup is `--setup`, else `local_setup`
    (`demo.local.toml`'s), else the setups file's default, else none. A `--board` (`board_args`,
    a role-less one for a one-role demo) wins over the setup's board for its role. Without a
    setup, a one-role demo's role is `resolve(None)` (the pairing); a demo with several roles
    needs a `--board` for each. `resolve(text)` is the board a name or address stands for."""
    setup = _chosen_setup(setup_arg, local_setup, setups)
    given: dict[str, str] = {}
    for role, board in board_args:
        if role is None:
            if len(roles) != 1:
                raise UsageError(
                    f"--board {board}: the demo has the roles {', '.join(roles)}: --board "
                    f"ROLE={board} names the role"
                )
            role = roles[0]
        elif role not in roles:
            raise UsageError(
                f"--board {role}={board}: the demo has no role {role} (its roles: "
                f"{', '.join(roles)})"
            )
        if role in given:
            raise UsageError(f"--board gives the role {role} twice")
        given[role] = board
    boards = {}
    for role in roles:
        if role in given:
            boards[role] = resolve(given[role])
        elif setup is not None:
            boards[role] = resolve(setup.roles[role])
        elif len(roles) == 1:
            boards[role] = resolve(None)
        else:
            raise UsageError(
                f"no board for {role}: the demo has the roles {', '.join(roles)}; give "
                f"--setup NAME or --board {role}=BOARD"
            )
    return Resolved(setup, boards)


def _chosen_setup(
    setup_arg: str | None, local_setup: str | None, setups: SetupsFile | None
) -> Setup | None:
    if setup_arg is not None:
        name, where = setup_arg, "--setup"
    elif local_setup is not None:
        name, where = local_setup, LOCAL_FILE
    elif setups is not None and setups.default is not None:
        return setups.setups[setups.default]
    else:
        return None
    if setups is None:
        raise UsageError(f"{where} names the setup {name}, but the demo has no {SETUPS_FILE}")
    if name not in setups.setups:
        raise UsageError(f"no setup {name} (from {where}; the setups: {_names(setups.setups)})")
    return setups.setups[name]
