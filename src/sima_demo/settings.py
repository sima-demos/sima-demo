"""A demo's settings: their kinds and checks, the checkout's `demo.local.toml`, and how the
sources combine (`resolve_settings`)."""

from __future__ import annotations

import math
import re
import tomllib
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from sima_demo.cli import UsageError

LOCAL_FILE = "demo.local.toml"
SETTINGS_ENV_PREFIX = "SIMA_DEMO_"
WHOLE_NUMBER = re.compile(r"[+-]?[0-9]+")


@dataclass(frozen=True)
class Setting:
    """One setting: its default, and what a value may be (all optional, all checked in this
    order): one of `choices`; a whole number (`kind=int`) or a number (`kind=float`) within
    `min` and `max`; accepted by `check`, which returns what is wrong or None."""

    default: str
    choices: tuple[str, ...] | None = None
    kind: type[int] | type[float] | None = None
    min: float | None = None
    max: float | None = None
    check: Callable[[str], str | None] | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.default, str):
            raise ValueError(f"a setting's default is text, not {self.default!r}")
        if self.kind not in (None, int, float):
            raise ValueError(f"a setting's kind is int or float, not {self.kind!r}")
        if self.kind is None and (self.min is not None or self.max is not None):
            raise ValueError("min and max need a kind (int or float)")

    def problem(self, value: str) -> str | None:
        """What is wrong with `value` (None when it is valid)."""
        if self.choices is not None and value not in self.choices:
            return f"not one of {', '.join(self.choices)}"
        if self.kind is not None and (problem := self._number_problem(value)):
            return problem
        return self.check(value) if self.check else None

    def _number_problem(self, value: str) -> str | None:
        if self.kind is int:
            if not WHOLE_NUMBER.fullmatch(value):
                return "not a whole number"
            number = int(value)
        else:
            try:
                number = float(value)
            except ValueError:
                return "not a number"
            if not math.isfinite(number):
                return "not a number"
        if self.min is not None and number < self.min:
            return f"below {self.min:g}"
        if self.max is not None and number > self.max:
            return f"above {self.max:g}"
        return None


@dataclass(frozen=True)
class LocalConfig:
    """What `demo.local.toml` holds: this machine's default setup, its setting values, and the
    demo's own tables (untouched)."""

    setup: str | None
    settings: dict[str, str]
    tables: dict[str, dict]


def load_local(checkout: Path) -> LocalConfig:
    """The checkout's `demo.local.toml` (an empty config without one). Setting values that are
    text or numbers become text; anything else in the file's own keys is a usage error."""
    path = checkout / LOCAL_FILE
    if not path.is_file():
        return LocalConfig(None, {}, {})
    try:
        with path.open("rb") as file:
            data = tomllib.load(file)
    except (tomllib.TOMLDecodeError, UnicodeDecodeError) as error:
        raise UsageError(f"{LOCAL_FILE} is not valid TOML: {error}") from error
    setup, settings, tables = None, {}, {}
    for key, value in data.items():
        if key == "setup":
            if not isinstance(value, str):
                raise UsageError(f"{LOCAL_FILE}: setup is not text")
            setup = value
        elif key == "settings":
            if not isinstance(value, dict):
                raise UsageError(f"{LOCAL_FILE}: settings is not a table")
            settings = {name: _text(name, item) for name, item in value.items()}
        elif isinstance(value, dict):
            tables[key] = value
        else:
            raise UsageError(
                f"{LOCAL_FILE}: unknown key {key} (the file has `setup`, the [settings] table "
                "and the demo's own tables)"
            )
    return LocalConfig(setup, settings, tables)


def _text(key: str, value: object) -> str:
    if isinstance(value, bool) or not isinstance(value, (str, int, float)):
        raise UsageError(f"{LOCAL_FILE}: {key} is not text or a number")
    return str(value)


def resolve_settings(
    specs: Mapping[str, Setting],
    removed: Mapping[str, str],
    *,
    local: LocalConfig,
    recorded: Mapping[str, str],
    environ: Mapping[str, str],
    given: Sequence[tuple[str, str]],
) -> dict[str, str]:
    """The settings of a run, lowest first: the defaults, the local file, the recorded values
    (those of settings that still exist, as they were valid when recorded), `SIMA_DEMO_<KEY>`
    and `--set`. Every value from the file, the environment and `--set` is checked."""
    values = {key: spec.default for key, spec in specs.items()}
    values.update(_checked(specs, removed, local.settings.items(), LOCAL_FILE))
    values.update({key: value for key, value in recorded.items() if key in specs})
    from_environ = [
        (name.removeprefix(SETTINGS_ENV_PREFIX).lower(), value)
        for name, value in environ.items()
        if name.startswith(SETTINGS_ENV_PREFIX)
    ]
    values.update(
        _checked(specs, removed, from_environ, lambda key: SETTINGS_ENV_PREFIX + key.upper())
    )
    values.update(_checked(specs, removed, given, "--set"))
    return values


def _checked(
    specs: Mapping[str, Setting],
    removed: Mapping[str, str],
    items: Iterable[tuple[str, str]],
    where: str | Callable[[str], str],
) -> dict[str, str]:
    """The `items` (key, value) that are valid settings; a usage error names where a bad one
    came from (`where`, or a function of the key)."""
    checked = {}
    for key, value in items:
        source = where if isinstance(where, str) else where(key)
        if key in removed:
            raise UsageError(f"{key} no longer exists: {removed[key]}; remove it from {source}")
        if key not in specs:
            known = ", ".join(sorted(specs)) or "none"
            raise UsageError(
                f"no such setting: {key} (from {source}; the demo's settings: {known})"
            )
        if problem := specs[key].problem(value):
            raise UsageError(f"bad value for {key}: {value!r} ({problem}), from {source}")
        checked[key] = value
    return checked
