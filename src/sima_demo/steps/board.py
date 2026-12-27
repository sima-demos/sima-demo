"""Ready-made steps for the board: it answers, it can reach the checkout, it has the right Neat.

None of them changes the board's Python environment; only `checkout` has a fix, which makes the
demo's board folder when the board gets a copy of the checkout.
"""

from __future__ import annotations

import ipaddress
import re
import shlex
from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING

from sima_demo.boards import BoardError, describe
from sima_demo.context import demo_code
from sima_demo.keys import FLAG, install_key
from sima_demo.remote import (
    board_folder_state,
    check_python,
    make_board_folder,
    shell_python,
)
from sima_demo.steps import Problem, ReportOnly, StepFailed, own_identity

if TYPE_CHECKING:
    from sima_demo.context import Context

VERSION = re.compile(r"[A-Za-z0-9][A-Za-z0-9.+-]*")
DEB_VERSION = re.compile(r"[A-Za-z0-9][A-Za-z0-9.+~:-]*")
DATE = re.compile(r"\d{4}-\d{2}-\d{2}")
DEB_NAME = re.compile(r"[a-z0-9][a-z0-9+.-]+")
BUILDINFO = "/etc/buildinfo"
STRIP_QUOTES = shlex.quote("'\"")  # tr's set: both quote characters


class _Pairing:
    """The board answers over ssh. Setup fixes it only with `--install-key-with-default-login`:
    it logs in once with the factory login and installs this machine's key (`keys.py`)."""

    name = "pairing"
    readme = "Pairing"
    gate = True
    fixable = False
    answers_the_board = True  # its fix makes a board that did not answer answer

    def __init__(self, name: str | None, readme: str | None):
        self.name, self.readme = own_identity(self.name, self.readme, name, readme)

    def fixable_for(self, ctx: Context) -> bool:
        return ctx.install_key

    def check(self, ctx: Context) -> Problem | None:
        if ctx.remote.answers():
            return None
        return Problem(
            f"the board does not answer at {describe(ctx.board)}: pair the SDK "
            "with it (sima-cli sdk setup --devkit <address>), name another board with --board, "
            f"or install this machine's key with its factory login ({FLAG})",
            self.readme,
        )

    def fix(self, ctx: Context) -> None:
        install_key(ctx)


def pairing(*, name: str | None = None, readme: str | None = None):
    """The board answers over ssh. `name` and `readme` (default `pairing` and `Pairing`) name the
    step and the README section its problems point to."""
    return _Pairing(name, readme)


class _Checkout:
    name = "checkout"
    readme = "Checkout"
    fixable = True

    def __init__(self, name: str | None, readme: str | None):
        self.name, self.readme = own_identity(self.name, self.readme, name, readme)

    def check(self, ctx: Context) -> Problem | None:
        try:
            if ctx.mode == "nfs":
                return None
            folder = ctx.layout.root
            state = board_folder_state(ctx.remote, folder)
        except BoardError as error:
            return Problem(str(error), self.readme)
        if state == "ready":
            return None
        if ctx.mode == "copy":
            what = (
                f"the board does not see this checkout, and the folder it is copied to, {folder},"
            )
        else:
            what = f"the demo's board folder, {folder},"
        if state == "missing":
            return Problem(f"{what} does not exist yet", self.readme)
        return Problem(
            f"{what} is not a folder this user can write to (or a symlink, or inside one): set "
            "another folder for this board in the boards file",
            self.readme,
        )

    def fix(self, ctx: Context) -> None:
        if ctx.mode != "nfs":
            make_board_folder(ctx.remote, ctx.layout.root)

    def detail(self, ctx: Context) -> str:
        if ctx.mode == "nfs":
            return "nfs"
        if ctx.mode == "copy":
            return f"copy to {ctx.layout.root}"
        return f"not on the board, folder {ctx.layout.root}"


def checkout(*, name: str | None = None, readme: str | None = None):
    """The board runs the checkout: it sees it at the host's path (nfs), or up copies it into the
    demo's board folder (copy), which this step's fix makes; for a demo without its checkout on
    the board (none) the fix makes that folder alone. It never copies anything itself. `name` and
    `readme` (default `checkout` and `Checkout`) name the step and the README section its problems
    point to."""
    return _Checkout(name, readme)


def _min_free(min_free_mb: int | Mapping[str, int] | None, free_path: str) -> dict[str, int]:
    """The folders to check and the megabytes each needs: `{free_path: n}` for a number."""
    if min_free_mb is None:
        return {}
    if isinstance(min_free_mb, Mapping):
        if free_path != "/":
            raise ValueError("free_path names one folder: with min_free_mb as a mapping, leave it")
        if not min_free_mb:
            raise ValueError("min_free_mb names no folder")
        wanted = dict(min_free_mb)
    else:
        wanted = {free_path: min_free_mb}
    for path, megabytes in wanted.items():
        if not isinstance(path, str) or not path.startswith("/"):
            raise ValueError(f"{path!r} is not an absolute path on the board")
        if isinstance(megabytes, bool) or not isinstance(megabytes, int) or megabytes < 0:
            raise ValueError(f"{megabytes!r} is not a number of megabytes")
    return wanted


def _addresses(addresses: object) -> tuple[str, ...]:
    """`addresses` as normalized IP address texts, or ValueError."""
    if isinstance(addresses, str) or not isinstance(addresses, Sequence):
        raise ValueError(f"addresses is a list of IP addresses, not {addresses!r}")
    found = []
    for address in addresses:
        try:
            if not isinstance(address, str):
                raise ValueError
            found.append(str(ipaddress.ip_address(address)))
        except ValueError as error:
            raise ValueError(f"{address!r} is not an IP address") from error
    return tuple(found)


def _wanted(value: str, what: str, pattern: re.Pattern = VERSION) -> str:
    if not isinstance(value, str) or not pattern.fullmatch(value):
        raise ValueError(f"{value!r} is not {what}")
    return value


def deb_name(name: str) -> str:
    """`name`, when it is a Debian package name (`DEB_NAME`), which a shell takes as it is."""
    if not isinstance(name, str) or not DEB_NAME.fullmatch(name):
        raise ValueError(f"{name!r} is not a Debian package name")
    return name


def deb_version(version: str) -> str:
    """`version`, when it is a Debian package version (`DEB_VERSION`)."""
    return _wanted(version, "a package version", DEB_VERSION)


def deb_versions_command(names: Sequence[str]) -> str:
    """A board command that prints `deb:<name>=<version>` for each of the packages `names`
    (checked with `deb_name`) that is installed: `dpkg-query`'s second status letter is `i`, so
    a held package (`hi`) counts too."""
    listed = " ".join(shlex.quote(deb_name(name)) for name in names)
    return (
        f"for p in {listed}; do "
        "v=$(dpkg-query -W -f='${db:Status-Abbrev} ${Version}\\n' \"$p\" 2>/dev/null "
        "| awk 'substr($1, 2, 1) == \"i\" {print $2; exit}'); "
        'if [ -n "$v" ]; then echo "deb:$p=$v"; fi; done'
    )


def key_values(text: str) -> dict[str, str]:
    """The `key=value` lines of a board command's output, stripped; other lines left out."""
    found = {}
    for line in text.splitlines():
        key, separator, value = line.partition("=")
        if separator:
            found[key.strip()] = value.strip()
    return found


class _Baseline(ReportOnly):
    name = "baseline"
    readme = "Board"
    gate = True
    buildinfo = BUILDINFO  # a seam for tests

    def __init__(
        self,
        *,
        release: str | None,
        python: str | None,
        neat: Sequence[str] | None,
        neat_python: str | None,
        debs: Mapping[str, str] | None,
        present_debs: Sequence[str],
        min_free_mb: int | Mapping[str, int] | None,
        free_path: str,
        clock_floor: str | None,
        role: str | None,
        addresses: Sequence[str] | Callable[[Context], Sequence[str]] = (),
        name: str | None = None,
        readme: str | None = None,
    ):
        self.name, self.readme = own_identity(self.name, self.readme, name, readme)
        self.release = None if release is None else _wanted(release, "a firmware release")
        # not `self.python`: on `neat()` that is the Python's path, as 0.2's step had it
        self.python_version = None if python is None else _wanted(python, "a Python version")
        if isinstance(neat, str):
            raise ValueError("neat is a list of accepted versions, not a string")
        self.neat = None if neat is None else tuple(_wanted(v, "a Neat version") for v in neat)
        if self.neat == ():
            raise ValueError("neat names no accepted version")
        self.neat_python = None if neat_python is None else check_python(neat_python)
        self.debs = {deb_name(name): deb_version(version) for name, version in (debs or {}).items()}
        self.present_debs = tuple(deb_name(name) for name in present_debs if name not in self.debs)
        if not isinstance(free_path, str) or not free_path.startswith("/"):
            raise ValueError(f"{free_path!r} is not an absolute path on the board")
        self.free_path = free_path
        self.min_free_mb = min_free_mb
        self.min_free = _min_free(min_free_mb, free_path)
        self.addresses = addresses if callable(addresses) else _addresses(addresses)
        if clock_floor is not None and not DATE.fullmatch(clock_floor):
            raise ValueError(f"{clock_floor!r} is not a date (YYYY-MM-DD)")
        self.clock_floor = clock_floor
        self.role = role

    def _command(self, ctx: Context) -> str:
        """The one board command: it prints a `key=value` line for each fact asked for."""
        parts = []
        if self.release is not None:
            parts.append(
                "echo \"release=$(sed -n 's/^DISTRO_VERSION[[:space:]]*=[[:space:]]*//p' "
                f'{shlex.quote(self.buildinfo)} 2>/dev/null | head -n 1 | tr -d {STRIP_QUOTES})"'
            )
        if self.python_version is not None or self.neat is not None:
            python = shell_python(self.neat_python or ctx.python)
        if self.python_version is not None:
            parts.append(
                f"{python} -c 'import sys; print(\"python=%d.%d\" % sys.version_info[:2])' "
                "2>/dev/null"
            )
        if self.neat is not None:
            parts.append(
                f"{python} -c 'import pyneat; print(\"neat=\" + pyneat.__version__)' 2>/dev/null"
            )
        names = [*self.debs, *self.present_debs]
        if names:
            parts.append(deb_versions_command(names))
        for index, path in enumerate(self.min_free):
            parts.append(
                f'echo "free_mb.{index}=$(df -Pm {shlex.quote(path)} 2>/dev/null '
                "| awk 'NR==2 {print $(NF-2)}')\""
            )
        if callable(self.addresses) or self.addresses:
            parts.append(
                'ip -o addr show 2>/dev/null | awk \'{split($4, a, "/"); print "addr:" a[1] "=1"}\''
            )
        if self.clock_floor is not None:
            parts.append('echo "clock=$(date +%F)"')
        return "; ".join(parts)

    def _mismatches(self, facts: dict[str, str]) -> list[str]:
        found = []
        if self.release is not None and facts.get("release") != self.release:
            found.append(f"firmware {facts.get('release') or 'unknown'}, wanted {self.release}")
        if self.python_version is not None and facts.get("python") != self.python_version:
            found.append(f"python {facts.get('python') or 'unknown'}, wanted {self.python_version}")
        if self.neat is not None and facts.get("neat") not in self.neat:
            found.append(
                f"pyneat {facts.get('neat') or 'not installed'}, "
                f"wanted one of {', '.join(self.neat)}"
            )
        for name in self.present_debs:
            if not facts.get(f"deb:{name}"):
                found.append(f"{name} not installed")
        for name, wanted in self.debs.items():
            have = facts.get(f"deb:{name}")
            if have != wanted:
                found.append(f"{name} {have or 'not installed'}, wanted {wanted}")
        for index, (path, wanted) in enumerate(self.min_free.items()):
            free = facts.get(f"free_mb.{index}", "")
            if not free.isdigit():
                found.append(f"free space on {path} unknown, wanted {wanted} MB")
            elif int(free) < wanted:
                found.append(f"{free} MB free on {path}, wanted at least {wanted}")
        if self.clock_floor is not None:
            clock = facts.get("clock", "")
            if not DATE.fullmatch(clock):
                found.append(f"clock unknown, wanted {self.clock_floor} or later")
            elif clock < self.clock_floor:
                found.append(f"clock {clock}, wanted {self.clock_floor} or later")
        return found

    def _facts(self, ctx: Context) -> dict[str, str]:
        command = self._command(ctx)
        if not command:
            return {}
        return key_values(ctx.remote.run(command, check=False).stdout)

    def _wanted_addresses(self, ctx: Context) -> tuple[str, ...]:
        if not callable(self.addresses):
            return self.addresses
        with demo_code("addresses of baseline"):
            given = self.addresses(ctx)
        try:
            return _addresses(given)
        except ValueError as error:
            raise StepFailed(f"the demo's addresses of baseline: {error}") from error

    def _missing_addresses(
        self, facts: dict[str, str], wanted: Sequence[str], ctx: Context
    ) -> list[str]:
        has = set()
        for key in facts:
            if key.startswith("addr:"):
                try:
                    has.add(str(ipaddress.ip_address(key[5:])))
                except ValueError:
                    pass
        return [
            f"the board {describe(ctx.board)} has no address {address}: give the board that "
            "address (or change the address the demo expects)"
            for address in wanted
            if address not in has
        ]

    def check(self, ctx: Context) -> Problem | None:
        wanted = self._wanted_addresses(ctx)  # before the board is asked: it picks the command
        facts = self._facts(ctx)
        found = self._mismatches(facts) + self._missing_addresses(facts, wanted, ctx)
        return Problem("; ".join(found), self.readme) if found else None


def baseline(
    *,
    release: str | None = None,
    python: str | None = None,
    neat: Sequence[str] | None = None,
    neat_python: str | None = None,
    debs: Mapping[str, str] | None = None,
    present_debs: Sequence[str] = (),
    min_free_mb: int | Mapping[str, int] | None = None,
    free_path: str = "/",
    addresses: Sequence[str] | Callable[[Context], Sequence[str]] = (),
    clock_floor: str | None = None,
    role: str | None = None,
    name: str | None = None,
    readme: str | None = None,
):
    """What the board has, in one ssh call; every mismatch goes into one problem. Nothing is
    fixed. Each argument left out is not checked.

    `release`: the firmware release (`DISTRO_VERSION` in /etc/buildinfo). `python`: `major.minor`
    of the demo's Python (`neat_python`, else the context's). `neat`: the accepted `pyneat`
    versions of that Python. `debs`: installed packages and their exact versions; `present_debs`:
    packages that must be installed in any version. `min_free_mb`: free megabytes on `free_path`,
    or `{folder: megabytes}` for several folders (then `free_path` stays `/`). `addresses`: IP
    addresses the board must have (`ip addr`), or a function of the context returning them.
    `clock_floor`: the board's date (`YYYY-MM-DD`) is not before it. `name` and `readme` (default
    `baseline` and `Board`) name the step and the README section its problems point to."""
    return _Baseline(
        release=release,
        python=python,
        neat=neat,
        neat_python=neat_python,
        debs=debs,
        present_debs=present_debs,
        min_free_mb=min_free_mb,
        free_path=free_path,
        addresses=addresses,
        clock_floor=clock_floor,
        role=role,
        name=name,
        readme=readme,
    )


class _Neat(_Baseline):
    """`baseline(neat=[version], neat_python=python)` with the message the published demos know."""

    name = "neat"
    readme = "Neat"

    def __init__(
        self,
        version: str | Sequence[str],
        python: str | None,
        name: str | None,
        readme: str | None,
    ):
        super().__init__(
            release=None,
            python=None,
            neat=[version] if isinstance(version, str) else version,
            neat_python=python,
            debs=None,
            present_debs=(),
            min_free_mb=None,
            free_path="/",
            clock_floor=None,
            role=None,
            name=name,
            readme=readme,
        )
        self.version = version
        self.python = self.neat_python  # 0.2's attributes: the version and the Python's path

    def check(self, ctx: Context) -> Problem | None:
        found = self._facts(ctx).get("neat") or "none"
        if found in self.neat:
            return None
        return Problem(
            f"the board's pyneat ({self.neat_python or ctx.python}) is {found}, "
            f"the demo is made for {' or '.join(self.neat)}",
            self.readme,
        )


def neat(
    version: str | Sequence[str],
    python: str | None = None,
    *,
    name: str | None = None,
    readme: str | None = None,
):
    """The board's pyneat is `version` (or any of a list of versions), in `python` (default: the
    Python the demo's app runs with, `Demo(python=...)`, evaluated for the board). `name` and
    `readme` (default `neat` and `Neat`) name the step and the README section its problems point
    to."""
    return _Neat(version, python, name, readme)
