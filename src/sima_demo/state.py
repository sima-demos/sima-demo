"""What `up` leaves behind on the host (the record, the lock) and how the page's health reads.

The record is `.demo/up.json`: the setup `up` used, each role's board and where the demo lives
there, the parts it started and the mark (`DEMO_INSTANCE`) it gave them, so `status` and `down`
act on the boards and folders `up` used and find the app by its mark even when `up` was cut
short. sima-demo v0.2 wrote a record of one board without a `version` (v1), which still reads.
"""

from __future__ import annotations

import fcntl
import http.client
import ipaddress
import json
import os
import posixpath
import re
import ssl
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal, Protocol, TextIO

from sima_demo.boards import Board, BoardError, check_address, check_board
from sima_demo.errors import os_reason
from sima_demo.names import NAME, PART_NAME
from sima_demo.safety import UnsafeDelete, check_delete_root
from sima_demo.setups import Setup

INSTANCE = re.compile(r"[A-Za-z0-9-]+")
HEALTH_TIMEOUT = 3  # seconds

WAITING_MAX = 120  # characters of the app's `waiting` text that are kept
Health = Literal["ready", "starting", "other", "none"]


class Fetch(Protocol):
    """The body of a URL; raises OSError when nothing answers. Called as `fetch(url)`, and as
    `fetch(url, cafile=<path>)` for a page with a certificate of its own (`urlopen_fetch`)."""

    def __call__(self, url: str, *, cafile: str | None = None) -> str: ...


def stop_by_hand(boards: int) -> str:
    """What to do about a record that cannot be used, for a demo on `boards` boards."""
    if boards > 1:
        return "stop the demo's processes on its boards by hand"
    return "stop the app on the board by hand"


class StateError(Exception):
    """The up record is unusable or another command holds the checkout; the message says what."""


class PageCertificateError(StateError):
    """A page that must show a certificate of its own does not, or its certificate file is not
    there: not a page that is still starting."""


class PageCertificateMismatch(PageCertificateError):
    """The page answers with another certificate than the demo's: another app may answer there,
    or the page runs with another one."""


RECORD_VERSION = 2
V1_VERSION = 1  # sima-demo v0.2's record, which has no `version`; read, never written
V1_ROLE = "board"  # the one role of a v1 record
V1_MODES = ("nfs", "copy")
APP_PART = "app"  # the part that runs the demo's board app (`Demo(name, app)`)
HOST = "host"  # where a part runs that runs on the host, not on a role's board
MODES = ("nfs", "copy", "none")


@dataclass(frozen=True)
class BoardRecord:
    """One role's board as `up` used it, and where the demo lives there."""

    board: Board
    mode: Literal["nfs", "copy", "none"]  # none: nothing of the checkout is on the board
    board_dir: str | None  # the checkout as the board sees it (None in mode none)
    state_dir: str  # where the board writes its state: beside the copy, or in the checkout's .demo
    transport: str | None  # copy mode: how up copied the checkout
    pushed: str | None  # copy mode: `copy_fingerprint` of the checkout up copied


@dataclass(frozen=True)
class PartRecord:
    """A part `up` started: where (a role, or the host) and the fingerprint of what it started,
    which the next `up` compares to keep it running; "" matches nothing, so it starts again."""

    name: str
    where: str
    fingerprint: str
    container: str | None = None


@dataclass(frozen=True)
class UpRecord:
    instance: str
    setup: Setup | None  # the setup up used, as it was then; None without one
    boards: dict[str, BoardRecord]  # by role
    parts: list[PartRecord]
    started: str
    settings: dict[str, str]  # the demo's settings at up
    version: int = RECORD_VERSION  # V1_VERSION when read from a v0.2 record

    def part(self, name: str) -> PartRecord:
        """The recorded part `name`; StateError when the record has none."""
        for part in self.parts:
            if part.name == name:
                return part
        raise StateError(
            f"the up record has no part {name}: remove .demo/up.json and "
            f"{stop_by_hand(len(self.boards))}"
        )


@dataclass(frozen=True)
class Failing:
    """The app answers but is trying again after a failure; `reason` is that error on one line."""

    reason: str


@dataclass(frozen=True)
class Starting:
    """The app answers, is not ready and says what it waits for; `detail` is that text on one line
    (at most `WAITING_MAX` characters)."""

    detail: str


def check_instance(instance: str) -> str:
    if not isinstance(instance, str) or not INSTANCE.fullmatch(instance):
        raise StateError(f"{instance!r} is not an app instance mark (letters, digits and '-')")
    return instance


def open_own(path: Path, flags: int) -> TextIO:
    """Open the library's own file `path` in the checkout's `.demo` for writing, created when
    missing, with `flags` (os.O_APPEND, os.O_TRUNC or 0), never through a symlink: an earlier
    version gave `.demo` to the board user, who could have put one there."""
    return open(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_NOFOLLOW | flags, 0o644), "w")


def save_up(path: Path, record: UpRecord) -> None:
    """Write `record` to `path` atomically: a reader sees the old record or the new, never half."""
    check_instance(record.instance)
    save_own(path, json.dumps(asdict(record), indent=2) + "\n")


def save_own(path: Path, text: str) -> None:
    """Write `text` to the library's own file `path` in the checkout's `.demo` atomically (a
    reader sees the old file or the new, never half), through a temporary file of its own."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with open_own(temporary, os.O_TRUNC) as file:
        file.write(text)
        file.flush()
        os.fsync(file.fileno())
    os.replace(temporary, path)
    directory = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


def _text(data: dict, key: str, *, optional: bool = False) -> str | None:
    value = data.get(key)
    if value is None and optional:
        return None
    if not isinstance(value, str):
        raise ValueError(f"{key} is not text")
    if any(ord(char) < 32 or ord(char) == 127 for char in value):
        raise ValueError(f"{key} contains a control character")
    return value


def _flag(data: dict, key: str) -> bool:
    """A true/false value; a record from before the key existed has none, which is false."""
    value = data.get(key, False)
    if not isinstance(value, bool):
        raise ValueError(f"{key} is not true or false")
    return value


def _folder(data: dict, key: str, *, optional: bool = False) -> str | None:
    """A folder on the board as the boards file takes it: absolute, normalised, not `/`."""
    value = _text(data, key, optional=optional)
    if value is None:
        return None
    try:
        if check_delete_root(value, homes=()) != value:
            raise ValueError(f"{key} {value!r} is not a normalised path")
    except UnsafeDelete as error:
        raise ValueError(f"{key}: {error}") from error
    return value


def _path(data: dict, key: str) -> str:
    """A path on the board that nothing deletes: absolute, normalised and not `/`."""
    value = _text(data, key)
    if not value.startswith("/") or value.startswith("//") or value == "/":
        raise ValueError(f"{key} {value!r} is not an absolute path below /")
    if posixpath.normpath(value) != value:
        raise ValueError(f"{key} {value!r} is not a normalised path")
    return value


def _settings(data: dict) -> dict[str, str]:
    """The recorded settings: text to text (values reach the board only shell-quoted)."""
    settings = data.get("settings", {})
    if not isinstance(settings, dict) or not all(
        isinstance(value, str) for value in settings.values()
    ):
        raise ValueError("settings is not a table of texts")
    return dict(settings)


def _setup(data: object, roles: dict[str, BoardRecord]) -> Setup | None:
    """The recorded setup: a name and label, the host's address (checked as the setups file's
    is: it goes into commands), a board for each of the record's roles and text options."""
    if data is None:
        return None
    if not isinstance(data, dict):
        raise ValueError("setup is not a table")
    mapping, options = data.get("roles"), data.get("options")
    if not isinstance(mapping, dict) or sorted(mapping) != sorted(roles):
        raise ValueError("the setup does not map the record's roles")
    if not isinstance(options, dict):
        raise ValueError("the setup's options are not a table")
    host_address = _text(data, "host_address", optional=True)
    if host_address is not None:
        try:
            check_address(host_address, "the setup's host_address")
        except BoardError as error:
            raise ValueError(str(error)) from error
    return Setup(
        name=_text(data, "name"),
        label=_text(data, "label"),
        host_address=host_address,
        roles={role: _text(mapping, role) for role in mapping},
        options={key: _text(options, key) for key in options},
    )


def _board(data: dict, modes: tuple[str, ...] = MODES) -> BoardRecord:
    """One role's board record (a v1 record's top level is one); its board goes into ssh
    commands and its folders into deletes, so both are checked as `up` checked them."""
    board = data.get("board")
    if not isinstance(board, dict):
        raise ValueError("board is not a table")
    mode = data.get("mode")
    if mode not in modes:
        raise ValueError(f"mode {mode!r} is not one of {', '.join(modes)}")
    try:
        checked = check_board(
            Board(
                host=_text(board, "host"),
                user=_text(board, "user"),
                port=board.get("port"),
                folder=_folder(board, "folder", optional=True),
                name=_text(board, "name", optional=True),
                hostname=_text(board, "hostname", optional=True),
                offline=_flag(board, "offline"),
                link_address=_text(board, "link_address", optional=True),
            )
        )
    except BoardError as error:
        raise ValueError(str(error)) from error
    if mode == "none":
        if data.get("board_dir") is not None:
            raise ValueError("board_dir is set without a checkout on the board (mode none)")
        board_dir = None
    else:
        board_dir = _path(data, "board_dir")  # the app's checkout: nfs may see it at /demo
    return BoardRecord(
        board=checked,
        mode=mode,
        board_dir=board_dir,
        state_dir=_folder(data, "state_dir"),
        transport=_text(data, "transport", optional=True),
        pushed=_text(data, "pushed", optional=True),
    )


def _part(data: object, roles: dict[str, BoardRecord]) -> PartRecord:
    if not isinstance(data, dict):
        raise ValueError("a part is not a table")
    name, where = _text(data, "name"), _text(data, "where")
    if not PART_NAME.fullmatch(name):
        raise ValueError(f"{name!r} is not a part name")
    if where != HOST and where not in roles:
        raise ValueError(f"part {name} runs on {where!r}, which is neither the host nor a role")
    return PartRecord(
        name=name,
        where=where,
        fingerprint=_text(data, "fingerprint"),
        container=_text(data, "container", optional=True),
    )


def _parse(data: object) -> UpRecord:
    if not isinstance(data, dict):
        raise ValueError("not a record")
    try:
        instance = check_instance(_text(data, "instance"))
    except StateError as error:
        raise ValueError(str(error)) from error
    if "version" not in data:  # sima-demo v0.2: one board, the app on it
        return UpRecord(
            instance=instance,
            setup=None,
            boards={V1_ROLE: _board(data, V1_MODES)},
            parts=[PartRecord(APP_PART, V1_ROLE, fingerprint="")],
            started=_text(data, "started"),
            settings=_settings(data),
            version=V1_VERSION,
        )
    version = data["version"]
    if type(version) is not int or version != RECORD_VERSION:
        raise ValueError(f"version {version!r}: written by another sima-demo version")
    tables = data.get("boards")
    if not isinstance(tables, dict) or not tables:
        raise ValueError("boards is not a table of roles")
    boards = {}
    for role, table in tables.items():
        if not NAME.fullmatch(role):
            raise ValueError(f"{role!r} is not a role name")
        if not isinstance(table, dict):
            raise ValueError(f"the board of {role} is not a table")
        try:
            boards[role] = _board(table)
        except ValueError as error:
            raise ValueError(f"the board of {role}: {error}") from error
    parts = data.get("parts")
    if not isinstance(parts, list) or not parts:
        raise ValueError("parts is not a list of parts")
    parts = [_part(part, boards) for part in parts]
    for part in parts:
        if part.name == APP_PART and part.where not in boards:
            raise ValueError(f"the app runs on {part.where!r}, which is no role of the record")
    return UpRecord(
        instance=instance,
        setup=_setup(data.get("setup"), boards),
        boards=boards,
        parts=parts,
        started=_text(data, "started"),
        settings=_settings(data),
    )


def load_up(path: Path) -> UpRecord | None:
    """The record at `path`, None when there is none. A damaged or invalid one is a StateError:
    its board goes into ssh commands, so it is checked again as it was when `up` resolved it."""
    try:
        text = path.read_text()
    except FileNotFoundError:
        return None
    except (OSError, UnicodeDecodeError) as error:
        raise StateError(_damaged(path, str(error), 1)) from error
    try:
        data = json.loads(text)
    except ValueError as error:  # json.JSONDecodeError is one
        raise StateError(_damaged(path, str(error), 1)) from error
    try:
        return _parse(data)
    except ValueError as error:
        raise StateError(_damaged(path, str(error), _boards_in(data))) from error


def forget_up(path: Path, last: Path) -> None:
    """Retire the record at `path` to `last`: nothing is up any more, but `logs` still finds the
    app's log on the board up used. No record at `path` is no error."""
    try:
        os.replace(path, last)
    except FileNotFoundError:
        pass


def _damaged(path: Path, why: str, boards: int) -> str:
    return f"{path} is damaged ({why}): remove it and {stop_by_hand(boards)}"


def _boards_in(data: object) -> int:
    """How many boards a record that could not be read names: those of its boards table, else
    one (a v1 record's)."""
    boards = data.get("boards") if isinstance(data, dict) else None
    return len(boards) if isinstance(boards, dict) and boards else 1


@contextmanager
def checkout_lock(state_dir: Path) -> Iterator[None]:
    """Hold `<state_dir>/lock` (flock, not waiting) for the block: one up, down, setup or
    selftest at a time in a checkout, since two would start two apps or lose one's record."""
    state_dir.mkdir(parents=True, exist_ok=True)
    with open_own(state_dir / "lock", 0) as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise StateError(
                "another ./demo.py up, down, setup or selftest is running in this checkout"
            ) from None
        yield  # closing the file releases the lock


def _verified_name(host: str) -> str:
    """The name a server's certificate is checked against for `host`: an IPv6 address without
    its scope id (`fe80::2%eth0` is checked as `fe80::2`), anything else as it is. The scope
    only picks the interface the connection goes out on; a certificate names the address."""
    address, percent, _ = host.partition("%")
    return address if percent and ":" in address else host


class _PinnedContext(ssl.SSLContext):
    """A client context whose certificate check names the address without its scope id; the
    connection itself keeps the scope."""

    def wrap_socket(self, sock, *args, server_hostname=None, **kwargs):
        if server_hostname is not None:
            server_hostname = _verified_name(server_hostname)
        return super().wrap_socket(sock, *args, server_hostname=server_hostname, **kwargs)


def _pinned_context(url: str, cafile: str) -> ssl.SSLContext:
    """A TLS context that trusts `cafile` and nothing else, for its host name only (an IPv6
    address's without its scope id)."""
    if urllib.parse.urlsplit(url).scheme != "https":
        raise ValueError(f"a certificate to check {url} with needs an https URL")
    context = _PinnedContext(ssl.PROTOCOL_TLS_CLIENT)  # verifies the certificate and the name
    try:
        context.load_verify_locations(cafile=cafile)
    except FileNotFoundError:
        raise PageCertificateError(
            f"no certificate {cafile} to check the page with (the demo's setup makes it)"
        ) from None
    except ssl.SSLError as error:
        raise PageCertificateError(f"{cafile} is not a certificate: {error}") from None
    except OSError as error:
        raise PageCertificateError(
            f"cannot read the certificate {cafile}: {os_reason(error)}"
        ) from None
    return context


def _tls_context(url: str) -> ssl.SSLContext | None:
    """No certificate check for HTTPS to a loopback address (Insight in the SDK container has a
    self-signed one); the default checks for anything else."""
    parts = urllib.parse.urlsplit(url)
    try:
        loopback = ipaddress.ip_address(parts.hostname or "").is_loopback
    except ValueError:
        loopback = False
    if parts.scheme != "https" or not loopback:
        return None
    context = ssl.create_default_context()
    context.check_hostname = False
    context.verify_mode = ssl.CERT_NONE
    return context


class _SameHostRedirects(urllib.request.HTTPRedirectHandler):
    """Follows a redirect only to the host it was asked on: a page reached without a certificate
    check must not send the fetch elsewhere."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        here = urllib.parse.urlsplit(req.full_url).hostname
        there = urllib.parse.urlsplit(urllib.parse.urljoin(req.full_url, newurl)).hostname
        if there != here:
            raise urllib.error.URLError(
                f"refusing a redirect from {here} to another host ({there})"
            )
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _open(url: str, cafile: str | None):
    context = _tls_context(url) if cafile is None else _pinned_context(url, cafile)
    if context is None:
        return urllib.request.urlopen(url, timeout=HEALTH_TIMEOUT)
    opener = urllib.request.build_opener(
        urllib.request.HTTPSHandler(context=context), _SameHostRedirects
    )
    return opener.open(url, timeout=HEALTH_TIMEOUT)


def _not_verified(error: BaseException) -> ssl.SSLCertVerificationError | None:
    """The certificate check that failed behind `error` (urllib wraps it), if one did."""
    reason = error.reason if isinstance(error, urllib.error.URLError) else error
    return reason if isinstance(reason, ssl.SSLCertVerificationError) else None


def urlopen_fetch(url: str, *, cafile: str | None = None) -> str:
    """The body of `url` whatever the status: the page answers 503 before its first result, and
    that body says whether the app is starting or failing.

    With `cafile`, `url` is https and its server must show exactly that certificate, for the
    URL's host name (a demo's own self-signed one): a server that does not raises
    PageCertificateError. Without, HTTPS to this host's loopback address (Insight) is not checked
    for its certificate, and follows no redirect to another host.
    """
    try:
        with _open(url, cafile) as response:
            return response.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as error:
        with error:
            return error.read().decode("utf-8", errors="replace")
    except OSError as error:
        failed = _not_verified(error) if cafile is not None else None
        if failed is None:
            raise
        host = urllib.parse.urlsplit(url).netloc
        raise PageCertificateMismatch(
            f"the page at {host} does not show the certificate {cafile} "
            f"({failed.verify_message or failed}): another app may answer there, or the page "
            "runs with another certificate"
        ) from None


def http_status(url: str) -> int | None:
    """The HTTP status a GET of `url` answers with (redirects to the same host followed), None
    when nothing answers."""
    try:
        with _open(url, None) as response:
            return response.status
    except urllib.error.HTTPError as error:
        with error:
            return error.code
    except (OSError, http.client.HTTPException):
        return None


def health(
    page_url: str, instance: str, fetch: Fetch = urlopen_fetch
) -> Health | Failing | Starting:
    """What the page's health says: ready, starting (Starting when the app says what it waits
    for), Failing (the app is trying again after a failure), other (another app answers: not the
    one `up` started) or none (nothing answers).
    A PageCertificateError from `fetch` is no answer of the page's: it is raised."""
    try:
        body = json.loads(fetch(f"{page_url}/api/health"))
    except (OSError, http.client.HTTPException, ValueError):
        return "none"
    if not isinstance(body, dict):
        return "none"
    if body.get("instance") != instance:
        return "other"
    if body.get("ready"):
        return "ready"
    error = " ".join(str(body.get("error") or "").split())
    if error:
        return Failing(error)
    waiting = body.get("waiting")
    detail = " ".join(waiting.split())[:WAITING_MAX] if isinstance(waiting, str) else ""
    return Starting(detail) if detail else "starting"
