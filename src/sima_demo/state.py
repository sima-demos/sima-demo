"""What `up` leaves behind on the host (the record, the lock) and how it finds the app again.

The record is `.demo/up.json`: the board `up` used, where the app runs there and the mark
(`DEMO_INSTANCE`) it gave the app, so `status` and `down` act on the board and folder `up` used and
find the app by its mark even when `up` was cut short.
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
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Literal

from sima_demo.boards import Board, BoardError, check_board
from sima_demo.remote import Remote
from sima_demo.safety import UnsafeDelete, check_delete_root

INSTANCE = re.compile(r"[A-Za-z0-9-]+")
HEALTH_TIMEOUT = 3  # seconds

Health = Literal["ready", "starting", "other", "none"]
Fetch = Callable[[str], str]  # the body of a URL; raises OSError when nothing answers


class StateError(Exception):
    """The up record is unusable or another command holds the checkout; the message says what."""


@dataclass(frozen=True)
class UpRecord:
    instance: str
    board: Board
    mode: Literal["nfs", "copy"]
    board_dir: str  # where the app runs on the board
    state_dir: str  # where the board writes its state: beside the copy, or in the checkout's .demo
    transport: str | None
    started: str
    pushed: str | None = None  # copy mode: `copy_fingerprint` of the checkout up copied
    settings: dict[str, str] = field(default_factory=dict)  # the demo's settings at up


@dataclass(frozen=True)
class Failing:
    """The app answers but is trying again after a failure; `reason` is that error on one line."""

    reason: str


def check_instance(instance: str) -> str:
    if not isinstance(instance, str) or not INSTANCE.fullmatch(instance):
        raise StateError(f"{instance!r} is not an app instance mark (letters, digits and '-')")
    return instance


def save_up(path: Path, record: UpRecord) -> None:
    """Write `record` to `path` atomically: a reader sees the old record or the new, never half."""
    check_instance(record.instance)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with open(temporary, "w") as file:
        file.write(json.dumps(asdict(record), indent=2) + "\n")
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


def _parse(data: object) -> UpRecord:
    if not isinstance(data, dict) or not isinstance(data.get("board"), dict):
        raise ValueError("not a record")
    board = data["board"]
    mode = data.get("mode")
    if mode not in ("nfs", "copy"):
        raise ValueError(f"mode {mode!r} is neither nfs nor copy")
    try:
        checked = check_board(
            Board(
                host=_text(board, "host"),
                user=_text(board, "user"),
                port=board.get("port"),
                folder=_folder(board, "folder", optional=True),
                name=_text(board, "name", optional=True),
                hostname=_text(board, "hostname", optional=True),
            )
        )
        instance = check_instance(_text(data, "instance"))
    except (BoardError, StateError) as error:
        raise ValueError(str(error)) from error
    return UpRecord(
        instance=instance,
        board=checked,
        mode=mode,
        board_dir=_path(data, "board_dir"),  # the app's checkout: nfs may see it at /demo
        state_dir=_folder(data, "state_dir"),
        transport=_text(data, "transport", optional=True),
        started=_text(data, "started"),
        pushed=_text(data, "pushed", optional=True),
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
        raise StateError(_damaged(path, str(error))) from error
    try:
        return _parse(json.loads(text))
    except ValueError as error:  # json.JSONDecodeError is one
        raise StateError(_damaged(path, str(error))) from error


def forget_up(path: Path, last: Path) -> None:
    """Retire the record at `path` to `last`: nothing is up any more, but `logs` still finds the
    app's log on the board up used. No record at `path` is no error."""
    try:
        os.replace(path, last)
    except FileNotFoundError:
        pass


def _damaged(path: Path, why: str) -> str:
    return f"{path} is damaged ({why}): remove it and stop the app on the board by hand"


@contextmanager
def checkout_lock(state_dir: Path) -> Iterator[None]:
    """Hold `<state_dir>/lock` (flock, not waiting) for the block: one up, down or setup at a
    time in a checkout, since two would start two apps or lose one's record."""
    state_dir.mkdir(parents=True, exist_ok=True)
    with open(state_dir / "lock", "w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise StateError(
                "another ./demo.py up, down or setup is running in this checkout"
            ) from None
        yield  # closing the file releases the lock


def app_pids(remote: Remote, instance: str) -> list[int]:
    """The ids of the board processes whose environment carries `instance` as DEMO_INSTANCE, so a
    reused process id never counts. Raises BoardUnreachable when the board does not answer."""
    mark = check_instance(instance)
    found = remote.run(
        f"grep -lzx DEMO_INSTANCE={mark} /proc/[0-9]*/environ 2>/dev/null"
        " | cut -d/ -f3 | paste -sd ' '"
    ).stdout
    words = found.split()
    if not all(word.isascii() and word.isdigit() for word in words):
        raise StateError(
            f"the board {remote.board.ssh_target} answered the search for the app's processes "
            f"with something else than process ids: {found.strip()[:200]!r}"
        )
    return [int(word) for word in words]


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


def _open(url: str):
    context = _tls_context(url)
    if context is None:
        return urllib.request.urlopen(url, timeout=HEALTH_TIMEOUT)
    opener = urllib.request.build_opener(
        urllib.request.HTTPSHandler(context=context), _SameHostRedirects
    )
    return opener.open(url, timeout=HEALTH_TIMEOUT)


def urlopen_fetch(url: str) -> str:
    """The body of `url` whatever the status: the page answers 503 before its first result, and
    that body says whether the app is starting or failing. HTTPS to this host's loopback address
    (Insight) is not checked for its certificate, and follows no redirect to another host."""
    try:
        with _open(url) as response:
            return response.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as error:
        with error:
            return error.read().decode("utf-8", errors="replace")


def health(page_url: str, instance: str, fetch: Fetch = urlopen_fetch) -> Health | Failing:
    """What the page's health says: ready, starting, Failing (the app is trying again after a
    failure), other (another app answers: not the one `up` started) or none (nothing answers)."""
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
    return Failing(error) if error else "starting"
