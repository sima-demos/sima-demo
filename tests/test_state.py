import json
import os
import socket
import ssl
import subprocess
import threading
import urllib.request
from contextlib import contextmanager
from dataclasses import fields, replace
from functools import partial
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

from sima_demo.boards import Board, url_host, without_scope_id
from sima_demo.context import Layout
from sima_demo.setups import Setup
from sima_demo.state import (
    BoardRecord,
    Failing,
    PageCertificateError,
    PartRecord,
    Starting,
    StateError,
    UpRecord,
    _pinned_context,
    checkout_lock,
    health,
    http_status,
    load_up,
    save_own,
    save_up,
    urlopen_fetch,
)

BOARD = Board(host="board.local", user="sima", port=2222, folder="/data/demos", name="lab")
BOARD_FIELDS = {item.name for item in fields(BoardRecord)}


def record(**changes) -> UpRecord:
    """A v2 record of one role, `board`; `changes` to a BoardRecord field change its board's."""
    on_board = {key: changes.pop(key) for key in list(changes) if key in BOARD_FIELDS}
    board = dict(
        board=BOARD,
        mode="copy",
        board_dir="/home/sima/sima-demo/app/checkout",
        state_dir="/home/sima/sima-demo/app/state",
        transport="rsync",
        pushed=None,
    )
    values = dict(
        instance="abc-123",
        setup=None,
        boards={"board": BoardRecord(**{**board, **on_board})},
        parts=[PartRecord("app", "board", fingerprint="f1")],
        started="2026-12-11T10:00:00+00:00",
        settings={},
    )
    return UpRecord(**{**values, **changes})


def test_record_round_trips_with_an_int_port(tmp_path: Path):
    path = tmp_path / ".demo" / "up.json"
    save_up(path, record())
    assert load_up(path) == record()
    assert isinstance(load_up(path).boards["board"].board.port, int)
    assert not path.with_name("up.json.tmp").exists()


def test_a_record_keeps_the_boards_hostname(tmp_path: Path):
    path = tmp_path / "up.json"
    alias = record(board=Board(host="devkit", user="ann", port=2222, hostname="192.0.2.10"))
    save_up(path, alias)
    assert load_up(path) == alias


def test_record_keeps_offline_and_link_address(tmp_path: Path):
    path = tmp_path / "up.json"
    linked = record(board=Board(host="devkit", offline=True, link_address="10.5.0.2"))
    save_up(path, linked)
    assert load_up(path) == linked


def test_a_record_without_offline_and_link_address_loads_with_defaults(tmp_path: Path):
    path = tmp_path / "up.json"
    save_up(path, record())
    data = json.loads(path.read_text())
    board = data["boards"]["board"]["board"]
    del board["offline"], board["link_address"]
    path.write_text(json.dumps(data))
    assert load_up(path) == record()


def test_nfs_record_without_transport_round_trips(tmp_path: Path):
    path = tmp_path / "up.json"
    nfs = record(
        mode="nfs",
        transport=None,
        board_dir="/workspace/dev/app",
        state_dir="/workspace/dev/app/.demo",
    )
    save_up(path, nfs)
    assert load_up(path) == nfs


def test_an_nfs_checkout_at_depth_one_round_trips(tmp_path: Path):
    """Only the state folder must be deep enough to delete in; the checkout may be /demo."""
    path = tmp_path / "up.json"
    shallow = record(mode="nfs", transport=None, board_dir="/demo", state_dir="/demo/.demo")
    save_up(path, shallow)
    assert load_up(path) == shallow
    assert Layout.of_record(load_up(path).boards["board"], boards=1).board_dir == "/demo"


def test_missing_record_is_none(tmp_path: Path):
    assert load_up(tmp_path / "up.json") is None


def damaged(tmp_path: Path, **changes) -> Path:
    data = {
        "instance": "abc-123",
        "board": {"host": "b", "user": "sima", "port": 22, "folder": None, "name": None},
        "mode": "copy",
        "board_dir": "/x/y/checkout",
        "state_dir": "/x/y/state",
        "transport": None,
        "started": "now",
    }
    data.update(changes)
    path = tmp_path / "up.json"
    path.write_text(json.dumps(data))
    return path


@pytest.mark.parametrize("text", ["", "{not json", "[]", '"x"'])
def test_damaged_record_names_the_file(tmp_path: Path, text: str):
    path = tmp_path / "up.json"
    path.write_text(text)
    with pytest.raises(StateError) as error:
        load_up(path)
    assert str(path) in str(error.value)
    assert "stop the app on the board by hand" in str(error.value)


@pytest.mark.parametrize(
    "changes",
    [
        {"instance": "a b; rm"},
        {"instance": ""},
        {"mode": "ftp"},
        {"board": {"host": "-oProxyCommand=x", "user": "sima", "port": 22}},
        {"board": {"host": "b", "user": "sima", "port": "22"}},
        {"board": {"host": "b", "user": "sima", "port": 0}},
        {"board": {"host": "b", "user": "sima"}},
        {"board": "b"},
        {"board_dir": "relative"},
        {"board_dir": "/"},
        {"board_dir": "//x/y"},
        {"board_dir": "/x/y/"},
        {"board_dir": "/.."},
        {"state_dir": "/x"},
        {"board_dir": "/x/../y/z"},
        {"board_dir": "/x/y/./z"},
        {"board_dir": "/x/y//z"},
        {"board_dir": "/x/y/z\n"},
        {"state_dir": "/x/y/z\0"},
        {"board": {"host": "b", "user": "sima", "port": 22, "folder": "relative"}},
        {"board": {"host": "b", "user": "sima", "port": 22, "folder": "/data/../x"}},
        {"board": {"host": "b", "user": "sima", "port": 22, "name": "a\nb"}},
        {"board": {"host": "b", "user": "sima", "port": 22, "hostname": "-oProxyCommand=x"}},
        {"started": "now\x1b[0m"},
        {"transport": "tar\n"},
        {"state_dir": 5},
        {"started": None},
        {"transport": 3},
    ],
)
def test_invalid_record_is_refused(tmp_path: Path, changes):
    path = damaged(tmp_path, **changes)
    with pytest.raises(StateError, match="stop the app on the board by hand"):
        load_up(path)


def test_save_refuses_an_invalid_instance(tmp_path: Path):
    with pytest.raises(StateError):
        save_up(tmp_path / "up.json", record(instance="a b"))


def test_v1_record_reads_as_one_board_role(tmp_path: Path):
    """A record of sima-demo v0.2 (no version) is one role, `board`, running the app."""
    path = damaged(tmp_path, transport="rsync", pushed="abc", settings={"channel": "3"})
    assert load_up(path) == UpRecord(
        instance="abc-123",
        setup=None,
        boards={
            "board": BoardRecord(
                board=Board(host="b"),
                mode="copy",
                board_dir="/x/y/checkout",
                state_dir="/x/y/state",
                transport="rsync",
                pushed="abc",
            )
        },
        parts=[PartRecord("app", "board", fingerprint="")],
        started="now",
        settings={"channel": "3"},
        version=1,
    )


@pytest.mark.parametrize("mode", ["none", "ftp"])
def test_a_v1_record_has_an_nfs_or_copy_checkout(tmp_path: Path, mode: str):
    with pytest.raises(StateError, match=f"mode '{mode}' is not one of nfs, copy"):
        load_up(damaged(tmp_path, mode=mode, board_dir=None if mode == "none" else "/x/y/z"))


CARDS = Setup(
    name="cards",
    label="Two PCIe cards",
    host_address="10.0.0.1",
    roles={"stage0": "pcie-card0", "stage1": "sima@10.0.0.3"},
    options={"link_label": "PCIe"},
)


def test_v2_record_round_trip_with_two_roles(tmp_path: Path):
    path = tmp_path / "up.json"
    two = record(
        setup=CARDS,
        boards={
            "stage0": BoardRecord(BOARD, "copy", "/x/y/checkout", "/x/y/state", "rsync", "abc"),
            "stage1": BoardRecord(
                Board(host="b2", link_address="10.0.0.3"), "none", None, "/x/z", None, None
            ),
        },
        parts=[
            PartRecord("app", "stage0", fingerprint="f1"),
            PartRecord("gateway", "host", fingerprint="f2", container="demo-gateway"),
        ],
        settings={"channel": "3"},
    )
    save_up(path, two)
    assert json.loads(path.read_text())["version"] == 2
    assert load_up(path) == two


def test_a_record_of_ipv6_boards_and_host_address_round_trips(tmp_path: Path):
    path = tmp_path / "up.json"
    on_board = BoardRecord(
        Board(host="fe80::2%eth0", link_address="fd00::2"), "none", None, "/x/z", None, None
    )
    ipv6 = record(
        setup=replace(CARDS, host_address="fe80::1%eth0"),
        boards={"stage0": on_board, "stage1": on_board},
        parts=[PartRecord("app", "stage0", fingerprint="f1")],
    )
    save_up(path, ipv6)
    assert load_up(path) == ipv6


V2_BOARD = {"host": "b", "user": "sima", "port": 22}
SETUP = {
    "name": "cards",
    "label": "Two PCIe cards",
    "host_address": "10.0.0.1",
    "roles": {"stage0": "pcie-card0", "stage1": "pcie-card1"},
    "options": {"link_label": "PCIe"},
}
SEVERAL = "remove it and stop the demo's processes on its boards by hand"


def v2(tmp_path: Path, **changes) -> Path:
    data = {
        "version": 2,
        "instance": "abc-123",
        "setup": None,
        "boards": {
            role: {
                "board": V2_BOARD,
                "mode": "copy",
                "board_dir": "/x/y/checkout",
                "state_dir": "/x/y/state",
                "transport": None,
                "pushed": None,
            }
            for role in ("stage0", "stage1")
        },
        "parts": [{"name": "app", "where": "stage0", "fingerprint": "f1", "container": None}],
        "started": "now",
        "settings": {},
    }
    data.update(changes)
    path = tmp_path / "up.json"
    path.write_text(json.dumps(data))
    return path


def test_a_valid_v2_record_loads(tmp_path: Path):
    assert set(load_up(v2(tmp_path)).boards) == {"stage0", "stage1"}


@pytest.mark.parametrize("role", ["stage0", "stage1"])
@pytest.mark.parametrize(
    "bad",
    [
        {"board": {"host": "-oProxyCommand=x", "user": "sima", "port": 22}},
        {"board": {**V2_BOARD, "link_address": "a b"}},
        {"board": {**V2_BOARD, "folder": "/data/../x"}},
        {"board_dir": "relative"},
        {"state_dir": "/x"},
        {"mode": "ftp"},
        {"mode": "none"},  # without a checkout there is no board_dir
    ],
)
def test_record_with_a_bad_board_in_any_role_is_damaged(tmp_path: Path, role: str, bad: dict):
    path = v2(tmp_path)
    data = json.loads(path.read_text())
    data["boards"][role].update(bad)
    path.write_text(json.dumps(data))
    with pytest.raises(StateError, match=SEVERAL):
        load_up(path)


@pytest.mark.parametrize(
    "changes",
    [
        {"version": 3},
        {"version": 1},
        {"setup": "cards"},
        {"setup": {**SETUP, "roles": {"stage0": "a"}}},
        {"setup": {**SETUP, "roles": {"stage0": "a", "stage1": 2}}},
        {"setup": {**SETUP, "options": {"n": 1}}},
        {"setup": {**SETUP, "options": None}},
        {"setup": {**SETUP, "host_address": "a;b"}},
        {"setup": {**SETUP, "label": None}},
        {"setup": {**SETUP, "name": "a\nb"}},
        {"parts": [{"name": "app", "where": "host", "fingerprint": "f1", "container": None}]},
        {"version": "2"},
        {"setup": 3},
        {"setup": "a\nb"},
        {"parts": []},
        {"parts": {}},
        {"parts": [{"name": "app", "where": "stage9", "fingerprint": "f1", "container": None}]},
        {"parts": [{"name": "app", "where": "stage0", "fingerprint": 1, "container": None}]},
        {"parts": [{"name": "app", "where": "stage0", "fingerprint": "f", "container": 2}]},
        {"parts": [{"where": "stage0", "fingerprint": "f", "container": None}]},
        {"parts": ["app"]},
        {"settings": {"channel": 3}},
    ],
)
def test_an_invalid_v2_record_is_damaged(tmp_path: Path, changes: dict):
    with pytest.raises(StateError, match=SEVERAL):
        load_up(v2(tmp_path, **changes))


@pytest.mark.parametrize("boards", [{}, [], {"Stage": {}}])
def test_a_v2_record_without_valid_boards_is_damaged(tmp_path: Path, boards):
    with pytest.raises(StateError, match="stop the app on the board by hand"):
        load_up(v2(tmp_path, boards=boards))


def test_a_v2_record_keeps_its_whole_setup(tmp_path: Path):
    record = load_up(v2(tmp_path, setup=SETUP))
    assert record.setup == Setup(**SETUP)
    assert load_up(v2(tmp_path, setup={**SETUP, "host_address": None})).setup.host_address is None


def test_a_damaged_record_of_one_board_says_to_stop_the_app_as_before(tmp_path: Path):
    path = v2(tmp_path, settings=3)
    data = json.loads(path.read_text())
    del data["boards"]["stage1"]
    path.write_text(json.dumps(data))
    with pytest.raises(StateError) as error:
        load_up(path)
    assert str(error.value) == (
        f"{path} is damaged (settings is not a table of texts): remove it and stop the app on the "
        "board by hand"
    )


def test_second_lock_holder_is_refused_until_the_first_lets_go(tmp_path: Path):
    state_dir = tmp_path / ".demo"
    with checkout_lock(state_dir):
        with pytest.raises(StateError, match="another ./demo.py up, down, setup or selftest"):
            with checkout_lock(state_dir):
                pytest.fail("the second holder got the lock")
    with checkout_lock(state_dir):
        pass


def test_lock_is_released_when_the_block_fails(tmp_path: Path):
    with pytest.raises(RuntimeError):
        with checkout_lock(tmp_path / ".demo"):
            raise RuntimeError("boom")
    with checkout_lock(tmp_path / ".demo"):
        pass


def fetching(body: str | BaseException):
    urls = []

    def fetch(url: str) -> str:
        urls.append(url)
        if isinstance(body, BaseException):
            raise body
        return body

    fetch.urls = urls
    return fetch


def reply(**health) -> str:
    return json.dumps(health)


@pytest.mark.parametrize(
    ("body", "expected"),
    [
        (reply(instance="i1", ready=True), "ready"),
        (reply(instance="i1", ready=False), "starting"),
        (reply(instance="i1", ready=False, error=""), "starting"),
        (reply(instance="other", ready=True), "other"),
        (reply(ready=True), "other"),
        ("<html>nope</html>", "none"),
        ("", "none"),
        ("[1, 2]", "none"),
        (ConnectionRefusedError(), "none"),
        (TimeoutError(), "none"),
    ],
)
def test_health_mapping(body, expected):
    fetch = fetching(body)
    assert health("http://board:8080", "i1", fetch) == expected
    assert fetch.urls == ["http://board:8080/api/health"]


def test_health_waiting_detail():
    body = reply(instance="i1", ready=False, waiting="loading  models\n(2/3)")
    assert health("http://board:8080", "i1", fetching(body)) == Starting("loading models (2/3)")


def test_health_waiting_is_cut_to_120_characters():
    body = reply(instance="i1", ready=False, waiting="x" * 200)
    assert health("http://board:8080", "i1", fetching(body)) == Starting("x" * 120)


@pytest.mark.parametrize("waiting", [3, "", " \n ", None, ["a"]])
def test_health_waiting_not_text(waiting):
    body = reply(instance="i1", ready=False, waiting=waiting)
    assert health("http://board:8080", "i1", fetching(body)) == "starting"


def test_health_error_wins_over_waiting():
    body = reply(instance="i1", ready=False, error="no frame", waiting="loading")
    assert health("http://board:8080", "i1", fetching(body)) == Failing("no frame")


def test_health_ready_ignores_waiting():
    body = reply(instance="i1", ready=True, waiting="loading")
    assert health("http://board:8080", "i1", fetching(body)) == "ready"


def test_health_failing_carries_the_error_as_one_line():
    body = reply(instance="i1", ready=False, error="the pipeline stopped:\n  no   frame\t\n")
    assert health("http://board:8080", "i1", fetching(body)) == Failing(
        "the pipeline stopped: no frame"
    )


def test_failed_write_leaves_the_old_record(tmp_path: Path, monkeypatch):
    path = tmp_path / "up.json"
    save_up(path, record())

    def failing_fsync(fd):
        raise OSError("disk full")

    monkeypatch.setattr("sima_demo.state.os.fsync", failing_fsync)
    with pytest.raises(OSError):
        save_up(path, record(instance="new-one"))
    monkeypatch.undo()
    assert load_up(path) == record()


def test_save_own_replaces_the_file_and_never_writes_through_a_symlink(tmp_path: Path):
    target = tmp_path / "elsewhere"
    target.write_text("not the library's\n")
    path = tmp_path / ".demo" / "selftest.json"
    path.parent.mkdir()
    path.symlink_to(target)
    save_own(path, "one\n")
    assert path.read_text() == "one\n" and not path.is_symlink()
    assert target.read_text() == "not the library's\n"
    save_own(path, "two\n")
    assert path.read_text() == "two\n"
    assert sorted(p.name for p in path.parent.iterdir()) == ["selftest.json"]  # no temporary left
    (path.parent / "selftest.json.tmp").symlink_to(target)
    with pytest.raises(OSError):
        save_own(path, "three\n")
    assert target.read_text() == "not the library's\n" and path.read_text() == "two\n"


class _Page(BaseHTTPRequestHandler):
    def do_GET(self):
        status, body = self.server.answer
        self.send_response(status)
        self.end_headers()
        self.wfile.write(body.encode())

    def log_message(self, *args):
        pass


@pytest.fixture
def page():
    """A local page whose answer a test sets: `page.answer = (status, body)`."""
    server = HTTPServer(("127.0.0.1", 0), _Page)
    server.answer = (200, "")
    thread = threading.Thread(target=server.serve_forever)
    thread.start()
    server.url = f"http://127.0.0.1:{server.server_port}"
    try:
        yield server
    finally:
        server.shutdown()
        thread.join()
        server.server_close()


@pytest.mark.parametrize(
    ("status", "body", "expected"),
    [
        (200, reply(instance="i1", ready=True), "ready"),
        (503, reply(instance="i1", ready=False, error=None), "starting"),
        (503, reply(instance="i1", ready=False, error="no frame"), Failing("no frame")),
        (404, reply(instance="app2", ready=True), "other"),
        (404, "<html>not found</html>", "none"),
    ],
)
def test_health_over_a_real_http_answer(page, status: int, body: str, expected):
    page.answer = (status, body)
    assert health(page.url, "i1", urlopen_fetch) == expected


def test_health_with_nothing_listening_is_none():
    server = HTTPServer(("127.0.0.1", 0), _Page)
    url = f"http://127.0.0.1:{server.server_port}"
    server.server_close()
    assert health(url, "i1", urlopen_fetch) == "none"


def make_cert(folder: Path, name: str) -> tuple[Path, Path]:
    """A self-signed certificate for `name` (`IP:<address>` or `DNS:<name>`) and its key, made as
    genai-studio makes its page's; skips the test where openssl cannot make one."""
    folder.mkdir(parents=True, exist_ok=True)
    cert, key = folder / "cert.pem", folder / "key.pem"
    made = subprocess.run(
        [
            "openssl",
            "req",
            "-x509",
            "-newkey",
            "ec",
            "-pkeyopt",
            "ec_paramgen_curve:P-256",
            "-nodes",
            "-days",
            "1",
            "-subj",
            "/CN=sima-demo test",
            "-addext",
            f"subjectAltName={name}",
            "-keyout",
            str(key),
            "-out",
            str(cert),
        ],
        capture_output=True,
        check=False,
    )
    if made.returncode != 0:
        pytest.skip("openssl cannot make a certificate here")
    return cert, key


class _IPv6Server(HTTPServer):
    address_family = socket.AF_INET6


def _scoped_loopback() -> str | None:
    """`::1` with the loopback interface's index as its scope id (`::1%1`; glibc takes no
    interface name on an address that is not link-local), None on a machine without `::1` or
    an interface `lo`."""
    try:
        index = socket.if_nametoindex("lo")
        with socket.socket(socket.AF_INET6) as probe:
            probe.bind(("::1", 0))
    except OSError:
        return None
    return f"::1%{index}"


SCOPED_LOOPBACK = _scoped_loopback()
needs_scoped_loopback = pytest.mark.skipif(
    SCOPED_LOOPBACK is None, reason="no ::1 on an interface lo on this machine"
)


@pytest.fixture
def no_proxy_env(monkeypatch):
    """No proxy from the environment: no_proxy lists `::1` but cannot match `[::1%1]`, and
    these tests are about the fetch, not a proxy. urlopen's opener, which read the proxies
    when it was first made, is made again."""
    for name in ("http_proxy", "https_proxy", "all_proxy"):
        monkeypatch.delenv(name, raising=False)
        monkeypatch.delenv(name.upper(), raising=False)
    monkeypatch.setattr(urllib.request, "_opener", None)


@contextmanager
def serving(handler, answer: tuple[int, str] = (200, ""), *, host: str = "127.0.0.1", tls=None):
    """A local page on `host` (an IPv4 or IPv6 address), answering `answer`; HTTPS with the
    certificate and key `tls`."""
    server = (_IPv6Server if ":" in host else HTTPServer)((host, 0), handler)
    if tls is not None:
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        context.load_cert_chain(*tls)
        server.socket = context.wrap_socket(server.socket, server_side=True)
    server.answer = answer
    server.url = f"{'http' if tls is None else 'https'}://{url_host(host)}:{server.server_port}"
    thread = threading.Thread(target=server.serve_forever)
    thread.start()
    try:
        yield server
    finally:
        server.shutdown()
        thread.join()
        server.server_close()


def serving_tls(cert: Path, key: Path, answer: tuple[int, str] = (200, "")):
    """A local HTTPS page on 127.0.0.1 with this certificate, answering `answer`."""
    return serving(_Page, answer, tls=(cert, key))


@pytest.fixture
def tls_page(tmp_path: Path):
    """A local HTTPS page with a self-signed certificate, as Insight in the SDK container has."""
    cert, key = make_cert(tmp_path / "insight", "DNS:insight")
    with serving_tls(cert, key, (200, '{"max_video_channels": 48}')) as server:
        yield server


def test_https_on_this_host_does_not_verify_the_self_signed_certificate(tls_page):
    url = f"https://127.0.0.1:{tls_page.server_port}/api/viewer-url"
    assert json.loads(urlopen_fetch(url)) == {"max_video_channels": 48}


def test_https_by_any_other_name_verifies_the_certificate(tls_page):
    url = f"https://localhost:{tls_page.server_port}/api/viewer-url"
    with pytest.raises(OSError, match="CERTIFICATE_VERIFY_FAILED"):
        urlopen_fetch(url)


class _Redirect(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/moved":
            self.send_response(302)
            self.send_header("Location", self.server.location)
            self.end_headers()
            return
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b"answered here")

    def log_message(self, *args):
        pass


@pytest.fixture
def other_host():
    """A plain HTTP page on another loopback address, which a redirect could lead to."""
    server = HTTPServer(("127.0.0.2", 0), _Redirect)
    thread = threading.Thread(target=server.serve_forever)
    thread.start()
    try:
        yield server
    finally:
        server.shutdown()
        thread.join()
        server.server_close()


def test_https_on_this_host_follows_no_redirect_to_another_host(tls_page, other_host):
    tls_page.RequestHandlerClass = _Redirect
    port = tls_page.server_port
    tls_page.location = f"https://127.0.0.1:{port}/here"
    assert urlopen_fetch(f"https://127.0.0.1:{port}/moved") == "answered here"
    tls_page.location = f"http://127.0.0.2:{other_host.server_port}/elsewhere"
    with pytest.raises(OSError, match="another host"):
        urlopen_fetch(f"https://127.0.0.1:{port}/moved")


# --- a page with its own certificate (pinned) -----------------------------------------------------


def test_a_pinned_https_page_is_checked_against_its_own_certificate(tmp_path: Path):
    cert, key = make_cert(tmp_path / "page", "IP:127.0.0.1")
    with serving_tls(cert, key, (200, reply(instance="i1", ready=True))) as page:
        assert health(page.url, "i1", partial(urlopen_fetch, cafile=str(cert))) == "ready"


def test_a_pinned_page_with_another_certificate_is_refused_also_on_this_host(tmp_path: Path):
    cert, _ = make_cert(tmp_path / "page", "IP:127.0.0.1")
    other_cert, other_key = make_cert(tmp_path / "other", "IP:127.0.0.1")
    with serving_tls(other_cert, other_key, (200, reply(instance="i1", ready=True))) as page:
        assert urlopen_fetch(f"{page.url}/api/health")  # unpinned, this host is not checked
        with pytest.raises(PageCertificateError, match=f"does not show the certificate {cert}"):
            urlopen_fetch(f"{page.url}/api/health", cafile=str(cert))
        # not a page that is not there yet: health does not wait for it
        with pytest.raises(PageCertificateError):
            health(page.url, "i1", partial(urlopen_fetch, cafile=str(cert)))


def test_a_pinned_page_reached_by_another_name_than_its_certificates_is_refused(tmp_path: Path):
    cert, key = make_cert(tmp_path / "page", "IP:192.0.2.10")
    with serving_tls(cert, key) as page:
        with pytest.raises(PageCertificateError, match="192.0.2.10|127.0.0.1"):
            urlopen_fetch(f"{page.url}/api/health", cafile=str(cert))


@needs_scoped_loopback
def test_a_pinned_page_at_a_scoped_ipv6_address_is_checked_without_the_scope(
    tmp_path: Path, no_proxy_env
):
    # The connection goes to ::1%1; the certificate, for ::1, is checked against ::1.
    cert, key = make_cert(tmp_path / "page", "IP:::1")
    answer = (200, reply(instance="i1", ready=True))
    with serving(_Page, answer, host="::1", tls=(cert, key)) as page:
        url = f"https://{url_host(SCOPED_LOOPBACK)}:{page.server_port}"
        assert url.startswith("https://[::1%25")
        assert health(url, "i1", partial(urlopen_fetch, cafile=str(cert))) == "ready"


def test_the_name_a_pinned_certificate_is_checked_against_drops_the_scope(tmp_path: Path):
    assert without_scope_id("fe80::2%eth0") == "fe80::2"
    assert [without_scope_id(host) for host in ("::1", "devkit", "192.0.2.10")] == [
        "::1",
        "devkit",
        "192.0.2.10",
    ]
    cert, _ = make_cert(tmp_path / "page", "IP:fe80::2")
    context = _pinned_context("https://[fe80::2%25eth0]:8443", str(cert))
    with socket.socket(socket.AF_INET6) as sock:
        wrapped = context.wrap_socket(
            sock, server_hostname="fe80::2%eth0", do_handshake_on_connect=False
        )
        assert wrapped.server_hostname == "fe80::2"


@needs_scoped_loopback
def test_a_url_host_url_with_a_scope_id_is_fetched(no_proxy_env):
    with serving(_Page, (200, "answered"), host="::1") as page:
        url = f"http://{url_host(SCOPED_LOOPBACK)}:{page.server_port}/"
        assert url.startswith("http://[::1%25")
        assert urlopen_fetch(url) == "answered"
        assert http_status(url) == 200


def test_a_pinned_page_without_its_certificate_file_says_so(tmp_path: Path):
    missing = tmp_path / "tls" / "cert.pem"
    with pytest.raises(PageCertificateError, match=f"no certificate {missing}"):
        urlopen_fetch("https://127.0.0.1:9/api/health", cafile=str(missing))


def test_a_pinned_page_that_does_not_answer_is_none(tmp_path: Path):
    cert, _ = make_cert(tmp_path / "page", "IP:127.0.0.1")
    server = HTTPServer(("127.0.0.1", 0), _Page)
    url = f"https://127.0.0.1:{server.server_port}"
    server.server_close()
    assert health(url, "i1", partial(urlopen_fetch, cafile=str(cert))) == "none"


def test_a_certificate_for_a_plain_http_page_is_refused(tmp_path: Path):
    cert, _ = make_cert(tmp_path / "page", "IP:127.0.0.1")
    with pytest.raises(ValueError, match="https"):
        urlopen_fetch("http://127.0.0.1:9/api/health", cafile=str(cert))


@pytest.mark.parametrize("kind", ["directory", "unreadable"])
def test_a_pinned_page_whose_certificate_file_cannot_be_read_says_so(tmp_path: Path, kind: str):
    cert = tmp_path / "cert.pem"
    if kind == "directory":
        cert.mkdir()
    else:
        cert.write_text("x")
        cert.chmod(0)
        if os.access(cert, os.R_OK):
            pytest.skip("this user reads files whatever their mode (root)")
    with pytest.raises(PageCertificateError, match=f"cannot read the certificate {cert}"):
        urlopen_fetch("https://127.0.0.1:9/api/health", cafile=str(cert))
