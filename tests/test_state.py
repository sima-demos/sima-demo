import json
import os
import ssl
import subprocess
import threading
from contextlib import contextmanager
from functools import partial
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest
from fakes import FakeBoard

from sima_demo.boards import Board
from sima_demo.context import Layout
from sima_demo.remote import BoardUnreachable, Remote
from sima_demo.state import (
    Failing,
    PageCertificateError,
    StateError,
    UpRecord,
    app_pids,
    checkout_lock,
    health,
    load_up,
    save_up,
    urlopen_fetch,
)

BOARD = Board(host="board.local", user="sima", port=2222, folder="/data/demos", name="lab")


def record(**changes) -> UpRecord:
    values = dict(
        instance="abc-123",
        board=BOARD,
        mode="copy",
        board_dir="/home/sima/sima-demo/app/checkout",
        state_dir="/home/sima/sima-demo/app/state",
        transport="rsync",
        started="2026-12-11T10:00:00+00:00",
    )
    return UpRecord(**{**values, **changes})


def test_record_round_trips_with_an_int_port(tmp_path: Path):
    path = tmp_path / ".demo" / "up.json"
    save_up(path, record())
    assert load_up(path) == record()
    assert isinstance(load_up(path).board.port, int)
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
    del data["board"]["offline"], data["board"]["link_address"]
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
    assert Layout.of_record(load_up(path)).board_dir == "/demo"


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


def test_second_lock_holder_is_refused_until_the_first_lets_go(tmp_path: Path):
    state_dir = tmp_path / ".demo"
    with checkout_lock(state_dir):
        with pytest.raises(StateError, match="another ./demo.py up, down or setup is running"):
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


def make_remote(board: FakeBoard) -> Remote:
    return Remote(BOARD, board)


def test_app_pids_greps_the_marked_environments():
    fake = FakeBoard()
    fake.on("grep -lzx", stdout="4242 17\n")
    assert app_pids(make_remote(fake), "abc-123") == [4242, 17]
    command = fake.remote_commands[-1]
    assert "-lzx DEMO_INSTANCE=abc-123 /proc/[0-9]*/environ" in command


def test_no_output_from_the_search_means_no_processes():
    fake = FakeBoard()  # grep found no environment with this mark
    assert app_pids(make_remote(fake), "abc-123") == []


def test_app_pids_refuses_an_instance_that_could_inject_a_command():
    fake = FakeBoard()
    for bad in ("", "a b", "x; reboot", "a$(id)", "a\nb", "a_b"):
        with pytest.raises(StateError):
            app_pids(make_remote(fake), bad)
    assert fake.remote_commands == []


def test_app_pids_raises_when_the_board_does_not_answer():
    fake = FakeBoard(unreachable=True)
    with pytest.raises(BoardUnreachable):
        app_pids(make_remote(fake), "abc-123")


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


@pytest.mark.parametrize("output", ["12 abc\n", "Permission denied\n", "-5", "1.5"])
def test_app_pids_refuses_output_that_is_not_process_ids(output: str):
    fake = FakeBoard()
    fake.on("grep -lzx", stdout=output)
    with pytest.raises(StateError, match="sima@board.local"):
        app_pids(make_remote(fake), "abc-123")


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


@contextmanager
def serving_tls(cert: Path, key: Path, answer: tuple[int, str] = (200, "")):
    """A local HTTPS page on 127.0.0.1 with this certificate, answering `answer`."""
    server = HTTPServer(("127.0.0.1", 0), _Page)
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.load_cert_chain(cert, key)
    server.socket = context.wrap_socket(server.socket, server_side=True)
    server.answer = answer
    server.url = f"https://127.0.0.1:{server.server_port}"
    thread = threading.Thread(target=server.serve_forever)
    thread.start()
    try:
        yield server
    finally:
        server.shutdown()
        thread.join()
        server.server_close()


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
