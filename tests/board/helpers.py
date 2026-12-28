"""What the board tests share: a fake Insight, a page server on a free port, a plain GET, the
fake pyneat's folder, a worker launched as a supervisor launches one, a wait for a condition."""

import json
import os
import socket
import subprocess
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import TextIO

from sima_demo_board.server import PageServer
from sima_demo_board.worker import STATUS_FD

FAKE_PYNEAT = Path(__file__).parent / "fake"  # holds the fake `pyneat` package
# A time in the library's log format (`sima_demo_board.log.stamp`).
STAMP = r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d[+-]\d\d:\d\d"


class FakeInsight(ThreadingHTTPServer):
    """Answers an offer POST with what the test sets, and remembers the requests."""

    def __init__(self):
        super().__init__(("127.0.0.1", 0), _FakeInsightHandler)
        self.answer = (200, b'{"type": "answer", "sdp": "v=0 answer"}')
        self.requests = []
        threading.Thread(target=self.serve_forever, daemon=True).start()


class _FakeInsightHandler(BaseHTTPRequestHandler):
    def do_POST(self):
        body = self.rfile.read(int(self.headers["Content-Length"]))
        self.server.requests.append((self.path, body))
        status, payload = self.server.answer
        self.send_response(status)
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, *args):
        pass


def start(page_dir, insight_url="http://127.0.0.1:9", **options):
    """The page server on a free port, relaying offers to insight_url's offer path for a channel."""
    options = {
        "config": {"channel": 3},
        "health": lambda: {"ready": False, "error": None},
        "instance": "mark-1",
        **options,
    }
    server = PageServer(
        0, page_dir=page_dir, offer_url=insight_url + "/offer/{channel}?x=1", **options
    )
    scheme = "https" if options.get("ssl_context") else "http"
    return server.start(), f"{scheme}://127.0.0.1:{server.server_address[1]}"


def get(url, data=None, context=None):
    """(status, content type, body) of a GET, or of a POST with `data`."""
    try:
        request = urllib.request.Request(url, data=data)
        with urllib.request.urlopen(request, timeout=5, context=context) as answer:
            return answer.status, answer.headers.get("Content-Type"), answer.read()
    except urllib.error.HTTPError as error:
        return error.code, error.headers.get("Content-Type"), error.read()


def error_code(body):
    return json.loads(body)["error"]["code"]


def has_ipv6_loopback() -> bool:
    """Whether this machine has `::1` (a container without IPv6 has not)."""
    try:
        with socket.socket(socket.AF_INET6) as probe:
            probe.bind(("::1", 0))
    except OSError:
        return False
    return True


def launch_worker(argv, env) -> tuple[subprocess.Popen, TextIO]:
    """`argv` started with `env` as a supervisor starts a worker (its status pipe in
    DEMO_STATUS_FD, its stdin a pipe; its stdout dropped): the process and the reading end of
    its status pipe."""
    read, write = os.pipe()
    process = subprocess.Popen(
        argv,
        env={**env, STATUS_FD: str(write)},
        pass_fds=(write,),
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
    )
    os.close(write)
    return process, os.fdopen(read)


def wait_for(condition, timeout: float = 10.0) -> None:
    """Returns once `condition()` is true; AssertionError after `timeout` seconds."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if condition():
            return
        time.sleep(0.02)
    raise AssertionError("condition not met in time")
