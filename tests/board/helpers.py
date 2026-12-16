"""What the board tests share: a fake Insight, a page server on a free port, a plain GET."""

import json
import socket
import threading
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from sima_demo_board.server import PageServer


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
