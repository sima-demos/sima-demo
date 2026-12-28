"""The page server: the built page, the demo's API and its events, on the board (stdlib only: the
board's venv has no web framework). Every demo's board app builds on it.

Built in:

- `GET /api/config`: what the page shows about the demo (`config`, a dict or a callable).
- `GET /api/health`: the app's `health()` plus `instance` (the mark `./demo.py up` gave the start,
  `DEMO_INSTANCE`) and `error` (None unless the app says) and `waiting` (only when the app
  sets it while not ready: one line saying what it waits for); 200 once `ready`, else 503. `up`
  waits for it and `status` reads it.
- `GET /api/events`: server-sent events, the dicts the app `publish`es (or `every` publishes), each
  to every page that listens; `initial_events` first for a page that just connected, a keep-alive
  comment when nothing happens. With `run_mark`, a page that connects gets
  `{"type": "app", "run": ...}` before them: the mark of this run of the app (`server.run`, new
  at each start of it). Another mark than the page had means the app started again (what it
  replays is new), the same one a reconnect.
- `POST /api/offer?channel=N`: the page's WebRTC offer, relayed to Insight at `offer_url`
  (`{channel}` filled in), status and body unchanged. Insight refuses offers from pages of
  another origin, so the page cannot post there itself.
- Anything else under `api_prefixes` (`/api/`): 404. Any other path: a file of the page, or its
  index.html for the page's routes; 503 while the page is not built.

The demo's own routes go in `routes`, `{("POST", "/api/mode"): handler}`. A path ending in `/`
matches everything under it (`request.rest` is the remainder). A handler gets a `Request` and
returns `(status, body bytes, content type)`, the same with a dict of headers (or None, for none)
as a fourth item, or a JSON-able value (answered with 200); it raises `ApiError` for an error the
page should see, or answers itself with `request.stream(...)`. Every answer carries
`Cache-Control: no-cache` unless its headers name a `Cache-Control` of their own (`no-store`,
say), which replaces it.

With an `ssl_context` the server speaks HTTPS (each handshake in its connection's own thread);
`page_tls(cert)` is the one for the certificate and key the demo's `page_certificate` step makes.
It listens on every IPv4 and, where the board has IPv6, every IPv6 address, so the page answers
whichever address the board was given by.
"""

import http.client
import json
import os
import queue
import re
import secrets
import socket
import ssl
import sys
import threading
import traceback
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, BinaryIO
from urllib.parse import parse_qs, unquote, urlparse

CONTENT_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".mjs": "text/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".json": "application/json",
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".ico": "image/x-icon",
    ".woff": "font/woff",
    ".woff2": "font/woff2",
    ".txt": "text/plain; charset=utf-8",
}
MAX_OFFER_BYTES = 64 * 1024  # Insight's own limit
KEY_FILE = "key.pem"  # the page's key, beside its certificate
# Every answer's headers, unless it gives its own of the name (in any case): a page always asks
# again, so a new build or a changed answer is seen at once.
DEFAULT_HEADERS = {"Cache-Control": "no-cache"}
OWN_HEADERS = ("Content-Type", "Content-Length")  # an answer's own, never given as headers
BUILT_IN = (
    ("GET", "/api/config"),
    ("GET", "/api/health"),
    ("GET", "/api/events"),
    ("POST", "/api/offer"),
)


def page_tls(cert: Path) -> ssl.SSLContext:
    """The server TLS context of the page's certificate `cert` and the key beside it
    (`key.pem`), as `sima_demo.steps.tls.page_certificate` makes them; SystemExit saying so when
    they are missing or cannot be loaded."""
    key = cert.parent / KEY_FILE
    if not (cert.is_file() and key.is_file()):
        raise SystemExit(
            f"no certificate and key for the page at {cert} and {KEY_FILE}: "
            "./demo.py setup makes them"
        )
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    try:
        context.load_cert_chain(cert, key)
    except (OSError, ssl.SSLError) as error:
        raise SystemExit(
            f"the page's certificate {cert} or its key cannot be loaded ({error}): remove "
            "both, then ./demo.py setup makes them again"
        ) from None
    return context


def answer_headers(headers: Mapping[str, str] | None) -> dict[str, str]:
    """The headers of an answer besides its Content-Type and Content-Length: `DEFAULT_HEADERS`,
    each replaced by a header of `headers` (None: none) of the same name in any case, and
    `headers`. ValueError for a Content-Type or Content-Length in `headers`: the answer sets
    those."""
    headers = headers or {}
    given = {name.lower(): name for name in headers}
    for name in OWN_HEADERS:
        if name.lower() in given:
            raise ValueError(f"{given[name.lower()]} is the answer's own, not one of its headers")
    defaults = {name: value for name, value in DEFAULT_HEADERS.items() if name.lower() not in given}
    return {**defaults, **headers}


def api_error(code: str, message: str) -> dict:
    """An error in Insight's shape, so the page handles the relay's and Insight's alike."""
    return {"error": {"code": code, "message": message}}


class ApiError(Exception):
    """An answer the page should see as `{"error": {"code", "message"}}` with this status."""

    def __init__(self, status: int, code: str, message: str):
        super().__init__(message)
        self.status, self.code, self.message = status, code, message


class Request:
    """What a route's handler sees of the request."""

    def __init__(self, handler: BaseHTTPRequestHandler, url, rest: str):
        self._handler = handler
        self.method: str = handler.command
        self.path: str = url.path
        self.query: dict[str, str] = {k: v[0] for k, v in parse_qs(url.query).items()}
        self.headers = handler.headers
        # For a prefix route, the path after the prefix, URL-decoded and otherwise as sent: it may
        # hold `..` and `/`, so a handler that maps it to files must check where it ends up.
        self.rest = rest

    def body(self, limit: int, too_large: str = "too_large") -> bytes:
        """The request body: ApiError 400 without a valid Content-Length, 413 (code `too_large`)
        above `limit`."""
        length = self.headers.get("Content-Length", "")
        if not re.fullmatch(r"\d{1,9}", length):
            raise ApiError(400, "invalid_request", "the request needs a Content-Length")
        if int(length) > limit:
            raise ApiError(413, too_large, f"the request is larger than {limit} bytes")
        return self._handler.rfile.read(int(length))

    def stream(
        self, status: int, content_type: str, headers: Mapping[str, str] | None = None
    ) -> BinaryIO:
        """Sends the headers of an answer whose length is not known yet (it ends when the
        connection closes) and returns the stream to write it to. `headers` replace the defaults
        of the same name (`answer_headers`)."""
        self._handler.start_stream(status, content_type, headers)
        return self._handler.wfile


Handler = Callable[[Request], Any]


class _Listener:
    """One page's event queue, bounded so a tab that stops reading is dropped, never waited for."""

    def __init__(self, maxsize: int):
        self.queue: queue.Queue[dict | None] = queue.Queue(maxsize)
        self.closed = False

    def close(self) -> None:
        self.closed = True
        # Wakes its stream; a full queue is read until `closed` is seen anyway.
        try:
            self.queue.put_nowait(None)
        except queue.Full:
            pass


class PageServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(
        self,
        port: int,
        *,
        page_dir: Path,
        offer_url: str,
        config: dict | Callable[[], dict],
        health: Callable[[], dict],
        routes: Mapping[tuple[str, str], Handler] | None = None,
        instance: str | None = None,
        initial_events: Callable[[], list[dict]] = list,
        api_prefixes: tuple[str, ...] = ("/api/",),
        ssl_context: ssl.SSLContext | None = None,
        keep_alive_s: float = 15.0,
        max_queued_events: int = 1000,
        run_mark: bool = False,
    ):
        routes = dict(routes or {})
        for method, path in BUILT_IN:
            if (method, path) in routes:
                raise ValueError(f"{method} {path} is built in")
        if socket.has_dualstack_ipv6():  # one socket for both, IPv4 clients as ::ffff:a.b.c.d
            self.address_family = socket.AF_INET6
            super().__init__(("::", port), _Handler)
        else:
            super().__init__(("0.0.0.0", port), _Handler)
        self.page_dir = page_dir.resolve()
        self.offer_url = offer_url  # with {channel} for the channel's number
        self.config = config
        self.health = health
        self.routes = routes
        self.instance = os.environ.get("DEMO_INSTANCE", "") if instance is None else instance
        # This run's mark, the `app` event a page gets first with `run_mark`. DEMO_INSTANCE is
        # up's, which an up that starts only the app again keeps: the run is this process's.
        self.run = secrets.token_hex(8)
        self.run_mark = run_mark
        self.initial_events = initial_events
        self.api_prefixes = api_prefixes
        self.ssl_context = ssl_context
        self.keep_alive_s = keep_alive_s
        self.max_queued_events = max_queued_events
        self.stopping = threading.Event()
        self.insight_tls = ssl._create_unverified_context()  # Insight's own certificate
        self._listeners: list[_Listener] = []
        # Held by `publish` and `subscribe`. An app that keeps events to replay in `initial_events`
        # appends and publishes them while holding it, so a new page gets each event exactly once.
        # `initial_events` and each `every`'s `make_event` run under it (when a page connects), so
        # they must not take a lock the app holds while it calls `publish`: that is a lock-order
        # deadlock.
        self.events_lock = threading.RLock()
        self._tickers: list[tuple[float, Callable[[], dict], bool]] = []
        self._ticker_threads: list[threading.Thread] = []
        self._started = False

    def start(self) -> "PageServer":
        if self._started:
            raise RuntimeError("the page server is already started")
        self._started = True
        threading.Thread(
            target=self.serve_forever, args=(0.05,), name="page-server", daemon=True
        ).start()
        for ticker in self._tickers:
            self._run_ticker(*ticker)
        return self

    def every(
        self, interval_s: float, make_event: Callable[[], dict], only_while_listening: bool = True
    ) -> None:
        """Publishes `make_event()` every `interval_s` seconds from a thread of the server (started
        with it, ended by `stop`), by default only while a page listens. A page that connects gets
        the current `make_event()` at once, so it need not wait for the next tick."""
        ticker = (interval_s, make_event, only_while_listening)
        self._tickers.append(ticker)
        if self._started:
            self._run_ticker(*ticker)

    def _run_ticker(self, interval_s, make_event, only_while_listening) -> None:
        def run():
            while not self.stopping.wait(interval_s):
                if self.listening() or not only_while_listening:
                    event = self._tick(make_event)
                    if event is not None:
                        self.publish(event)

        thread = threading.Thread(target=run, name="page-events", daemon=True)
        self._ticker_threads.append(thread)
        thread.start()

    @staticmethod
    def _tick(make_event: Callable[[], dict]) -> dict | None:
        """`make_event()`, or None after logging why it raised: one bad tick must not end the
        ticker, nor keep a page from connecting."""
        try:
            return make_event()
        except Exception:
            traceback.print_exc()
            return None

    def stop(self) -> None:
        self.stopping.set()  # ends the event streams
        with self.events_lock:
            for listener in self._listeners:
                listener.close()
        for thread in self._ticker_threads:
            thread.join(timeout=2)
        self.shutdown()
        self.server_close()

    def server_bind(self):
        if self.address_family == socket.AF_INET6:
            self.socket.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 0)
        super().server_bind()

    def get_request(self):
        connection, address = super().get_request()
        if self.ssl_context is not None:  # the handshake runs in the connection's own thread
            connection = self.ssl_context.wrap_socket(
                connection, server_side=True, do_handshake_on_connect=False
            )
        return connection, address

    def handle_error(self, request, client_address):
        if isinstance(sys.exc_info()[1], (ConnectionError, TimeoutError, ssl.SSLError)):
            return  # a browser that went away mid-request is no error worth a log line
        super().handle_error(request, client_address)

    def publish(self, event: dict) -> None:
        """Sends `event` to every page listening on /api/events."""
        with self.events_lock:
            for listener in list(self._listeners):
                try:
                    listener.queue.put_nowait(event)
                except queue.Full:  # a tab that stopped reading: dropped
                    listener.closed = True
                    self._listeners.remove(listener)

    def listening(self) -> bool:
        """Whether any page listens on /api/events (an app may skip costly events if not)."""
        return self.listener_count() > 0

    def listener_count(self) -> int:
        with self.events_lock:
            return sum(not listener.closed for listener in self._listeners)

    def subscribe(self) -> tuple[_Listener, list[dict]]:
        """A new listener and the events it starts with (with `run_mark` the `app` event with
        this run's mark, then the app's `initial_events` and the current value of each `every`).
        Both are taken under the lock `publish` takes, so no event is in the starting events and
        in the queue as well, and none falls between them."""
        listener = _Listener(self.max_queued_events)
        with self.events_lock:
            mark = [{"type": "app", "run": self.run}] if self.run_mark else []
            ticks = (self._tick(make) for _, make, _ in self._tickers)
            first = [
                *mark,
                *self.initial_events(),
                *(event for event in ticks if event is not None),
            ]
            self._listeners.append(listener)
        return listener, first

    def unsubscribe(self, listener: _Listener) -> None:
        with self.events_lock:
            if listener in self._listeners:
                self._listeners.remove(listener)


class _Handler(BaseHTTPRequestHandler):
    server: PageServer
    timeout = 15  # a client that stops sending mid-request does not hold a thread for long

    headers_sent = False  # set once a status line is out: an error then cannot send another

    def setup(self):
        self.request.settimeout(self.timeout)
        self.shook_hands = True
        if self.server.ssl_context is not None:
            try:
                self.request.do_handshake()
            except (ssl.SSLError, OSError):  # plain HTTP to this port, a browser that distrusts us
                self.shook_hands = False
        super().setup()

    def handle(self):
        if self.shook_hands:
            super().handle()

    def do_GET(self):
        self._dispatch()

    def do_POST(self):
        self._dispatch()

    def _dispatch(self):
        self.headers_sent = False
        url = urlparse(self.path)
        path = url.path
        server = self.server
        try:
            if self.command == "GET" and path == "/api/config":
                config = server.config() if callable(server.config) else server.config
                self._json(200, config)
            elif self.command == "GET" and path == "/api/health":
                health = self._health()
                self._json(200 if health.get("ready") else 503, health)
            elif self.command == "GET" and path == "/api/events":
                self._events()
            elif self.command == "POST" and path == "/api/offer":
                self._offer(Request(self, url, ""))
            elif (route := self._route(path)) is not None:
                handler, rest = route
                self._answer(handler, Request(self, url, rest))
            elif path.startswith(server.api_prefixes):
                self._json(404, api_error("not_found", "no such route"))
            elif self.command == "GET":
                self._page(unquote(path))
            else:
                self._json(404, api_error("not_found", "no such route"))
        except (ConnectionError, TimeoutError):
            raise
        except ApiError as error:
            self._fail(error.status, api_error(error.code, error.message))
        except Exception:
            self._fail(500, api_error("internal_error", "the demo failed to answer"))

    def _fail(self, status: int, error: dict):
        """Answers with `error`, unless an answer is already under way (`request.stream`, events):
        a second status would end up in its body, so the error is only logged and the connection
        closed."""
        if self.headers_sent:
            self.server.handle_error(self.request, self.client_address)
            self.close_connection = True
        else:
            if status == 500:
                self.server.handle_error(self.request, self.client_address)  # logged by the base
            self._json(status, error)

    def _health(self) -> dict:
        """The app's health with `instance` (and `error`). An app whose health raises is
        not ready, and says why: the host must still see the instance to know it is the app it
        started."""
        try:
            return {
                "error": None,
                **self.server.health(),
                "instance": self.server.instance,
            }
        except Exception as error:
            self.server.handle_error(self.request, self.client_address)
            reason = str(error) or type(error).__name__
            return {"ready": False, "error": reason, "instance": self.server.instance}

    def _route(self, path: str) -> tuple[Handler, str] | None:
        handler = self.server.routes.get((self.command, path))
        if handler is not None:
            return handler, ""
        for (method, prefix), handler in self.server.routes.items():
            if method == self.command and prefix.endswith("/") and path.startswith(prefix):
                return handler, unquote(path[len(prefix) :])
        return None

    def _answer(self, handler: Handler, request: Request):
        result = handler(request)
        if self.headers_sent:  # the handler answered itself, with `request.stream`
            return
        if isinstance(result, tuple) and len(result) in (3, 4):
            self._send(*result)
        else:
            self._json(200, result)

    def _offer(self, request: Request):
        channel = request.query.get("channel", "")
        if not re.fullmatch(r"\d{1,2}", channel):
            raise ApiError(400, "invalid_request", "channel must be a number")
        body = request.body(MAX_OFFER_BYTES, too_large="offer_too_large")
        try:
            upstream = urllib.request.Request(
                self.server.offer_url.replace("{channel}", channel),
                data=body,
                method="POST",
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(
                upstream, timeout=15, context=self.server.insight_tls
            ) as answer:
                status, payload = answer.status, answer.read()
        except urllib.error.HTTPError as error:
            status, payload = error.code, error.read()
        except (urllib.error.URLError, http.client.HTTPException, OSError, ValueError) as error:
            raise ApiError(
                502, "insight_unreachable", f"Insight does not answer: {error}"
            ) from None
        self._send(status, payload, "application/json")

    def _events(self):
        server = self.server
        listener, first = server.subscribe()
        try:
            self.start_stream(200, "text/event-stream")
            for event in first:
                self._event(event)
            while not server.stopping.is_set() and not listener.closed:
                try:
                    event = listener.queue.get(timeout=server.keep_alive_s)
                except queue.Empty:
                    self.wfile.write(b": keep-alive\n\n")
                    self.wfile.flush()
                    continue
                if event is None:  # the server stops
                    break
                self._event(event)
        except OSError:
            pass  # the tab went away
        finally:
            server.unsubscribe(listener)

    def start_stream(
        self, status: int, content_type: str, headers: Mapping[str, str] | None = None
    ):
        """The headers of an answer that ends when the connection closes; `headers` replace the
        defaults of the same name (`answer_headers`)."""
        extra = answer_headers(headers)  # before anything is sent: a refusal is a 500 still
        self.headers_sent = True
        self.close_connection = True
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self._send_headers(extra)

    def _event(self, event: dict):
        self.wfile.write(b"data: " + json.dumps(event).encode() + b"\n\n")
        self.wfile.flush()

    def _page(self, path: str):
        """A file of the page by its path; index.html for a path without an extension (the page's
        routes). Looked up per request, so a new build needs no restart."""
        root = self.server.page_dir
        index = root / "index.html"
        if not index.is_file():
            self._json(503, api_error("page_not_built", "the page is not built: ./demo.py setup"))
            return
        name = path.lstrip("/")
        try:
            target = (root / name).resolve()
        except (OSError, ValueError):  # a NUL in the path, say
            target = None
        if name and target is not None and target.is_relative_to(root) and target.is_file():
            self._file(target)
        elif "." in name.rsplit("/", 1)[-1]:
            self._json(404, api_error("not_found", "no such file"))
        else:
            self._file(index)

    def _file(self, path: Path):
        try:
            payload = path.read_bytes()
        except OSError:  # gone between the lookup and the read: the page is being built again
            self._json(503, api_error("page_not_built", "the page is being built: try again"))
            return
        self._send(200, payload, CONTENT_TYPES.get(path.suffix, "application/octet-stream"))

    def _json(self, status: int, data):
        self._send(status, json.dumps(data).encode(), "application/json")

    def _send(
        self,
        status: int,
        payload: bytes,
        content_type: str,
        headers: Mapping[str, str] | None = None,
    ):
        """A whole answer; `headers` replace the defaults of the same name (`answer_headers`)."""
        extra = answer_headers(headers)  # before anything is sent: a refusal is a 500 still
        self.headers_sent = True
        try:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(payload)))
            self._send_headers(extra)
            self.wfile.write(payload)
        except (BrokenPipeError, ConnectionResetError):
            pass  # the client went away

    def _send_headers(self, headers: Mapping[str, str]):
        for name, value in headers.items():
            self.send_header(name, value)
        self.end_headers()

    def log_message(self, *args):
        pass  # requests are not worth a log line on a booth
