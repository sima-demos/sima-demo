import http.client
import json
import shutil
import socket
import ssl
import subprocess
import threading
import urllib.request

import pytest
from helpers import error_code, get, has_ipv6_loopback, start

from sima_demo_board.server import ApiError, PageServer, answer_headers, page_tls


def test_config_is_a_dict_or_a_callable(page_dir):
    for config in ({"channel": 3}, lambda: {"channel": 3}):
        server, url = start(page_dir, config=config)
        try:
            assert get(url + "/api/config") == (200, "application/json", b'{"channel": 3}')
        finally:
            server.stop()


def test_health_is_503_until_ready_and_names_the_instance(page_dir):
    for ready, status in ((False, 503), (True, 200)):
        server, url = start(page_dir, health=lambda ready=ready: {"ready": ready, "results": 5})
        try:
            code, _, body = get(url + "/api/health")
            assert code == status
            # `instance` comes from the base; `error` is there for the host even if the app has none
            assert json.loads(body) == {
                "ready": ready,
                "results": 5,
                "error": None,
                "instance": "mark-1",
            }
        finally:
            server.stop()


def test_health_shows_the_apps_error(page_dir):
    server, url = start(page_dir, health=lambda: {"ready": False, "error": "no camera"})
    try:
        code, _, body = get(url + "/api/health")
        assert (code, json.loads(body)["error"]) == (503, "no camera")
    finally:
        server.stop()


def test_health_has_no_waiting_unless_the_app_sets_it(page_dir):
    server, url = start(page_dir, health=lambda: {"ready": False})
    try:
        _, _, body = get(url + "/api/health")
        assert json.loads(body) == {"ready": False, "error": None, "instance": "mark-1"}
    finally:
        server.stop()


def test_health_passes_waiting(page_dir):
    server, url = start(
        page_dir, health=lambda: {"ready": False, "waiting": "loading Llama (2 of 3 models)"}
    )
    try:
        code, _, body = get(url + "/api/health")
        assert (code, json.loads(body)["waiting"]) == (503, "loading Llama (2 of 3 models)")
    finally:
        server.stop()


def test_the_instance_defaults_to_the_environment(page_dir, monkeypatch):
    monkeypatch.setenv("DEMO_INSTANCE", "from-env")
    server = PageServer(
        0, page_dir=page_dir, offer_url="", config={}, health=lambda: {"ready": True}
    ).start()
    try:
        port = server.server_address[1]
        assert json.loads(get(f"http://127.0.0.1:{port}/api/health")[2])["instance"] == "from-env"
    finally:
        server.stop()


@pytest.mark.skipif(not has_ipv6_loopback(), reason="no ::1 on this machine")
def test_the_page_answers_on_ipv4_and_ipv6(page_dir):
    # A board given by an IPv6 address shows its page at https://[address]:port.
    server, _ = start(page_dir, health=lambda: {"ready": True})
    try:
        for host in ("127.0.0.1", "::1"):
            connection = http.client.HTTPConnection(host, server.server_address[1], timeout=5)
            try:
                connection.request("GET", "/api/health")
                assert connection.getresponse().status == 200
            finally:
                connection.close()
    finally:
        server.stop()


def read_events(stream, count):
    """The next `count` events of a server-sent stream; comments (keep-alives) are skipped."""
    events = []
    while len(events) < count:
        line = stream.readline()
        assert line, "the stream ended"
        if line.startswith(b"data: "):
            events.append(json.loads(line.removeprefix(b"data: ")))
    return events


def wait_for_listener(server):
    for _ in range(200):
        if server.listening():
            return
        threading.Event().wait(0.01)
    raise AssertionError("nobody listens")


def test_published_events_reach_every_listener(page_dir):
    server, url = start(page_dir)
    try:
        with (
            urllib.request.urlopen(url + "/api/events", timeout=5) as a,
            urllib.request.urlopen(url + "/api/events", timeout=5) as b,
        ):
            assert a.headers["Content-Type"] == "text/event-stream"
            while server.listener_count() < 2:
                threading.Event().wait(0.01)
            server.publish({"type": "stats", "fps": 29.5})
            server.publish({"type": "stats", "fps": 30})
            for stream in (a, b):
                assert read_events(stream, 2) == [
                    {"type": "stats", "fps": 29.5},
                    {"type": "stats", "fps": 30},
                ]
    finally:
        server.stop()


def test_a_new_listener_first_gets_the_initial_events(page_dir):
    server, url = start(page_dir, initial_events=lambda: [{"type": "status", "n": 1}])
    try:
        with urllib.request.urlopen(url + "/api/events", timeout=5) as stream:
            wait_for_listener(server)
            server.publish({"type": "stats"})
            assert read_events(stream, 2) == [{"type": "status", "n": 1}, {"type": "stats"}]
    finally:
        server.stop()


def test_with_run_mark_a_new_listener_first_gets_the_runs_mark(page_dir):
    initial = [{"type": "status", "n": 1}]
    server, url = start(page_dir, initial_events=lambda: list(initial), run_mark=True)
    try:
        with urllib.request.urlopen(url + "/api/events", timeout=5) as stream:
            wait_for_listener(server)
            server.publish({"type": "stats"})
            assert read_events(stream, 3) == [
                {"type": "app", "run": server.run},
                *initial,
                {"type": "stats"},
            ]
    finally:
        server.stop()


def test_every_page_of_a_run_gets_its_mark_and_another_run_another(page_dir):
    """A page tells a reconnect (the same mark) from an app that started again (another)."""
    servers = [start(page_dir, run_mark=True) for _ in range(2)]
    try:
        marks = []
        for _, url in (servers[0], servers[0], servers[1]):
            with urllib.request.urlopen(url + "/api/events", timeout=5) as stream:
                marks.append(read_events(stream, 1)[0])
        first, again, other = marks
        assert first == again == {"type": "app", "run": servers[0][0].run}
        assert other == {"type": "app", "run": servers[1][0].run} != first
        assert len(first["run"]) == 16
    finally:
        for server, _ in servers:
            server.stop()


def test_without_run_mark_the_events_are_the_apps_alone(page_dir):
    """The mark is the app's choice: an app of 0.5.2 (its own `app` event, any event that is no
    dict) sees its events as before."""
    initial = [{"type": "app", "run": "the app's"}, "not a dict"]
    server, url = start(page_dir, initial_events=lambda: list(initial))
    try:
        with urllib.request.urlopen(url + "/api/events", timeout=5) as stream:
            assert read_events(stream, 2) == initial
    finally:
        server.stop()


def test_an_idle_stream_gets_keep_alive_comments(page_dir):
    server, url = start(page_dir, keep_alive_s=0.05)
    try:
        with urllib.request.urlopen(url + "/api/events", timeout=5) as stream:
            assert stream.readline() == b": keep-alive\n"
    finally:
        server.stop()


def test_a_listener_whose_queue_overflows_is_dropped_and_publish_never_blocks(page_dir):
    server, url = start(page_dir, max_queued_events=3)
    try:
        with urllib.request.urlopen(url + "/api/events", timeout=5):
            wait_for_listener(server)
            # the handler thread is not reading while publish runs flat out: the queue overflows
            for number in range(1000):
                server.publish({"n": number})
            assert not server.listening()  # dropped, and publish never blocked
            assert get(url + "/api/config")[0] == 200
    finally:
        server.stop()


def test_stop_ends_open_streams(page_dir):
    server, url = start(page_dir)
    stream = urllib.request.urlopen(url + "/api/events", timeout=5)
    wait_for_listener(server)
    server.stop()
    assert stream.read() == b""  # the stream ended
    stream.close()


def test_the_offer_is_relayed_unchanged(served, insight):
    offer = b'{"type": "offer", "sdp": "v=0 offer"}'
    assert get(served + "/api/offer?channel=3", data=offer) == (
        200,
        "application/json",
        b'{"type": "answer", "sdp": "v=0 answer"}',
    )
    assert insight.requests == [("/offer/3?x=1", offer)]  # the target's URL, {channel} filled in
    insight.answer = (503, b'{"error": {"code": "no_video"}}')
    code, _, body = get(served + "/api/offer?channel=3", data=offer)
    assert (code, error_code(body)) == (503, "no_video")


def raw_post(url, headers, body=b"", path="/api/offer?channel=3"):
    """A POST with exactly these headers, as a broken or hostile client might send it."""
    host, port = url.removeprefix("http://").split(":")
    connection = http.client.HTTPConnection(host, int(port), timeout=5)
    connection.putrequest("POST", path, skip_accept_encoding=True)
    for name, value in headers.items():
        connection.putheader(name, value)
    connection.endheaders(body)
    answer = connection.getresponse()
    return answer.status, error_code(answer.read())


def test_offer_refusals(served, page_dir):
    assert get(served + "/api/offer?channel=x", data=b"{}")[0] == 400
    # A claimed size over the limit is refused before the body is read.
    assert raw_post(served, {"Content-Length": str(64 * 1024 + 1)}, b"{}") == (
        413,
        "offer_too_large",
    )
    for length in ("abc", "-1", ""):
        assert raw_post(served, {"Content-Length": length}) == (400, "invalid_request"), length
    assert raw_post(served, {}) == (400, "invalid_request")
    assert get(served + "/api/nothing", data=b"{}")[0] == 404
    server, url = start(page_dir, "http://127.0.0.1:9")  # nothing listens on port 9
    try:
        code, _, body = get(url + "/api/offer?channel=1", data=b"{}")
        assert (code, error_code(body)) == (502, "insight_unreachable")
    finally:
        server.stop()


def test_the_page_its_routes_and_nothing_else(served):
    assert get(served + "/main.js")[:2] == (200, "text/javascript; charset=utf-8")
    for route in ("/", "/live", "/pipeline"):
        assert get(served + route)[2] == b"<html>index</html>"
    assert get(served + "/missing.js")[0] == 404
    assert get(served + "/../secret.txt")[2] != b"outside the page"
    assert get(served + "/%2e%2e/secret.txt")[0] == 404
    assert get(served + "/api/unknown")[0] == 404
    assert get(served + "/api/events/x")[0] == 404


def test_page_not_built(tmp_path):
    server, url = start(tmp_path / "missing")
    try:
        code, _, body = get(url + "/live")
        assert (code, error_code(body)) == (503, "page_not_built")
    finally:
        server.stop()


def test_a_registered_route_returns_json_or_a_full_answer(page_dir):
    seen = []

    def switch(request):
        seen.append((request.method, request.query, json.loads(request.body(1024))))
        return {"precision": "INT8"}

    routes = {
        ("GET", "/api/models"): lambda request: {"models": ["a"]},
        ("POST", "/api/model"): switch,
        ("POST", "/api/mode"): lambda request: (204, b"", "application/json"),
        ("GET", "/api/text"): lambda request: (200, b"plain", "text/plain"),
    }
    server, url = start(page_dir, routes=routes)
    try:
        assert get(url + "/api/models") == (200, "application/json", b'{"models": ["a"]}')
        assert (
            get(url + "/api/model?x=1", data=b'{"precision": "INT8"}')[2]
            == b'{"precision": "INT8"}'
        )
        assert seen == [("POST", {"x": "1"}, {"precision": "INT8"})]
        assert get(url + "/api/mode", data=b"{}") == (204, "application/json", b"")
        assert get(url + "/api/text") == (200, "text/plain", b"plain")
        assert get(url + "/api/model")[0] == 404  # GET is not what is registered
        assert get(url + "/api/models", data=b"{}")[0] == 404
    finally:
        server.stop()


def test_an_answer_s_headers_replace_the_default_cache_control(page_dir):
    no_store = {"cache-control": "no-store", "X-Frame": "a"}

    def stream(request):
        request.stream(200, "text/plain", {"Cache-Control": "no-store"}).write(b"streamed")

    def typed_stream(request):
        request.stream(200, "text/plain", {"Content-Type": "text/html"}).write(b"never")

    routes = {
        ("GET", "/api/view.jpg"): lambda request: (200, b"jpeg", "image/jpeg", no_store),
        ("GET", "/api/plain"): lambda request: (200, b"plain", "text/plain"),
        ("GET", "/api/none"): lambda request: (200, b"none", "text/plain", None),
        ("GET", "/api/stream"): stream,
        ("GET", "/api/length"): lambda request: (200, b"x", "text/plain", {"Content-Length": "9"}),
        ("GET", "/api/typed"): typed_stream,
    }
    server, url = start(page_dir, routes=routes)
    try:
        for path, cache_control, body in (
            ("/api/view.jpg", ["no-store"], b"jpeg"),
            ("/api/plain", ["no-cache"], b"plain"),
            ("/api/none", ["no-cache"], b"none"),
            ("/api/stream", ["no-store"], b"streamed"),
            ("/api/config", ["no-cache"], b'{"channel": 3}'),
            ("/main.js", ["no-cache"], b"console.log(1)"),
        ):
            with urllib.request.urlopen(url + path, timeout=5) as answer:
                assert answer.headers.get_all("Cache-Control") == cache_control, path
                assert answer.read() == body
        with urllib.request.urlopen(url + "/api/view.jpg", timeout=5) as answer:
            assert answer.headers.get_all("X-Frame") == ["a"]
            assert answer.headers.get_all("Content-Type") == ["image/jpeg"]
        for path in ("/api/length", "/api/typed"):  # the answer's own header: a bug of the route
            code, _, body = get(url + path)
            assert (code, error_code(body)) == (500, "internal_error"), path
    finally:
        server.stop()


def test_answer_headers():
    assert answer_headers({}) == answer_headers(None) == {"Cache-Control": "no-cache"}
    assert answer_headers({"CACHE-CONTROL": "no-store"}) == {"CACHE-CONTROL": "no-store"}
    assert answer_headers({"X-Id": "1"}) == {"Cache-Control": "no-cache", "X-Id": "1"}
    for own in ("Content-Type", "content-length"):
        with pytest.raises(ValueError, match=f"{own} is the answer's own"):
            answer_headers({own: "1"})


def test_a_route_may_not_replace_a_built_in(page_dir):
    for method, path in (
        ("GET", "/api/health"),
        ("GET", "/api/config"),
        ("GET", "/api/events"),
        ("POST", "/api/offer"),
    ):
        with pytest.raises(ValueError, match=path):
            PageServer(
                0,
                page_dir=page_dir,
                offer_url="",
                config={},
                health=dict,
                routes={(method, path): lambda request: {}},
            )


def test_a_prefix_route_gets_the_rest_of_the_path(page_dir):
    routes = {("GET", "/cats/"): lambda request: {"name": request.rest}}
    server, url = start(page_dir, routes=routes)
    try:
        assert json.loads(get(url + "/cats/cat-shh.jpg")[2]) == {"name": "cat-shh.jpg"}
        assert json.loads(get(url + "/cats/a%20b")[2]) == {"name": "a b"}
        assert get(url + "/cat")[2] == b"<html>index</html>"  # the SPA fallback, not the prefix
    finally:
        server.stop()


def test_a_handler_raises_api_errors_and_its_bugs_are_500s(page_dir):
    def refuse(request):
        raise ApiError(503, "inference_not_running", "the inference does not run")

    def bug(request):
        raise RuntimeError("boom")

    routes = {
        ("POST", "/api/mode"): refuse,
        ("GET", "/api/bug"): bug,
        ("POST", "/api/body"): lambda request: {"n": len(request.body(4))},
    }
    server, url = start(page_dir, routes=routes)
    try:
        code, _, body = get(url + "/api/mode", data=b"{}")
        assert (code, error_code(body)) == (503, "inference_not_running")
        code, _, body = get(url + "/api/bug")
        assert (code, error_code(body)) == (500, "internal_error")
        assert "boom" not in body.decode()
        assert get(url + "/api/body", data=b"abc")[2] == b'{"n": 3}'
        assert raw_post(url, {"Content-Length": "5"}, b"abcde", "/api/body") == (413, "too_large")
        assert raw_post(url, {}, b"", "/api/body") == (400, "invalid_request")
        assert get(url + "/api/config")[0] == 200  # the server survived
    finally:
        server.stop()


def test_a_handler_may_stream_its_answer(page_dir):
    def relay(request):
        out = request.stream(200, "text/plain", {"X-Request-Id": "abc"})
        out.write(b"one ")
        out.write(b"two")

    server, url = start(
        page_dir, routes={("POST", "/v1/chat"): relay}, api_prefixes=("/api/", "/v1/")
    )
    try:
        with urllib.request.urlopen(url + "/v1/chat", data=b"{}", timeout=5) as answer:
            assert (answer.status, answer.headers["X-Request-Id"]) == (200, "abc")
            assert answer.read() == b"one two"
        assert get(url + "/v1/unknown")[0] == 404  # an API prefix of the demo
    finally:
        server.stop()


def test_dropped_connections_leave_no_trace(page_dir, capfd):
    server, url = start(page_dir, routes={("GET", "/api/slow"): lambda request: {"n": 1}})
    try:
        port = server.server_address[1]
        for request in (b"GET /api/slow HTTP/1.1\r\nHost: x\r\n\r\n", b"GET /api/sl", b""):
            with socket.create_connection(("127.0.0.1", port)) as client:
                client.sendall(request)
                client.setsockopt(
                    socket.SOL_SOCKET, socket.SO_LINGER, b"\x01\x00\x00\x00\x00\x00\x00\x00"
                )
        assert get(url + "/api/config")[0] == 200
    finally:
        server.stop()
    assert capfd.readouterr().err == ""


@pytest.fixture(scope="module")
def certificate(tmp_path_factory):
    if shutil.which("openssl") is None:
        pytest.skip("no openssl to make a test certificate")
    folder = tmp_path_factory.mktemp("tls")
    subprocess.run(
        [
            "openssl",
            "req",
            "-x509",
            "-newkey",
            "rsa:2048",
            "-nodes",
            "-days",
            "1",
            "-subj",
            "/CN=127.0.0.1",
            "-addext",
            "subjectAltName=IP:127.0.0.1",
            "-keyout",
            str(folder / "key.pem"),
            "-out",
            str(folder / "cert.pem"),
        ],
        check=True,
        capture_output=True,
    )
    return folder / "cert.pem", folder / "key.pem"


def test_it_can_serve_https(page_dir, certificate, capfd):
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.load_cert_chain(*certificate)
    server, url = start(page_dir, ssl_context=context)
    try:
        client = ssl.create_default_context(cafile=str(certificate[0]))
        assert get(url + "/api/config", context=client)[0] == 200
        assert get(url + "/live", context=client)[2] == b"<html>index</html>"
        with urllib.request.urlopen(url + "/api/events", timeout=5, context=client) as stream:
            wait_for_listener(server)
            server.publish({"type": "stats"})
            assert read_events(stream, 1) == [{"type": "stats"}]
        # a client that speaks plain HTTP, or never finishes the handshake, holds only its thread
        port = server.server_address[1]
        with socket.create_connection(("127.0.0.1", port)) as plain:
            plain.sendall(b"GET /api/config HTTP/1.1\r\n\r\n")
        with socket.create_connection(("127.0.0.1", port)):
            assert get(url + "/api/config", context=client)[0] == 200
    finally:
        server.stop()
    assert capfd.readouterr().err == ""


def test_page_tls_is_the_certificate_and_the_key_beside_it(page_dir, certificate):
    server, url = start(page_dir, ssl_context=page_tls(certificate[0]))
    try:
        client = ssl.create_default_context(cafile=str(certificate[0]))
        assert get(url + "/api/config", context=client)[0] == 200
    finally:
        server.stop()


def test_page_tls_without_its_files_says_that_setup_makes_them(tmp_path, certificate):
    folder = tmp_path / "tls"
    with pytest.raises(SystemExit) as stopped:
        page_tls(folder / "cert.pem")
    assert str(stopped.value) == (
        f"no certificate and key for the page at {folder}/cert.pem and key.pem: "
        "./demo.py setup makes them"
    )
    folder.mkdir()
    (folder / "cert.pem").write_text("not a certificate")
    (folder / "key.pem").write_bytes(certificate[1].read_bytes())
    with pytest.raises(SystemExit, match=f"^the page's certificate {folder}/cert.pem or its key "):
        page_tls(folder / "cert.pem")


def test_every_publishes_while_a_page_listens_and_greets_a_new_page(page_dir):
    ticks = []

    def make_event():
        ticks.append(1)
        return {"type": "stats", "n": len(ticks)}

    server, url = start(page_dir)
    server.every(0.05, make_event)
    try:
        threading.Event().wait(0.3)
        assert ticks == []  # nobody listens: no tick
        with urllib.request.urlopen(url + "/api/events", timeout=5) as stream:
            first, second = read_events(stream, 2)
            assert first == {"type": "stats", "n": 1}  # the current value, at once
            assert second["type"] == "stats"
    finally:
        server.stop()


def test_every_can_run_without_listeners(page_dir):
    ticks = []
    server, _ = start(page_dir)
    server.every(0.02, lambda: ticks.append(1) or {"type": "stats"}, only_while_listening=False)
    try:
        for _ in range(200):
            if len(ticks) >= 2:
                break
            threading.Event().wait(0.01)
        assert len(ticks) >= 2
    finally:
        server.stop()


def test_a_new_listener_gets_no_event_twice(page_dir):
    history = []
    server, url = start(page_dir, initial_events=lambda: list(history))
    done = threading.Event()

    def publisher():
        for number in range(3000):
            with server.events_lock:
                history.append({"n": number})
                server.publish({"n": number})
            if number == 1000:
                done.set()

    try:
        thread = threading.Thread(target=publisher)
        thread.start()
        done.wait(5)
        with urllib.request.urlopen(url + "/api/events", timeout=5) as stream:
            thread.join()
            numbers = []
            while not numbers or numbers[-1] != 2999:
                numbers.append(read_events(stream, 1)[0]["n"])
        assert numbers == list(range(numbers[0], 3000))  # no gap, no repeat
        assert numbers[0] <= 1001
    finally:
        server.stop()


def test_a_failure_after_the_headers_adds_no_second_status(page_dir, capfd):
    def fails_midway(request):
        out = request.stream(200, "text/plain")
        out.write(b"partial")
        out.flush()
        raise RuntimeError("boom")

    server, url = start(page_dir, routes={("GET", "/api/half"): fails_midway})
    try:
        port = server.server_address[1]
        with socket.create_connection(("127.0.0.1", port)) as client:
            client.sendall(b"GET /api/half HTTP/1.0\r\n\r\n")
            answer = b""
            while chunk := client.recv(4096):
                answer += chunk
        assert answer.startswith(b"HTTP/1.0 200")
        assert answer.endswith(b"partial")
        assert answer.count(b"HTTP/1.") == 1
    finally:
        server.stop()
    assert "boom" in capfd.readouterr().err  # logged, not sent


def test_health_that_raises_is_503_with_the_instance_and_the_reason(page_dir):
    def broken():
        raise RuntimeError("camera gone")

    server, url = start(page_dir, health=broken)
    try:
        code, _, body = get(url + "/api/health")
        assert code == 503
        assert json.loads(body) == {"ready": False, "error": "camera gone", "instance": "mark-1"}
    finally:
        server.stop()


def test_an_offer_url_that_is_no_url_is_a_502(page_dir):
    server, url = start(page_dir, insight_url="")
    try:
        code, _, body = get(url + "/api/offer?channel=1", data=b"{}")
        assert (code, error_code(body)) == (502, "insight_unreachable")
    finally:
        server.stop()


def test_the_page_does_not_leave_its_folder(page_dir, tmp_path, served):
    (page_dir / "link.txt").symlink_to(tmp_path / "secret.txt")
    (page_dir / "linked").symlink_to(tmp_path, target_is_directory=True)
    assert get(served + "/link.txt")[0] == 404
    assert get(served + "/linked/secret.txt")[0] == 404
    # `//etc/passwd` reads as a host and a path `/passwd`: the page's route, not the file
    assert get(served + "//etc/passwd")[2] == b"<html>index</html>"


def test_an_api_error_after_the_headers_adds_no_second_status(page_dir):
    def refuses_midway(request):
        out = request.stream(200, "text/plain")
        out.write(b"partial")
        out.flush()
        raise ApiError(503, "late", "too late")

    server, _ = start(page_dir, routes={("GET", "/api/half"): refuses_midway})
    try:
        with socket.create_connection(("127.0.0.1", server.server_address[1])) as client:
            client.sendall(b"GET /api/half HTTP/1.0\r\n\r\n")
            answer = b""
            while chunk := client.recv(4096):
                answer += chunk
        assert answer.startswith(b"HTTP/1.0 200")
        assert answer.endswith(b"partial")
        assert answer.count(b"HTTP/1.") == 1
    finally:
        server.stop()


def test_stop_ends_the_tickers(page_dir):
    server, _ = start(page_dir)
    server.every(0.01, lambda: {"type": "stats"}, only_while_listening=False)
    tickers = [t for t in threading.enumerate() if t.name == "page-events"]
    assert tickers
    server.stop()
    assert not any(t.is_alive() for t in tickers)


def test_a_failing_make_event_is_logged_and_the_ticker_goes_on(page_dir, capfd):
    calls = []

    def make_event():
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError("sensor gone")
        return {"type": "stats", "n": len(calls)}

    server, url = start(page_dir)
    server.every(0.02, make_event, only_while_listening=False)
    try:
        # connecting works although the first value fails; the later ticks arrive
        with urllib.request.urlopen(url + "/api/events", timeout=5) as stream:
            assert read_events(stream, 1)[0]["type"] == "stats"
    finally:
        server.stop()
    assert "sensor gone" in capfd.readouterr().err


def test_start_twice_is_refused(page_dir):
    server, _ = start(page_dir)
    try:
        with pytest.raises(RuntimeError, match="already started"):
            server.start()
    finally:
        server.stop()
