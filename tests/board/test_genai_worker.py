"""The GenAI worker (`sima_demo_board.genai_worker`): its manifest, its run on the fake pyneat
(tests/board/fake), its warm-up requests, and the worker itself as a process under a
Supervisor."""

import io
import json
import os
import re
import socket
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pyneat  # the fake, from tests/board/fake
import pytest
from helpers import FAKE_PYNEAT, STAMP, launch_worker, wait_for

from sima_demo_board.genai_worker import Model, http_warm, load_manifest, run, supervisor

CHAT = Model("Qwen3-VL-2B-Instruct-GPTQ-a16w4", "qwen3-vl-2b", "chat")
ASR = Model("whisper-small-a16w8", "whisper-small", "speech")
STORE = Path("/media/nvme/llima/models")


def write_manifest(folder: Path, models) -> Path:
    path = folder / "manifest.json"
    path.write_text(json.dumps({"models": models}))
    return path


def entry(**fields):
    return {"id": "M-a16w4", "served": "m", "kind": "chat"} | fields


# --- the manifest ---


def test_the_manifest_gives_its_models_in_order_with_the_demos_own_fields(tmp_path):
    path = write_manifest(
        tmp_path,
        [
            entry(id=CHAT.id, served=CHAT.served, label="Qwen3-VL 2B", default=True),
            entry(id=ASR.id, served=ASR.served, kind="speech"),
        ],
    )
    chat, asr = load_manifest(path)
    assert (chat.id, chat.served, chat.kind) == (CHAT.id, CHAT.served, "chat")
    assert chat.extra == {"label": "Qwen3-VL 2B", "default": True}  # the page's, the library's not
    assert asr == ASR


@pytest.mark.parametrize(
    "models, message",
    [
        ([entry(), entry(id="Other")], "served name 'm' twice"),
        ([entry(), entry(served="n")], "llima id 'M-a16w4' twice"),
        ([entry(kind="tts")], "M-a16w4 has kind 'tts', not one of chat, speech"),
        ([{"id": "M", "served": "m"}], "a model lacks kind"),
        ([entry(id="../etc")], "'../etc' is not a llima id"),
        ([entry(id="a/b")], "'a/b' is not a llima id"),
        ([entry(served="two words")], "'two words' is not a served name"),
        ([entry(served=3)], "3 is not a served name"),
        (["M-a16w4"], "a model is an object with id, served and kind, not 'M-a16w4'"),
        ([], "it names no model"),
        ("all", "'models' is a list of models"),
    ],
)
def test_a_manifest_that_is_not_one_names_what_is_wrong(tmp_path, models, message):
    path = write_manifest(tmp_path, models)
    with pytest.raises(ValueError, match=f"^{re.escape(message)}"):  # the caller names the file
        load_manifest(path)


def test_a_manifest_without_models_or_not_json_is_refused(tmp_path):
    path = tmp_path / "manifest.json"
    path.write_text("[]")
    with pytest.raises(ValueError, match="^not an object with 'models'$"):
        load_manifest(path)
    path.write_text("{")
    with pytest.raises(ValueError, match="^not JSON: "):
        load_manifest(path)


# --- loading the models ---


@pytest.fixture
def server():
    pyneat.CALLS.clear()
    options = pyneat.GenAIServerOptions()
    options.host, options.port = "127.0.0.1", 0
    return FakeServer(options)


class FakeServer(pyneat.GenAIServer):
    """The fake without its HTTP part: these tests inject `warm`."""

    def start(self):
        pyneat.CALLS.append(("start",))


def lines(status: io.StringIO) -> list[dict]:
    return [json.loads(line) for line in status.getvalue().splitlines()]


def test_loads_and_warms_each_model_in_manifest_order(server, capsys):
    status, warmed, stop = io.StringIO(), [], threading.Event()
    threading.Timer(0.3, stop.set).start()  # stop once ready, so run() returns
    assert run(server, [CHAT, ASR], STORE, status, warmed.append, stop) == 0
    assert lines(status) == [
        {"event": "waiting", "message": "loading qwen3-vl-2b (1 of 2 models)"},
        {"event": "waiting", "message": "loading whisper-small (2 of 2 models)"},
        {"event": "ready"},
    ]
    assert [c for c in pyneat.CALLS if c[0] == "add_model"] == [
        ("add_model", str(STORE / CHAT.id), "qwen3-vl-2b"),
        ("add_model", str(STORE / ASR.id), "whisper-small"),
    ]
    assert warmed == [CHAT, ASR]
    log = capsys.readouterr().out.splitlines()
    loaded = [re.fullmatch(rf"({STAMP}) loaded (\S+) in \d+\.\d s", line) for line in log]
    assert all(loaded), log  # each line with its time, as the library's log lines have
    assert [match[2] for match in loaded] == ["qwen3-vl-2b", "whisper-small"]


def test_failed_load_reports_error_and_returns_1(server, monkeypatch):
    monkeypatch.setenv("FAKE_PYNEAT_FAIL_ADD", "whisper-small")
    status = io.StringIO()
    assert run(server, [CHAT, ASR], STORE, status, lambda m: None, threading.Event()) == 1
    error = lines(status)[-1]
    assert error["event"] == "error"
    assert error["message"] == f"whisper-small: {pyneat.OUT_OF_MEMORY}"
    assert pyneat.CALLS[-1] == ("stop",)


def test_failed_warm_reports_error(server):
    def warm(model):
        raise OSError("connection refused")

    status = io.StringIO()
    assert run(server, [CHAT], STORE, status, warm, threading.Event()) == 1
    assert lines(status)[-1] == {"event": "error", "message": "qwen3-vl-2b: connection refused"}


def test_a_server_that_does_not_start_reports_error(server):
    def start():
        raise RuntimeError("port 8092 is taken")

    server.start = start
    status = io.StringIO()
    assert run(server, [CHAT], STORE, status, lambda m: None, threading.Event()) == 1
    assert lines(status) == [{"event": "error", "message": "port 8092 is taken"}]


def test_stop_event_stops_the_server(server):
    status, stop = io.StringIO(), threading.Event()
    threading.Timer(0.2, stop.set).start()
    assert run(server, [CHAT], STORE, status, lambda m: None, stop) == 0
    assert lines(status)[-1] == {"event": "ready"}
    assert pyneat.CALLS[-1] == ("stop",)


def test_stop_while_loading_skips_the_rest(server):
    status, stop = io.StringIO(), threading.Event()
    assert run(server, [CHAT, ASR], STORE, status, lambda m: stop.set(), stop) == 0
    # The first model was loading when the stop came: the second is never added.
    assert len([c for c in pyneat.CALLS if c[0] == "add_model"]) == 1
    assert {"event": "ready"} not in lines(status)


# --- the warm-up ---


class _Recorder(BaseHTTPRequestHandler):
    def do_POST(self):
        body = self.rfile.read(int(self.headers["Content-Length"]))
        self.server.requests.append((self.path, self.headers["Content-Type"], body))
        self.send_response(200)
        self.send_header("Content-Length", "2")
        self.end_headers()
        self.wfile.write(b"{}")

    def log_message(self, *args):
        pass


def test_http_warm_requests():
    http = ThreadingHTTPServer(("127.0.0.1", 0), _Recorder)
    http.requests = []
    threading.Thread(target=http.serve_forever, daemon=True).start()
    try:
        warm = http_warm(f"http://127.0.0.1:{http.server_address[1]}")
        warm(CHAT)
        warm(ASR)
    finally:
        http.shutdown()
        http.server_close()
    (chat_path, chat_type, chat_body), (asr_path, asr_type, asr_body) = http.requests
    assert chat_path == "/v1/chat/completions" and chat_type == "application/json"
    assert json.loads(chat_body) == {
        "model": "qwen3-vl-2b",
        "max_tokens": 8,
        "messages": [{"role": "user", "content": "Say hello."}],
    }
    assert asr_path == "/v1/audio/transcriptions"
    assert asr_type.startswith("multipart/form-data; boundary=")
    assert b'name="model"\r\n\r\nwhisper-small\r\n' in asr_body
    assert b'filename="silence.wav"' in asr_body and b"RIFF" in asr_body


# --- the worker as a process ---


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def app_env(tmp_path: Path) -> dict:
    """The app's environment as the worker inherits it: the fake pyneat importable, the store
    the demo's env passes."""
    path = os.pathsep.join([str(FAKE_PYNEAT), os.environ.get("PYTHONPATH", "")])
    return dict(os.environ, PYTHONPATH=path, DEMO_LLIMA_STORE=str(tmp_path / "store"))


def test_supervises_the_real_worker(tmp_path):
    models = [
        entry(id=CHAT.id, served=CHAT.served),
        entry(id=ASR.id, served=ASR.served, kind="speech"),
    ]
    manifest = write_manifest(tmp_path, models)
    worker = supervisor(
        manifest,
        free_port(),
        lambda snapshot: None,
        env=app_env(tmp_path),
        delays_s=(0.05,),
        stop_timeout_s=5,
    )
    assert worker.name == "model worker"
    worker.start()
    try:
        wait_for(lambda: worker.snapshot().state == "ready")
    finally:
        worker.stop()
    assert worker.process_exit_code() == 0  # stopped cleanly, not killed


def run_worker(env: dict) -> tuple[int, list[dict]]:
    """The worker run to its end with `env`: its exit code and status lines."""
    argv = [sys.executable, "-u", "-m", "sima_demo_board.genai_worker"]
    process, status = launch_worker(argv, env)
    with status:
        events = [json.loads(line) for line in status]
    return process.wait(timeout=10), events


def test_the_worker_says_which_setting_is_missing(tmp_path):
    env = app_env(tmp_path)
    del env["DEMO_LLIMA_STORE"]
    env |= {"DEMO_LLIMA_MANIFEST": str(write_manifest(tmp_path, [entry()])), "DEMO_GENAI_PORT": "1"}
    code, events = run_worker(env)
    assert code == 1
    assert events == [
        {
            "event": "error",
            "message": "not set: DEMO_LLIMA_STORE (the demo's demo.py passes them: Demo(env=...))",
        }
    ]


@pytest.mark.parametrize("variable", ["DEMO_LLIMA_MANIFEST", "DEMO_GENAI_PORT"])
def test_the_worker_says_that_its_supervisor_sets_its_own_settings(tmp_path, variable):
    env = app_env(tmp_path)
    env |= {"DEMO_LLIMA_MANIFEST": str(write_manifest(tmp_path, [entry()])), "DEMO_GENAI_PORT": "1"}
    del env[variable]
    message = f"not set: {variable} (the app's genai_worker.supervisor sets them)"
    assert run_worker(env) == (1, [{"event": "error", "message": message}])


def test_the_worker_names_a_manifest_it_cannot_read(tmp_path):
    manifest = tmp_path / "missing.json"
    env = app_env(tmp_path) | {"DEMO_LLIMA_MANIFEST": str(manifest), "DEMO_GENAI_PORT": "1"}
    message = f"{manifest}: No such file or directory"
    assert run_worker(env) == (1, [{"event": "error", "message": message}])


def test_the_worker_says_what_is_wrong_with_its_manifest(tmp_path):
    manifest = write_manifest(tmp_path, [entry(kind="tts")])
    env = app_env(tmp_path) | {"DEMO_LLIMA_MANIFEST": str(manifest), "DEMO_GENAI_PORT": "1"}
    code, events = run_worker(env)
    assert code == 1
    message = f"{manifest}: M-a16w4 has kind 'tts', not one of chat, speech"
    assert events == [{"event": "error", "message": message}]


def test_the_worker_says_when_its_python_has_no_pyneat(tmp_path):
    env = dict(os.environ, DEMO_LLIMA_STORE=str(tmp_path))  # no fake pyneat on the path
    env |= {"DEMO_LLIMA_MANIFEST": str(write_manifest(tmp_path, [entry()])), "DEMO_GENAI_PORT": "1"}
    code, events = run_worker(env)
    assert code == 1
    message = f"{sys.executable} cannot import pyneat: No module named 'pyneat'"
    assert events == [{"event": "error", "message": message}]
