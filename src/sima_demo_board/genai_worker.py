"""The GenAI worker: pyneat's `GenAIServer` on 127.0.0.1 with the LLiMa models a manifest names,
each loaded from the board's llima store and warmed with a first request, as a worker the app
supervises (`worker.py`). The app starts it with

    worker = genai_worker.supervisor(manifest, port, on_change).start()

stops it with `sima_demo_board.worker.stop_all([worker, ...])` (with its other workers'
supervisors), and while it is ready
reaches the models at `http://127.0.0.1:<port>` (GenAIServer's `/v1/chat/completions`,
`/v1/audio/transcriptions`). It runs in the app's Python, which must import pyneat, as
`python -u -m sima_demo_board.genai_worker` with the app's environment and:

- `DEMO_LLIMA_MANIFEST`, `DEMO_GENAI_PORT`: the manifest and the port (`supervisor` sets them);
- `DEMO_LLIMA_STORE`: the llima store the models are in (the demo's `env` passes it to the app:
  `sima_demo.steps.llima.llima_store(ctx)`, where its `llima_models` step pulls them).

The manifest is JSON, `{"models": [{"id": ..., "served": ..., "kind": ...}, ...]}`: each model's
llima id (its folder in the store), the name GenAIServer serves it under, and its kind, `chat` or
`speech` (what its warm-up asks). The models load in its order. An entry may hold fields of the
demo's own (a label for the page, a licence): the worker ignores them, `Model.extra` has them.

While it loads, it says `loading <served> (<n> of <count> models)` (the supervisor's `waiting`);
each load's time goes to the app's log (a line with its time, `sima_demo_board.log`). A model that
fails to load or warm up ends it with an error naming the model, and the supervisor starts it
again.
"""

import io
import json
import os
import re
import sys
import threading
import time
import urllib.request
import uuid
import wave
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, NoReturn, TextIO

from sima_demo_board.log import log
from sima_demo_board.settings import env_settings
from sima_demo_board.worker import Supervisor, WorkerSnapshot, emit, status_pipe, stop_event

KINDS = ("chat", "speech")
REQUIRED = ("id", "served", "kind")
NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")  # a llima id or a served name
APP_SETTINGS = {"llima_store": Path}  # the app's, from the demo's env
OWN_SETTINGS = {"llima_manifest": Path, "genai_port": int}  # set by `supervisor`
WARM_TIMEOUT_S = 120  # the first request after a load also warms the model


@dataclass(frozen=True)
class Model:
    id: str  # the llima id, also its folder in the store
    served: str  # the name GenAIServer serves it under
    kind: str  # one of KINDS
    extra: dict[str, Any] = field(default_factory=dict)  # the entry's other fields, the demo's


def load_manifest(path: Path) -> list[Model]:
    """The manifest's models in its order; OSError when it cannot be read, ValueError saying
    what is wrong first (without the path: the caller names the file as it knows it)."""
    try:
        data = json.loads(path.read_text())
    except ValueError as error:
        raise ValueError(f"not JSON: {error}") from None
    if not isinstance(data, dict) or "models" not in data:
        raise ValueError("not an object with 'models'")
    entries = data["models"]
    if not isinstance(entries, list):
        raise ValueError(f"'models' is a list of models, not {entries!r:.40}")
    if not entries:
        raise ValueError("it names no model")
    models = [_model(entry) for entry in entries]
    for what, names in (
        ("llima id", [model.id for model in models]),
        ("served name", [model.served for model in models]),
    ):
        for name in names:
            if names.count(name) > 1:
                raise ValueError(f"{what} {name!r} twice")
    return models


def _model(entry: object) -> Model:
    if not isinstance(entry, dict):
        raise ValueError(
            f"a model is an object with {', '.join(REQUIRED[:-1])} and {REQUIRED[-1]}, "
            f"not {entry!r:.40}"
        )
    missing = [name for name in REQUIRED if name not in entry]
    if missing:
        raise ValueError(f"a model lacks {', '.join(missing)}")
    for name, what in (("id", "llima id"), ("served", "served name")):
        value = entry[name]
        if not isinstance(value, str) or not NAME.fullmatch(value):
            raise ValueError(f"{value!r} is not a {what} (letters, digits, '.', '_', '-')")
    if entry["kind"] not in KINDS:
        raise ValueError(f"{entry['id']} has kind {entry['kind']!r}, not one of {', '.join(KINDS)}")
    extra = {name: value for name, value in entry.items() if name not in REQUIRED}
    return Model(entry["id"], entry["served"], entry["kind"], extra)


def supervisor(
    manifest: Path,
    port: int,
    on_change: Callable[[WorkerSnapshot], None],
    *,
    name: str = "model worker",
    env: Mapping[str, str] = os.environ,
    **options,
) -> Supervisor:
    """A Supervisor (not started yet) of the GenAI worker for `manifest`'s models on
    127.0.0.1:`port`, in this Python, with the environment `env` (the app's: it has
    `DEMO_LLIMA_STORE`). `options` go to the Supervisor (`delays_s`, `stable_after_s`,
    `stop_timeout_s`)."""
    argv = [sys.executable, "-u", "-m", "sima_demo_board.genai_worker"]
    env = {**env, "DEMO_LLIMA_MANIFEST": str(manifest), "DEMO_GENAI_PORT": str(port)}
    return Supervisor(name, argv, env, on_change, **options)


def run(
    server,
    models: Sequence[Model],
    store: Path,
    status: TextIO,
    warm: Callable[[Model], None],
    stop: threading.Event,
) -> int:
    """Starts `server` (a GenAIServer), loads and warms each model in order, says ready, and
    serves until `stop`. Returns the exit code: 0 when stopped, 1 after an error."""
    model = None
    try:
        server.start()
        for number, model in enumerate(models, start=1):
            loading = f"loading {model.served} ({number} of {len(models)} models)"
            emit(status, "waiting", message=loading)
            started = time.monotonic()
            server.add_model(str(store / model.id), model.served)
            warm(model)
            log(f"loaded {model.served} in {time.monotonic() - started:.1f} s")
            if stop.is_set():
                break
        else:
            emit(status, "ready")
            stop.wait()
    except Exception as error:  # a load or warm-up that failed: the supervisor starts it again
        where = f"{model.served}: " if model else ""
        emit(status, "error", message=f"{where}{str(error) or type(error).__name__}")
        server.stop()
        return 1
    server.stop()
    return 0


def silence_wav(seconds: float = 1.0, rate: int = 16000) -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(rate)
        out.writeframes(b"\0\0" * int(seconds * rate))
    return buffer.getvalue()


def http_warm(base_url: str) -> Callable[[Model], None]:
    """A warm-up through the server itself: a short chat, or a second of silence to
    transcribe."""

    def warm(model: Model) -> None:
        if model.kind == "chat":
            messages = [{"role": "user", "content": "Say hello."}]
            body = json.dumps({"model": model.served, "max_tokens": 8, "messages": messages})
            request = urllib.request.Request(
                f"{base_url}/v1/chat/completions",
                data=body.encode(),
                headers={"Content-Type": "application/json"},
            )
        else:
            boundary = uuid.uuid4().hex
            head = (
                f'--{boundary}\r\nContent-Disposition: form-data; name="model"\r\n\r\n'
                f"{model.served}\r\n--{boundary}\r\nContent-Disposition: form-data; "
                'name="file"; filename="silence.wav"\r\nContent-Type: audio/wav\r\n\r\n'
            )
            request = urllib.request.Request(
                f"{base_url}/v1/audio/transcriptions",
                data=head.encode() + silence_wav() + f"\r\n--{boundary}--\r\n".encode(),
                headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
            )
        with urllib.request.urlopen(request, timeout=WARM_TIMEOUT_S) as answer:
            answer.read()

    return warm


def _fail(status: TextIO, message: str) -> NoReturn:
    emit(status, "error", message=message)
    sys.exit(1)


def main() -> None:
    status = status_pipe()
    stop = stop_event()
    try:  # env_settings ends the program for a setting missing or of the wrong type
        settings = env_settings(APP_SETTINGS) | env_settings(
            OWN_SETTINGS, set_by="the app's genai_worker.supervisor sets them"
        )
    except SystemExit as error:
        _fail(status, str(error))
    manifest = settings["llima_manifest"]
    try:
        models = load_manifest(manifest)
    except OSError as error:
        _fail(status, f"{manifest}: {error.strerror or error}")
    except ValueError as error:
        _fail(status, f"{manifest}: {error}")
    try:
        import pyneat  # only here: the board's, which the library's tests do without
    except ImportError as error:
        _fail(status, f"{sys.executable} cannot import pyneat: {error}")
    port = settings["genai_port"]
    options = pyneat.GenAIServerOptions()
    options.host = "127.0.0.1"
    options.port = port
    server = pyneat.GenAIServer(options)
    warm = http_warm(f"http://127.0.0.1:{port}")
    sys.exit(run(server, models, settings["llima_store"], status, warm, stop))


if __name__ == "__main__":
    main()
