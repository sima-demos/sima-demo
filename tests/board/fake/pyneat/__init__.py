"""A stand-in for pyneat's GenAIServer, for the GenAI worker's tests without a board: it records
its calls in `CALLS` and answers every POST with 200 and `{}`, as a warm-up needs. Environment
knobs, so a worker run as a subprocess can be steered too:

- FAKE_PYNEAT_FAIL_ADD=<served>: add_model of that name raises the board's out-of-memory error.
- FAKE_PYNEAT_ADD_S=<seconds>: add_model takes this long.
"""

import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

__version__ = "0.6.2"
CALLS: list[tuple] = []
OUT_OF_MEMORY = (
    "[resource.memory_allocation_failed] DMA_HEAP_IOCTL_ALLOC from simaai,dms: "
    "Cannot allocate memory errno=12"
)


class GenAIServerOptions:
    host = "0.0.0.0"
    port = 9998


class _Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        self.rfile.read(int(self.headers.get("Content-Length", "0")))
        self.send_response(200)
        self.send_header("Content-Length", "2")
        self.end_headers()
        self.wfile.write(b"{}")

    def log_message(self, *args):
        pass


class GenAIServer:
    def __init__(self, options: GenAIServerOptions):
        self.options = options
        self.http: ThreadingHTTPServer | None = None

    def start(self):
        CALLS.append(("start", self.options.host, self.options.port))
        self.http = ThreadingHTTPServer((self.options.host, self.options.port), _Handler)
        threading.Thread(target=self.http.serve_forever, daemon=True).start()

    def add_model(self, model_dir: str, served: str) -> str:
        CALLS.append(("add_model", model_dir, served))
        time.sleep(float(os.environ.get("FAKE_PYNEAT_ADD_S", "0")))
        if os.environ.get("FAKE_PYNEAT_FAIL_ADD") == served:
            raise RuntimeError(OUT_OF_MEMORY)
        return served

    def stop(self):
        CALLS.append(("stop",))
        if self.http:
            self.http.shutdown()
            self.http.server_close()
            self.http = None
