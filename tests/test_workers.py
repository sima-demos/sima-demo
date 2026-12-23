"""`worker_status` (`sima_demo.workers`): a worker's line in `./demo.py status`, read from the
page's health, and `ctx.fetch_page`, which asks the page as `up` and `status` do."""

import json
from pathlib import Path

import pytest

from sima_demo import Demo
from sima_demo.state import PageCertificateMismatch
from sima_demo.testing import make_context
from sima_demo.workers import worker_status
from sima_demo_board.worker import WorkerSnapshot


def make_demo(page_cert: str | None = "tls/cert.pem") -> Demo:
    return Demo(
        "chat-demo",
        "chat_app",
        steps=[],
        page_port=8443,
        page_cert=page_cert,
        status_parts=[worker_status("models", "worker"), worker_status("voice")],
    )


def health(worker: WorkerSnapshot, voice: WorkerSnapshot) -> dict:
    """The page's health as an app with two workers gives it."""
    return {"ready": False, "instance": "1-2-3", "error": None} | {
        "worker": worker.view(),
        "voice": voice.view(),
    }


READY = WorkerSnapshot("ready")


@pytest.mark.parametrize(
    "answer, models, voice",
    [
        (health(READY, READY), "OK", "OK"),
        (
            health(READY, WorkerSnapshot("failed", detail="supertonic-3: DMA_HEAP_IOCTL_ALLOC")),
            "OK",
            "FAILED (supertonic-3: DMA_HEAP_IOCTL_ALLOC)",
        ),  # chat goes on, only the voice is down
        (
            health(
                WorkerSnapshot("starting", waiting="loading qwen3-vl-2b (1 of 2 models)"),
                WorkerSnapshot("restarting", detail="voice worker exited with code 1"),
            ),
            "STARTING (loading qwen3-vl-2b (1 of 2 models))",
            "RESTARTING (voice worker exited with code 1)",
        ),
        (
            health(
                WorkerSnapshot("stopped"), WorkerSnapshot("restarting", detail="x", waiting="y")
            ),
            "STOPPED",
            "RESTARTING (x)",  # why it is not ready comes before what it waits for
        ),
        ({"ready": True}, "DOWN", "DOWN"),  # not an app with these workers
        ({"worker": "ready", "voice": {"state": 3}}, "DOWN", "DOWN"),
        (OSError("refused"), "DOWN", "DOWN"),
        ("not json", "DOWN", "DOWN"),
        (PageCertificateMismatch("another app answers"), "DOWN", "DOWN"),
    ],
)
def test_status_shows_each_worker_as_the_pages_health_says(tmp_path: Path, answer, models, voice):
    asked = []

    def fetch(url, cafile=None):
        asked.append((url, cafile))
        if isinstance(answer, Exception):
            raise answer
        return answer if isinstance(answer, str) else json.dumps(answer)

    demo = make_demo()
    ctx = make_context(demo, tmp_path / "checkout", fetch=fetch)
    parts = demo.status_parts
    assert [(part.name, part.status(ctx)) for part in parts] == [
        ("models", models),
        ("voice", voice),
    ]
    assert asked[0] == ("https://192.0.2.10:8443/api/health", str(ctx.checkout / "tls/cert.pem"))


def test_a_page_without_a_certificate_of_its_own_is_asked_over_http(tmp_path: Path):
    asked = []

    def fetch(url, **options):
        asked.append((url, options))
        return json.dumps({"voice": READY.view()})

    demo = make_demo(page_cert=None)
    ctx = make_context(demo, tmp_path / "checkout", fetch=fetch)
    assert ctx.fetch_page("/api/health") == '{"voice": {"state": "ready", "detail": null, ' + (
        '"waiting": null, "restarts": 0}}'
    )
    assert demo.status_parts[1].status(ctx) == "OK"
    assert asked == [("http://192.0.2.10:8443/api/health", {})] * 2


def test_a_worker_status_has_the_name_and_reads_the_key_it_is_given():
    part = worker_status("models", "worker")
    assert (part.name, part.key) == ("models", "worker")
    assert worker_status("voice").key == "voice"
