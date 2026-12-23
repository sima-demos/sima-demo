"""A worker's line in `./demo.py status`: the board app's workers (`sima_demo_board.worker`) as
the page's health tells them, so a worker that is down shows as such while the app runs on.
"""

from __future__ import annotations

import http.client
import json
from typing import TYPE_CHECKING

from sima_demo.state import PageCertificateError

if TYPE_CHECKING:
    from sima_demo.context import Context


class _WorkerStatus:
    def __init__(self, name: str, key: str):
        self.name = name
        self.key = key

    def status(self, ctx: Context) -> str:
        try:
            health = json.loads(ctx.fetch_page("/api/health"))
        except (OSError, http.client.HTTPException, ValueError, PageCertificateError):
            return "DOWN"
        view = health.get(self.key) if isinstance(health, dict) else None
        state = view.get("state") if isinstance(view, dict) else None
        if not isinstance(state, str) or not state:
            return "DOWN"
        if state == "ready":
            return "OK"
        why = view.get("detail") or view.get("waiting")
        return f"{state.upper()} ({why})" if why else state.upper()


def worker_status(name: str, key: str | None = None):
    """The status part `name` (for `Demo(status_parts=[...])`) of the worker whose view
    (`WorkerSnapshot.view()`) the app's health holds under `key` (default: `name`): `OK` while
    it is ready, else its state upper-cased with why it is not ready (its `detail`) or what it
    waits for (`waiting`): `FAILED (m: out of memory)`, `STARTING (loading m (1 of 2 models))`.
    `DOWN` when the page does not answer, or not with such a view."""
    return _WorkerStatus(name, name if key is None else key)
