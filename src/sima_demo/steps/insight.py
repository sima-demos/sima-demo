"""Ready-made steps for Insight (insight-next, in the SDK container): it answers and has the
demo's channel, and the demo's source has a stream. Both also report a status line.

Insight is asked on this host at INSIGHT_URL through the host's fetch; its certificate is
self-signed, which the fetch accepts for this host only.
"""

from __future__ import annotations

import http.client
import json
from typing import TYPE_CHECKING

from sima_demo.steps import Problem, ReportOnly

if TYPE_CHECKING:
    from sima_demo.context import Context

INSIGHT_URL = "https://127.0.0.1:9900"
# live: Insight plays a clip on the source or pulls a stream into it; external: something else
# publishes to it (a camera). Either way the source has a stream to read.
STREAMING = ("live", "external")


def _number(value: int, what: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise ValueError(f"{value!r} is not an Insight {what} number")
    return value


def _get(ctx: Context, path: str) -> object:
    """Insight's JSON answer at `path`, or None when it does not answer with JSON."""
    try:
        return json.loads(ctx.host.fetch(INSIGHT_URL + path))
    except (OSError, http.client.HTTPException, ValueError):
        return None


class _Insight(ReportOnly):
    name = "insight"
    readme = "Insight"

    def __init__(self, channel: int):
        self.channel = _number(channel, "channel")

    def check(self, ctx: Context) -> Problem | None:
        answer = _get(ctx, "/api/viewer-url")
        channels = answer.get("max_video_channels") if isinstance(answer, dict) else None
        if not isinstance(channels, int) or isinstance(channels, bool):
            return Problem(
                f"Insight does not answer at {INSIGHT_URL}: is the SDK container's Insight "
                "running? (insight-admin status)",
                self.readme,
            )
        if self.channel < channels:
            return None
        return Problem(
            f"Insight has channels 0..{channels - 1}, the demo shows on channel {self.channel}",
            self.readme,
        )

    def status(self, ctx: Context) -> str:
        return "OK" if self.check(ctx) is None else "DOWN"


def insight(channel: int):
    """Insight answers and has the channel the demo shows on."""
    return _Insight(channel)


class _Source(ReportOnly):
    name = "source"
    readme = "Video source"

    def __init__(self, slot: int):
        self.slot = _number(slot, "source")

    def _state(self, ctx: Context) -> str:
        answer = _get(ctx, "/api/slots")
        slots = answer.get("slots") if isinstance(answer, dict) else None
        if not isinstance(slots, list):
            return "unknown"
        slot = next(
            (slot for slot in slots if isinstance(slot, dict) and slot.get("n") == self.slot), {}
        )
        state = slot.get("state", "missing")
        return state if isinstance(state, str) and state.isprintable() else "unknown"

    def check(self, ctx: Context) -> Problem | None:
        state = self._state(ctx)
        if state in STREAMING:
            return None
        return Problem(
            f"Insight's source src{self.slot} is {state}: put a camera or a clip on it and start "
            "it (Insight, Streaming)",
            self.readme,
        )

    def status(self, ctx: Context) -> str:
        return "OK" if self._state(ctx) in STREAMING else f"DOWN (src{self.slot} not live)"


def source(slot: int):
    """Insight's source `src<slot>` has a stream: a clip or stream Insight plays (live), or a
    camera that publishes to it (external)."""
    return _Source(slot)
