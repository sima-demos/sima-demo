"""Ready-made steps for Insight (insight-next, in the SDK container): it answers and has the
demo's channel, and the demo's source has a stream. Both also report a status line.

Insight is asked on this host at INSIGHT_URL through the host's fetch; its certificate is
self-signed, which the fetch accepts for this host only.
"""

from __future__ import annotations

import http.client
import json
from collections.abc import Iterable
from typing import TYPE_CHECKING

from sima_demo.steps import Problem, ReportOnly, own_identity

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

    def __init__(self, channel: int, name: str | None, readme: str | None):
        self.name, self.readme = own_identity(self.name, self.readme, name, readme)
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


def insight(channel: int, *, name: str | None = None, readme: str | None = None):
    """Insight answers and has the channel the demo shows on. `name` and `readme` (the step's
    name and the README section its problems point to; default `insight` and `Insight`) let a
    demo use the step twice."""
    return _Insight(channel, name, readme)


def insight_slot(ctx: Context, slot: int) -> dict | None:
    """Insight's entry for source `src<slot>` in its `/api/slots`: None when Insight does not
    answer with a list of slots, an empty dict when it has no such source."""
    answer = _get(ctx, "/api/slots")
    slots = answer.get("slots") if isinstance(answer, dict) else None
    if not isinstance(slots, list):
        return None
    return next((s for s in slots if isinstance(s, dict) and s.get("n") == slot), {})


def _text(value: object) -> str | None:
    return value if isinstance(value, str) and value and value.isprintable() else None


def slot_codec(slot: dict | None) -> str:
    """The video codec of an Insight source entry (`insight_slot`): its publisher's, else the
    slot's own ("h264", "h265", ...); "unknown" when Insight does not say or gives it in another
    shape."""
    slot = slot or {}
    publisher = slot.get("publisher")
    codec = _text(publisher.get("codec")) if isinstance(publisher, dict) else None
    return codec or _text(slot.get("codec")) or "unknown"


def _codec_names(codecs: Iterable[str] | None) -> tuple[str, ...] | None:
    if codecs is None:
        return None
    if isinstance(codecs, str):
        raise ValueError(f"{codecs!r} is no list of codec names")
    names = tuple(codecs)
    if not names or not all(_text(name) and " " not in name for name in names):
        raise ValueError(f"{codecs!r} is no list of codec names")
    return names


class _Source(ReportOnly):
    name = "source"
    readme = "Video source"

    def __init__(
        self, slot: int, codecs: Iterable[str] | None, name: str | None, readme: str | None
    ):
        self.name, self.readme = own_identity(self.name, self.readme, name, readme)
        self.slot = _number(slot, "source")
        self.codecs = _codec_names(codecs)

    def _problem(self, ctx: Context) -> tuple[Problem | None, str]:
        """The check's problem and the status line, from one question to Insight."""
        entry = insight_slot(ctx, self.slot)
        state = "unknown" if entry is None else entry.get("state", "missing")
        if not isinstance(state, str) or not state.isprintable():
            state = "unknown"
        if state not in STREAMING:
            return (
                Problem(
                    f"Insight's source src{self.slot} is {state}: put a camera or a clip on it "
                    "and start it (Insight, Streaming)",
                    self.readme,
                ),
                f"DOWN (src{self.slot} not live)",
            )
        codec = slot_codec(entry)
        if self.codecs is None or codec in self.codecs:
            return None, "OK"
        accepted = " or ".join(self.codecs)
        return (
            Problem(
                f"Insight's source src{self.slot} is {codec} video: the demo takes {accepted}",
                self.readme,
            ),
            f"DOWN (src{self.slot} is {codec} video, not {accepted})",
        )

    def check(self, ctx: Context) -> Problem | None:
        return self._problem(ctx)[0]

    def status(self, ctx: Context) -> str:
        return self._problem(ctx)[1]


def source(
    slot: int,
    codecs: Iterable[str] | None = None,
    *,
    name: str | None = None,
    readme: str | None = None,
):
    """Insight's source `src<slot>` has a stream: a clip or stream Insight plays (live), or a
    camera that publishes to it (external). With `codecs` (names as Insight gives them, e.g.
    ("h264", "h265")) the stream must also be in one of them. `name` and `readme` (default
    `source` and `Video source`) let a demo use the step twice."""
    return _Source(slot, codecs, name, readme)
