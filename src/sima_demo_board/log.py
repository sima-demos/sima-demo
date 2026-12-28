"""Log lines with the time they were written, in the one format of the library's logs: the local
time to the second with its offset from UTC (`2026-12-28T10:15:03+01:00`), as in the line
`./demo.py up` writes at each start of the app's log and `setup` at each run of setup.log.
A time is in the zone of the machine that writes it: the host's on the host, the board's on the
board. Standard library only: the host side uses `stamp` too."""

from datetime import datetime

# `stamp()`'s format for GNU date, for the lines a shell writes (`date '+%FT%T%:z'`).
DATE_FORMAT = "+%FT%T%:z"


def stamp(when: float | None = None) -> str:
    """The time `when` (seconds since the epoch; default now) in the library's log format."""
    moment = datetime.now() if when is None else datetime.fromtimestamp(when)
    return moment.astimezone().isoformat(timespec="seconds")


def log(message: str) -> None:
    """Prints `message` to stdout, the app's log, after the time (`stamp()`), and flushes it."""
    print(f"{stamp()} {message}", flush=True)
