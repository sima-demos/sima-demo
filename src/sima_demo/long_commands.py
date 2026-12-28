"""Long board commands: run detached on the board, followed by setup, picked up by the next setup.

A step whose command runs for hours (a build) cannot hang on one ssh connection: a dropped
connection or a Ctrl-C would end it. `run_long` starts it in a session of its own
(`parts.detached_command`), under a wrapper `bash` with the mark `DEMO_LONG=<demo>:<name>:<hash of
the state folder>` in its environment. Beside its log `<state_dir>/logs/<name>.log` it keeps
these files, each written to a partial file first and moved in place, so each is there only
whole:

- `<name>.sh`: the script text, which the wrapper runs, written before the command starts;
- `<name>.script`: the sha256 of the script text, written before the command starts;
- `<name>.pid`: the wrapper's process id, written by the wrapper before it runs the script;
- `<name>.exit`: the command's exit status, written by the wrapper once the script ended;
- `<name>.taken`: the exit file, renamed once a setup has taken its result.

The command runs while its wrapper runs: the process of `<name>.pid`, with the mark. Processes
the script left behind (a daemon it started) carry the mark too, but never count. A setup run
again while it runs follows it instead of starting a second one; one run after it ended
unfollowed (the connection dropped) collects its result when the script text is the same. A
result is taken once: the next `run_long` starts afresh.

The check whether it runs and the start happen together under `flock` on `<name>.lock`, held
only for that moment, so two setups at once (two checkouts copying to the same board folder)
start it once and both follow it. They go to the board as one script on ssh's stdin
(`Remote.run_script`), which carries the script text in a here-document: no argument holds it,
whatever its size.
"""

from __future__ import annotations

import hashlib
import posixpath
import re
import shlex
from dataclasses import dataclass
from typing import TYPE_CHECKING

from sima_demo.boards import describe
from sima_demo.errors import Failed
from sima_demo.names import PART_NAME
from sima_demo.parts import (
    LONG_MARK,
    SIGNAL,
    Stop,
    detached_command,
    environ_search_command,
    parse_environ_search,
    stop_processes,
)
from sima_demo.readiness import SECTION, log_bytes_command
from sima_demo.remote import BoardUnreachable, CommandFailed
from sima_demo.safety import (
    PARTIAL,
    board_folder_command,
    board_remove_files_command,
    board_write_file_command,
    no_symlink,
    real_folder,
)
from sima_demo.state import StateError
from sima_demo.steps import StepFailed
from sima_demo.steps.stamp import board_path
from sima_demo_board.log import DATE_FORMAT

if TYPE_CHECKING:
    from sima_demo.context import Context

__all__ = ["run_long", "stop_long_commands"]

EXIT = ".exit"  # beside the log: the command's exit status, once it ended
TAKEN = ".taken"  # the exit file, once a setup has taken the result
SCRIPT = ".script"  # the sha256 of the script text it runs
TEXT = ".sh"  # the script text it runs
PID = ".pid"  # the wrapper's process id
LOCK = ".lock"  # what the check and the start lock
WRITTEN = (EXIT, SCRIPT, PID)  # the files written through a partial file
SHA256 = re.compile(r"[0-9a-f]{64}")
MARK_HASH = 12  # hex digits of the state folder's sha256 in the mark
COLLECT_BYTES = 64 * 1024  # how much of its log's end setup reads from a run that ended unfollowed
LOCK_WAIT_S = 30  # how long a start waits for another setup's check and start
START_TRIES, START_PAUSE_S = 100, 0.1  # how a start waits for the wrapper's process id
LAST_LINES = 20  # of the log, when the wrapper did not start
STOP = Stop((("INT", 10), ("TERM", 5)))  # how `setup --stop` stops a wrapper's process group


@dataclass(frozen=True)
class _Long:
    """One long command on the board: its name, mark, logs folder (checked), the board root that
    lies in and the board user's home."""

    name: str
    mark: str
    logs: str
    root: str
    home: str

    def path(self, suffix: str) -> str:
        return f"{self.logs}/{self.name}{suffix}"

    @property
    def log(self) -> str:
        return self.path(".log")

    @property
    def header(self) -> str:
        """The line a start appends to the log (a printf format: `%s` is the board's date)."""
        return f"--- %s: ./demo.py setup starts {self.name}"

    def is_header(self, line: str) -> bool:
        before, _, after = self.header.partition("%s")
        return line.startswith(before) and line.endswith(after) and len(line) > len(before + after)

    def write(self, suffix: str, word: str) -> str:
        """The board command that writes the shell word `word` (`board_write_file_command`'s
        `printf_value`) as a line to `<name><suffix>`, through a partial file moved in place."""
        return board_write_file_command(
            self.path(suffix), self.root, home=self.home, printf_value=word
        )

    def write_text(self, script: str, sha256: str) -> str:
        """The board command that writes `script` (its sha256 `sha256`) to `<name>.sh`, through a
        partial file moved in place, from a here-document (a line ends it): its end marker
        holds the sha256, so no line of the script is it. A script without a newline at its
        end gets one."""
        end = f"SIMA_DEMO_SCRIPT_{sha256}"
        write = board_write_file_command(
            self.path(TEXT), self.root, home=self.home, content_on_stdin=True
        )
        body = script if script.endswith("\n") else f"{script}\n"
        return f"{{ {write}; }} <<'{end}' || exit 1\n{body}{end}"

    def make_logs(self) -> str:
        """The board command that makes the logs folder below its root, the demo's board folder,
        which must exist: a step that makes it runs first."""
        missing = (
            "make sure a step that creates the demo's board folder (board.checkout()) runs "
            f"before {self.name}, then ./demo.py setup"
        )
        return board_folder_command(self.logs, self.root, home=self.home, missing=missing)

    def remove_files(self) -> str:
        """The board command that removes the files of the run before, partial ones included
        (guarded single files)."""
        names = [self.name + suffix for suffix in (EXIT, TAKEN, SCRIPT, PID)]
        names += [self.name + suffix + PARTIAL for suffix in WRITTEN]
        return board_remove_files_command(self.logs, names, self.root, home=self.home)

    def wrapper_search(self) -> str:
        """Shell text that sets `found` to the mark of the wrapper's process, empty when it does
        not run: the process of the pid file, when it carries the mark."""
        q = shlex.quote
        search = environ_search_command(f"{LONG_MARK}={_bre_literal(self.mark)}", pids='"$pid"')
        return (
            f"pid=$(cat -- {q(self.path(PID))} 2>/dev/null); "
            "case \"$pid\" in ''|*[!0-9]*) pid=0;; esac; "
            f"found=$({search})"
        )


@dataclass(frozen=True)
class _Look:
    """One look at a long command: whether its wrapper runs, its exit status (None: it has not
    ended) and whether a setup took it, the script hash its start recorded (None: none), its
    log's size in bytes and the log's bytes from the look's offset on."""

    running: bool
    status: int | None
    taken: bool
    script: str | None
    size: int
    text: str


def _bre_literal(text: str) -> str:
    """`text` as a grep basic regex that matches exactly it."""
    return re.sub(r"([.\[\]*^$\\])", r"\\\1", text)


def _look(ctx: Context, long: _Long, since: int | None) -> _Look:
    """One ssh call: whether the wrapper runs, then the exit (or taken) file and the script hash,
    then the log's size and (unless `since` is None) the log's bytes from byte `since` up to that
    size. In this order, no exit file while the wrapper does not run means the command ended
    without one."""
    q = shlex.quote
    section = f"printf '\\n%s\\n' {q(SECTION)}"
    command = [
        f"{long.wrapper_search()}; printf '%s\\n' \"$found\"",
        section,
        f"cat -- {q(long.path(EXIT))} 2>/dev/null",
        section,
        f"cat -- {q(long.path(TAKEN))} 2>/dev/null",
        section,
        f"cat -- {q(long.path(SCRIPT))} 2>/dev/null",
        section,
        log_bytes_command(long.log, since),
    ]
    out = ctx.remote.run("; ".join(command)).stdout
    sections = out.split(f"\n{SECTION}\n", 5)
    garbled = StepFailed(
        f"the look at {long.name} on the board answered with something else: {out.strip()[:200]!r}"
    )
    if len(sections) != 6:
        raise garbled
    found, exit, taken, script, size, text = (*(s.strip() for s in sections[:5]), sections[5])
    if not all(value == "" or value.isdigit() for value in (exit, taken)) or not size.isdigit():
        raise garbled
    if not (script == "" or SHA256.fullmatch(script)):
        raise garbled
    try:
        entries = parse_environ_search(found, (LONG_MARK,), f"the search for {long.name}")
    except StateError as error:
        raise StepFailed(str(error)) from None
    status = exit or taken
    return _Look(
        running=any(value == long.mark for _, _, value in entries),
        status=int(status) if status else None,
        taken=not exit and bool(taken),
        script=script or None,
        size=int(size),
        text=text,
    )


def _last(lines: list[str]) -> str | None:
    """The last line of `lines` that is not blank, stripped."""
    return next((line.strip() for line in reversed(lines) if line.strip()), None)


def _start(ctx: Context, long: _Long, script: str, sha256: str) -> int | None:
    """Start `script` detached on the board, unless its wrapper runs (another setup started it a
    moment ago): None then. It is checked and started under the lock on `<name>.lock`, which
    the wrapper does not inherit: the files of the run before removed, the script's hash
    recorded, a header line appended to the log, and the start waits for the wrapper's pid
    file. Returns the log's size before the command wrote to it, where setup follows it from. A
    wrapper that did not start raises StepFailed with the log's last line."""
    q = shlex.quote
    pid = q(long.path(PID))
    write_pid = long.write(PID, '"$$"')
    write_status = long.write(EXIT, '"$status"')
    # `script` runs from its file, in a bash of its own: an `exit` in it ends only that bash,
    # and the status is still written.
    wrapper = f"{write_pid} || exit 1; bash {q(long.path(TEXT))}; status=$?; {write_status}"
    start = detached_command([f"{LONG_MARK}={q(long.mark)}"], wrapper, long.log)
    command = "\n".join(
        [
            f"{long.make_logs()} || exit 1",
            # the lock and the log are appended to (`9>>`, `>>`), which follows a symlink; the
            # pid, script and exit files are written by board_write_file_command
            f"{no_symlink(long.path(LOCK))} && {no_symlink(long.log)} || exit 1",
            f"{{ flock -w {LOCK_WAIT_S} 9; locked=$?",
            'if [ "$locked" -eq 1 ]; then echo busy',
            'elif [ "$locked" -ne 0 ]; then echo "flock failed: $locked" >&2; exit 1',
            f"else {long.wrapper_search()}",
            'if [ -n "$found" ]; then echo running',
            f"else {long.remove_files()} || exit 1",
            long.write_text(script, sha256),
            f"{long.write(SCRIPT, sha256)} || exit 1",
            f"cd {q(ctx.state_dir)} || exit 1",
            f"printf '\\n{long.header}\\n' \"$(date {q(DATE_FORMAT)})\" >> {q(long.log)} || exit 1",
            f"size=$(stat -c %s -- {q(long.log)}) || exit 1",
            f"{start} 9>&-",  # the wrapper does not hold the lock
            f'i=0; while [ ! -e {pid} ] && [ "$i" -lt {START_TRIES} ]; do '
            f"sleep {START_PAUSE_S}; i=$((i + 1)); done",
            f'if [ -e {pid} ]; then echo "started $size"; '
            f"else echo failed; tail -n {LAST_LINES} -- {q(long.log)}; fi",
            f"fi; fi; }} 9>> {q(long.path(LOCK))}",
        ]
    )
    out = ctx.remote.run_script(command).stdout
    first, _, rest = out.partition("\n")
    if first == "running":
        return None
    if first == "busy":
        raise StepFailed(
            f"another setup has been starting {long.name} on the board for {LOCK_WAIT_S} s: "
            "run ./demo.py setup again"
        )
    if first == "failed":
        last = _last(rest.splitlines()) or f"nothing in its log {long.log}"
        raise StepFailed(f"{long.name} did not start on the board: {last}")
    size = first.removeprefix("started ")
    if not (first.startswith("started ") and size.isdigit()):
        raise StepFailed(f"the start of {long.name} on the board answered {out.strip()[:200]!r}")
    return int(size)


def _take(ctx: Context, long: _Long) -> None:
    """Take the result of `long`'s run: its exit file renamed, so the next `run_long` starts
    afresh, while a setup that follows the same run still reads it. Another setup that followed
    the same run may have taken it already; the logs folder must resolve to exactly itself, as
    for every write there."""
    q = shlex.quote
    take = f"mv -f -T -- {q(long.path(EXIT))} {q(long.path(TAKEN))}"
    ctx.remote.run(f"{real_folder(long.logs)} && {{ {take} 2>/dev/null || true; }}")


def _ended(ctx: Context, long: _Long, status: int | None, last: str | None) -> None:
    """This script's run ended with `status`: setup.log says so and the result is taken
    (`_take`); a status other than 0 raises StepFailed with `last`, the log's last line. None:
    it ended without a status (killed), StepFailed too."""
    if status is None:
        raise StepFailed(
            f"{long.name} ended on the board without an exit status (killed, or the board "
            "restarted): run ./demo.py setup again to start it again"
        )
    ctx.log_setup(f"{long.name}: exit status {status}")
    _take(ctx, long)
    if status == 0:
        return
    if last is None:
        raise StepFailed(
            f"{long.name} failed with exit status {status}; its log is {long.log} on the board"
        )
    raise StepFailed(f"{long.name} failed with exit status {status}: {last}")


def _collect(ctx: Context, long: _Long, look: _Look, progress: re.Pattern[str] | None) -> None:
    """Take the result of the run that ended while no setup followed it (`look` has its exit
    status): the end of its log (up to `COLLECT_BYTES`, after its start's header line) goes to
    setup.log, its last line matching `progress` to the screen."""
    since = max(0, look.size - COLLECT_BYTES)
    lines = [line.rstrip("\r") for line in _look(ctx, long, since).text.split("\n")]
    if since:
        lines = lines[1:]  # the read began inside it
    headers = [index for index, line in enumerate(lines) if long.is_header(line)]
    if headers:
        lines = lines[headers[-1] + 1 :]
    ctx.say(f"{long.name} ended on the board while no setup followed it ({long.log})")
    ctx.log_setup(f"{long.name}: ended on the board while no setup followed it; its log ends:")
    if lines:
        ctx.log_setup("\n".join(lines))
    shown = [line for line in lines if progress is not None and progress.search(line)]
    if shown:
        ctx.say(f"{long.name}: {shown[-1]}")
    _ended(ctx, long, look.status, _last(lines))


def _follow(
    ctx: Context,
    long: _Long,
    offset: int,
    progress: re.Pattern[str] | None,
    poll_s: float,
    unreachable_s: float,
) -> tuple[int | None, str | None]:
    """Follow `long` from byte `offset` of its log until it ends: the log's new lines go to
    setup.log, those matching `progress` to the screen. Returns its exit status (None: it is
    gone without one) and its log's last line that is not blank. A board silent for longer than
    `unreachable_s` raises StepFailed; Ctrl-C says that the command keeps running and that
    setup follows it again, and raises KeyboardInterrupt."""
    try:
        return _follow_lines(ctx, long, offset, progress, poll_s, unreachable_s)
    except KeyboardInterrupt:
        ctx.say(f"{long.name} keeps running on the board: ./demo.py setup follows it again")
        ctx.log_setup(f"{long.name}: interrupted; it keeps running on the board")
        raise


def _follow_lines(
    ctx: Context,
    long: _Long,
    offset: int,
    progress: re.Pattern[str] | None,
    poll_s: float,
    unreachable_s: float,
) -> tuple[int | None, str | None]:
    """`_follow` without its Ctrl-C."""
    host, name = ctx.host, long.name
    pending = ""  # the log's last line, until the board has written its end
    last = None  # the last line that is not blank
    answered = host.clock()
    silent = False
    while True:
        try:
            look = _look(ctx, long, offset)
        except BoardUnreachable:
            if host.clock() - answered > unreachable_s:
                raise StepFailed(
                    f"the board has not answered for {unreachable_s:g} s; {name} still runs on "
                    "the board: run ./demo.py setup again to follow it"
                ) from None
            if not silent:
                host.say(
                    f"the board does not answer: waiting up to {unreachable_s:g} s for it, "
                    f"{name} keeps running there"
                )
                silent = True
            host.sleep(poll_s)
            continue
        answered, silent, offset = host.clock(), False, look.size
        ended = look.status is not None or not look.running
        *lines, pending = (pending + look.text).split("\n")
        if ended and pending:
            lines, pending = [*lines, pending], ""
        if lines:
            ctx.log_setup("\n".join(lines))
        lines = [line.rstrip("\r") for line in lines]
        last = _last(lines) or last
        for line in lines:
            if progress is not None and progress.search(line):
                host.say(f"{name}: {line}")
        if ended:
            return look.status, last
        host.sleep(poll_s)


def _logs(ctx: Context) -> tuple[str, str, str]:
    """The folder of `ctx`'s long commands on the board (checked), the board root it lies in and
    the hash of their state folder in their marks."""
    logs, root = board_path(ctx, f"{ctx.state_dir}/logs")
    return logs, root, hashlib.sha256(posixpath.dirname(logs).encode()).hexdigest()[:MARK_HASH]


def _long(ctx: Context, name: str, logs: str, root: str, state: str) -> _Long:
    """`ctx`'s long command `name`, its files in `logs` (from `_logs`, as `root` and `state`)."""
    return _Long(name, f"{ctx.demo.name}:{name}:{state}", logs, root, ctx.remote.home())


def run_long(
    ctx: Context,
    name: str,
    script: str,
    *,
    progress: str | None = None,
    poll_s: float = 10,
    unreachable_s: float = 600,
) -> None:
    """`Context.run_long`: collect, follow or start the bash text `script` on `ctx`'s board,
    until a run of this script text ended."""
    if not (isinstance(name, str) and PART_NAME.fullmatch(name)):
        raise ValueError(f"{name!r} is not a long command's name (a-z, 0-9, '_' and '-')")
    if name in (part.name for part in ctx.demo.parts):
        raise ValueError(
            f"{name!r} names a part of the demo, whose log is {name}.log as well: give the long "
            "command another name"
        )
    if not (isinstance(script, str) and script.strip()):
        raise ValueError(f"the long command {name}'s script is a bash text, not {script!r}")
    try:
        pattern = None if progress is None else re.compile(progress)
    except (re.error, TypeError) as error:
        raise ValueError(f"the long command {name}'s progress {progress!r} is not a regex") from (
            error
        )
    for value, what in ((poll_s, "poll_s"), (unreachable_s, "unreachable_s")):
        if isinstance(value, bool) or not isinstance(value, int | float) or value <= 0:
            raise ValueError(f"the long command {name}'s {what} is a number above 0: {value!r}")

    sha256 = hashlib.sha256(script.encode()).hexdigest()
    long = _long(ctx, name, *_logs(ctx))
    following = (pattern, poll_s, unreachable_s)
    while True:
        look = _look(ctx, long, None)
        if look.status is not None and not look.taken and look.script == sha256:
            _collect(ctx, long, look, pattern)
            return
        if look.running and look.script == sha256:
            ctx.say(f"{name} already runs on the board: following it ({long.log})")
            ctx.log_setup(
                f"{name}: already runs on the board, followed from byte {look.size} of {long.log}"
            )
            _ended(ctx, long, *_follow(ctx, long, look.size, *following))
            return
        if look.running:
            # Its result is not this script's: the caller would take it for the new inputs'. It
            # ends first (whatever its status: that belongs to the old command), then this
            # script starts.
            ctx.say(
                f"an earlier {name} with another command still runs: following it, then starting "
                "this one"
            )
            ctx.log_setup(f"{name}: an earlier run with another command still runs: following it")
            earlier, _ = _follow(ctx, long, look.size, *following)
            ended = "without an exit status" if earlier is None else f"with exit status {earlier}"
            ctx.log_setup(f"{name}: the earlier run ended {ended}")
            continue
        ctx.give_app_folder_to_board()  # nfs, run as root: the board writes the app's folder
        offset = _start(ctx, long, script, sha256)
        if offset is None:  # another setup started it a moment ago: look again
            continue
        ctx.say(f"started {name} on the board, where it runs on without this host ({long.log})")
        ctx.log_setup(f"{name}: started on the board, its log is {long.log}")
        _ended(ctx, long, *_follow(ctx, long, offset, *following))
        return


# --- setup --stop ---------------------------------------------------------------------------------

# Shell text: `stat_of PID` sets `group` and `start` to the process's group and start time (clock
# ticks after boot) from /proc/<pid>/stat, read after its name, which may hold spaces; fails when
# the process is gone.
STAT_OF = (
    'stat_of() { s=$(cat "/proc/$1/stat" 2>/dev/null) || return 1; s="${s##*) }"; '
    "set -- $s; group=$3; start=${20}; }"
)
_PID_FILE = re.compile(r"([a-z0-9_-]+)\.pid (\d+)")
SIGNALLED = "signalled"  # what `_signal_command` prints once the board's kill sent the signal


@dataclass(frozen=True)
class _Process:
    """A process with a long command's mark: its process group, its start time (clock ticks
    after boot) and the mark's value."""

    group: int
    start: int
    mark: str


@dataclass(frozen=True)
class _Table:
    """What `_table` read on the board: the process group of the shell that read it (the ssh
    session's), the processes that carry one of the demo's marks of the state folder, by pid,
    and the pid in each long command's pid file, by name."""

    own_group: int
    marked: dict[int, _Process]
    pid_files: dict[str, int]


@dataclass(frozen=True)
class _Wrapper:
    """A long command's running wrapper: its process id, which is its process group's (setsid
    made it lead one), and its start time, which tells it from a later process of that id."""

    long: _Long
    group: int
    start: int


def _table(ctx: Context, logs: str, state: str) -> _Table:
    """One ssh call: the processes whose environment has the mark of one of `ctx`'s demo's long
    commands of the state folder hashed `state` (the whole entry, so another demo's whose name
    starts the same never matches), their process groups and start times, and the pid files in
    `logs`."""
    q = shlex.quote
    entry = f"{LONG_MARK}={_bre_literal(ctx.demo.name)}:[a-z0-9_-][a-z0-9_-]*:{state}"
    section = f"printf '\\n%s\\n' {q(SECTION)}"
    marked = "$(printf '%s\\n' \"$found\" | sed -n 's|^/proc/\\([0-9]*\\)/environ:.*|\\1|p')"
    command = [
        f"found=$({environ_search_command(entry)})",
        "printf '%s\\n' \"$$\"",
        section,
        "printf '%s\\n' \"$found\"",
        section,
        f"for pid in $$ {marked}; do stat=$(cat /proc/$pid/stat 2>/dev/null) && "
        'printf \'%s %s\\n\' "$pid" "${stat##*) }"; done',
        section,
        f'for f in {q(logs)}/*.pid; do case "${{f##*/}}" in *[!a-z0-9_.-]*) continue;; esac; '
        'if [ -f "$f" ]; then printf \'%s %s\\n\' "${f##*/}" '
        '"$(head -c 32 -- "$f" | tr -d \'\\n\')"; fi; done',  # a status of 0
    ]
    out = ctx.remote.run("; ".join(command)).stdout
    sections = [section.strip() for section in out.split(f"\n{SECTION}\n")]
    garbled = Failed(
        f"the search for {ctx.demo.name}'s long commands on {describe(ctx.board)} answered with "
        f"something else: {out.strip()[:200]!r}; run ./demo.py setup --stop again"
    )
    if len(sections) != 4 or not sections[0].isdigit():
        raise garbled
    own, found, stats, pid_files = sections
    groups: dict[int, tuple[int, int]] = {}
    for line in stats.splitlines():
        pid, _, rest = line.partition(" ")
        fields = rest.split()
        if not (
            pid.isdigit() and len(fields) >= 20 and fields[2].isdigit() and fields[19].isdigit()
        ):
            raise garbled
        groups[int(pid)] = (int(fields[2]), int(fields[19]))
    if int(own) not in groups:
        raise garbled
    try:
        entries = parse_environ_search(found, (LONG_MARK,), "the search for long commands")
    except StateError as error:
        raise Failed(str(error)) from None
    files = {}
    for line in pid_files.splitlines():
        if (match := _PID_FILE.fullmatch(line)) and PART_NAME.fullmatch(match[1]):
            files[match[1]] = int(match[2])
    return _Table(
        own_group=groups[int(own)][0],
        marked={pid: _Process(*groups[pid], mark) for pid, _, mark in entries if pid in groups},
        pid_files=files,
    )


def _wrappers(ctx: Context, table: _Table, logs: str, root: str, state: str) -> list[_Wrapper]:
    """The running wrappers of `ctx`'s long commands in `table`: each pid file's process, when it
    carries exactly that long command's mark and leads its own process group, as its start
    made it (a pid file's process that does not is another process that got the id)."""
    wrappers = []
    for name, pid in sorted(table.pid_files.items()):
        long = _long(ctx, name, logs, root, state)
        process = table.marked.get(pid)
        if pid <= 1 or pid == table.own_group or process is None:
            continue
        if process.mark == long.mark and process.group == pid:
            wrappers.append(_Wrapper(long, pid, process.start))
    return wrappers


def _members(table: _Table, wrapper: _Wrapper) -> list[int]:
    """The processes of `wrapper`'s process group in `table` that carry its mark: none once the
    group is gone, and none when the group's id names a process other than the wrapper (it
    started at another time)."""
    leader = table.marked.get(wrapper.group)
    if leader is not None and leader.start != wrapper.start:
        return []
    mark, group = wrapper.long.mark, wrapper.group
    return sorted(
        pid
        for pid, process in table.marked.items()
        if (process.mark, process.group) == (mark, group)
    )


def _signal_command(wrapper: _Wrapper, signal: str) -> str:
    """The board command that sends `signal` to `wrapper`'s process group, checked again right
    before: not the group of the shell that sends it (the ssh session's), its leader's id not
    taken by a process that started at another time, and a process of the group still carrying
    the wrapper's mark. It prints `SIGNALLED` when the board's `kill` sent the signal, and
    nothing when a check found the group gone or `kill` did not reach it. `kill -SIG -<group>`,
    not `kill -SIG -- -<group>`: dash's kill refuses `--`."""
    group = wrapper.group
    if group <= 1 or not SIGNAL.fullmatch(signal):
        raise ValueError(f"not signalling the process group {group!r} with {signal!r}")
    entry = shlex.quote(f"{LONG_MARK}={_bre_literal(wrapper.long.mark)}")
    return "\n".join(
        [
            STAT_OF,
            "stat_of $$ || exit 1",
            # not the ssh session's group; its leader, while it runs, the wrapper by its start
            f'if [ "$group" != {group} ] && '
            f'{{ ! stat_of {group} || [ "$start" = {wrapper.start} ]; }}; then',
            f"for f in $(grep -lzx -e {entry} /proc/[0-9]*/environ 2>/dev/null); do",
            "p=${f#/proc/}; p=${p%/environ}",
            f'if stat_of "$p" && [ "$group" = {group} ]; then',
            f"if kill -{signal} -{group}; then printf '%s\\n' {SIGNALLED}; fi; break",
            "fi",
            "done",
            "fi",
        ]
    )


def stop_long_commands(ctx: Context) -> bool:
    """`setup --stop` on `ctx`'s board: stop each running long command of the demo there (of the
    state folder of `ctx`), its wrapper's process group as `STOP` says, and take its result, so
    the next setup starts it again. Each is stopped on its own: one that does not stop is said
    and the others are still stopped. A run that ended by itself before the board sent it a
    signal keeps its result. Says what it stopped, or that none runs; False when one did not
    stop or the board's answer could not be read. Raises BoardUnreachable when the board does not
    answer."""
    logs, root, state = _logs(ctx)
    board = describe(ctx.board)
    try:
        wrappers = _wrappers(ctx, _table(ctx, logs, state), logs, root, state)
    except (Failed, CommandFailed) as error:
        ctx.say(str(error))
        return False
    stopped, failed = False, False
    for wrapper in wrappers:
        name = wrapper.long.name
        try:
            signalled, left = _stop(ctx, wrapper, logs, state, board)
        except (Failed, CommandFailed) as error:
            ctx.say(f"the long command {name} on {board} was not stopped: {error}")
            failed = True
            continue
        if left:
            what, it = ("process", "it") if len(left) == 1 else ("processes", "them")
            ctx.say(
                f"the long command {name} on {board} did not stop: its {what} "
                f"{', '.join(map(str, left))} survived KILL, maybe stuck in the kernel: check "
                f"{it} on the board"
            )
            failed = True
        elif signalled:
            _take(ctx, wrapper.long)
            ctx.log_setup(f"{name}: stopped by ./demo.py setup --stop")
            ctx.say(f"stopped the long command {name} on {board}")
            stopped = True
        else:  # it ended by itself a moment ago: its result stands for the next setup
            ctx.log_setup(f"{name}: had ended by itself when ./demo.py setup --stop came")
    if not (stopped or failed):
        ctx.say(f"no long command of {ctx.demo.name} runs on {board}")
    return not failed


def _stop(
    ctx: Context, wrapper: _Wrapper, logs: str, state: str, board: str
) -> tuple[bool, list[int]]:
    """Stop `wrapper`'s process group as `STOP` says (`stop_processes`): whether the board sent
    a signal (none when the group was gone already, also when it ended between the last look and
    the board's own checks) and the processes of it that are left."""
    sent: list[str] = []

    def left() -> list[int]:
        return _members(_table(ctx, logs, state), wrapper)

    def send(signal: str, _: list[int]) -> None:
        done = ctx.remote.run(_signal_command(wrapper, signal), check=False)
        if SIGNALLED in done.stdout.splitlines():
            sent.append(signal)

    def escalating(signal: str, waited: float) -> None:
        then = "killing it" if signal == "KILL" else f"sending {signal}"
        name = wrapper.long.name
        ctx.say(f"the long command {name} on {board} did not stop in {waited:g} s: {then}")

    left_over = stop_processes(
        STOP, left, send, clock=ctx.host.clock, sleep=ctx.host.sleep, escalating=escalating
    )
    return bool(sent), left_over
