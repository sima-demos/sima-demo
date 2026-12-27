"""What setup is made of: steps that check one thing a demo needs and, where they can, fix it.

A step is anything with a `name`, `fixable`, `check(ctx)` and `fix(ctx)` (`Step`). The library's
ready-made steps live in this package's modules; a demo's own steps are plain functions turned
into a step with `Demo.step`. A step that can also say how its part is doing right now has a
`status(ctx)` (`StatusPart`), which `./demo.py status` shows as a line of its own; one whose ok
line says more in `setup --check` has a `detail(ctx)` (`Detailed`). `wrapped` puts a demo's own
check or fix around a step; the library reads a wrapped step's kind with `kind_of`.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal, Protocol, runtime_checkable

from sima_demo.names import PART_NAME

if TYPE_CHECKING:
    from sima_demo.context import Context


DEFAULT_STATE = "missing"
STATES = (DEFAULT_STATE, "outdated", "badsum")
IN_UP = ("fix", "check")


@dataclass(frozen=True)
class Problem:
    """What a check found missing or wrong, and the README section (under Requirements) that
    says more. `state` says why it is not ready: `missing` (the default, shown as `missing`),
    `outdated` or `badsum` (shown upper-case in `setup --check`)."""

    message: str
    readme: str
    state: str = field(default=DEFAULT_STATE, kw_only=True)

    def __post_init__(self):
        if self.state not in STATES:
            raise ValueError(f"a problem's state is one of {', '.join(STATES)}, not {self.state!r}")


class StepFailed(Exception):
    """A step's fix could not do its work; the message says why."""


class Step(Protocol):
    """A step may also carry these, which the library reads with defaults (a step without them
    behaves as before): `in_up` (`"fix"`, or `"check"`: `up` only checks the step and says
    `run ./demo.py setup` when it is not ready), `optional` (False; True: setup runs it only when
    named in `--only`), `role` (None: the demo's first role; a role's name; or `HOST` for a
    step that only works on the host, whose context is the first role's) and `long_command`
    (None; the name of the long board command its fix runs with `ctx.run_long`, which no part
    of the demo may have), `fixable_for(ctx)` (a step's `fixable` for this run, where an option
    of the command line decides it: the pairing step's `--install-key-with-default-login`) and
    `answers_the_board` (False; True: its fix can make a board that does not answer answer, so
    setup runs it even then, the pairing step's)."""

    name: str
    fixable: bool  # False: the step only reports, setup cannot fix what it finds

    def check(self, ctx: Context) -> Problem | None:
        """None when the step's part is ready; changes nothing."""
        ...

    def fix(self, ctx: Context) -> None:
        """Make the part ready; raises StepFailed when it cannot."""
        ...


def in_up_value(name: str, in_up: object) -> str:
    """`in_up`, when it is `"fix"` or `"check"`: what `up` does with the step `name`."""
    if in_up not in IN_UP:
        raise ValueError(f"the step {name!r}: in_up is 'fix' or 'check', not {in_up!r}")
    return in_up


def long_command_name(name: str, kind: str) -> str:
    """`name`, when it can name a step of `kind` (`Debian packages`) and its long board command
    as well (`ctx.run_long`'s rule)."""
    if not (isinstance(name, str) and PART_NAME.fullmatch(name)):
        raise ValueError(f"{name!r} is not a step name for {kind} (a-z, 0-9, '_', '-')")
    return name


def own_identity(
    default_name: str, default_readme: str, name: object, readme: object
) -> tuple[str, str]:
    """The name and README section a ready-made step has: those the demo gave (`name=`,
    `readme=`, which let a demo use one kind of step twice), else the kind's own. A name that
    cannot name a step (a-z, 0-9, `_`, `-`, as a long board command's, and not starting with `-`),
    or a README section that is no one line of text without space around it, is refused with a
    sentence."""
    if name is None:
        name = default_name
    elif not (isinstance(name, str) and PART_NAME.fullmatch(name)) or name.startswith("-"):
        raise ValueError(
            f"{name!r} is not a name for the {default_name} step (a-z, 0-9, '_', '-'; not "
            "starting with '-', which `--only` would read as an option)"
        )
    if readme is None:
        readme = default_readme
    elif not (
        isinstance(readme, str) and readme and readme == readme.strip() and readme.isprintable()
    ):
        raise ValueError(
            f"{readme!r} is not a README section for the {default_name} step (one line of text, "
            "without space around it)"
        )
    return name, readme


class ReportOnly:
    """A step that setup cannot fix: it only reports what it finds. A subclass gives the `name`,
    the `readme` section its problems point to and `check(ctx)`. A problem of a step with
    `gate = True` stops `setup` there (the steps after it are NOT RUN); otherwise `setup` reports
    it and goes on."""

    name: str
    readme: str
    fixable = False
    gate = False

    def fix(self, ctx: Context) -> None:
        raise StepFailed(f"setup cannot fix the {self.name} step")


@runtime_checkable
class StatusPart(Protocol):
    name: str

    def status(self, ctx: Context) -> str | Sequence[str]:
        """The part's state: `OK`, or what is wrong in a few words (`DOWN (src1 not live)`).
        Several lines (a sequence) are shown in order; a line passes when its first word is
        `OK`, so `OK detections: 10.1 Hz` does and `SLOW detections: 3 Hz` does not."""
        ...


def status_lines(status: object, name: str) -> list[str]:
    """What the `StatusPart.status` of the part `name` returned as a list of lines: a text is
    one line, an empty sequence gives one `DOWN` line (it is no evidence that the part works).
    Anything but a text or a sequence of texts raises StepFailed saying what it gave."""
    if isinstance(status, str):
        return [status]
    if isinstance(status, Sequence) and all(isinstance(line, str) for line in status):
        return list(status) or ["DOWN (no status line)"]
    raise StepFailed(
        f"the status of {name} returned {status!r:.80}, not a line of text or a list of lines"
    )


def status_ok(line: str) -> bool:
    """Whether a status line passes: its first word is exactly `OK` (case-sensitive)."""
    words = line.split(maxsplit=1)
    return bool(words) and words[0] == "OK"


@runtime_checkable
class Detailed(Protocol):
    """A step with a `detail` attribute counts as Detailed (the check looks for the name only),
    so a step's `detail` must be this method, never data."""

    def detail(self, ctx: Context) -> str:
        """What `setup --check` adds to the step's ok line, in a few words (`copy to <folder>`).
        Called only after the step's check found it ready."""
        ...


def fixable_now(step: Step, ctx: Context) -> bool:
    """Whether setup fixes `step` in this run: its `fixable_for(ctx)` where it has one, else its
    `fixable`."""
    decide = getattr(step, "fixable_for", None)
    return bool(decide(ctx)) if decide is not None else bool(step.fixable)


Check = Callable[["Context"], "Problem | str | None"]
Fix = Callable[["Context"], None]


class FunctionStep:
    """A step from a demo's own functions: a check, and a fix unless the step only reports.

    The check may return a plain message, which becomes a Problem with the step's README section.
    """

    def __init__(
        self,
        name: str,
        readme: str,
        fixable: bool,
        *,
        in_up: Literal["fix", "check"] = "fix",
        optional: bool = False,
        role: str | None = None,
    ):
        self.name = name
        self.readme = readme
        self.fixable = fixable
        self.in_up = in_up_value(name, in_up)
        self.optional = optional
        self.role = role
        self.check_function: Check | None = None
        self.fix_function: Fix | None = None

    def check(self, ctx: Context) -> Problem | None:
        if self.check_function is None:
            raise ValueError(f"the step {self.name!r} has no check")
        result = self.check_function(ctx)
        return Problem(result, self.readme) if isinstance(result, str) else result

    def fix(self, ctx: Context) -> None:
        if self.fix_function is None:
            raise ValueError(f"the step {self.name!r} has no fix")
        self.fix_function(ctx)

    def missing(self) -> str | None:
        """What the step still lacks before it can run, or None."""
        if self.check_function is None:
            return f"the step {self.name!r} has no check (@demo.step({self.name!r}).check)"
        if self.fixable and self.fix_function is None:
            return (
                f"the step {self.name!r} has no fix (@demo.step({self.name!r}).fix, or "
                "fixable=False for a step that only reports)"
            )
        return None


class StepBuilder:
    """Decorators that give a FunctionStep its check and its fix; each returns the step."""

    def __init__(self, step: FunctionStep):
        self.step = step

    def check(self, function: Check) -> FunctionStep:
        if self.step.check_function is not None:
            raise ValueError(f"the step {self.step.name!r} has a check already")
        self.step.check_function = function
        return self.step

    def fix(self, function: Fix) -> FunctionStep:
        if not self.step.fixable:
            raise ValueError(f"the step {self.step.name!r} only reports: it takes no fix")
        if self.step.fix_function is not None:
            raise ValueError(f"the step {self.step.name!r} has a fix already")
        self.step.fix_function = function
        return self.step


WrapCheck = Callable[["Context", Step], "Problem | None"]
WrapFix = Callable[["Context", Step], None]


class _Wrapped:
    """A step with a demo's check or fix around another (`wrapped`)."""

    def __init__(self, inner: Step, check: WrapCheck | None, fix: WrapFix | None):
        for what, function in (("check", check), ("fix", fix)):
            if function is not None and not callable(function):
                raise ValueError(
                    f"the {what} of the wrapped step {inner.name!r} is a function of the context "
                    f"and the step, or None, not {function!r}"
                )
        if fix is not None and not inner.fixable:  # setup never fixes it: the fix would not run
            raise ValueError(f"the step {inner.name!r} only reports: it takes no fix")
        self.inner = inner
        self._check, self._fix = check, fix

    # What the library reads from any step, with the defaults it reads them with.
    name = property(lambda self: self.inner.name)
    fixable = property(lambda self: self.inner.fixable)
    readme = property(lambda self: getattr(self.inner, "readme", None))
    in_up = property(lambda self: getattr(self.inner, "in_up", "fix"))
    optional = property(lambda self: getattr(self.inner, "optional", False))
    role = property(lambda self: getattr(self.inner, "role", None))
    long_command = property(lambda self: getattr(self.inner, "long_command", None))
    gate = property(lambda self: getattr(self.inner, "gate", False))

    def fixable_for(self, ctx: Context) -> bool:
        return fixable_now(self.inner, ctx)

    def check(self, ctx: Context) -> Problem | None:
        if self._check is None:
            return self.inner.check(ctx)
        problem = self._demo_code("check", self._check, ctx)
        if problem is not None and not isinstance(problem, Problem):
            raise StepFailed(
                f"the demo's check of {self.name} gave {problem!r:.80}, not a Problem or None"
            )
        return problem

    def fix(self, ctx: Context) -> None:
        if self._fix is None:
            self.inner.fix(ctx)
        else:
            self._demo_code("fix", self._fix, ctx)

    def _demo_code(self, what: str, function: Callable, ctx: Context):
        """`function(ctx, inner)` as the demo's code: its own mistake is one line naming it,
        what a step's check or fix may raise (`demo.STEP_ERRORS`, the inner step's own
        included) passes unchanged."""
        from sima_demo.context import demo_code  # context needs this module
        from sima_demo.demo import STEP_ERRORS  # demo needs this module

        with demo_code(f"{what} of {self.name}", passing=STEP_ERRORS):
            return function(ctx, self.inner)


def wrapped(step: Step, *, check: WrapCheck | None = None, fix: WrapFix | None = None) -> Step:
    """`step` with the demo's own `check(ctx, step)` or `fix(ctx, step)` in place of its own
    (None: its own), each given the context and `step`, so it can run code before or after
    `step.check(ctx)` or `step.fix(ctx)`, or instead of it. The wrapped step has `step`'s name,
    readme, `fixable`, `in_up`, `optional`, `role`, `long_command` and `gate`; `inner` is `step`,
    and the library sees its kind through it (`kind_of`): a wrapped `board_tree` is still a
    board folder step. A `fix` for a step that only reports (`fixable` False, such as `pairing`)
    is refused (ValueError), as `@demo.step(...).fix` refuses it: setup never fixes such a step.
    A callable's own error (a KeyError, say) fails the step in one line naming it; a check that
    gives anything but a Problem or None fails it too."""
    return _Wrapped(step, check, fix)


def kind_of(step: Step) -> Step:
    """The step whose type says what `step` is: the innermost one of a wrapped step, else
    `step`. The library selects what it does by a step's type through it."""
    while isinstance(step, _Wrapped):
        step = step.inner
    return step
