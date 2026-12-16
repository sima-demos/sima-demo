"""How a verb fails: the exceptions whose class sets the exit code. They live apart from `demo`,
which uses them, so the modules `demo` builds on can raise them."""

__all__ = [
    "ConfigurationError",
    "DockerUnavailable",
    "ExitError",
    "Failed",
    "NotUp",
    "Unreachable",
    "os_reason",
]


class ConfigurationError(Exception):
    """The configuration a verb resolves its boards from is wrong (no board, a `--board` that
    names none, a boards file that cannot be read); the message says what (exit 2, as a usage
    error, but without pointing to `--help`)."""


class Failed(Exception):
    """The verb failed; the message says why and what to do (exit 1)."""


class Unreachable(Failed):
    """A board the verb acts on does not answer (exit 4)."""


class NotUp(Failed):
    """A part of the demo did not come up (exit 5)."""


class DockerUnavailable(Failed):
    """Docker is not usable on this host (exit 6)."""


class ExitError(Exception):
    """The verb fails with the exit code `code`, that of the error it reports in other words (as
    selftest reports a failed up); the message says why and what to do."""

    def __init__(self, message: str, code: int):
        super().__init__(message)
        self.code = code


def os_reason(error: BaseException) -> str:
    """Why an OS call failed, for a message: the error's `strerror` when it is a non-empty
    string, else `str(error)`, else the exception's class name (`OSError()` has neither)."""
    reason = getattr(error, "strerror", None)
    if isinstance(reason, str) and reason:
        return reason
    return str(error) or type(error).__name__
