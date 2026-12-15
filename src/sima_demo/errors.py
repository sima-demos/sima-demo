"""How a verb fails: the exceptions whose class sets the exit code. They live apart from `demo`,
which uses them, so the modules `demo` builds on can raise them."""

__all__ = ["DockerUnavailable", "Failed", "NotUp", "Unreachable"]


class Failed(Exception):
    """The verb failed; the message says why and what to do (exit 1)."""


class Unreachable(Failed):
    """A board the verb acts on does not answer (exit 4)."""


class NotUp(Failed):
    """A part of the demo did not come up (exit 5)."""


class DockerUnavailable(Failed):
    """Docker is not usable on this host (exit 6)."""
