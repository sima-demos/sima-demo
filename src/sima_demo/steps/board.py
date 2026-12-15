"""Ready-made steps for the board: it answers, it can reach the checkout, it has the right Neat.

None of them changes the board's Python environment; only `checkout` has a fix, which makes the
demo's board folder when the board gets a copy of the checkout.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

from sima_demo.boards import BoardError
from sima_demo.remote import (
    board_folder_state,
    check_python,
    make_board_folder,
    shell_python,
)
from sima_demo.steps import Problem, ReportOnly

if TYPE_CHECKING:
    from sima_demo.context import Context

VERSION = re.compile(r"[A-Za-z0-9][A-Za-z0-9.+-]*")


class _Pairing(ReportOnly):
    name = "pairing"
    readme = "Pairing"

    def check(self, ctx: Context) -> Problem | None:
        if ctx.remote.answers():
            return None
        return Problem(
            f"the board does not answer at {ctx.board.ssh_target}:{ctx.board.port}: pair the SDK "
            "with it (sima-cli sdk setup --devkit <address>) or name another board with --board",
            self.readme,
        )


def pairing():
    """The board answers over ssh."""
    return _Pairing()


class _Checkout:
    name = "checkout"
    readme = "Checkout"
    fixable = True

    def check(self, ctx: Context) -> Problem | None:
        try:
            if ctx.mode == "nfs":
                return None
            folder = ctx.layout.root
            state = board_folder_state(ctx.remote, folder)
        except BoardError as error:
            return Problem(str(error), self.readme)
        if state == "ready":
            return None
        if ctx.mode == "copy":
            what = (
                f"the board does not see this checkout, and the folder it is copied to, {folder},"
            )
        else:
            what = f"the demo's board folder, {folder},"
        if state == "missing":
            return Problem(f"{what} does not exist yet", self.readme)
        return Problem(
            f"{what} is not a folder this user can write to (or a symlink, or inside one): set "
            "another folder for this board in the boards file",
            self.readme,
        )

    def fix(self, ctx: Context) -> None:
        if ctx.mode != "nfs":
            make_board_folder(ctx.remote, ctx.layout.root)

    def detail(self, ctx: Context) -> str:
        if ctx.mode == "nfs":
            return "nfs"
        if ctx.mode == "copy":
            return f"copy to {ctx.layout.root}"
        return f"not on the board, folder {ctx.layout.root}"


def checkout():
    """The board runs the checkout: it sees it at the host's path (nfs), or up copies it into the
    demo's board folder (copy), which this step's fix makes; for a demo without its checkout on
    the board (none) the fix makes that folder alone. It never copies anything itself."""
    return _Checkout()


class _Neat(ReportOnly):
    name = "neat"
    readme = "Neat"

    def __init__(self, version: str, python: str | None):
        if not isinstance(version, str) or not VERSION.fullmatch(version):
            raise ValueError(f"{version!r} is not a Neat version")
        self.version = version
        self.python = None if python is None else check_python(python)

    def check(self, ctx: Context) -> Problem | None:
        python = self.python or ctx.python
        result = ctx.remote.run(
            f"{shell_python(python)} -c 'import pyneat; print(pyneat.__version__)'", check=False
        )
        words = result.stdout.split()
        found = words[-1] if result.returncode == 0 and words else "none"
        if found == self.version:
            return None
        return Problem(
            f"the board's pyneat ({python}) is {found}, the demo is made for {self.version}",
            self.readme,
        )


def neat(version: str, python: str | None = None):
    """The board's pyneat is `version`, in `python` (default: the Python the demo's app runs
    with, `Demo(python=...)`, evaluated for the board)."""
    return _Neat(version, python)
