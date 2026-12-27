"""A ready-made step for the LLiMa models a demo's GenAI worker serves
(`sima_demo_board.genai_worker`): those its manifest names are in the board's llima store, pulled
there by the board's own `llima` (internet on the board). It never removes a model.

The store is llima's own on the NVMe drive, which the demos share, else a folder of the demo's in
the board user's home (`llima_store`). The demo's `env` passes it to the app, whose GenAI worker
loads the models from there: `env=lambda ctx: {"DEMO_LLIMA_STORE": llima_store(ctx)}`.
"""

from __future__ import annotations

import shlex
from typing import TYPE_CHECKING, Literal

from sima_demo.context import NVME
from sima_demo.errors import os_reason
from sima_demo.steps import Problem, StepFailed, in_up_value, own_identity
from sima_demo.steps._files import checkout_file
from sima_demo_board.genai_worker import load_manifest

if TYPE_CHECKING:
    from sima_demo.context import Context

NVME_STORE = f"{NVME}/llima/models"


def llima_store(ctx: Context) -> str:
    """Where the board keeps the LLiMa models: llima's own store on the NVMe drive
    (`/media/nvme/llima/models`), else `models` in the demo's folder in the board user's home
    (`<home>/<demo>/models`)."""
    if ctx.board_data_dir == NVME:
        return NVME_STORE
    return f"{ctx.board_data_dir}/{ctx.demo.name}/models"


def _llima(ctx: Context, *args: str) -> str:
    """A llima command on the store (llima finds it through LLIMA_MODELS_PATH)."""
    return f"LLIMA_MODELS_PATH={shlex.quote(llima_store(ctx))} llima {shlex.join(args)}"


class _LlimaModels:
    name = "llima"
    readme = "Models"
    fixable = True

    def __init__(self, manifest: str, in_up: str, name: str | None, readme: str | None):
        self.name, self.readme = own_identity(self.name, self.readme, name, readme)
        self.long_command = self.name  # the pulls run as a long board command of that name
        self.manifest = checkout_file(manifest, "manifest")
        self.in_up = in_up_value(self.name, in_up)

    def _missing(self, ctx: Context) -> list[str]:
        """The manifest's llima ids the store lacks; StepFailed when the manifest cannot be read
        or llima does not answer."""
        try:
            ids = [model.id for model in load_manifest(ctx.checkout / self.manifest)]
        except FileNotFoundError:
            raise StepFailed(
                f"{self.manifest} is missing: check out the whole repository"
            ) from None
        except OSError as error:
            raise StepFailed(f"{self.manifest} cannot be read: {os_reason(error)}") from None
        except ValueError as error:  # its message leaves the path to us
            raise StepFailed(f"{self.manifest} is damaged: {error}") from None
        listed = ctx.remote.run(_llima(ctx, "list"), check=False)
        if listed.returncode != 0:
            lines = [line.strip() for line in listed.stderr.splitlines() if line.strip()]
            why = f": {lines[-1]}" if lines else ""
            raise StepFailed(
                "llima does not answer on the board "
                f"(llima list: exit status {listed.returncode}{why})"
            )
        installed = {line.strip() for line in listed.stdout.splitlines()}
        return [model for model in ids if model not in installed]

    def check(self, ctx: Context) -> Problem | None:
        try:
            missing = self._missing(ctx)
        except StepFailed as error:
            return Problem(str(error), self.readme)
        if not missing:
            return None
        return Problem(
            f"not in the board's llima store ({llima_store(ctx)}): {', '.join(missing)}",
            self.readme,
        )

    def fix(self, ctx: Context) -> None:
        missing = self._missing(ctx)
        if not missing:
            return
        ctx.say(f"  pulling {', '.join(missing)} on the board (several GB)")
        lines = ["set -e", f"export LLIMA_MODELS_PATH={shlex.quote(llima_store(ctx))}"]
        for model in missing:
            lines += [f"echo {shlex.quote(f'pulling {model}')}", f"llima pull {shlex.quote(model)}"]
        ctx.run_long(self.name, "\n".join(lines) + "\n", progress="^pulling ")


def llima_models(
    manifest: str,
    *,
    in_up: Literal["fix", "check"] = "check",
    name: str | None = None,
    readme: str | None = None,
):
    """The LLiMa models `manifest` (a path in the checkout, the GenAI worker's manifest) names
    are in the board's llima store (`llima_store`): the fix pulls those it lacks with the board's
    `llima pull`, as a long board command (`ctx.run_long`, named `llima`). `up` only checks it
    unless `in_up="fix"`. `name` and `readme` (default `llima` and `Models`) name the step, and the
    long board command with it, and the README section its problems point to."""
    return _LlimaModels(manifest, in_up, name, readme)
