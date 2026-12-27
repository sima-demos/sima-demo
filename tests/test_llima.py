"""The `llima_models` step (`sima_demo.steps.llima`) against a fake board, `ctx.run_long`
replaced by a recorder (its own tests are the long commands')."""

import json
import re
from pathlib import Path

import pytest

from sima_demo import Demo, StepFailed
from sima_demo.steps.board import checkout
from sima_demo.steps.llima import llima_models, llima_store
from sima_demo.testing import FakeBoard, make_context

MODELS = ["Qwen3-VL-2B-Instruct-GPTQ-a16w4", "whisper-small-a16w8"]
NVME_STORE = "/media/nvme/llima/models"
EMMC_STORE = "/home/sima/chat-demo/models"


def make_demo(**options) -> Demo:
    return Demo(
        "chat-demo", "chat_app", steps=[checkout(), llima_models("models/manifest.json", **options)]
    )


def context(tmp_path: Path, *, nvme: bool = True, manifest: object = None):
    """The demo's context on a fake board (with or without an NVMe drive), its checkout holding
    a manifest of MODELS (or `manifest`, written as it is when a string), and the fake."""
    fake = FakeBoard()
    if not nvme:
        fake.on("/proc/self/mounts", returncode=1)
    demo = make_demo()
    ctx = make_context(demo, tmp_path / "checkout", fake=fake)
    path = ctx.checkout / "models" / "manifest.json"
    path.parent.mkdir(parents=True)
    if manifest is None:
        manifest = {
            "models": [{"id": name, "served": name.lower(), "kind": "chat"} for name in MODELS]
        }
    path.write_text(manifest if isinstance(manifest, str) else json.dumps(manifest))
    return demo.steps[1], ctx, fake


def recorded_runs(ctx, monkeypatch) -> list[tuple[str, str, str | None]]:
    runs = []
    monkeypatch.setattr(
        ctx, "run_long", lambda name, script, progress=None: runs.append((name, script, progress))
    )
    return runs


def test_the_store_is_llimas_own_on_the_nvme_drive_else_the_demos_folder(tmp_path):
    _, ctx, _ = context(tmp_path)
    assert llima_store(ctx) == NVME_STORE
    _, ctx, _ = context(tmp_path / "emmc", nvme=False)
    assert llima_store(ctx) == EMMC_STORE


def test_the_models_llima_lacks_are_missing_and_pulled(tmp_path, monkeypatch):
    step, ctx, fake = context(tmp_path, nvme=False)
    fake.on("llima list", stdout=f"{MODELS[0]}-older\n  {MODELS[1]}  \n")
    problem = step.check(ctx)
    assert problem.message == f"not in the board's llima store ({EMMC_STORE}): {MODELS[0]}"
    assert problem.readme == "Models"
    listed = next(c for c in fake.remote_commands if "llima list" in c)
    assert listed == f"LLIMA_MODELS_PATH={EMMC_STORE} llima list"
    runs = recorded_runs(ctx, monkeypatch)
    step.fix(ctx)
    [(name, script, progress)] = runs
    assert (name, progress) == ("llima", "^pulling ")
    assert script == (
        "set -e\n"
        f"export LLIMA_MODELS_PATH={EMMC_STORE}\n"
        f"echo 'pulling {MODELS[0]}'\n"
        f"llima pull {MODELS[0]}\n"
    )
    assert f"pulling {MODELS[0]} on the board (several GB)" in ctx.host.stdout.getvalue()
    fake.on("llima list", stdout="\n".join(MODELS) + "\n")
    assert step.check(ctx) is None


def test_a_fix_with_nothing_missing_pulls_nothing(tmp_path, monkeypatch):
    step, ctx, fake = context(tmp_path)
    fake.on("llima list", stdout="\n".join(MODELS) + "\n")
    runs = recorded_runs(ctx, monkeypatch)
    step.fix(ctx)
    assert runs == []


def test_a_llima_that_does_not_answer_is_a_problem_and_fails_the_fix(tmp_path, monkeypatch):
    step, ctx, fake = context(tmp_path)
    fake.on("llima list", returncode=127, stderr="bash: llima: command not found\n")
    expected = (
        "llima does not answer on the board (llima list: exit status 127: "
        "bash: llima: command not found)"
    )
    assert step.check(ctx).message == expected
    recorded_runs(ctx, monkeypatch)
    with pytest.raises(StepFailed, match=f"^{re.escape(expected)}$"):
        step.fix(ctx)


@pytest.mark.parametrize(
    "manifest, message",
    [
        (None, "models/manifest.json is missing: check out the whole repository"),
        ("{", "models/manifest.json is damaged: "),
        (
            {"models": [{"id": "a b", "served": "m", "kind": "chat"}]},
            "models/manifest.json is damaged: 'a b' is not a llima id (letters, digits, '.', '_', "
            "'-')",
        ),
    ],
)
def test_a_manifest_that_cannot_be_read_is_a_problem_and_fails_the_fix(
    tmp_path, monkeypatch, manifest, message
):
    step, ctx, fake = context(tmp_path, manifest="{}" if manifest is None else manifest)
    if manifest is None:
        (ctx.checkout / "models" / "manifest.json").unlink()
    assert step.check(ctx).message.startswith(message)  # the manifest's path once
    assert not any("llima" in command for command in fake.remote_commands)
    runs = recorded_runs(ctx, monkeypatch)
    with pytest.raises(StepFailed, match="models/manifest.json"):
        step.fix(ctx)
    assert runs == []


def test_the_step_pulls_in_setup_and_only_checks_in_up_unless_it_says_so():
    step = make_demo().steps[1]
    assert (step.name, step.readme, step.fixable, step.in_up, step.long_command) == (
        "llima",
        "Models",
        True,
        "check",
        "llima",
    )
    assert make_demo(in_up="fix").steps[1].in_up == "fix"


@pytest.mark.parametrize("manifest", ["/abs/manifest.json", "../manifest.json", ""])
def test_the_manifest_is_a_path_in_the_checkout(manifest):
    with pytest.raises(ValueError, match="manifest"):
        llima_models(manifest)


def test_a_renamed_step_pulls_as_a_long_command_of_its_new_name(tmp_path, monkeypatch):
    _, ctx, fake = context(tmp_path)
    step = llima_models("models/manifest.json", name="llima2", readme="Models 2")
    assert (step.name, step.readme, step.long_command) == ("llima2", "Models 2", "llima2")
    fake.on("llima list", stdout="")
    assert step.check(ctx).readme == "Models 2"
    runs = recorded_runs(ctx, monkeypatch)
    step.fix(ctx)
    assert [name for name, _, _ in runs] == ["llima2"]


def test_two_llima_steps_with_two_names_are_two_long_commands():
    demo = Demo(
        "chat-demo",
        "chat_app",
        steps=[
            checkout(),
            llima_models("models/manifest.json"),
            llima_models("models/second.json", name="llima2"),
        ],
    )
    assert [step.long_command for step in demo.steps[1:]] == ["llima", "llima2"]
