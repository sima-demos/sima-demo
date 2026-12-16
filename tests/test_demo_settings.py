"""Settings with kinds and checks, the local settings file, and how the sources combine."""

from __future__ import annotations

from pathlib import Path

import pytest

from sima_demo.cli import UsageError
from sima_demo.settings import LOCAL_FILE, LocalConfig, Setting, load_local, resolve_settings

EMPTY = LocalConfig(setup=None, settings={}, tables={})


def resolve(specs, *, removed=None, local=EMPTY, recorded=None, environ=None, given=()):
    return resolve_settings(
        specs,
        removed or {},
        local=local,
        recorded=recorded or {},
        environ=environ or {},
        given=list(given),
    )


def write_local(folder: Path, text: str) -> None:
    (folder / LOCAL_FILE).write_text(text)


# --- Setting.problem ------------------------------------------------------------------------------


def test_choices_refuse_a_value_naming_the_choices():
    setting = Setting("fast", choices=("fast", "default"))
    assert setting.problem("slow") == "not one of fast, default"
    assert setting.problem("fast") is None


def test_int_kind_with_bounds():
    setting = Setting("2", kind=int, min=1, max=4)
    assert setting.problem("0") == "below 1"
    assert setting.problem("5") == "above 4"
    assert setting.problem("x") == "not a whole number"
    assert setting.problem("2.5") == "not a whole number"
    assert setting.problem("3") is None


def test_float_kind_with_bounds():
    setting = Setting("0.5", kind=float, min=0, max=1)
    assert setting.problem("1.5") == "above 1"
    assert setting.problem("-0.1") == "below 0"
    assert setting.problem("half") == "not a number"
    assert setting.problem("nan") == "not a number"
    assert setting.problem("1") is None


def test_check_function_message():
    setting = Setting(
        "a", check=lambda value: None if value.startswith("a") else "must start with a"
    )
    assert setting.problem("b") == "must start with a"
    assert setting.problem("abc") is None


def test_a_setting_without_constraints_takes_any_text():
    assert Setting("x").problem("anything\n") is None


@pytest.mark.parametrize("options", [{"min": 1}, {"max": 2}, {"kind": str}])
def test_a_setting_declaration_that_makes_no_sense_is_refused(options):
    with pytest.raises(ValueError):
        Setting("1", **options)


# --- The local settings file ----------------------------------------------------------------------


def test_missing_local_file_is_an_empty_config(tmp_path: Path):
    assert load_local(tmp_path) == EMPTY


def test_local_file_values_become_text(tmp_path: Path):
    write_local(tmp_path, 'setup = "card"\n[settings]\nn = 3\nratio = 0.5\npath = "/data/x.tgz"\n')
    local = load_local(tmp_path)
    assert local.setup == "card"
    assert local.settings == {"n": "3", "ratio": "0.5", "path": "/data/x.tgz"}


def test_local_file_keeps_other_tables(tmp_path: Path):
    write_local(tmp_path, '[settings]\nn = 1\n[camera]\nname = "front"\n[camera.lens]\nmm = 8\n')
    local = load_local(tmp_path)
    assert local.tables == {"camera": {"name": "front", "lens": {"mm": 8}}}


@pytest.mark.parametrize(
    ("text", "names"),
    [
        ("[settings]\nitems = [1, 2]\n", "items"),
        ("[settings]\nflag = true\n", "flag"),
        ("[settings]\nsub = {a = 1}\n", "sub"),
        ("setup = 3\n", "setup"),
        ("surprise = 1\n", "surprise"),
        ("settings = 1\n", "settings"),
    ],
)
def test_local_file_refuses_what_is_not_text_or_a_number(tmp_path: Path, text: str, names: str):
    write_local(tmp_path, text)
    with pytest.raises(UsageError) as error:
        load_local(tmp_path)
    assert LOCAL_FILE in str(error.value) and names in str(error.value)


def test_local_file_refuses_bad_toml(tmp_path: Path):
    write_local(tmp_path, "[settings\n")
    with pytest.raises(UsageError, match=LOCAL_FILE):
        load_local(tmp_path)


# --- How the sources combine ----------------------------------------------------------------------

SPECS = {"mode": Setting("fast", choices=("fast", "slow")), "n": Setting("1", kind=int, min=1)}


def test_precedence_default_local_recorded_env_set():
    local = LocalConfig(None, {"n": "2"}, {})
    levels = {
        "local": local,
        "recorded": {"n": "3"},
        "environ": {"SIMA_DEMO_N": "4"},
        "given": [("n", "5")],
    }
    assert resolve(SPECS, **levels)["n"] == "5"
    del levels["given"]
    assert resolve(SPECS, **levels)["n"] == "4"
    del levels["environ"]
    assert resolve(SPECS, **levels)["n"] == "3"
    del levels["recorded"]
    assert resolve(SPECS, **levels)["n"] == "2"
    del levels["local"]
    assert resolve(SPECS, **levels) == {"mode": "fast", "n": "1"}


def test_recorded_values_of_settings_that_no_longer_exist_are_dropped():
    assert "old" not in resolve(SPECS, recorded={"old": "x", "n": "3"})


def test_recorded_values_are_not_validated_again():
    assert resolve(SPECS, recorded={"n": "0"})["n"] == "0"


def test_removed_key_in_local_file_names_why_and_file():
    local = LocalConfig(None, {"fps": "30"}, {})
    with pytest.raises(UsageError) as error:
        resolve(SPECS, removed={"fps": "use frame_rate"}, local=local)
    assert str(error.value) == f"fps no longer exists: use frame_rate; remove it from {LOCAL_FILE}"


def test_removed_key_in_env_and_set_names_where():
    removed = {"fps": "use frame_rate"}
    with pytest.raises(UsageError, match="remove it from SIMA_DEMO_FPS"):
        resolve(SPECS, removed=removed, environ={"SIMA_DEMO_FPS": "x"})
    with pytest.raises(UsageError, match="remove it from --set"):
        resolve(SPECS, removed=removed, given=[("fps", "x")])


def test_unknown_key_in_env_names_SIMA_DEMO_variable():
    with pytest.raises(UsageError) as error:
        resolve(SPECS, environ={"SIMA_DEMO_NOPE": "1"})
    assert "SIMA_DEMO_NOPE" in str(error.value) and "mode, n" in str(error.value)


def test_unknown_key_in_the_local_file_and_in_set():
    with pytest.raises(UsageError, match=f"{LOCAL_FILE}.*mode, n"):
        resolve(SPECS, local=LocalConfig(None, {"nope": "1"}, {}))
    with pytest.raises(UsageError, match="--set.*mode, n"):
        resolve(SPECS, given=[("nope", "1")])


def test_bad_value_from_set_names_key_value_and_where():
    with pytest.raises(UsageError) as error:
        resolve(SPECS, given=[("mode", "medium")])
    text = str(error.value)
    assert (
        "mode" in text
        and "'medium'" in text
        and "--set" in text
        and "not one of fast, slow" in text
    )


def test_bad_values_from_the_environment_and_the_local_file_name_their_source():
    with pytest.raises(UsageError, match="SIMA_DEMO_N"):
        resolve(SPECS, environ={"SIMA_DEMO_N": "0"})
    with pytest.raises(UsageError, match=LOCAL_FILE):
        resolve(SPECS, local=LocalConfig(None, {"n": "x"}, {}))


def test_shell_text_in_a_setting_is_kept_verbatim():
    text = "; rm -rf ~\n"
    plain = {"cmd": Setting("")}
    assert resolve(plain, given=[("cmd", text)])["cmd"] == text
    assert resolve(plain, local=LocalConfig(None, {"cmd": text}, {}))["cmd"] == text


# --- The demo's declaration -----------------------------------------------------------------------


def make(settings, **options):
    from sima_demo import Demo

    return Demo("demo", "app", steps=[], settings=settings, **options)


def test_plain_strings_and_settings_mix_and_the_defaults_stay_text():
    demo = make({"a": "1", "b": Setting("fast", choices=("fast", "slow"))})
    assert demo.settings == {"a": "1", "b": "fast"}
    assert demo.setting_specs == {"a": Setting("1"), "b": Setting("fast", choices=("fast", "slow"))}


def test_a_default_that_fails_its_own_check_is_refused():
    with pytest.raises(ValueError, match="'b'.*not one of fast, slow"):
        make({"b": Setting("medium", choices=("fast", "slow"))})


def test_a_key_that_is_a_setting_and_removed_is_refused():
    with pytest.raises(ValueError, match="a"):
        make({"a": "1"}, removed={"a": "gone"})


def test_a_removed_key_must_be_a_setting_name():
    with pytest.raises(ValueError, match="Bad-Key"):
        make({}, removed={"Bad-Key": "gone"})


@pytest.mark.parametrize("value", [3, None, 0.5])
def test_a_default_that_is_not_text_is_refused(value):
    with pytest.raises(ValueError, match="text"):
        Setting(value)
    with pytest.raises(ValueError, match="text"):
        make({"a": value})
