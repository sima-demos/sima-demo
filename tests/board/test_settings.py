from pathlib import Path

import pytest

from sima_demo_board.settings import env_settings


def test_values_are_read_from_demo_variables_by_type():
    env = {
        "DEMO_PORT": "8090",
        "DEMO_SOURCE": "rtsp://x/y",
        "DEMO_MODEL": "/m/a.tar.gz",
        "DEMO_THRESHOLD": "0.5",
        "OTHER": "ignored",
    }
    spec = {"port": int, "source": str, "model": Path, "threshold": float}
    assert env_settings(spec, env) == {
        "port": 8090,
        "source": "rtsp://x/y",
        "model": Path("/m/a.tar.gz"),
        "threshold": 0.5,
    }


def test_missing_variables_are_named_together():
    with pytest.raises(SystemExit) as stopped:
        env_settings(
            {"port": int, "source": str, "channel": int}, {"DEMO_PORT": "1", "DEMO_CHANNEL": ""}
        )
    assert str(stopped.value) == (
        "not set: DEMO_SOURCE, DEMO_CHANNEL (the demo's demo.py passes them: Demo(env=...))"
    )


def test_the_message_says_who_sets_them():
    with pytest.raises(SystemExit) as stopped:
        env_settings({"port": int}, {}, set_by="the supervisor sets it")
    assert str(stopped.value) == "not set: DEMO_PORT (the supervisor sets it)"


def test_defaults_make_a_variable_optional():
    env = {"DEMO_PORT": "9"}
    spec = {"port": int, "channel": int}
    assert env_settings(spec, env, defaults={"channel": 0}) == {"port": 9, "channel": 0}
    assert env_settings(spec, {**env, "DEMO_CHANNEL": "4"}, defaults={"channel": 0})["channel"] == 4


def test_a_value_of_the_wrong_type_is_named():
    with pytest.raises(SystemExit) as stopped:
        env_settings({"port": int}, {"DEMO_PORT": "http"})
    assert str(stopped.value) == "DEMO_PORT=http is not a valid int"


def test_the_environment_defaults_to_the_processs(monkeypatch):
    monkeypatch.setenv("DEMO_PORT", "7")
    assert env_settings({"port": int}) == {"port": 7}
