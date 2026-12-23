"""A demo's settings in the app's environment: one `DEMO_<NAME>` variable each.

`./demo.py up` sets `DEMO_PORT` (the page's port); the app's other variables come from the demo's
`Demo(env=...)` in its demo.py, which passes the settings the app needs. Settings are not
exported by themselves. A worker the app starts inherits them, and gets more from its supervisor
(the GenAI worker its manifest and port).
"""

import os
from collections.abc import Callable, Mapping
from typing import Any


def env_settings(
    spec: Mapping[str, Callable[[str], Any]],
    env: Mapping[str, str] = os.environ,
    defaults: Mapping[str, Any] | None = None,
    *,
    set_by: str = "the demo's demo.py passes them: Demo(env=...)",
) -> dict[str, Any]:
    """The settings named in `spec` (name -> type, e.g. `{"port": int}`), each read from
    `DEMO_<NAME upper-cased>` and converted with its type. A setting that is not set, or empty, is
    taken from `defaults` if it is listed there; the ones left over end the program with one
    message naming all of them and who sets them (`set_by`), as does a value of the wrong
    type."""
    defaults = defaults or {}
    values: dict[str, Any] = {}
    missing = []
    for name, kind in spec.items():
        variable = f"DEMO_{name.upper()}"
        text = env.get(variable, "")
        if text:
            try:
                values[name] = kind(text)
            except ValueError:
                raise SystemExit(f"{variable}={text} is not a valid {kind.__name__}") from None
        elif name in defaults:
            values[name] = defaults[name]
        else:
            missing.append(variable)
    if missing:
        raise SystemExit(f"not set: {', '.join(missing)} ({set_by})")
    return values
