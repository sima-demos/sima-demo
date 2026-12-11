# sima-demo

A Python library that runs the SiMa demos on a DevKit. A demo is a folder with a `demo.py` that
uses this library; `./demo.py setup`, `up`, `down`, `status` and `logs` do the rest: they check
what the demo needs (the board, its Neat, Insight, a video source, models, the page's build), fix
what they can, start the demo's app on the board, wait for its first results and stop it again.

The library has two parts:

- `sima_demo` runs on the host (your machine or the Neat SDK container): the command line, the
  boards, setup steps, the checkout's transfer to the board, the state of a running demo.
- `sima_demo_board` runs on the board, standard library only (Python 3.13): the base of the demo's
  page server.

The library is private for now. See [Access](#access-while-the-repository-is-private).

## Requirements

- [uv](https://docs.astral.sh/uv/). A demo's `demo.py` starts with a `uv run --script` shebang and
  uv fetches this library and its Python by itself. Install it with
  `curl -LsSf https://astral.sh/uv/install.sh | sh`.
- The Neat SDK container (the host the demos run from), or a machine with `ssh` and, for a copy
  checkout, `rsync` or `tar`.
- A DevKit the SDK is paired with (`sima-cli sdk setup --devkit <address>`), or one you name with
  `--board`.

## A demo

```python
#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12"
# dependencies = ["sima-demo @ git+ssh://git@github.com/sima-demos/sima-demo@v0.1.0"]
# ///
from sima_demo import Demo
from sima_demo.steps.board import checkout, neat, pairing

demo = Demo(
    "my-demo",  # the board folder's name in copy mode
    "my_app",  # the board app: board/my_app/__main__.py in the checkout
    steps=[pairing(), checkout(), neat("0.6.2")],
)

if __name__ == "__main__":
    demo.main()
```

Make it executable (`chmod +x demo.py`) and run `./demo.py --help`. The checkout is the folder of
the running `demo.py`.

## The verbs

| Command | What it does |
|---|---|
| `./demo.py setup [--check]` | Runs every step's check and fixes what is missing. `--check` changes nothing: it lists what is missing, with the README section that explains it, and exits 0 when all is ready. |
| `./demo.py up` | Runs setup, starts the app on the board, waits for the app's first results and prints the page's address. Up again while the demo runs changes nothing; when the settings or a copied checkout changed since, it stops the app and starts it again. |
| `./demo.py down` | Stops what `up` started. Nothing up is no error. When the board does not answer, `down` keeps its record and says the demo may still run. |
| `./demo.py status` | One line per part (`OK`, `STARTING`, `FAILING`, `DOWN`) and the page's address; exit 0 when all are `OK`. |
| `./demo.py logs [app\|setup]` | The last lines of a log (`DEMO_LOG_LINES=200` for more). |

Exit codes: 0 done, 1 failed (the message says why and what to do), 2 usage error.

`--set KEY=VALUE` overrides a setting for this run (see [Settings](#settings)). Only one command
runs in a checkout at a time; a second one is refused.

## Boards

`setup` and `up` take `--board`; `down`, `status` and `logs` act on the board `up` used, as
recorded in `.demo/up.json`.

- Default: the board the SDK is paired with, from `~/.devkit-sync.rc` (`DEVKIT_SYNC_DEVKIT_IP`,
  `DEVKIT_SYNC_DEVKIT_USER` (default `sima`), `DEVKIT_SYNC_DEVKIT_PORT` (default 22),
  `CONTAINER_HOST_IP`). The file is read, never executed, and wins over the environment.
- `--board sima@192.0.2.10:2222`, `--board 192.0.2.10` or `--board my-ssh-host`. A user or port
  left out is the one your ssh config sets for that host (`ssh -G`), else `sima` and 22; ssh
  gets the name as given, so the rest of its config applies too, and the page's address is the
  config's `HostName`.
- `--board NAME` for a board named in `~/.config/sima-demo/boards.toml`, which all demos share:

```toml
[boards.lab]
address = "sima@192.0.2.10"
port = 22                # optional
folder = "/data/demos"   # optional: where copy checkouts go
```

Up on another board than the running one is refused: `down` first.

## Checkout modes

`setup` probes how the board gets the demo:

- `nfs`: the board sees the checkout at the same path (`<checkout>/board/<app>/__main__.py`). The
  app runs straight from it and writes into the checkout's `.demo`.
- `copy`: the board does not see it. `up` copies the checkout to `<home>/sima-demo/<demo-name>` on
  the board (or `<folder>/<demo-name>` for a named board with `folder`), with rsync when both ends
  have it, else a tar stream over ssh. `status` names the mode and the transport. Never under
  `/workspace-rsync`: the SDK's own mirror deletes there.

The board folder, `<folder>`, holds `checkout` (the copy), `state` (what the board writes: logs)
and `lib` (the board-side base). A change in the checkout is copied again by the next `up`; an
interrupted copy is copied in full again.

Everything the library deletes goes through `sima_demo.safety`, which refuses anything not strictly
inside `<checkout>/.demo` on the host or the demo's board folder on the board.

## Writing a step

A step checks one thing the demo needs and, where it can, fixes it. Your own steps are functions:

```python
@demo.step("cats", readme="Cats").check
def cats_present(ctx):
    # None when ready; else what is missing (a message, or a Problem)
    return None if (ctx.checkout / "data" / "cats.txt").is_file() else "the cats are missing"


@demo.step("cats").fix
def fetch_cats(ctx):
    ctx.run_logged(["fetch-cats", str(ctx.checkout / "data")])  # raises StepFailed on failure
```

`readme` names the section of your demo's README, under Requirements, that explains the step; the
message points to it. `fixable=False` makes a step that only reports. A step with a `status(ctx)`
(a `StatusPart`) gets a line in `./demo.py status`.

The `ctx` gives the board (`ctx.board`, `ctx.remote.run("...")`), the checkout and where the demo
lives on the board (`ctx.mode`, `ctx.board_dir`, `ctx.state_dir`), the settings (`ctx.settings`),
`ctx.run_logged(argv)` for host tools (output goes to `setup.log`), and the guarded deletes
`ctx.delete_host(path)` and `ctx.delete_board(path)`.

Ready-made steps, in `sima_demo.steps`:

| Step | Ensures |
|---|---|
| `board.pairing()` | The board answers over ssh. |
| `board.checkout()` | The board can run the checkout (nfs), or its folder for a copy exists. |
| `board.neat(version)` | The board's `pyneat` has this version. |
| `insight.insight(channel)` | Insight answers and has the channel. |
| `insight.source(slot)` | Insight's source `src<slot>` has a stream. |
| `models.model_browser(id, variant, file)` | A model package from the Model Browser (`sima-cli models download`). |
| `models.release_models(manifest, repo, tag)` | The packages a manifest pins, from a GitHub release. |
| `page.node(version, sha256)` | A Node for the page's build (the container's, or a checked download). |
| `page.page(build_dir="ui")` | The page is built (`npm ci`, `npm run build`) when its inputs changed. |

## Settings

A demo declares settings with their defaults (`Demo(..., settings={"channel": "0"})`). Override
one with `--set channel=3` or the environment variable `SIMA_DEMO_CHANNEL=3`; read them in steps
as `ctx.settings["channel"]`, and give the app what it needs with `Demo(env=lambda ctx: {...})`.

**Settings are recorded in `.demo/up.json` in plain text, so secrets never go through settings.**
`GH_TOKEN` (for a private release) comes from the environment only, is passed to tools on stdin or
in their environment, never on a command line, and is never logged.

## The board side

`sima_demo_board` is placed on the app's `PYTHONPATH` by `up`. A demo's board app builds on it:

```python
# board/my_app/__main__.py
from pathlib import Path

from sima_demo_board.server import ApiError, PageServer
from sima_demo_board.settings import env_settings

settings = env_settings({"channel": int}, defaults={"channel": 0})  # DEMO_CHANNEL, set by up
state = {"ready": False}


def hello(request):
    return {"hello": "world"}  # JSON-able: answered with 200


server = PageServer(
    8090,
    page_dir=Path(__file__).parents[2] / "ui" / "dist",
    offer_url="https://localhost:9900/api/channels/{channel}/offer",
    config=lambda: {"channel": settings["channel"]},
    health=lambda: {"ready": state["ready"]},
    routes={("GET", "/api/hello"): hello},
).start()
server.every(1.0, lambda: {"type": "stats"})  # published to every page that listens
```

Built in: `GET /api/config`, `GET /api/health` (200 once `ready`; `up` waits for it, `status`
reads it), `GET /api/events` (server-sent events: what the app `publish`es or `every` ticks),
`POST /api/offer?channel=N` (the page's WebRTC offer, relayed to Insight). Your `routes` map
`(method, path)` to a handler; a path ending in `/` matches everything under it. Handlers return a
JSON-able value or `(status, bytes, content type)`, or raise `ApiError(status, code, message)`.
The board's Python environment is never modified: the base needs nothing installed.

## Testing a step

`sima_demo.testing` lets a demo test its own steps without a board: a `FakeBoard` that records
every ssh command and answers from rules (`fake.on("text", stdout="...")`, `unreachable=True`),
`stub_executables` for host tools on a PATH of their own, and `make_context` for a `Context` in a
temporary checkout.

```python
from sima_demo.testing import FakeBoard, make_context, stub_executables


def test_cats_fix(tmp_path):
    environ = stub_executables(
        tmp_path / "stub",
        {"fetch-cats": '#!/bin/sh\nmkdir -p "$1" && echo meow > "$1/cats.txt"\n'},
    )
    ctx = make_context(demo, tmp_path / "checkout", environ=environ, fake=FakeBoard())
    step = demo.steps[0]
    assert step.check(ctx) is not None
    step.fix(ctx)
    assert step.check(ctx) is None
```

`demo.run(["setup", "--check", "--board", "sima@192.0.2.10"], host=ctx.host)` runs a whole verb
against the fake; its output is in `ctx.host.stdout`. Host time in such a context moves only when the
code sleeps, so `up` and `down` reach their timeouts at once; deletes happen only inside the
checkout, and `ctx.host.remover.removed` lists them.

## Access while the repository is private

The pin `git+ssh://git@github.com/sima-demos/sima-demo@v0.1.0` fetches over ssh with your GitHub
key (an account that can read the repository). In the SDK container, the container user needs
such a key too (the container sees no host agent unless you forward it). Without access, uv fails
fetching the library with a `Permission denied (publickey)` error.

## Development

```
uv sync
uv run ruff check
uv run ruff format --check
uv run pytest
uv run --python 3.13 pytest tests/board
```
