# sima-demo

A Python library that runs the SiMa demos on SiMa boards (a Modalix DevKit, a PCIe card). A demo is
a folder with a `demo.py` that uses this library; `./demo.py setup`, `up`, `down`, `status`, `logs`
and `selftest` do the rest: they check what the demo needs (the board, its Neat, Insight, a video
source, models, builds on the host and the board), fix what they can, start the demo's parts on
the host and its boards, wait until they are ready, measure them and stop them again.

The library has two parts:

- `sima_demo` runs on the host (your machine or the Neat SDK container): the command line, the
  boards and setups, setup steps, the checkout's transfer to the board, the parts on the host and
  the boards, the state of a running demo.
- `sima_demo_board` runs on the board, standard library only (Python 3.13): the base of the demo's
  page server, and the workers it keeps running beside it (a GenAI model server).

The library is a prototype: its interface can still change between versions, so pin a tag.

## Requirements

On the host:

- [uv](https://docs.astral.sh/uv/). A demo's `demo.py` starts with a `uv run --script` shebang and
  uv fetches this library and its Python by itself. Install it with
  `curl -LsSf https://astral.sh/uv/install.sh | sh`.
- The Neat SDK container (the host the demos run from), or a Linux machine with `ssh` and, for a
  copy checkout, `rsync` or GNU `tar`. The library's deletes on the host read
  `/proc/self/mountinfo` and delete nothing without it, so the host is Linux. GNU `tar` also
  sends board trees and the downloads the host stages for an offline board.
- Docker, for a demo with `Container` parts or a `docker_image` step (exit 6 when it is not
  usable).
- A DevKit the SDK is paired with (`sima-cli sdk setup --devkit <address>`), or the boards you
  name with `--board` or a setup.

On the board, the library's own commands need:

- `bash`, GNU coreutils (`stat -c`, `sync FILE`), GNU `tar`, GNU `find` and `rm`, `sort` and
  `awk`;
- util-linux's `setsid` (with `-f`, to start every part) and `flock` (long board commands);
- a readable `/proc/self/mountinfo` (the guarded deletes);
- `curl` for the downloads a board with internet makes itself (`ctx.fetch_to_board`);
- for `debs_unpacked`, `dpkg-deb`; for it and `tarballs_unpacked`, a `python3` with
  `os.path.ALLOW_MISSING` (3.12.11, 3.13.4 or later); for `debs_installed`, `sudo` without a
  password (else it says what to run by hand).

Nothing is installed on the board for the library: the board-side base needs only the board's
Python.

## What changed in 0.5.3

A `demo.py` written for 0.5.2 keeps working, and so does its board app; every name keeps its
meaning. New names only add.

- **A run mark for pages that replay events** (`sima_demo_board.server`): with
  `PageServer(..., run_mark=True)` every `/api/events` stream starts with
  `{"type": "app", "run": "<mark>"}`, the mark of this run of the app (`server.run`, new at each
  start of it), so a page that keeps replayed events (a chat) tells a reconnect from an app that
  started again. It is off by default: an app of 0.5.2, and its tests, see the same events as
  before. An app that sends such an event itself (the open-vocabulary tracker's `app` event)
  moves over by dropping its own from its `initial_events` and setting `run_mark=True`; its page
  reads the same event. See [A page that connects again](#a-page-that-connects-again).
- **An answer's headers replace the default `Cache-Control: no-cache`**: a route may return
  `(status, bytes, content type, headers)`, and `request.stream(status, content type, headers)`'s
  headers now replace a default of the same name (in any case) instead of adding a second one, so
  a `no-store` answer carries one `Cache-Control`; headers that are None are none. Content-Type
  and Content-Length given as headers fail the request with a 500. (A handler's tuple of four
  items is such an answer now, no longer a JSON list.)
- **`sima_demo_board.log`**: `log(message)` prints a log line after the time it was written
  (`2026-12-28T10:15:03+01:00 ...`), the format of the lines `up` and `setup` write in the logs;
  `stamp()` is that time. The GenAI worker's `loaded <model> in <s> s` lines carry it now
  (pyneat's own output is as it prints it), and so does the line a long board command's log gets
  at each start (it was `2026-12-28 10:15:03`, without the zone).
- **`logs` counts a log's lines as the board's `tail -n` does**: a log read on this host (nfs
  mode, host parts) ended a line at a carriage return too, so a progress line redrawn in place
  took up many of the `DEMO_LOG_LINES`, and its carriage returns became newlines. A line ends at
  a newline only now, and the text is shown as written.

## What changed in 0.5.2

A `demo.py` written for 0.5.1 keeps working; every name keeps its meaning, except that the
Model Browser step's README row changes (below).

- **Every ready-made step takes `name=` and `readme=`**, so a demo can use one kind of step
  twice (two `hf_models`, two `insight`). `name` is the step's name (for `--only`, in `setup`'s
  lines and in the problems); `readme` is the README section, under Requirements, its problems
  point to. Both are keyword-only and default to the kind's own (`insight`/`Insight`,
  `models`/`Models`, ...); a step that already took a `name` (`board_tree`, `debs_installed`,
  `docker_image`, ...) is as before. A name is letters `a-z`, digits, `_` and `-` (not starting
  with `-`, which `--only` would read as an option), one name per step in a demo; a `readme` is
  one line of text without space around it; anything else is refused when the demo is defined.
  Two kinds cannot be used twice, as two would share their stamps in `.demo` and each build would
  make the other's step outdated, so `setup` would never settle: a demo with two `page` steps, or
  with two `cmake_cross` steps for one target (a second target is fine), is refused when it is
  defined. `llima_models(name=)` renames its long board command with it, and
  `cmake_cross(name=)` replaces the target as the step's name. Until now `wrapped()` could not rename a step, and a demo set the
  attributes on the library's step objects itself.
- **`models.model_browser`'s README section is `Models`** (it was `Model`, a section demos do
  not have): its problems now say `README.md, Requirements: Models`, the row the other model
  steps point to. A demo that wants another row passes `readme=`.

## What changed in 0.5.1

A `demo.py` written for 0.5.0 keeps working; every name keeps its meaning.

- **`models.hf_models(..., kind="dataset")`** fetches from a Hugging Face dataset repository
  (`https://huggingface.co/datasets/<repo>/resolve/<revision>/<file>`) as it fetches from a model
  repository: the same manifest, the same full commit id, public, no token. `kind` is `"model"`
  (the default, as before) or `"dataset"`; any other value is refused when the demo is defined.

## What changed in 0.5.0

A `demo.py` written for 0.4.3 keeps working; every name keeps its meaning. New names only add.
The new parts come from genai-studio, which had them as its own, so that every demo with a
language or speech model uses the same ones.

- **Workers** (board side, `sima_demo_board.worker`): a `Supervisor` starts a process of the app's
  beside its page server, follows the status lines it writes, starts it again with growing waits
  when it ends or fails, and stops it with the app: `stop_all(supervisors)` tells every
  supervisor first (`request_stop`), then stops them together, so that none takes its worker's
  exit for a crash when `./demo.py down` signals the app and its workers at once. The worker side
  is `status_pipe`, `emit` and `stop_event`. See [Workers](#workers).
- **A GenAI worker** (`sima_demo_board.genai_worker`): pyneat's `GenAIServer` on 127.0.0.1 with
  the LLiMa models a JSON manifest names, each loaded and warmed, as such a worker. See
  [A GenAI worker](#a-genai-worker).
- **`steps.llima.llima_models(manifest)`**: the manifest's models in the board's llima store,
  pulled by the board's `llima` as a long board command; `llima_store(ctx)` is where they are.
- **`steps.tls.page_certificate()`**: the page's self-signed certificate (at `page_cert`) and its
  key, made with the host's openssl for the board's address; `sima_demo_board.server.page_tls`
  loads them on the board. See [An HTTPS page](#an-https-page).
- **`workers.worker_status(name, key)`**: a worker's line in `./demo.py status`, from the page's
  health; `ctx.fetch_page(path)` asks the page as `up` and `status` do.

## What changed in 0.4.3

- A board that refuses this machine's ssh key says so in every verb, not only in the pairing
  step: `status`, `logs`, `down`, a copy that breaks off and every step after pairing add "this
  machine's ssh key is not on the board: ./demo.py setup --install-key-with-default-login installs
  it with the board's factory login". Only ssh's own refusal of the key adds it; a board that does
  not answer at all, or whose host key changed, does not.

## What changed in 0.4.2

A `demo.py` written for 0.4.1 keeps working; every name keeps its meaning. New names only add.

- **`--install-key-with-default-login`** (`setup`, `up`): a board that does not take this
  machine's ssh key (a new DevKit, a customer's) gets it, with one login as its factory user and
  password; see [Boards](#boards). Every other ssh call still uses the key alone.
- The `node` step unpacks Node's `.tar.xz` with Python's own `tarfile`, so the host needs no `xz`
  program (the Neat SDK container has none, and setup stopped there); members that would land
  outside the folder or link out of it are refused.
- `logs` reads a log the board writes over NFS (nfs mode) on the first try: it read it with
  `O_NONBLOCK`, which an NFS server's lease on the file failed with "Resource temporarily
  unavailable" until the next call. Symlinks and pipes are still refused.
- A step may carry `fixable_for(ctx)` (whether setup fixes it in this run) and
  `answers_the_board` (its fix can make a board that did not answer answer); see
  [Writing a step](#writing-a-step).

## What changed in 0.4.1

A `demo.py` written for 0.4.0 keeps working; every name keeps its meaning. New names only add.

- **Tools:** `Demo(..., tools=[Tool(...)])` adds the demo's own commands to `./demo.py`, with the
  library's `--setup`, `--board` and `--set`; a `ToolContext` gives a tool the settings, and the
  board `Context` the verbs would use when it asks (see "Tools"). `make_tool_context` is its test
  helper.
- `setup --check` lists a board error in one step's check as that step's problem and goes on with
  the next steps (it stopped before), as 0.4.0 already did for a ready-made step's demo callable
  that fails in its check.
- A `Page` can name the host it is reached at (`host=`, a value or a function of the context,
  which `up` calls before it starts anything, as it does the port's); `container_name(demo, part)`
  is public.
- `Context.step_stamp(name)` reads another step's stamp without knowing the board layout.
- `ros.colcon_build` says which `setup` to run when its sources or dependencies are missing, in its
  check as in its fix.
- `steps.wrapped(step, check=, fix=)` puts the demo's own check or fix around a library step and
  keeps its kind (in `status_parts` too); `steps.kind_of` finds the library step inside. A `fix`
  around a step that only reports is refused.
- `safety.write_replacing` writes a host file whole through `<file>.partial`, which the write holds
  alone (an exclusive `flock`): a second write of the same file at the same time is refused, and
  the first one finishes. `HostStamp` and `cmake_cross`'s program are written with it, and
  `HostStamp.clear(ctx)` removes a stamp and its partial. A partial a killed setup left is taken
  over, but a symlink or hardlinked partial is refused (`cmake_cross` also refuses a symlink at the
  program path, where 0.4.0 replaced it). `save_image` writes through the same partial and refuses
  any partial that is there already beside the file you named.
- A `<out>.old` left by an interrupted `swap_in` is reported by `leftover_old` and removed by
  `remove_leftover_old` (and by the next `swap_in`), never by a check. `swap_in` refuses a
  symlinked `<out>.old`, and an `out` outside `ctx.host_roots`, before it moves anything, a first
  swap included.
- A download on the board says how many files and how big (`downloading N files (S MB) into ...`);
  the names go to `setup.log`.

## What changed in 0.4

A `demo.py` written for 0.3.1 keeps working; every name keeps its meaning except where the first
line says otherwise.

- **`setup` stops at the first failed fix or gate step** and lists the steps after it as `NOT RUN`
  (0.3.1 went on; a step built on a failed one did harm). `setup --check` still reports every step.
- **Upgrading re-unpacks** every existing `debs_unpacked` folder once (its script changed). Parts
  whose readiness or page port is a function get a new fingerprint, so the first `up` restarts
  them; the `tarballs_unpacked` stamp leaves out the unpacking script, so a script change does not
  unpack again.
- Long board scripts travel on ssh's stdin, and pinned file names may hold `~`.
- `debs_installed` also installs named packages from the board's archive.
- `debs_unpacked` can lay a sysroot out for building on the board (`board_links`, `cmake_paths`,
  `board_libs`).
- Pinned source tarballs are unpacked on the board (`tarballs_unpacked`); `colcon_build` takes
  CMake arguments.
- `baseline` checks several folders' free space and the board's addresses; `neat` takes a list of
  versions.
- `board_files` keeps files the demo renders on the board.
- `setup --stop` stops the demo's running long commands on their boards.
- A part reads only its own settings; ports, timeouts and node lists may come from the settings.
- A part's log starts anew at each start and is read incrementally; several nodes may share a
  process.
- A demo can check its settings together, a status part can print several lines, and a selftest
  check can have more grace.
- Host: model files may live in folders, the image step's hash is public and can leave build args
  out, and long host commands show progress; `save_image` streams `docker save` into a partial
  file it alone removes.
- A status part that raises or returns no lines is one `DOWN` line; a part whose name starts with
  `-` starts again; `--board-libs` refusals say what to do.

## What changed in 0.3

A `demo.py` written for sima-demo 0.2 keeps working: `Demo(name, app, ...)` is a demo of one part,
the board app. What a demo's author and its users notice:

- **Exit codes.** A board that does not answer is 4 (it was 1), a part that did not come up (in
  `up` or `selftest`) is 5 (it was 1), Docker not usable is 6. A board that cannot be resolved
  (no pairing and no `--board`, a `--board` that is no valid address, a boards file that cannot be
  read) is a configuration error, 2 (it was 1). 0, 1, 2 and 130 keep their meaning otherwise (see
  [The verbs](#the-verbs)).
- **A failed `up` stops what it started.** 0.2 left an app that missed `up_timeout_s` running; now
  `up` stops the parts it started in that run, the last first. An app whose first start (a model
  load, a cold cache) comes close to its `up_timeout_s` needs a larger one.
- **`SIMA_DEMO_*` variables are settings only.** Every `SIMA_DEMO_<KEY>` in the environment must
  name one of the demo's settings; any other is a usage error (exit 2) naming the known ones
  (0.2 ignored it). Settings may also declare what they accept, and removed ones say what replaces
  them (see [Settings](#settings)).
- **`demo.local.toml`** holds a machine's own settings and setup: add it to the demo's
  `.gitignore` (see [Settings](#settings)).
- **`logs PART`** names a part (`logs app` for a one-part demo, as before), or `setup`.
- **`selftest`** is new in every demo: `up`, a window of measurements, and the library's own
  check that every part stayed up (see [Selftest](#selftest)).
- **Host deletes need Linux**: they read `/proc/self/mountinfo` and delete nothing without it.
- New for demos of more than one app: [parts](#parts) on the host and the boards,
  [roles and setups](#setups), a checkout kept off the board (`checkout=False`), and ready-made
  steps for board trees, pinned downloads, Debian packages, colcon workspaces, Docker images and
  long board commands (see [Writing a step](#writing-a-step)).

### 0.3.1

A patch release; everything 0.3.0 exports keeps its name and meaning.

- **Board folders are made only under real folders.** A file or symlink where a folder belongs, and
  a folder where a file belongs, end in a `sima-demo: ...` message saying what to remove (exit 1;
  exit 5 when `up` had already started other parts and rolls them back); nothing is made through
  a symlinked parent. A board part's start makes its logs folder only below
  its layout root, a host part's only below the checkout's `.demo`. The shell-text helpers behind
  it (`safety.folder_made`, `safety.Place` with `ON_THE_BOARD` and `ON_THIS_HOST`) are for the
  library's steps, not for demos.
- **Downloads lie in a folder per sha256** (`<folder>/<sha256>/<name>`, on the board and in
  `.demo/board-downloads`), so two pins of one name never replace each other
  (see [downloads](#writing-a-step)). Files a 0.3.0 run left flat stay where they are.
- **IPv6 boards and host addresses**: `--board`, the boards file, the pairing and a setup's
  `host_address` take them, `describe` and the library's URLs put them in brackets. New:
  `boards.url_host`, `boards.rsync_host`, `Board.rsync_target`, `boards.same_address` (see
  [the app's environment](#the-apps-environment)). The board-side `PageServer` also listens on
  IPv6.
- **ROS underlays** inside a built folder count as dependencies, `errors.os_reason` gives an OS
  error's reason for messages (never `None`), `PartCheck` is documented under [Selftest](#selftest),
  and `place_base` swaps the new base in without deleting the only whole copy first.
- **`waiting`** in an app's `health()`: `up` and `status` show what a starting app waits for; the
  host side reads it as `sima_demo.state.Starting` (see
  [Saying what the app waits for](#saying-what-the-app-waits-for)).

## A demo

```python
#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12"
# dependencies = ["sima-demo @ git+https://github.com/sima-demos/sima-demo@v0.5.3"]
# ///
from sima_demo import Demo
from sima_demo.boards import url_host
from sima_demo.steps.board import checkout, neat, pairing

demo = Demo(
    "my-demo",  # the board folder's name in copy mode
    "my_app",  # the board app: board/my_app/__main__.py in the checkout
    steps=[pairing(), checkout(), neat("0.6.2")],
    settings={"channel": "0"},
    # What the app gets beyond what up sets; settings are not passed by themselves.
    env=lambda ctx: {
        "DEMO_CHANNEL": ctx.settings["channel"],
        "DEMO_OFFER_URL": (
            f"https://{url_host(ctx.host_address)}:9900/api/channels/{{channel}}/offer"
        ),
    },
)

if __name__ == "__main__":
    demo.main()
```

Make it executable (`chmod +x demo.py`) and run `./demo.py --help`. The checkout is the folder of
the running `demo.py`; a `demo.py` refuses to run in a folder without its
`board/<app>/__main__.py`.

A demo commits `demo.py.lock`, uv's lock of the script, written with `uv lock --script demo.py`
(again after changing the header). With it, runs after the first one work offline and pin exactly
the versions it names.

`Demo` takes, besides its name, app and steps:

| Option | Default | What it is |
|---|---|---|
| `parts` | none | Instead of `app`: what `up` starts, in start order (see [Parts](#parts)). A demo has `app` or `parts`. |
| `page` | none | With `parts`: `Page(part, port, cert=None, path="/")`, the part that serves the demo's page. |
| `roles` | `("board",)` | The demo's boards by role (see [Boards](#boards) and [Setups](#setups)). |
| `checkout` | `True` | `False` keeps the checkout off the boards (see [Checkout modes](#checkout-modes)). |
| `board_folders` | none | `ctx -> [path]`: folders on the board the demo owns, where its steps and the library may delete (see [Checkout modes](#checkout-modes)). |
| `host_folders` | none | Folders in the checkout, relative to it, that the demo owns likewise. |
| `selftest` | none | The demo's own checks, `fn(ctx, window) -> [Result]` (see [Selftest](#selftest)). |
| `check_settings` | none | `settings -> message or None`: checks the resolved settings together (see [Settings](#settings)). |
| `settings` | none | The demo's settings: a default, or a `Setting` with what it accepts (see [Settings](#settings)). |
| `removed` | none | `{key: why}`: settings that no longer exist; giving one is an error with that text. |
| `env` | none | `ctx -> {name: value}`: the variables the app gets beyond the ones `up` sets (see [The app's environment](#the-apps-environment)). |
| `page_port` | `8090` | With `app`: the port of the app's page on the board. `up` passes it as `DEMO_PORT` and waits on `http://<board>:<page_port>/api/health` (`https://` with `page_cert`). |
| `page_cert` | none | With `app`: the page's own certificate, a path in the checkout, outside `.demo` so that copy mode carries it (`tls/cert.pem`, git-ignored): the page is HTTPS, checked against exactly this certificate (see [An HTTPS page](#an-https-page)). |
| `up_timeout_s` | `120` | With `app`: how long `up` waits for the app's first results before it stops the app and fails (exit 5). An app that loads a model needs more (the template's tracker: 180). A part has its own `timeout_s`. |
| `stop_timeout_s` | `30` | With `app`: how long `down` waits for the app to end after `TERM` before it kills it. A part has its own `stop`. |
| `python` | `~/pyneat/bin/python` | The board's Python the app runs with (absolute or `~/`), the one `neat()` checks. A function of the context for a path that depends on the board, evaluated per run: `python=lambda ctx: f"{ctx.board_data_dir}/genai-studio/venv/bin/python"`. Its result is checked like the string; steps read it as `ctx.python`. |
| `status_parts` | the steps with a status | The steps with a line of their own in `./demo.py status`, beside the parts. |

An exception in `env` or in a `python` function is one line naming it, not a traceback: `up`
fails with `demo.py: the demo's env: KeyError: 'channel'`, and setup lists it as the problem of the
step that needed it.

## The verbs

| Command | What it does |
|---|---|
| `./demo.py setup [--check] [--only STEP[,STEP]]` | Runs every step's check and fixes what is missing, except optional steps (below), and stops at the first step whose fix failed (or did not make it ready) or whose report-only problem belongs to a gate: it prints `setup stopped at STEP: the steps after it did not run`, lists each later step as `NOT RUN STEP` (on screen and in setup.log) and exits 1, so no step runs on one that is not ready. The library's `baseline` and `pairing` are gates; every other report step (`insight`, `source`, a demo's own) is reported and setup goes on, so a machine can be prepared without a camera streaming. A step whose check found the board not answering is not fixed and does not stop setup: the steps after it that need the board say `not checked`; `--only` runs exactly the steps named, optional ones included, and an unknown name is a usage error. `--check` changes nothing and takes no lock (so it also runs beside another command): it checks every step and lists what is missing, with the README section that explains it, and exits 0 when all is ready. Both exit 4 when a board does not answer (the pairing step found it, or another step), and `up` too when its setup stops there; `up`'s setup stops at a failed step the same way, before any part starts; its `in_up="check"` steps are only checked and reported together as one error (`X is not ready ...: run ./demo.py setup`), also before any part starts. |
| `./demo.py setup --stop` | Stops the demo's long board commands (`ctx.run_long`, a build that runs on without setup) on each board of the setup (or `--board`): it finds them by their mark `DEMO_LONG=<demo>:` and stops each one's process group with INT, then TERM after 10 s, then KILL after 5 s, saying `stopped the long command <name> on <board>` or `no long command of <demo> runs on <board>`; exit 0. Their files are left as a stopped run's: the next `setup` starts them again; a run that ended by itself just before keeps its result. It runs no step, takes no `--check` or `--only`, and does not run the demo's `check_settings` (settings it refuses do not keep a stop from running); it takes the checkout's lock as `setup` does: a `setup` that is following the command in this checkout must be left with Ctrl-C first (the command runs on). Each long command and board is stopped on its own: one whose processes survive KILL (stuck in the kernel, say) is named with them, a board that does not answer is named, and the others are still stopped; `setup --stop` then exits 1 (4 when a board did not answer). |
| `./demo.py up` | Runs setup, starts the demo's parts in order (the app, for `Demo(name, app)`), each once the one before is ready, and prints the page's address. Up again while the demo runs changes nothing; a part that is gone, or whose settings, copied checkout or configuration changed since, is stopped and started again in its place, and the other parts keep running (see [Parts](#parts)). When a part does not come up, `up` stops the parts it started, the last first, and exits 5 (4 when a board stopped answering). |
| `./demo.py down` | Stops what `up` started, the last part first. Nothing up is no error. When a board does not answer, `down` stops the other parts, keeps that board's parts in its record, says the demo may still run there and exits 4. |
| `./demo.py status` | One line per part (`OK`, `STARTING`, `FAILING`, `DOWN`, and its restarts) and per node it watches, the lines of the demo's status parts (one may print several), and the page's address; exit 0 when every part (and node) passes, that is when its state, the first word of its status line, is exactly `OK` (see [Writing a step](#writing-a-step)). |
| `./demo.py logs [PART\|setup]` | The last lines of a part's log since its last start (default the first part; `DEMO_LOG_LINES=200` for more; the log before that start is `<part>.log.1` beside it), or setup's. A container part's log comes from `docker logs`: without a usable Docker, `logs` exits 6. |
| `./demo.py selftest [--duration S]` | Runs `up`, then measures for `S` seconds (default 60): the demo's own checks and that every part stayed up. Prints a table of results and `selftest: PASS` or `FAIL`, writes `.demo/selftest.json` and leaves the demo running; exit 0 on pass, 1 on fail, and `up`'s own exit code when `up` failed (see [Selftest](#selftest)). |

Exit codes: 0 done, 1 failed or not ready (the message says why and what to do), 2 usage or
configuration error, 4 a board does not answer, 5 the demo did not come up, 6 Docker is not usable.

Ctrl-C while `up` waits for a part leaves what it started running and recorded (`./demo.py status`,
`./demo.py down`) and exits 130.

`setup`, `up` and `selftest` take `--set KEY=VALUE`, which overrides a setting for this run (see
[Settings](#settings)). Only one `setup`, `up`, `down` or `selftest` runs in a checkout at a time;
a second one is refused (`setup --check`, `status` and `logs` take no lock and run any time).

## Tools

A demo adds its own commands to `./demo.py` with `Demo(..., tools=[Tool(...)])`:

```python
from sima_demo import Demo, Tool, ToolContext


def record(ctx: ToolContext, args: list[str]) -> int:
    ctx.host.say(f"recording {args} in {ctx.checkout}")
    return 0


demo = Demo(
    "app",
    "app",
    steps=[],
    tools=[Tool("record", record, "Records a clip.", usage="NAME [--seconds N]")],
)
```

`Tool(name, run, summary, usage="")`: `run(context, args)` gets a `ToolContext` and the tool's
arguments, and returns the exit code. `summary` is the line `--help`
shows, `usage` the arguments after the name. A name is lower case letters and digits with single
`-` between them, starts with a letter, has at most 32 characters, and is neither one of the
library's commands (`setup up down status logs selftest`), nor `help`, nor another tool's: else
`Demo(...)` raises `ValueError`.

The command line is `./demo.py TOOL [ARG]...`. The library takes `--setup SETUP`,
`--board [ROLE=]BOARD` and `--set KEY=VALUE` (also as `--x=V`) wherever they stand before a `--`;
every other argument goes to the tool in order, and so does everything after `--`, unchanged (the
`--` itself is dropped). `-h` and `--help` go to the tool, so it prints its own help.
`./demo.py --help` prints the library's usage, then `Tools of this demo:` with one entry per tool in
declaration order (`./demo.py NAME USAGE`, then its summary), and nothing more for a demo without
tools.

A `ToolContext` has `demo`, `host`, `checkout`, `settings` (read-only), `local` (`demo.local.toml`;
`local.tables` holds the demo's own tables), `is_up` (the checkout has an up record), `say(text)`,
`warn(text)`, `verb_args()` and `context()`:

- `settings` are what `setup` and `up` run with: the demo's defaults, `demo.local.toml`, the ones
  `up` recorded while the demo is up, `SIMA_DEMO_<KEY>`, then `--set`, checked together by the
  demo's `check_settings`. They are resolved when the tool starts: a bad or removed setting is
  exit 2 before the tool runs.
- `context()` is the board `Context` the verbs would use, made on the first call and the same
  object after. While the demo is up and neither `--setup` nor `--board` is given, it is the one
  `up` recorded (its boards, layouts and setup; the settings as above). Otherwise it is resolved
  as `up` resolves it (`--setup`, `--board`, `demo.local.toml`, `setups.toml`, the pairing), and
  while the demo is up a setup or board other than the running one is refused (exit 2, as `up`
  words it). A tool that never calls `context()` resolves no board: it needs no pairing, no boards
  file and no answer from a board. `is_up`, `settings` and the record `context()` follows are as
  they were when the tool started: a tool that runs `./demo.py up` itself and calls `context()`
  after it gets a context resolved as `up` resolved it, not read from the new record.
- A tool takes no checkout lock. A tool that brings the demo up or down runs `./demo.py up` or
  `./demo.py down` as a process, which takes the lock itself. `verb_args()` gives the `--setup`,
  `--board` and `--set` options of this command line, in the order given and in the `--x V` form
  (`["--board", "r=b", "--set", "k=v"]`), to append to the command line of `setup`, `up` or
  `selftest`, the verbs that take them. `down`, `status` and `logs` take none: they act on what
  `up` recorded, so a tool runs them without these options.

The exit code is the int the tool returns. Anything but an int from 0 to 255 is a bug of the demo:
`demo.py: the tool NAME returned X, not an exit code 0-255`, exit 1. A tool's errors end as the
verbs' do, with the message printed as `demo.py: ...`: `UsageError` and `ConfigurationError` exit 2,
`BoardUnreachable` 4, `NotUp` 5, a missing Docker 6, and `Failed`, `StepFailed` (a tool says a
failure as a step does), `CommandFailed`, `BoardError`, `StateError`, `UnsafeDelete` and `OSError`
exit 1. Any other exception is not caught: its traceback shows.

## Parts

`Demo(name, app)` is a demo of one part, `app`, running the board app on the demo's first role. A
demo with more declares its `parts`, in start order, and the part that serves its `page`:

```python
from sima_demo import HOST, Command, Container, Demo, Http, LogLines, Node, Page, Part, Stop

demo = Demo(
    "my-stack",
    parts=[
        Part(
            "gateway",
            HOST,
            Container("my-gateway:1", ["serve", "--port", "8090"]),
            ready=(Http(8090, ok=(200, 503)),),
        ),
        Part(
            "stack",
            "board",
            Command("source setup.bash && ros2 launch my_stack.launch"),
            ready=(LogLines((Node("planner", r"planner_node", r"planner ready"),)),),
            timeout_s=300,
            stop=Stop((("INT", 10), ("TERM", 5))),
        ),
    ],
    page=Page("gateway", 8090),
    steps=[...],
)
```

`Part(name, where, run, ready=(), timeout_s=120, stop=Stop(), max_restarts=0, settings=None)`: a
part runs on the host (`HOST`) or on a role's board (`where`), and `run` is a `PythonApp(module)`
(a board app, as `Demo(name, app)` has it), a `Command` (any long-running bash text, on the host
or a board; its log lines carry the epoch second they were written at) or a `Container` (a Docker
container on the host, named `<demo>-<part>` and labelled with the demo, the up and its
configuration; its image must be on the host, which the demo's setup sees to, with a
`docker_image` step for instance).
`Command(shell, env=None)` and `Container(image, command, mounts=(), env=None, network="host",
ipc=None, user=None)` take their texts, image, command and mounts as values or as functions of the
context; a mount is `(host path, container path, read-only)` and `user="host"` runs the container
as the host user's `uid:gid`. A container's `env` reaches `docker run` as names only (`-e NAME`,
the value in the docker client's environment), except `HOME` and `PATH`, which are no secrets and
go on its command line as `-e NAME=value` (the client keeps its own); it cannot set `DOCKER_*` or
`LD_*`, which the client reads. Every process of a part carries `up`'s mark and the part's name in
its environment, which is how `down` and `status` find it; no pid file is trusted.

A part is ready when all of its `ready` checks are: `PageHealth()` (the page's `/api/health`, only
on the page's part), `Http(port, path="/", ok=(200,), host="localhost")` (a GET on `host`, where
`localhost` is the part's own machine: this host for a host part, the board's address for a board
part), `LogLines(nodes, hold_s=3, deaths=2, window_s=60, started=,
died=)` (each `Node(name, process, ready)`'s ready line, a regex, after its last start in the
part's log, staying so for `hold_s`; more than `deaths` process deaths in `window_s` is a crash
loop, which fails `up` at once; `started` and `died` are the regexes of a start and a death,
ROS 2 launch's by default) and `ReadyCheck(fn)` (`fn(ctx)` is None, else what is missing). `up`
waits up to the part's `timeout_s` and says every 15 s what it still waits for.

Each start of a `Command` or `PythonApp` part begins its log anew: the log of the start before
moves to `<part>.log.1`, replacing an older one, through the guarded board commands (`rm -f` of
the older file and a rename, only once the logs folder resolves to exactly itself; a log that is a
symlink or a folder is refused and the part does not start). A part `up` keeps running keeps its
log. So `LogLines` sees only this start's lines: `up`'s wait reads the log on from look to look
(only what it got since the look before), `status` and `selftest` read it whole. A `LogLines` start
line counts for every node whose `process` matches the process it names: several nodes in one
process (components loaded into one container) share its starts and its restarts (counted once
for the part), each ready by its own ready line after the start. Nodes are told apart only by
their `process` patterns: two nodes of one executable need patterns that match only their own
process, for example by the node name it is started with
(`r"lib/filters/resize_node( |$).*__node:=front( |$)"`); patterns that match both processes give
each node the starts of both. A part stops
with the signals of its `stop` (`Stop(signals=(("TERM", 30),))`, each a signal and its wait),
then `KILL`; a container with `docker stop -t` of the waits' sum, then it is removed.

A part's `timeout_s`, an `Http`'s `port` and `host`, a `LogLines`' `nodes` and the `Page`'s `port`
and `host` may be functions of the context instead of values, for what the settings decide
(`Http(lambda ctx: int(ctx.settings["port"]))`, a node list that leaves out the nodes a setting
turns off). Each is called once per context, its result checked as a value is; a mistake in it is
one line naming it (`the demo's part gateway's Http port: KeyError: 'port'`), and `up` meets it
before it starts or stops anything.

`up` keeps a running part whose fingerprint is unchanged: what it runs (its command, image and the
image's id, mounts), its env, its settings, the copied checkout, and what its readiness functions
give (an `Http`'s port and host, a `LogLines`' nodes) and, for the page's part, a page port
function (its `DEMO_PORT`). Its settings are every setting, or only those it names in `settings`
(`settings=("rate",)`; each a setting of the demo, else `Demo` raises ValueError): a part that
names its settings is not restarted when another one changes, unless what its command, env,
readiness or page port render changes with it. Name every other setting the part reads, the ones
its `timeout_s` and a `ReadyCheck` read included: those are not in the fingerprint. A part whose
fingerprint did not change keeps running wherever it is in the order; only the changed ones are
stopped (the last first) and started again in their place, each once the part before it is ready,
and `up` waits for the kept ones to be ready in their place too. They share
the up's mark. When a part fails to start or to get ready, or a kept one is not ready, `up` stops
the parts it started in that run, the last first; the kept parts run on and stay recorded. The
record (`.demo/up.json`) has each part before it starts, so `down` finds whatever did.

The page of a host part is `http://localhost:<port>`; of a board part, the board's address. A page
that is reached at another name or address (it is bound to `0.0.0.0`, say) says so with
`Page(part, port, host="viewer.example")`, or `host=` a function of the context
(`lambda ctx: "localhost" if ctx.settings["bind"] == "127.0.0.1" else ctx.host_address`), checked
as the other functions of the context are; `status` and `up` print that host, while the checks
keep asking the part's own machine. A container's name is `sima_demo.container_name(demo, part)`
(`<demo>-<part>`), for a demo that runs `docker` on it itself. `status` prints, for example:

```text
board      sima@192.0.2.68:22
checkout   nfs
gateway    OK, 1 restart
stack      OK
  planner  OK
page       http://localhost:8090
```

## Selftest

`./demo.py selftest` runs `up` (which changes nothing when the demo already runs with the same
settings), then measures over a window of `--duration` seconds (default 60). While the demo is up,
a plain `selftest` acts on what `up` used: its setup (read again from `setups.toml` by its name, or
as recorded when the file no longer has it) and its boards, as `down`, `status` and `logs` do.
`--setup` and `--board` are taken as `up` takes them, so a setup or board other than the running
one is refused until `down`. A demo adds its own checks as functions of the context and the window
that return a list of results:

```python
import time

from sima_demo import Context, Demo, Result, Window


def frame_rate(ctx: Context, window: Window) -> list[Result]:
    began, first = time.monotonic(), read_frame_count(ctx)  # the demo's own measurement
    window.wait_end()
    fps = (read_frame_count(ctx) - first) / (time.monotonic() - began)
    return [Result("frame rate", f"{fps:.1f} fps", ">= 25 fps", fps >= 25)]


demo = Demo("my-stack", parts=[...], steps=[...], selftest=[frame_rate])
```

`Result(name, value, limit, ok, detail="")` is one row of the table: text, and whether it passed.
The checks run at the same time, so one can probe the page for the whole window while another
reads the board's statistics after it. `window` has `duration_s`, `host_start` (the host's clock
at the start, in epoch seconds), `board_start` (each role's board clock then, from `date
+%s.%N`; `None` when it could not be read) and `wait_end()`, which returns at the window's end
(at once after it). A check counts what it measured over the time it measured it, as above: it
starts a moment after the window. A check that raises (or calls `sys.exit`), or returns something
else than a list of `Result`, is a failed row named after the function, with the error in one
line; so is one that has not returned 5 s after the window's end, which selftest leaves behind.
A check that needs longer (a probe that waits for its first messages before it measures) says so
with `@selftest_check(grace_s=30)` (from `sima_demo`): it then has 30 s past the end.

Every demo gets the library's own check, also one without checks of its own: each part stayed up
through the window, with no more restarts than the part's `max_restarts` (default 0), and its
`LogLines` nodes are all ready at the end. A part with `LogLines` counts the restarts of its nodes'
processes (one that several nodes share counts once) and fails on a crash loop; a container must be the same running container at the end (Docker's
restart count is shown); any other part must have the same processes.

That check is `sima_demo.selftest.PartCheck`, one per part: `selftest` makes each (taking a first
look at its part) before the window opens and calls `result()` for its row at the end. A demo's
own checks are not given them: `result()` returns the row (`Result`) named `<part> stayed up`,
whose value is "unknown" when the part could not be looked at (the detail then gives the reason)
and whose detail otherwise says what went wrong (not running, replaced or changed processes, nodes
not ready, a crash loop); `placed` is the part as `up` placed it (its context included) and
`silent` is true when its board did not answer, which makes `selftest` exit 4.

```text
selftest: measuring for 60 s
ok    frame rate         29.8 fps    >= 25 fps
ok    gateway stayed up  0 restarts  <= 0
FAIL  stack stayed up    3 restarts  <= 1
selftest: FAIL
```

`selftest` exits 0 when every row passed and 1 when one failed; 4 when a board does not answer.
When `up` fails, nothing is checked and `selftest` exits as `up` would have (5 when a part did not
come up, 1 when setup is not complete, ...). Ctrl-C ends it at once (130). The demo keeps running
either way, so what was measured can be looked at (`./demo.py status`, `./demo.py logs`).
`.demo/selftest.json` has the start, the window's length, the setup, the verdict (`pass`) and every
result; after a failed `up` or a Ctrl-C, `pass` is false, there are no results and `error` says
why (it is null otherwise), so the file never shows an earlier run's pass.

## Boards

`setup`, `up` and `selftest` take `--board` (and `--setup`, see [Setups](#setups)); `down`,
`status` and `logs` act on the boards `up` used, as recorded in `.demo/up.json`, and so does
`selftest` without `--board` and `--setup` while the demo is up.

A demo runs on one board unless it names roles: `Demo(..., roles=("stage0", "stage1"))` (role
names are lower case letters, digits and `_`). A demo that names none has one role, `board`. The
app runs on the first role; steps get the first role's context, whose `ctx.boards` has every
role's board and `ctx.for_role("stage1")` the context of another role. `--board ROLE=BOARD` gives
one role its board, and may be repeated; a plain `--board BOARD` is for a demo with one role.

- Default: the setup's board for each role (see [Setups](#setups)); without a setup, for a demo
  with one role, the board the SDK is paired with, from `~/.devkit-sync.rc`
  (`DEVKIT_SYNC_DEVKIT_IP`, `DEVKIT_SYNC_DEVKIT_USER` (default `sima`), `DEVKIT_SYNC_DEVKIT_PORT`
  (default 22), `CONTAINER_HOST_IP`). The file is read, never executed, and wins over the
  environment.
- `--board sima@192.0.2.10:2222`, `--board 192.0.2.10` or `--board my-ssh-host`. A user or port
  left out is the one your ssh config sets for that host (`ssh -G`), else `sima` and 22; ssh
  gets the name as given, so the rest of its config applies too, and the page's address is the
  config's `HostName`.
- An IPv6 address, with an interface's scope id where it needs one: `--board sima@2001:db8::7`,
  `--board fe80::2%eth0`, or in brackets with a port, `--board sima@[2001:db8::7]:2222`
  (`[fe80::2%eth0]` without one). Without brackets every `:` belongs to the address, so the port
  comes from the boards file's `port` or the ssh config. The boards file's `address` takes the
  same forms; its `link_address`, the pairing's values and a setup's `host_address` are written
  without brackets. One board written two ways (`2001:DB8::7`, `2001:db8:0::7`) is the same
  board (`sima_demo.boards.same_address`; a scope id counts as written).
- `--board NAME` for a board named in `~/.config/sima-demo/boards.toml`, which all demos share, or
  in a `boards.toml` committed in the demo's repo (same format); the user's entry wins on a
  name clash:

```toml
[boards.lab]
address = "sima@192.0.2.10"
port = 22                # optional
folder = "/data/demos"   # optional: where copy checkouts go
offline = true           # optional: the board has no internet; downloads are staged from the host
link_address = "10.0.0.2"  # optional: the address other machines use for data traffic

[boards.v6]
address = "sima@[2001:db8::7]:2222"  # an IPv6 address; or "sima@2001:db8::7" and port = 2222
```

Any other key in a board entry is refused, naming the file.

Up on another board or setup than the running one is refused: `down` first.

The library reaches every board over ssh with a key (`BatchMode=yes`) and never with a password. A
board that does not take this machine's key answers "Permission denied", and the pairing step
says so. `setup` or `up` with `--install-key-with-default-login` then logs in once as the DevKit's
factory user (`sima`) with its factory password and appends this machine's public key (the first
of `~/.ssh/id_ed25519`, `id_ecdsa`, `id_rsa`; ssh-keygen makes an ed25519 key when there is none)
to the board user's `authorized_keys`, as `ssh-copy-id` does. The password goes to ssh through
`SSH_ASKPASS`, never to setup.log; a board seen for the first time is accepted, one whose host key
changed is refused. A board whose user is not `sima`, or whose password was changed, says so: put
the key there yourself (`ssh-copy-id`).

## Setups

A demo whose boards come in fixed combinations (a DevKit, or two PCIe cards) commits them in a
`setups.toml` in its repo, one table per setup:

```toml
default = "devkit-all"         # optional: the setup when none is chosen

[setups.devkit-all]
label = "Modalix DevKit, the whole chain"
host_address = ""              # the host as the boards reach it; "" = from the pairing or the board
roles = { stage0 = "devkit", stage1 = "devkit" }   # each role: a board name or user@host[:port]
options = { host_label = "Laptop" }                # optional: text the demo reads

[setups.two-cards]
label = "Two PCIe cards"
host_address = "10.0.0.1"
roles = { stage0 = "pcie-card0", stage1 = "pcie-card1" }
```

Each setup maps exactly the demo's roles and needs a `label`. Any other key, in a setup or at the
top of the file, is a usage error (exit 2) saying this sima-demo version does not support it.

`setup` and `up` use the setup named with `--setup NAME`, else the `setup` in `demo.local.toml`
(see [Settings](#settings)), else the file's `default`; an unknown name is a usage error listing
the setups. A `--board` wins over the setup's board for its role. Without a setup, a demo with
several roles needs a `--board ROLE=BOARD` for each; a demo without `setups.toml` and with one
role runs as before, on the paired board or the one `--board` names.

Steps read the setup as `ctx.setup` (None without one): its `name`, `label`, `options` and
`host_address`. A setup's `host_address` is the context's `ctx.host_address` on every board. `up`
records the whole setup and each role's board; `down`, `status` and `logs` act on that record, so
their `ctx.setup` is the one `up` used, whatever the setups file says by then. A plain `selftest`
runs `up` on that setup and those boards too (see [Selftest](#selftest)). A demo started by
sima-demo v0.2 has no setup: `up` on a setup with the same board starts it again once.

## Checkout modes

`setup` probes how the board gets the demo (a demo with `checkout=False` skips the probe, see
`none` below):

- `nfs`: the board sees the checkout at the same path (`<checkout>/board/<app>/__main__.py`, or
  `<checkout>/demo.py` for a demo without a board app). The app runs straight from it and writes
  into the checkout's `.demo/app`.
- `copy`: the board does not see it. `up` copies the checkout to `<home>/sima-demo/<demo-name>` on
  the board (or `<folder>/<demo-name>` for a named board with `folder`), with rsync when both ends
  have it, else a tar stream over ssh. `status` names the mode and the transport. Never under
  `/workspace-rsync`: the SDK's own mirror deletes there.
- `none`: `Demo(..., checkout=False)` keeps the checkout off the board: nothing of it goes there
  except what the demo's own steps send, so big or licensed data in the checkout never leaves the
  host. Such a demo has no `PythonApp` part. Its board folder is the same as in copy mode,
  `ctx.layout.root` (`ctx.board_dir` is None), which `up` makes; its board parts run from the
  folder's `state`. The checkout is the folder with the demo's `demo.py`. `status` shows
  `checkout   not on the board (folder <folder>)`.

The board folder, `<folder>`, holds `checkout` (the copy), `state` (what the board writes: logs)
and `lib` (the board-side base); without the checkout on the board, `state` only. A change in the
checkout is copied again by the next `up`; an interrupted copy is copied in full again.

Everything the library deletes goes through `sima_demo.safety`, which refuses anything not strictly
inside one of the demo's folders: on the host the checkout's `.demo` (never the app's folder,
`.demo/app`) and the demo's `host_folders`; on the board the demo's board folder (the checkout's
`.demo` in nfs mode) and the folders its `board_folders` gives. A demo that keeps data of its own
elsewhere declares those folders, and `ctx.delete_host(path)` and `ctx.delete_board(path)` then
delete strictly inside them too:

```python
demo = Demo(
    "my-stack",
    parts=[...],
    checkout=False,
    board_folders=lambda ctx: [ctx.settings["stack_dir"]],  # e.g. /media/nvme/my-stack
    host_folders=["build"],  # in the checkout, relative to it
    settings={"stack_dir": "/media/nvme/my-stack"},
    steps=[...],
)
```

A declared board folder gets the checks of the demo's own: an absolute path at least two folders
below `/`, neither the board user's home nor above it, not under `/workspace-rsync`; nor may it be
or contain the demo's own board folder, nor, in nfs mode, be, contain or lie in the checkout (the
board would delete the host's files). `setup`, `setup --check` and `up` check them before any step
runs (`ctx.board_roots` has them all). A host folder must be a folder inside the checkout, not the
checkout itself, that no symlink leads elsewhere (`ctx.host_roots`).

Beyond those folder rules, a delete on the board refuses, and deletes nothing, when:

- the path or a folder above it is a symlink, or `$HOME` is not absolute or does not resolve;
- the root does not resolve, or the shell's `test` has no `-ef`, or `find`, `sort` or `awk`
  fails;
- the path or the root is `$HOME` or a folder above it, compared by path and by device and inode
  from the resolved `$HOME` up to `/` (this also catches a symlink or bind mount of them);
- the board's mount table (`/proc/self/mountinfo`) lists a mount point at the path or below it,
  a bind mount from the same filesystem included, or cannot be read;
- `find -xdev` finds a folder on a second device inside the path, or `-samefile` finds `$HOME` or
  a folder above it (but `/`) inside it, on the path's own filesystem (a bind mount of them inside
  it). Only folders count: on an overlay filesystem, as a board's root can be, a file reports the
  device of the layer it lies in, not the overlay's.

`rm` then runs with `--one-file-system`, so it does not delete into another filesystem mounted
below the path (it fails there instead). What these checks need on the board is listed under
[Requirements](#requirements).

A delete on the host refuses, and deletes nothing, when the path or a folder above it within its
root is a symlink, the root resolves to the home or above it, the tree at the path holds a folder
on another device (a mount point) or the home or a folder above it (but `/`) by device and inode,
or the host's mount table (`/proc/self/mountinfo`) lists a mount point at the resolved path or
below it, or cannot be read. It reads the tree once before deleting, without following symlinks.
The host therefore needs a readable `/proc/self/mountinfo` (Linux); without one it deletes nothing.

### Running as root in the SDK container

The Neat SDK container runs `./demo.py` as root, and the host's NFS export of the workspace to the
board keeps root as root (`no_root_squash`): in nfs mode, what root makes in the checkout is root's
on the board too. The board's user (such as `sima`) then could neither write the app's log into a
root-owned folder nor read a file only its owner may read, such as a page's key (`0600`).

So the board writes to one folder only, the app's: `.demo/app` (`DEMO_STATE_DIR`, with its
`logs/app.log`). When `./demo.py` runs as root and the checkout is nfs, `up` gives that folder and
its `logs` to the board's user (its user and group ids, asked once per run) before the app starts:
it makes the folder when it is missing and, while the folder is root's (never given), adds `logs`,
checks that each is a folder exactly where it should be (no symlink) and changes the owner of `logs`
first and of the folder last, never through a symlink. A folder the board's user owns already is
left alone (the app's start makes `logs` in it); one another user owns (another board's) is refused:
`./demo.py down`, then remove `.demo/app`. Everything else in `.demo` stays root's: the lock,
`up.json`, `logs/setup.log`, the board-side base in `board-lib`, downloads and tools. Once the
folder is given, the library makes, writes, deletes and re-owns nothing in it from the host (its
guarded deletes refuse it; the app's start on the board, as the board's user, starts its log anew),
and `./demo.py logs app` only reads the log there, without following a symlink. As any
other user, or in copy mode (the board then owns its copy on the board), nothing is given and
nothing checked.

The board's user is trusted: on a DevKit it usually has the uid of the checkout's owner and `sudo`,
and the export keeps root as root, so it can write the checkout and act as root on it anyway. The
split keeps the app working (it can write its log and read its key) and root's own files to root;
it is not a security boundary.

sima-demo v0.2.4 gave the whole `.demo` and `.demo/logs` to the board's user. As root, `setup` and
`up` refuse such a `.demo` (one that someone else than root and the checkout's owner owns): run
`./demo.py down`, then remove `.demo`. The library opens its own files in `.demo` without following
a symlink.

A demo whose own steps make files the app reads in the checkout calls
`ctx.give_to_board(path, ...)` for them, e.g. for its key and certificate:

```python
@demo.step("tls").fix
def make_certificate(ctx):
    ...  # writes tls/key.pem (0600) and tls/cert.pem
    ctx.give_to_board("tls/key.pem", "tls/cert.pem")
```

Paths are absolute or relative to the checkout and must be files that lie inside it, outside
`.demo`, once resolved (a symlink leading out is refused); each gets a plain `chown`. Never a
folder: in a folder the board's user owns, it could swap a file root writes there later for a
symlink. What the app writes goes to `DEMO_STATE_DIR`. As any other
user, or in copy mode (the board then owns its copy), nothing changes and the board is not asked.
Files the board only reads and anyone may read (the board-side base in `.demo/board-lib`, models,
a built program) are left as they are.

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
message points to it. `fixable=False` makes a step that only reports.

`Demo.step` takes three more options, for a step that takes long or runs elsewhere:

- `in_up="check"`: `up` only checks the step and fails with `<step> is not ready (<message>): run
  ./demo.py setup` instead of fixing it, so an `up` never starts hours of work. `up` names every
  check-only step that is not ready (after the first, it only checks the other check-only steps),
  but fix steps listed before the first one still run in `up`. `setup` fixes it as any step.
  Default `"fix"`. The library's ready-made steps follow one rule: a step that may take long or
  needs sudo defaults to `"check"` (`debs_installed`, `debs_unpacked`, `tarballs_unpacked`,
  `colcon_build`, `docker_image`), any other to `"fix"` (`board_tree` and `board_files` too); each
  takes `in_up=` to say otherwise.
- `optional=True`: `setup` and `up` skip the step; it runs only for `setup --only NAME`, and
  `setup --check` lists it as `SKIPPED   NAME (optional: setup --only NAME)`.
- `role="stage1"`: the step's `ctx` is that role's (default: the demo's first role). `role=HOST`
  (from `sima_demo`) marks a step that works on the host only; its context is the first
  role's.

A check says why it is not ready with `Problem(message, readme, state="outdated")`: the states are
`missing` (default, listed as `missing`), `outdated` and `badsum` (listed as `OUTDATED`, `BADSUM`).
Any step, not only a `FunctionStep`, may carry the attributes `in_up`, `optional` and `role`;
steps without them behave as before.

A check that setup can only report (a camera that is not plugged in, a service the user starts)
is a class built on `sima_demo.steps.ReportOnly`, which makes it `fixable = False` with a `fix`
that raises (`setup cannot fix the <name> step`); setup never calls it. The class gives the
step's `name`, its `readme` section and `check(ctx)`:

```python
from sima_demo import Problem
from sima_demo.steps import ReportOnly


class Camera(ReportOnly):
    name = "camera"
    readme = "Camera"  # the README section, under Requirements, its problem points to

    def check(self, ctx):
        if ctx.remote.run("test -e /dev/video0", check=False).returncode == 0:
            return None
        return Problem("no camera at /dev/video0: plug it in", self.readme)
```

Setup reports such a problem and goes on with the steps after it. A report step that must block
them (one the later steps are built on) says `gate = True`: setup then stops there and lists the
later steps as `NOT RUN`. The library's `baseline` and `pairing` are gates. A step whose fixing depends on
the command line says so with `fixable_for(ctx)`, read in place of `fixable` for that run (the
`pairing` step is fixable only with `--install-key-with-default-login`); one whose fix can make a
board that does not answer answer says `answers_the_board = True`, and setup runs its fix even
then (every other step is left as `not checked`).

A step with a line of its own in `./demo.py status` needs a class: one with a `name` and a
`status(ctx)` that returns `OK` or what is wrong in a few words (a `StatusPart`), given in `steps`
(with `fixable`, `check` and `fix`) or in `status_parts`. The function steps of `demo.step` have
no status. A worker of the board app has a ready-made one, `workers.worker_status(name, key)`
(see [Workers](#workers)).

`status` may also return several lines (a list of text, shown in order, each with the part's
name). A part passes when its state, the first word of its status line, is exactly `OK` (case-sensitive): `OK detections: 10.1 Hz`
passes; `SLOW detections: 3 Hz`, `OKAY`, `OK:`, `OK,`, `ok` and an empty line fail. `status` exits
0 only when every line of every part passes. An empty list fails too (`DOWN (no status line)`): it
is no evidence that the part works. A `status` that raises, or returns anything but a text or a
list of texts (None, say), is one failing line saying so (`DOWN (the demo's status of camera:
KeyError: 'rate')`), and the other parts are still shown.

The `ctx` a step gets has:

| Name | What it is |
|---|---|
| `ctx.board`, `ctx.remote.run("...")`, `ctx.remote.run_script("...")` | The context's board and a command on it over ssh; a bash text far past `run`'s bound, sent on ssh's stdin to `bash -s` (one argument of `run` holds at most 128 KiB). bash parses the script whole before it runs any of it, so one cut short on its way runs nothing; its commands read /dev/null as stdin, as `run`'s do. What bounds it is bash's parser, which recurses once per command of a list: some 25,000 commands in one list (lines or `&&`) exhaust an 8 MB stack and run nothing. |
| `ctx.role`, `ctx.boards`, `ctx.for_role(role)` | The context's role, every role's board, another role's context (same host, settings and setup). |
| `ctx.setup` | The run's setup (`name`, `label`, `options`, `host_address`), None without one (see [Setups](#setups)). |
| `ctx.checkout`, `ctx.mode`, `ctx.board_dir`, `ctx.state_dir`, `ctx.layout` | The checkout on the host, and how and where the demo lives on the board (see [Checkout modes](#checkout-modes)). |
| `ctx.settings`, `ctx.local.tables` | The run's settings, and the demo's own tables of `demo.local.toml` (see [Settings](#settings)). |
| `ctx.python` | The board's Python the app runs with. |
| `ctx.host_address` | The host's address as the board reaches it (see [The app's environment](#the-apps-environment)). |
| `ctx.board_data_dir` | Where big data goes on the board (see [The board's data folder](#the-boards-data-folder)). |
| `ctx.page_url` | The page's address. |
| `ctx.fetch_page(path)` | The body of the page's `path` (`/api/health`) whatever its status, asked as `up` and `status` ask its health: at its part's own machine, against exactly its own certificate when it has one (PageCertificateError when it does not show it); OSError or `http.client.HTTPException` when it does not answer. |
| `ctx.say(text)`, `ctx.log_setup(text)`, `ctx.log_path(part)` | A line for the user, a line in `setup.log`, the host's log of a part (or `setup`). |
| `ctx.run_logged(argv, progress=None)` | A host tool, its output in `setup.log`; StepFailed when it fails. With `progress` (a regex), each line of its output that matches is also printed, indented, as it comes (a build's steps, say); a `progress` that is not a regex is a ValueError before the tool runs. `stdout=` (a binary file) gets its standard output as it comes, for output too big to hold (it is then neither returned nor logged). |
| `ctx.delete_host(path)`, `ctx.delete_board(path)`, `ctx.host_roots`, `ctx.board_roots` | The guarded deletes, strictly inside the demo's folders (see [Checkout modes](#checkout-modes)). |
| `ctx.give_to_board(path, ...)` | Files of the checkout the app reads, given to the board's user (see [Running as root in the SDK container](#running-as-root-in-the-sdk-container)). |
| `ctx.fetch_to_board(files, folder="downloads")` | Pinned files on the board, verified; their board paths (below). |
| `ctx.run_long(name, script, progress=None, poll_s=10, unreachable_s=600)` | A board command of hours that survives a dropped connection (below). |

`ctx.fetch_to_board(files, folder="downloads")` takes files pinned by their sha256
(`steps.downloads.Pinned(url, sha256, size=None, name=None)`, `https://` only, or
`steps.downloads.read_pins(path)` for a file of lines `url sha256 [size]`; a name is letters,
digits, `.`, `_`, `+`, `~` and `-`, the URL's `%2b` and `%7e` decoded, so quote a returned path
in a command) and returns each file's name with its path on the board, in `folder` (relative to
the demo's board folder, or in one of its `board_folders`), each verified, with a sidecar
`<name>.sha256` (its sum and size) beside it. A file lies in a folder of its own sha256,
`<folder>/<sha256>/<name>`, so two checkouts pinning one name with different sums into one
absolute folder never replace each other's file (the returned path keeps the file's own name, a
`.deb` stays `.deb`). A board with internet downloads what is missing itself (with curl), saying
`downloading N files (S MB) into <folder> on the board` and writing their names to `setup.log`.
S is the sum of the pinned sizes: `at least S MB` when some files have no size, and no size at
all when none has one. For a board marked `offline` the host downloads them into
`.demo/board-downloads/<sha256>/<name>` (kept for the next board) and copies them over, which
needs GNU tar on the host.

`ctx.run_long(name, script, progress=None, poll_s=10, unreachable_s=600)` runs a bash text on the
board that takes hours (a build) so that it survives a dropped ssh connection and Ctrl-C: it runs
detached, its output in `<state_dir>/logs/<name>.log` (copied to `setup.log` as it arrives), and
setup follows it, printing the log lines that match `progress` (a regex), and fails with its last
log line when it exits with another status than 0. The script text identifies the run: run setup
again while it runs, and setup follows it instead of starting it a second time (a run of another
text is followed to its end, then this one starts); when it ended while no setup followed it, the
next setup takes its result instead of running it again. So a step whose inputs can change
without the text changing puts a stamp of its inputs into the text. Two setups at once start it
once (the board needs `flock`). A board that does not answer for longer than `unreachable_s`
seconds fails the step, the command running on. The script reaches the board on ssh's stdin
(no 128 KiB bound, as for `run_script`: up to some 25,000 commands in one list) and runs from the
file `<state_dir>/logs/<name>.sh` (its `$0`).

`run_long` needs the demo's board folder: it keeps the log and its own files in the state folder
there and makes nothing at or above that folder. A step that creates it (`board.checkout()`) must
run before the step that calls `run_long`; without the folder, the step fails with "make sure a
step that creates the demo's board folder (board.checkout()) runs before <name>, then ./demo.py
setup". A log, lock, pid, script or exit file that is a symlink is refused, never written
through.

`./demo.py setup --stop` stops a running long command (see [The verbs](#the-verbs)); a `setup`
following it in the same checkout is left with Ctrl-C first, as `setup --stop` takes the same
lock. It stops the process of its pid file, when it carries exactly its mark and leads its own
process group, and that group, each signal checked again on the board right before it is sent.
Processes a run left behind in groups of their own are left alone, and so are another demo's
long commands, also one whose name starts the same, and those of another state folder of this
demo (another checkout seen over nfs).

Ready-made steps, in `sima_demo.steps`. The steps below that have no `name` among their
arguments take `name=None, readme=None` as keyword-only arguments, not shown in the table: the
step's name and the README section its problems point to, by default the kind's own (`insight`
and `Insight`; `model` and `Models` for the Model Browser step; ...), so that a demo can use a kind twice (`insight(0)` and
`insight(1, name="insight_side", readme="Insight side")`).

| Step | Ensures |
|---|---|
| `board.pairing()` | The board answers over ssh. |
| `board.checkout()` | The board can run the checkout (nfs), or its folder for a copy (or, with `checkout=False`, the demo's board folder) exists. |
| `board.neat(version, python=None)` | The board's `pyneat` has this version (or one of several, when `version` is a list; the message names them all), in `python` (default: the demo's, `ctx.python`). `baseline(neat=[version])` with the message the published demos know. |
| `board.baseline(release=, python=, neat=, neat_python=, debs=, present_debs=(), min_free_mb=, free_path="/", addresses=(), clock_floor=, role=None)` | What the board has, read in one ssh call, every mismatch in one problem; each argument left out is not checked. `release`: the firmware release (`DISTRO_VERSION` in `/etc/buildinfo`); `python`: `major.minor` of the demo's Python (`neat_python`, else `ctx.python`); `neat`: the accepted `pyneat` versions, a list; `debs`: `{package: exact version}`; `present_debs`: packages in any version; `min_free_mb`: free megabytes on `free_path`, or `{folder: megabytes}` to check several folders (then `free_path` stays `/`; the problem names each folder that is short, with its free and needed MB); `addresses`: IP addresses the board must have (`ip addr`), a list or a function of the context (the problem says which address is missing); `clock_floor`: the board's date (`YYYY-MM-DD`) not before it. Reports only: it never flashes or installs. Its problem points to the README section `Board`. |
| `insight.insight(channel)` | Insight answers and has the channel. |
| `insight.source(slot, codecs=None)` | Insight's source `src<slot>` has a stream, and with `codecs` (names as Insight gives them, `("h264", "h265")`) one in one of them. |
| `models.model_browser(id, variant, file)` | A model package from the Model Browser (`sima-cli models download`). |
| `models.release_models(manifest, repo, tag)` | The packages a manifest pins, from a GitHub release. |
| `models.hf_models(manifest, repo, revision, into=None, kind="model")` | The files a manifest pins, from a commit (its full id) of a public Hugging Face model repository (with `kind="dataset"`, a dataset repository; any other `kind` is refused when the demo is defined), each at its path there: beside the manifest, or in the checkout's folder `into`. `manifest` may instead be a function of the context giving a list of `models.ModelFile(path, size, sha256)`, read from a manifest of the demo's own format; then `into` is required, and a `path` may hold folders (`detector/model.tar.gz`: names of letters, digits, `.`, `_` and `-`, each starting with a letter or digit, joined by `/`; never absolute, never `..`). A path that leads out of `into` through a symlink, or a function that fails or gives anything but distinct `ModelFile`s (one whose path is the folder of another's, `a` and `a/b`, included), fails the step in one line before anything is downloaded. |
| `llima.llima_models(manifest, in_up="check")` | The LLiMa models `manifest` (a path in the checkout: the GenAI worker's JSON manifest, see [A GenAI worker](#a-genai-worker)) names are in the board's llima store, `llima.llima_store(ctx)`: llima's own on the NVMe drive (`/media/nvme/llima/models`, which the demos share), else `<home>/<demo>/models`. One `llima list` on the board says which are there; the fix pulls the others with the board's `llima pull` (internet on the board, several GB each) as a long board command named `llima` (`ctx.run_long`), printing `pulling <id>` as each starts. It never removes a model. A manifest that is missing or damaged, or a `llima` that does not answer, is its problem. The demo's `env` passes the store to the app (`"DEMO_LLIMA_STORE": llima_store(ctx)`). `up` only checks it unless `in_up="fix"`. |
| `page.node(version, sha256)` | A Node for the page's build (the container's, or a checked download). |
| `page.page(build_dir="ui")` | The page is built (`npm ci`, `npm run build`) when its inputs changed. |
| `tls.page_certificate()` | The page's certificate, at the demo's `page_cert`, and its key beside it (`key.pem`), self-signed by the fix with the host's `openssl` (P-256, 825 days, named after the demo) for the board's address (`ctx.board.address`, an IPv6 address without its scope id). Made again when the certificate does not name the board's address (it changed since setup). Over nfs the board's user must be able to read the key: as root in the SDK container the fix gives both files to it (`ctx.give_to_board`). A Demo with the step but no `page_cert`, or with one named `key.pem` or ending in `.partial` (the step's own files), is refused when it is made. A failed fix leaves no partial file behind; the key and the certificate are replaced one after the other. See [An HTTPS page](#an-https-page). |
| `cmake.cmake_cross(source, target, build_dir="board/build", toolchain=None)` | A C++ program is built for the board with CMake when its inputs changed (see [A C++ program](#a-c-program)). |
| `trees.board_tree(name, sources, board_path, readme=, role=None, skip=("__pycache__",), in_up="fix")` | A folder of the checkout (or `{subfolder: checkout or host folder}`) is on the board at `board_path` as it is now: stamped by a hash of paths, modes and contents, copied again as a tar stream when that changed, and swapped in. A relative `board_path` lies in the demo's board folder's `trees/`, an absolute one in one of the demo's `board_folders`. Needs the demo's folder on the board: not with a checkout the board sees over nfs (use `checkout=False` or a copy); that folder (made by `board.checkout()`) or the declared one must exist. Two board trees (or a board tree and a `debs_unpacked` or `tarballs_unpacked` folder) whose folders meet are refused. `up` fixes it too unless `in_up="check"`. |
| `files.board_files(name, folder, files, readme=, role=None, in_up="fix")` | The files the demo renders (env files, configs) are in the board folder `folder` exactly as rendered: `files(ctx)` maps paths relative to `folder` (file names joined by `/`; no `..`, none starting with `-`, none ending in `.partial`) to each file's text, or to None for a file that must not exist (one an option turned off). One board command reads every file's sha256; the problem names each missing, outdated and left-over file. The fix writes only the files that differ, each whole (a partial file moved in place, its folders made below the root), and removes the left-over ones (`rm -f`: never a folder). `folder` is a board path as `board_tree` takes it (a relative one needs the demo's folder on the board: not with a checkout the board sees over nfs); a folder of it that is a symlink, or lies in one, is refused, and a `folder` that meets a board folder step's (`board_tree`, `debs_unpacked`, `tarballs_unpacked`, `colcon_build`) is refused when the Demo is made. A path the step cannot write fails the step before the board is asked anything. `up` fixes it too unless `in_up="check"`. |
| `debs.debs_installed(name, debs, packages=, hold=(), archive=(), readme=, role=None, in_up="check")` | Pinned `.deb` files (a list of `downloads.Pinned`, or a function of the context giving one) are installed with apt: each package of `packages` in exactly its version (held or not), each one of `hold` held (`apt-mark showhold`). The fix fetches the files (`ctx.fetch_to_board`) and runs `sudo -n DEBIAN_FRONTEND=noninteractive apt-get install -y --allow-downgrades --allow-change-held-packages -o Dpkg::Options::=--force-confdef -o Dpkg::Options::=--force-confold -o DPkg::Lock::Timeout=300 <files>` and `sudo -n apt-mark hold <hold>` as a long board command named after the step (`ctx.run_long`; no part may have that name). apt takes what the files depend on from the board's package sources, and `--allow-change-held-packages` lets it change any held package, not only the step's own. `archive` names packages (Debian package names, not in `packages`) installed from the board's Debian archive in any version: each must be installed (`dpkg-query` status `ii` or `hi`), else the check reports it missing; the fix, for the missing ones only, adds `sudo -n apt-get update` and `sudo -n DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends <the same three -o options> <names>` after the files. An offline board (`offline = true` in the boards file) with archive packages missing fails with the names to install by hand. When the board user has no sudo without a password, it fails with the commands to run on the board by hand. `up` only checks it unless `in_up="fix"`. |
| `debs.debs_unpacked(name, debs, into, readme=, board_links=False, cmake_paths=False, board_libs=None, role=None, in_up="check")` | Pinned `.deb` files are unpacked into the board folder `into` without sudo (a sysroot), in their order, by a long board command named after the step that makes `<into>.new` afresh, fills it, swaps it in and writes the stamp last (so a run the next setup collects is finished whole): `dpkg-deb --fsys-tarfile` into the tarfile of the board's `python3`, which must have `os.path.ALLOW_MISSING` (3.12.11, 3.13.4 or later), absolute symlinks made relative to the same path in the folder, setuid and setgid bits and device files left out, the absolute variables of pkg-config files (`prefix=/usr`, `libdir = /usr/lib/...`) rewritten to `into`. For building on the board itself, three options lay the folder out in `.new` before the swap: `board_links=True` points a symlink whose target the folder lacks (not even as a link) but the board's `/` has at the board's file (a -dev package's `libfoo.so -> libfoo.so.1`, whose runtime package the board has installed); `cmake_paths=True` rewrites an absolute `/usr` path in its CMake files (`*.cmake`) to lie in `into` where the folder has that path (paths only the board has, and relative ones, stay); `board_libs="/usr/lib/aarch64-linux-gnu"` (an absolute board folder) links each file there (its subfolders too, its `cmake/` not) the folder lacks into the same place in it (configs that look for their files next to themselves). The links they make point into the folder or at the board's files, never elsewhere. Stamped by one hash of the files' sorted sha256s, of the unpacking script and of the options (so changing one unpacks again). A sima-demo release that changes the unpacking script unpacks every such folder again once: upgrading to 0.4 does. `into` is a board path as `board_tree` takes it. A package that would write out of the folder (through a symlink, a hard link, its names or a path too long to resolve), or at a path that is a symlink already, is refused. `up` only checks it unless `in_up="fix"`. |
| `tarballs.tarballs_unpacked(name, pins, into, folder_of=<name up to .tar>, strip=1, readme=, role=None, in_up="check")` | Pinned source tarballs (a list of `downloads.Pinned`, or a function of the context giving one; a GitHub archive of a commit, say) are unpacked on the board, each into its own folder `<into>/<folder_of(pin)>` (one folder name or several joined by `/`; no two meeting; default: the file's name up to `.tar`, the commit of `<commit>.tar.gz`), the first `strip` parts of each member's name dropped (with the default 1, a GitHub archive's top folder `<repository>-<commit>/`; a member with nothing left is left out). The fix fetches them (`ctx.fetch_to_board`) and runs a long board command named after the step that makes `<into>.new` afresh with each tarball's folder, unpacks each (tarfile in the board's `python3`, through the filter `debs_unpacked` uses: nothing written out of its folder, through a symlink, a hard link, its names or a path too long to resolve, nor at a path that is a symlink already; absolute symlinks made relative to the same path in its folder; setuid and setgid bits and device files left out), swaps it in and writes the stamp last. Stamped by one hash of each tarball's sha256 with its folder (their order does not count) and of `strip`, not of the unpacking script: a later sima-demo whose extraction differs leaves folders already unpacked as they are until a pin, folder or `strip` changes (so a change to it never unpacks every source tree again). `into` is a board path as `board_tree` takes it. A `colcon_build` names it in `depends_on` to build the sources again when they change. `up` only checks it unless `in_up="fix"`. |
| `ros.colcon_build(name, src, ws, sources=, underlays=(), depends_on=(), packages_up_to=(), workers=None, cmake_args=(), extra_stamp=None, readme=, role=None, in_up="check")` | The ROS 2 packages in the board folder `src` (usually a `board_tree`'s or a `tarballs_unpacked`'s) are built with `colcon build` into the workspace `ws` on the board, in place (colcon keeps what it built before). Stamped by one hash of the stamps of the steps in `depends_on` (the source tree's `board_tree` or `tarballs_unpacked`, the steps that build the `underlays`: board folder steps of the same board listed before it), of `extra_stamp(ctx)` (a value of the host's, such as a library version the build depends on) and of the build command. The fix is a long board command named after the step that sources `sources` (absolute setup files on the board, such as ROS 2's own `setup.bash`; required, as where ROS 2 lies differs between boards) and each underlay's `install/local_setup.bash`, runs colcon (`--packages-up-to`, `--parallel-workers` and, last, `--cmake-args <cmake_args>` when given, such as `-DBUILD_TESTING=OFF`; the arguments are part of the build command, so changing them builds again; none may start with `--`, which colcon would read as its own) and writes the stamp only when colcon succeeded and the stamps it depends on did not change meanwhile; setup prints colcon's `Starting`, `Finished`, `Failed` and `Aborted` lines. `src`, `ws` and the underlays are board paths as `board_tree` takes them; the workspace may not meet another board folder step's folder. A `sources` file that is not on the board is a problem (and the fix refuses before colcon starts) naming the step of the demo whose board folder holds it (`run ./demo.py setup --only <step>`), else `run ./demo.py setup`; a dependency without a stamp is a problem of the check (`<ws> cannot be built yet: <dependency>, which it depends on, has no stamp on the board: run ./demo.py setup --only <dependency>,<step>`) and stops the fix with `<step> needs <dependency>, which is not made: run ./demo.py setup --only <dependency>,<step>`. `up` only checks it unless `in_up="fix"`. |
| `docker.docker_image(name, tag, dockerfile=, context=".", inputs=, build_args=None, unhashed_args=(), skip=("node_modules", "dist", ".angular", "__pycache__"), readme=, optional=False, in_up="check", progress=None)` | The Docker image `tag` is on the host, built from `dockerfile` with the build context `context` (paths in the checkout, which they may not leave), and built again when the hash of its inputs differs from the image's label `sima-demo.inputs`: the Dockerfile, `inputs` (files and folders; `skip` names are left out of folders) and `build_args` but those `unhashed_args` names (each must be one of them: a number of parallel jobs, say, which is passed to the build but changing it alone builds nothing again). `tag` and `build_args` may be functions of the context. `progress` (a regex) prints the build's output lines it matches as they come (BuildKit's steps: `progress=r"^#\d+ \["`); one that is not a regex is refused when the step is made. `step.wanted(ctx)` is the hash the image's label must carry (StepFailed when the checkout lacks an input). The context's contents count only through `inputs`, so they must cover everything the Dockerfile copies. A step of the host; without Docker it fails with exit 6. Build arguments show in `ps` and in setup.log: settings, never secrets. `up` only checks it unless `in_up="fix"`. `docker.save_image(ctx, step, path)` and `docker.load_image(ctx, step, path)` carry the image to a machine that cannot build it (below). |

`docker.save_image(ctx, step, path)` writes the image of the `docker_image` step `step` to the
file `path` as a gzip-compressed `docker save`, when the host's image is as this checkout builds it
(else it fails with `run ./demo.py setup --only <step> first`). `docker save`'s output is
compressed as it comes into `<path>.partial`, a new file, which replaces `path` only once whole;
a failed save removes the partial file it made and leaves `path` as it was. A `<path>.partial`
that is there already (an earlier save's) is refused, never written or removed: remove it by
hand; one another program replaced during the save is neither moved over `path` nor removed. A
`path` in the checkout's `.demo` or in one of the demo's `host_folders` (where the library
deletes) is refused. `docker.load_image(ctx, step, path)` on the other machine, in a
checkout of the same commit, reads the label of the image in the file before it loads it, so an
image built from other inputs never replaces the tag (it fails with "check out the commit it was
saved from, or build it"); it then runs `docker load`, checks the loaded image's label again and
tags it as the step's `tag`. When the host's image is already as this checkout builds it, it loads
nothing. Both raise StepFailed and DockerUnavailable as the step does; a demo calls them from a
command of its own.

### A check or fix around a library step

`steps.wrapped(step, check=None, fix=None)` puts the demo's own check or fix around a step, a
ready-made one included. Each is a function of the context and `step`; None keeps the step's own.
It runs code before or after `step.check(ctx)` or `step.fix(ctx)`, or instead of it. A `fix` for a
step that only reports (`fixable` False, such as `pairing()`) is refused with `ValueError`, as
setup never fixes one:

```python
from pathlib import Path

from sima_demo import Problem, StepFailed
from sima_demo.steps import wrapped
from sima_demo.steps.debs import debs_installed
from sima_demo.steps.downloads import read_pins
from sima_demo.steps.trees import board_tree


def toolchain_missing(ctx):
    if (ctx.checkout / "toolchain" / "bin").is_dir():
        return None
    return Problem("the host has no toolchain: run ./bootstrap.sh", "Toolchain")


# A check before the step: its problem refuses the step's own check and fix.
def check_tree(ctx, step):
    return toolchain_missing(ctx) or step.check(ctx)


def fix_tree(ctx, step):
    if (problem := toolchain_missing(ctx)) is not None:
        raise StepFailed(problem.message)
    step.fix(ctx)


# A check after the step: what its own check does not look at.
def check_app(ctx, step):
    if (problem := step.check(ctx)) is not None:
        return problem
    if ctx.remote.run("test -x /opt/app/bin/app", check=False).returncode != 0:
        return Problem("/opt/app/bin/app is missing: run ./demo.py setup --only app", "App")
    return None


# A refusal in the fix: the step's own check, a fix that says what to do by hand.
def fix_app(ctx, step):
    if ctx.board.offline:
        raise StepFailed("the board is offline: install app on it by hand, then ./demo.py setup")
    step.fix(ctx)


pins = read_pins(Path(__file__).parent / "debs.txt")  # steps.downloads.read_pins
steps = [
    wrapped(board_tree("tools", "tools", "tools", readme="Tools"), check=check_tree, fix=fix_tree),
    wrapped(
        debs_installed("app", pins, packages={"app": "1.2"}, readme="App"),
        check=check_app,
        fix=fix_app,
    ),
]
```

The wrapper does not keep what its check found: its fix asks again and decides (above, it refuses
with the check's message). A check gives a `Problem` or None.

The wrapped step has `step`'s `name`, `readme`, `fixable`, `in_up`, `optional`, `role`,
`long_command` and `gate`, and `inner` is `step`. Whatever the library does by a step's kind it
does for the wrapped one as for `step`: a wrapped `board_tree` is still a board folder step (the
checks of meeting folders and of `depends_on` when the Demo is made, the refusal of a checkout seen
over nfs), a wrapped `checkout()` keeps its `setup --check` detail, a wrapped `insight` its status
line (also when it is given in `status_parts`), and `save_image` and `load_image` take a wrapped
`docker_image`. `steps.kind_of(step)` gives the step whose type says what a step is (a wrapped
one's innermost step): read a ready-made step's own attributes or methods (`wanted`, say) through
it. Steps may be wrapped more than once; the outer function gets the inner wrapped step.

An exception a function raises that the library does not know (a KeyError, say) fails the step
in one line, `the demo's check of tools: KeyError: 'rate'`. The errors the library knows pass as
they are (`StepFailed`, a failed board command, a board that does not answer, Docker not usable, an
`OSError`, a refused delete), so the wrapped step fails as the step itself does: setup reports
them as it does the step's own, and Docker not usable is still exit 6.

### Stamped outputs

A step of your own whose output depends on inputs builds it with the helpers of
`sima_demo.steps.stamp`, as `cmake_cross`, `page`, `board_tree`, `debs_unpacked`,
`tarballs_unpacked` and `colcon_build` do: the output records the hash of what it was built from in a stamp file, is up
to date when that equals the hash of the inputs now, and a fix builds the new output beside the
old one and swaps it in, so an interrupted build leaves the old output usable.

| Name | What it is |
|---|---|
| `inputs_hash({name: value})` | One sha256 over named inputs: a `str` as text, a `Path` as a file, a tree or a symlink's target, a list of `Path` as a file set. |
| `tree_hash(root, skip=("__pycache__",))` | A tree's hash: its paths, modes, contents and symlinks by target, without the `skip` names. |
| `hash_files(folder, paths)`, `sha256_of(path)` | A set of files' hash (paths relative to `folder`, missing files left out), one file's sha256. |
| `HostStamp(path)` | A stamp file on the host: `read()` (None when there is none), `write(value)` (atomic, by `write_replacing`), and `clear(ctx)`, which deletes the stamp and a partial file a cut-off write left (only inside `ctx.host_roots`, never through a symlink): call it in a fix before building, so a failed or killed build builds again. |
| `sima_demo.safety.write_replacing(path, data, mode=0o644)` | Writes `data` (bytes, or a binary stream read to its end) to the host file `path` whole: into `<path>.partial`, a new file (created with `mode` less the umask) that the write holds alone (an exclusive `flock`, until it is moved or removed), flushed to disk and moved over `path`, so a reader sees the old file or the new one. A failed write leaves `path` as it was, removes the partial file only if it is still the one this write holds, and raises its own error (a failed cleanup is a note on it). A partial file that is there already (one a killed write left: the kernel let go of its lock) is taken over when no other write holds it and it is a regular file of this user with no other hard link: emptied and written anew. One that another write holds is refused (`UnsafeDelete`: `another write to it is in progress`), so of two writes of one file at the same time the second fails and the first one finishes. A symlink at `path` or at its partial file is refused (`UnsafeDelete`, naming it), as is any other partial file (a folder, a hard-linked file, another user's). |
| `BoardStamp(ctx, path)` | A stamp file on the board, in a folder inside one of `ctx.board_roots` (not in the root itself): `read()`, `write(value)`, and `write_command(value)` and `remove_command()` for a board script that writes it itself. A write removes a stale partial file first and never writes through a symlink. |
| `swap_in(ctx, built, out)` | Puts `built`, made beside `out` on the host, in place of `out` by way of `<out>.old`, which is deleted after (only inside `ctx.host_roots`, never a symlink); a `<out>.old` an interrupted swap left is deleted first. An `out` whose `<out>.old` the host may not delete (outside `ctx.host_roots`, a symlink) is refused (`UnsafeDelete`) before anything moves, also on a first swap. |
| `leftover_old(ctx, out)`, `remove_leftover_old(ctx, out)` | For a step that builds `out` with `swap_in`: a swap stopped after `out` was in place leaves `<out>.old`, a whole copy of the old output. While `out` is current, its check returns `leftover_old`'s message as its problem (`a leftover data/record.old from an interrupted setup (2048 MB)`; None when there is none), and its fix calls `remove_leftover_old`, which deletes only `<out>.old` (only inside `ctx.host_roots`, never a symlink: `UnsafeDelete` otherwise) and leaves `out` as it is. |
| `board_swap_command(ctx, new, out)` | The board command that does the same on the board, inside one of `ctx.board_roots`. |

`ctx.step_stamp(name)` is the stamp the demo's step `name` last wrote on the context's board (None
when the board has none; `ValueError` for a name the demo has no step of), for a step that puts
another step's stamp into its own inputs.

For a Docker image of your own, `sima_demo.host_parts.image_label(ctx, image, label)` is the value
of an image's label on the host (`""` when it has no such label, None when the host does not have
the image), as `docker_image` reads its stamp.

### Insight's source and its codec

`source(1, codecs=("h264", "h265"))` also refuses a stream in another codec: `setup` says
`Insight's source src1 is mjpeg video: the demo takes h264 or h265`, and `status` shows
`DOWN (src1 is mjpeg video, not h264 or h265)`. One question to Insight serves each check and each
status. A codec Insight does not give (or gives in another shape) is `unknown`.

A demo that needs the codec itself (to put it in the app's environment, say) asks the same way:

- `insight_slot(ctx, n)` is Insight's entry for source `src<n>` (a dict), `{}` when Insight has no
  such source, `None` when it does not answer with a list of slots.
- `slot_codec(slot)` is that entry's codec, its publisher's else its own: `"h264"`, `"h265"`, ...,
  or `"unknown"`. It takes `None` too.

### A C++ program

`cmake_cross("board/inference", "my-inference")` builds the CMake project in the checkout's
`board/inference` (its `CMakeLists.txt`) for the board and puts the program `my-inference` into the
checkout's `board/build/my-inference` (`build_dir`), where the app finds it on the board: straight
from the checkout (nfs) or in its copy. The step is named after the target, and its problems point
to your README's section "Build".

The build runs on the host, in the Neat SDK container: its login shell (`bash -l`) sets the cross
compiler and its flags (`CXX`, `CXXFLAGS`, `LDFLAGS`, `SYSROOT`, pkg-config's variables), which
CMake takes from the environment. Without `$CXX` the fix says so and builds nothing, so that no
program for the host ends up on the board. `toolchain="cmake/aarch64.cmake"` (a path in the
checkout) passes a toolchain file as `CMAKE_TOOLCHAIN_FILE` instead; it may name the compiler
itself.

setup builds again when a file in the source folder, the toolchain file, one of those variables
(`sima_demo.steps.cmake.BUILD_ENV`, `PATH` among them) or the compiler's `--version` output
(`$CXX`, else `aarch64-linux-gnu-g++`) changed. Not covered: the sysroot's contents (a changed
`SYSROOT` path is), and a compiler that only a toolchain file names. Every build configures a
fresh build tree in `.demo/cmake/trees/<target>` (CMake keeps the environment of its first
configure), with as many jobs as the host has CPUs, and replaces the program only once it is
built, so a failed build leaves the last one and builds again next time. The program is written
by `write_replacing` (through `<program>.partial`, with the built file's mode), so a symlink at
either name is refused, and a partial file a killed setup left is taken over. `build_dir` is a
folder of the checkout outside `.demo` and outside the source folder. The CMakeLists.txt leaves the
program's output folder to the step (no `RUNTIME_OUTPUT_DIRECTORY` of its own):

```cmake
cmake_minimum_required(VERSION 3.16)
project(my_inference CXX)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
find_package(Threads REQUIRED)
find_package(PkgConfig REQUIRED)
pkg_check_modules(DEPS REQUIRED IMPORTED_TARGET gstreamer-1.0 opencv4)
add_executable(my-inference main.cpp)
target_compile_options(my-inference PRIVATE -Wall -Wextra)  # your warning flags
target_link_libraries(my-inference PRIVATE PkgConfig::DEPS Threads::Threads sima_neat)
```

The Neat SDK also ships a CMake package: `find_package(SimaNeat REQUIRED CONFIG)` and
`target_link_libraries(my-inference PRIVATE SimaNeat::sima_neat)` in place of the pkg-config lines
(it needs `SYSROOT`'s `usr/lib/aarch64-linux-gnu` on `CMAKE_PREFIX_PATH`; the SDK's troubleshooting
page has the snippet).

A demo without C++ leaves the step out and needs neither CMake nor the cross compiler.

## Settings

A demo declares settings with their defaults (`Demo(..., settings={"channel": "0"})`); their
keys are lower case letters, digits and `_`. Override one with `--set channel=3` (on `setup`,
`up` and `selftest`) or the environment variable `SIMA_DEMO_CHANNEL=3`, and read them in steps as
`ctx.settings["channel"]`. `up` records the settings it started the parts with; `down`, `status`
and `logs` use those.

A setting may say what it accepts, with `sima_demo.Setting`: `Setting("fast", choices=("fast",
"default"))`, `Setting("2", kind=int, min=1, max=4)` (`kind=float` too) or `Setting("x",
check=fn)`, where `fn(value)` returns what is wrong or `None`. A plain string stays allowed. A
value that fails is a usage error (exit 2) naming the key, the value and where it came from. A
default that fails its own check is a `ValueError` when the demo is built.

`Demo(removed={"fps": "use frame_rate"})` retires a setting: giving it anywhere is a usage error
with that text. A key that is neither a setting nor removed is a usage error naming the known
ones, whether it comes from the file, `SIMA_DEMO_<KEY>` or `--set`.

`Demo(check_settings=fn)` checks the settings together, which one `Setting` cannot (a value that
is only valid with another). `fn(settings)` gets the resolved settings (read only) and returns a
message, or `None` when they are fine; a message is a configuration error, exit 2, printed as
`the settings: <message>`. It runs in `setup`, `setup --check` and `up` (so also in `selftest`),
after the values are resolved; `down`, `status` and `logs` act on the record and do not run it. A
`fn` that raises fails with one line naming it (`the demo's check_settings: KeyError: 'x'`,
exit 1), not a traceback.

**`demo.local.toml`** in the checkout root holds the machine's own values. It is not committed:
add `demo.local.toml` to the demo's `.gitignore`.

```toml
setup = "pcie-card0-all"      # optional: this machine's default setup
[settings]
dataset = "/data/datasets/sample.tgz"

[camera]                      # any other table is the demo's own: ctx.local.tables["camera"]
name = "front"
```

Setting values may be text or numbers (they become text). The sources combine as follows, the
last one winning: the demo's defaults, `demo.local.toml`, the recorded values (while the demo is
up), `SIMA_DEMO_<KEY>`, `--set`.

Settings set with `--set` stay until `down`: a plain `./demo.py up` keeps the recorded ones, and
only a value given in that run (`--set` or `SIMA_DEMO_<KEY>`) overrides a recorded one, with a
restart when it differs. A `SIMA_DEMO_<KEY>` inherited from the shell counts as given in every
`up`, so it overrides a recorded value each time. An `up` after `down` starts from the defaults
and the values given in that run. When the copied checkout changed too, the restart message names
both. `setup` and `setup --check` work with the same settings as `up`: the recorded ones (while
the demo is up) and the values given in that run, else the defaults and those values.

The app does not get the settings by themselves: the demo's `env` passes the ones it needs
(`Demo(env=lambda ctx: {"DEMO_CHANNEL": ctx.settings["channel"]})`).

**Secrets go through none of these.** Settings are recorded in `.demo/up.json` in plain text.
The values of `env` (the demo's, a `Command`'s, a `Container`'s) are on the start's command line,
which the board's or the host's process list shows; a container's travel in the docker client's
environment rather than its arguments, but end up in the container's configuration, which
`docker inspect` shows. A `docker_image` step's build arguments show in `ps` and in setup.log.
`GH_TOKEN` (for a private release) comes from the environment only, is passed to tools on stdin or
in their environment, never on a command line, and is never logged.

## An HTTPS page

A page that needs a secure context in the browser (the microphone, the camera) is served over
HTTPS, usually with a certificate the demo makes itself for the board's address
(`ctx.board.address`): the ready-made step `tls.page_certificate()` does. `Demo(...,
page_port=8443, page_cert="tls/cert.pem")` tells the library: `ctx.page_url` is
`https://<board>:8443`, and `up` and `status` check the page's health against exactly that
certificate (and the board's address in it), not against the host's certificate authorities and
not without a check. A page that shows another certificate fails `up` and `status` with a message
(another app answers, or the certificate changed since `up`: `./demo.py down`, then `./demo.py
up`); a missing certificate file fails them too.

The app serves it with the base's `PageServer(..., ssl_context=...)` and the key beside the
certificate. In copy mode the checkout's `.demo` is not copied: a certificate and key the app
reads on the board then live in the checkout outside `.demo`, git-ignored.

```python
# demo.py
from sima_demo.steps.tls import page_certificate

demo = Demo(..., steps=[..., page_certificate()], page_port=8443, page_cert="tls/cert.pem")
```

```python
# board/my_app/__main__.py
from sima_demo_board.server import PageServer, page_tls

CHECKOUT = Path(__file__).resolve().parents[2]
server = PageServer(settings["port"], ..., ssl_context=page_tls(CHECKOUT / "tls" / "cert.pem"))
```

`page_tls(cert)` loads the certificate and the `key.pem` beside it, and ends the app with a
message saying that `./demo.py setup` makes them when they are missing. The demo's `.gitignore`
names `tls/`: the key is never committed.

## The board's data folder

`ctx.board_data_dir` is where a demo keeps big data on the board (models, voice files, a venv):
`/media/nvme` when a filesystem is mounted there (a DevKit with its NVMe drive), else the board
user's home (one with its eMMC only). It is probed once per context; a demo's steps and its `env`
put their own folder under it, such as `f"{ctx.board_data_dir}/my-demo"`.

## The app's environment

`up` starts the app as `<python> -u -m <app>` in the checkout's `board` folder on the board,
detached in a session of its own (every part starts so), with:

| Variable | What it is |
|---|---|
| `DEMO_INSTANCE` | `up`'s mark for this start; the page's health answers with it, and `down` finds the part's processes by it. |
| `DEMO_PART` | The part's name (`app`). |
| `DEMO_PORT` | The page's port (`page_port`), on the page's part only. |
| `DEMO_STATE_DIR` | The folder the part may write to; its log is `logs/<part>.log` there (the one before its last start `logs/<part>.log.1`). On a board the checkout's `.demo/app` (nfs) or the board folder's `state` (copy, none); for a host part the checkout's `.demo/host`. |
| `DEMO_SETUP` | The setup's name, empty without one. |
| `DEMO_HOST_ADDRESS` | This host's address as the part's board reaches it (`ctx.host_address`, below). Empty when it cannot be found; `up` then says so once, with what to do: `host_address` in the setup, or `CONTAINER_HOST_IP` in the pairing. |
| `DEMO_BOARD_<ROLE>_ADDRESS` | Each role's board address for data (`link_address`, else its address). |
| `PYTHONPATH` | The board-side base first, then what the board had (a `PythonApp` only). |
| what `env` returns | The demo's own, and a `Command`'s or `Container`'s own `env`: a name of letters, digits and `_`, none of the above and none starting with `DEMO_BOARD_` or `DEMO_HOST_`. |

The values are in the start's command line (a container's in the docker client's environment), so
`env` must not carry secrets.

What the app needs from the host comes from its address as the board reaches it,
`ctx.host_address`: Insight's offer URL `https://<host_address>:9900/api/channels/{channel}/offer`
or an RTSP source `rtsp://<host_address>:8554/src1`. On the board the SDK is paired with it is the
pairing's `CONTAINER_HOST_IP`; on any other board (or without that value) it is the address the
board sees this host's ssh connection come from (its `$SSH_CLIENT`).

These addresses (`ctx.host_address`, `DEMO_HOST_ADDRESS`, `DEMO_BOARD_<ROLE>_ADDRESS`,
`ctx.board.address`) may be IPv6 addresses, given as they are, without brackets (`2001:db8::7`,
`fe80::1%eth0`). A scope id names an interface of the machine that uses the address: the host's
`fe80::2%enp1s0` for a board means nothing on another board, so a board whose
`DEMO_BOARD_<ROLE>_ADDRESS` other boards use needs a `link_address` they can use as written (a
global or unique-local address). In a URL an IPv6 address goes in brackets:
`sima_demo.boards.url_host(address)` gives `[2001:db8::7]` and `[fe80::1%25eth0]` (the scope id's
`%` written `%25`), anything else as it is: `f"rtsp://{url_host(ctx.host_address)}:8554/src1"`.
`rsync_host(address)` gives the form before rsync's or scp's `:path`, `[fe80::1%eth0]`, and
`ctx.board.rsync_target` the board's `user@[fe80::1%eth0]`; `ctx.board.ssh_target`, for ssh, keeps
the address bare. `ctx.page_url` and the library's own checks already put the board's address in
brackets; a page with its own certificate is checked against the address without its scope id.
Browsers take no scope id in a URL, so a page you open in a browser needs a board address without
one.

## The board side

`sima_demo_board` is placed on the app's `PYTHONPATH` by `up`. A demo's board app builds on it:

```python
# board/my_app/__main__.py
import threading
from pathlib import Path

from sima_demo_board.server import PageServer
from sima_demo_board.settings import env_settings

# DEMO_PORT comes from up; DEMO_CHANNEL and DEMO_OFFER_URL from the demo's env.
settings = env_settings({"port": int, "channel": int, "offer_url": str})
state = {"ready": False}


def hello(request):
    return {"hello": "world"}  # JSON-able: answered with 200


server = PageServer(
    settings["port"],
    page_dir=Path(__file__).parents[2] / "ui" / "dist",
    offer_url=settings["offer_url"],  # Insight's, with {channel}
    config=lambda: {"channel": settings["channel"]},
    health=lambda: {"ready": state["ready"]},
    routes={("GET", "/api/hello"): hello},
).start()  # serves in the background
server.every(1.0, lambda: {"type": "stats"})  # published to every page that listens

state["ready"] = True  # once the first results are there
threading.Event().wait()  # or the app's own loop: the app ends when this returns
```

Built in: `GET /api/config`, `GET /api/health` (200 once `ready`; `up` waits for it, `status`
reads it; see "Saying what the app waits for" below), `GET /api/events` (server-sent events: what the app `publish`es or `every` ticks;
with `run_mark=True` a mark of the app's run first, see "A page that connects again" below),
`POST /api/offer?channel=N` (the page's WebRTC offer, relayed to Insight). Your `routes` map
`(method, path)` to a handler; a path ending in `/` matches everything under it. Handlers return a
JSON-able value, `(status, bytes, content type)` or `(status, bytes, content type, headers)`, or
raise `ApiError(status, code, message)`. Every answer carries `Cache-Control: no-cache`; a
`Cache-Control` in its `headers` (or in `request.stream(status, content type, headers)`'s)
replaces it, in any case (`{"Cache-Control": "no-store"}` for a picture the browser must not
keep), and any other header is added. Content-Type and Content-Length are the answer's own: given
as headers, they fail the request with a 500.
`PageServer` listens on every IPv4 and, where the board has IPv6, every IPv6 address of the board.
The board's Python environment is never modified: the base needs nothing installed.

The app's output is its log. `sima_demo_board.log.log(message)` prints a line with the time it was
written, `2026-12-28T10:15:03+01:00 loaded the detector`: the format of the line `up` writes at
each start of the log, of setup.log's, of a long board command's and of the GenAI worker's lines,
so one log reads in one format. `sima_demo_board.log.stamp()` is that time alone. Each time is in
the zone of the machine that wrote it: a line the host writes (setup.log, the header `up` writes
into the app's log) carries the host's, a line the board writes (the app's, a long command's
header) the board's, so two lines of one log may show different offsets for the same moment.

### A page that connects again

A browser's `EventSource` connects again by itself after a network blip, and the stream then
starts with the app's `initial_events` again. A page that keeps what they replay (a chat) needs to
know whether the app it talks to is still the one it had: an app that sets
`PageServer(..., run_mark=True)` sends every page that connects `{"type": "app", "run": "<mark>"}`
first, before its `initial_events`: the mark of this run of the app (`server.run`, 16 hex
digits, new each time the app starts). The same mark is a reconnect: what follows is what the
page already shows. Another mark means the app started again: the page drops what it kept before
it takes the replayed events.

```ts
events.addEventListener("message", (message) => {
  const event = JSON.parse(message.data);
  if (event.type === "app") {
    if (run !== null && run !== event.run) chat = [];  // the app started again
    run = event.run;
  }
});
```

`DEMO_INSTANCE` (the health's `instance`) is not that mark: an `up` that starts only the app again
keeps it. Without `run_mark` (the default) the server sends no mark, and the events are the app's
alone. An app that sends such an event itself (the open-vocabulary tracker's own `app` event, from
before the server could) moves over by dropping it from its `initial_events` and setting
`run_mark=True`; `server.run` gives it the mark where it needs it.

### Saying what the app waits for

While the app is not ready, its `health()` may carry `waiting`: one line of text saying what it
waits for. The server serves it as `waiting` only when the app sets it (the body has no `waiting` key otherwise). Whitespace is collapsed
and the text is cut to 120 characters; a `waiting` that is not text, or empty, counts as none, and
an `error` wins over it. `up` adds it to its 15-second line (`waiting for the first results
(loading Llama-3.2-3B (2 of 3 models))`) and `status` to the part's state (`STARTING (loading
Llama-3.2-3B (2 of 3 models))`). An app that sets no `waiting` behaves as before.

```python
state = {"ready": False, "waiting": "loading Llama-3.2-3B (2 of 3 models)"}
# PageServer(..., health=lambda: dict(state)); change state["waiting"] as loading goes on,
# set state["ready"] = True (and "waiting" to None) at the end
```

### Workers

A part of the app that must run in a process of its own (pyneat 0.6 cannot hold a GenAI model
and the app's own Neat models in one process) is a worker: `sima_demo_board.worker.Supervisor`
starts it from the app, follows how it is doing, starts it again when it ends, and stops it with
the app.

```python
import os
import sys

from sima_demo_board.worker import Supervisor, stop_all


def on_change(snapshot):  # at each change, from the supervisor's thread (`stopped`: see below)
    print(f"worker: {snapshot.state}", flush=True)  # the app's log
    server.publish({"type": "worker", "worker": snapshot.view()})


worker = Supervisor(
    "model worker", [sys.executable, "-u", "-m", "my_app.worker"], os.environ, on_change
).start()


def health():  # PageServer(..., health=health)
    snapshot = worker.snapshot()
    return {
        "ready": snapshot.state == "ready",
        "waiting": snapshot.waiting,  # what up and status show while it loads
        "worker": snapshot.view(),  # what worker_status reads
    }


stop.wait()  # the app's own stop: an event its SIGTERM handler sets
stop_all([worker])  # first, before the rest of the app's teardown
server.stop()
```

Call `stop_all(supervisors)` right after the app's stop signal, before any other teardown, with
every supervisor of the app. `./demo.py down` sends SIGTERM to the app and its workers at the same
moment, so each worker ends by itself; a supervisor that was not told the app stops yet takes
that for a crash (`restarting`) and starts the worker again, a model load during shutdown.
`stop_all` tells every supervisor first (`supervisor.request_stop()`, which does not wait), then
stops them in parallel (each `supervisor.stop()`: closes the worker's stdin, SIGTERM, SIGKILL
after `stop_timeout_s`) and returns once each is `stopped`, without a `detail`. Stopping the
supervisors one by one with `stop()` leaves that window open for all but the first. Each
supervisor's last `on_change`, `stopped`, comes from a `stop <name>` thread of `stop_all`'s, so
the `on_change` of different supervisors may run at the same time: an `on_change` that shares
state with another takes a lock. A stop that raises (a failing `on_change`) lets the others
finish; `stop_all` then raises the first error.

An app whose main thread does not wait on a stop event but runs a loop of its own (a video
pipeline whose signal handler only ends the loop, its teardown after) tells its supervisors in
the signal handler, which does not wait, and stops them once the loop has ended:

```python
def on_sigterm(signum, frame):
    pipeline.stop()  # ends the loop
    for supervisor in supervisors:
        supervisor.request_stop()


signal.signal(signal.SIGTERM, on_sigterm)
pipeline.run()  # returns once the loop has ended and the pipeline is torn down
stop_all(supervisors)
```

The worker writes JSON lines on the file descriptor in `DEMO_STATUS_FD`: `waiting` (what it does
while it starts, any number), `ready`, and `error` (why it is about to exit). Its stdout and stderr
are the app's, so its own output lands in the app's log.

```python
# board/my_app/worker.py
from sima_demo_board.worker import emit, status_pipe, stop_event

status, stop = status_pipe(), stop_event()  # stop: SIGTERM, SIGINT, SIGHUP, or stdin ended
emit(status, "waiting", message="loading the model")
...
emit(status, "ready")
stop.wait()
```

`worker.snapshot()` is a `WorkerSnapshot`: `state` (`starting`, `ready`, `restarting`, `failed`,
`stopped`), `detail` (why it is not ready: its error, or how it exited), `waiting` (its last
`waiting` line while it starts, else None: as the health's `waiting`, see [Saying what the app waits
for](#saying-what-the-app-waits-for)) and `restarts`; `view()` gives it as JSON-able data for the
app's health and events. A worker that ends, fails or cannot be started is started again after each
of `delays_s` (2, 5, 10 and 30 s) in turn, the last repeating; one that stayed ready for
`stable_after_s` (60 s) starts the waits over. Its stdin is a pipe the supervisor holds: it ends
when the app does, even when the app is killed, so a worker that watches it (`stop_event`) never
outlives the app.

`workers.worker_status(name, key)` in `demo.py` shows a worker in `./demo.py status`, from the
view the app's health holds under `key` (default: `name`): `OK` while it is ready, else
`FAILED (m: out of memory)`, `STARTING (loading m (1 of 2 models))` and the like, `DOWN` when the
page does not answer. Given `status_parts` replace the steps' own lines (Insight's, say): list
those too.

### A GenAI worker

`sima_demo_board.genai_worker` is a ready-made worker: pyneat's `GenAIServer` on 127.0.0.1 with
the LLiMa models a manifest names, each loaded from the board's llima store and warmed with a first
request. The manifest is JSON, the models in load order:

```json
{"models": [
  {"id": "Qwen3-VL-2B-Instruct-GPTQ-a16w4", "served": "qwen3-vl-2b", "kind": "chat"},
  {"id": "whisper-small-a16w8", "served": "whisper-small", "kind": "speech"}
]}
```

`id` is the model's llima id (its folder in the store), `served` the name GenAIServer serves it
under, `kind` `chat` (warmed with a short chat) or `speech` (warmed with a second of silence to
transcribe). An entry may hold fields of the demo's own (a label for the page, a licence): the
worker ignores them, and `genai_worker.load_manifest(path)` gives them as each `Model`'s `extra`.
A manifest that is not one fails with a ValueError naming what is wrong (a missing field, an
unknown kind, an id or served name twice).

```python
# demo.py
from sima_demo.steps.llima import llima_models, llima_store
from sima_demo.workers import worker_status

demo = Demo(
    ...,
    steps=[..., llima_models("models/manifest.json")],
    env=lambda ctx: {"DEMO_LLIMA_STORE": llima_store(ctx)},
    status_parts=[worker_status("models", "worker")],
    up_timeout_s=240,  # loading and warming models cold takes minutes
)
```

```python
# board/my_app/__main__.py
from sima_demo_board import genai_worker

manifest = Path(__file__).resolve().parents[2] / "models" / "manifest.json"
worker = genai_worker.supervisor(manifest, 8092, on_change).start()
# while worker.snapshot().state == "ready": http://127.0.0.1:8092/v1/chat/completions,
# /v1/audio/transcriptions
...
stop_all([worker])  # sima_demo_board.worker.stop_all, as soon as the app stops
```

`genai_worker.supervisor(manifest, port, on_change, name="model worker", env=os.environ,
**options)` is a `Supervisor` (not started) of `python -u -m sima_demo_board.genai_worker` in the
app's Python (which must import pyneat: the default, `~/pyneat/bin/python`, does), with the app's
environment (which has `DEMO_LLIMA_STORE`) and `DEMO_LLIMA_MANIFEST` and `DEMO_GENAI_PORT`;
`options` go to the Supervisor. While it loads, its `waiting` is `loading <served> (<n> of <count>
models)`, and each load's time goes to the app's log, as a line with the time it was written
(`sima_demo_board.log`). A model that fails to load or warm up (the
MLA's memory is full, say) ends the worker with an error naming the model; so do a missing
setting, a manifest that is not one and a Python without pyneat.

## Testing a step

`sima_demo.testing` lets a demo test its own steps without a board: a `FakeBoard` that records
every ssh command and answers from rules (`fake.on("text", stdout="...")`, `unreachable=True`),
`stub_executables` for host tools on a PATH of their own, a `FakeDocker` that plays the host's
`docker` (containers, images and their labels, builds with `build_output` on stderr, `save`,
`load -i` and `tag`;
`missing=True` for a host without it), and
`make_context` for a `Context` in a temporary checkout. No test talks to a real board or Docker
daemon. A call's `text`, which rules match and `fake.remote_commands` lists, is the command sent
to the board; for `ctx.remote.run_script` the script, which `call.script` gives too (None for
any other call).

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

A tool is tested with `make_tool_context(demo, checkout, *, settings=None, local=None, up=None,
context=None)`: a `ToolContext` with no `--setup`, `--board` or `--set` (`verb_args()` is empty),
the demo's settings and `settings` over them, `local` as `demo.local.toml`'s content, `is_up` true
when `up` (an `UpRecord`) is given, and `context()` returning `context` (a `make_context` context,
by default a new one on the fake board). Its `host` is that context's, so `say` and `warn` land in
`ctx.host.stdout` and `.stderr`. `demo.run(["TOOL", ...], host=ctx.host)` runs the whole command
line instead.

For a demo with `page_cert`, `make_context(..., fetch=...)` gets `fetch(url, cafile=<path>)`;
`make_context(..., docker=FakeDocker(...))` gives the host's docker, which the test reaches as
`ctx.host.runner.docker` (its `calls`, `containers`, `images`, `image_labels`).
`demo.run(["setup", "--check", "--board", "sima@192.0.2.10"], host=ctx.host)` runs a whole verb
against the fake; its output is in `ctx.host.stdout`. Host time in such a context moves only when
the code sleeps, so `up` and `down` reach their timeouts at once; deletes happen only inside the
checkout, and `ctx.host.remover.removed` lists them. For a demo without a board app, the
context's checkout gets a `demo.py` (what makes it the demo's for `demo.run`) when it has none.
The context's host does not run as root, so `give_to_board` changes nothing; after
`ctx.host.euid = lambda: 0` (and `fake.on("id -u", stdout="1000\n1000\n")`) it records what it
gives in `ctx.host.chown.given`, still without changing an owner.

## Development

```
uv sync
uv run ruff check
uv run ruff format --check
uv run pytest
uv run --python 3.13 pytest tests/board
```
