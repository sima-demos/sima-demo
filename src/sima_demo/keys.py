"""`--install-key-with-default-login`: put this machine's ssh key on a board with its factory login.

Every other ssh call of the library runs with `BatchMode=yes` and never uses a password. A board
that has never seen this machine's key (a customer's fresh DevKit) answers those with
"Permission denied", and `setup` stops at its first step. With the flag, the pairing step logs in
once with the DevKit's factory credentials and appends this machine's public key to the board
user's `authorized_keys`, as `ssh-copy-id` does; from then on the key alone is used.

The password reaches ssh through OpenSSH's `SSH_ASKPASS` (forced, so no terminal is needed and no
`sshpass` either): a two-line script in the checkout's `.demo` that prints it from the
environment, removed again at once. Neither the password nor its variable goes to setup.log.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING

from sima_demo.remote import INSTALL_KEY_FLAG as FLAG
from sima_demo.steps import StepFailed

if TYPE_CHECKING:
    from sima_demo.context import Context

FACTORY_USER = "sima"
FACTORY_PASSWORD = "edgeai"  # the DevKit's factory password for `sima`, as SiMa documents it
KEY_NAMES = ("id_ed25519", "id_ecdsa", "id_rsa")  # ssh's default keys, the first one found
NEW_KEY = "id_ed25519"
PASSWORD_VARIABLE = "SIMA_DEMO_FACTORY_PASSWORD"
ASKPASS = f"#!/bin/sh\nprintf '%s\\n' \"${PASSWORD_VARIABLE}\"\n"

# On the board: append the key from stdin to authorized_keys unless it is there already.
APPEND_KEY = (
    "umask 077 && mkdir -p ~/.ssh && key=$(cat) && touch ~/.ssh/authorized_keys && "
    '{ grep -qxF -- "$key" ~/.ssh/authorized_keys || '
    "printf '%s\\n' \"$key\" >>~/.ssh/authorized_keys; }"
)

# One password login: no key offered, one prompt, a board seen for the first time accepted (as a
# fresh pairing does) but one whose key changed refused.
LOGIN_OPTIONS = (
    "-T",
    "-o",
    "BatchMode=no",
    "-o",
    "PubkeyAuthentication=no",
    "-o",
    "PreferredAuthentications=password,keyboard-interactive",
    "-o",
    "NumberOfPasswordPrompts=1",
    "-o",
    "StrictHostKeyChecking=accept-new",
    "-o",
    "ConnectTimeout=8",
)


def public_key(ctx: Context) -> str:
    """This machine's public ssh key: the first of ssh's default keys in `~/.ssh` that has one,
    else a new ed25519 key without a passphrase, made with ssh-keygen."""
    folder = Path(ctx.host.home) / ".ssh"
    for name in KEY_NAMES:
        if (folder / name).is_file() and (folder / f"{name}.pub").is_file():
            return _read_public(folder / f"{name}.pub")
    if (folder / NEW_KEY).exists():
        raise StepFailed(
            f"{folder / NEW_KEY} has no public key next to it ({NEW_KEY}.pub): make it with "
            f"ssh-keygen -y -f {folder / NEW_KEY}"
        )
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    ctx.say(f"  making an ssh key for this machine ({folder / NEW_KEY})")
    ctx.run_logged(
        [
            "ssh-keygen",
            "-q",
            "-t",
            "ed25519",
            "-N",
            "",
            "-C",
            "sima-demo",
            "-f",
            str(folder / NEW_KEY),
        ]
    )
    return _read_public(folder / f"{NEW_KEY}.pub")


def _read_public(path: Path) -> str:
    try:
        lines = [line.strip() for line in path.read_text().splitlines() if line.strip()]
    except (OSError, UnicodeDecodeError) as error:
        raise StepFailed(f"cannot read the public key {path}: {error}") from None
    if len(lines) != 1 or not lines[0].startswith(("ssh-", "ecdsa-")):
        raise StepFailed(f"{path} is not one public ssh key")
    return lines[0]


def install_key(ctx: Context) -> None:
    """Log in to the context's board once with the factory credentials and append this machine's
    public key to the board user's `authorized_keys`. Only for the factory user; a login that
    fails (another password, a board that does not answer, a changed host key) is a StepFailed
    that says so."""
    board = ctx.board
    if board.user != FACTORY_USER:
        raise StepFailed(
            f"{FLAG} logs in as {FACTORY_USER}, the factory user, but the board's user is "
            f"{board.user}: install the key yourself (ssh-copy-id {board.ssh_target})"
        )
    key = public_key(ctx)
    ctx.host_state.mkdir(parents=True, exist_ok=True)
    folder = Path(tempfile.mkdtemp(prefix="askpass-", dir=ctx.host_state))
    try:
        script = folder / "askpass"
        script.write_text(ASKPASS)
        os.chmod(script, 0o700)
        result = ctx.run_logged(
            ["ssh", *LOGIN_OPTIONS, "-p", str(board.port), "--", board.ssh_target, APPEND_KEY],
            env={
                "SSH_ASKPASS": str(script),
                "SSH_ASKPASS_REQUIRE": "force",
                "DISPLAY": ctx.host.environ.get("DISPLAY") or ":0",
                PASSWORD_VARIABLE: FACTORY_PASSWORD,
            },
            input=f"{key}\n".encode(),
            check=False,
        )
    finally:
        ctx.delete_host_if_present(folder)  # the folder mkdtemp just made, the script in it
    if result.returncode != 0:
        lines = [line.strip() for line in result.stderr.splitlines() if line.strip()]
        why = lines[-1] if lines else f"exit status {result.returncode}"
        raise StepFailed(
            f"the factory login to {board.ssh_target} failed ({why}): its password may have "
            f"been changed; install the key yourself (ssh-copy-id {board.ssh_target})"
        )
    ctx.say(f"  installed this machine's ssh key on {board.ssh_target} with the factory login")
    ctx.remote.ask_again()
