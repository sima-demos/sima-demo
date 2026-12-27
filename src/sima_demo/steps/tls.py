"""A ready-made step for a page served over HTTPS (`Demo(page_cert=...)`): its certificate, at
`page_cert`, and its key beside it (`key.pem`), self-signed by setup with the host's openssl for
the board's address. The browser asks once to trust it; the page is then a secure context (the
microphone and the camera need one). The board app serves them with
`sima_demo_board.server.page_tls`.

The files lie in the checkout, outside `.demo` (the board app reads them, and a copy leaves
`.demo` out): the demo's `.gitignore` names them, so no key is ever committed.
"""

from __future__ import annotations

import ipaddress
import os
import posixpath
import re
import shlex
from collections.abc import Sequence
from typing import TYPE_CHECKING

from sima_demo.boards import without_scope_id
from sima_demo.safety import PARTIAL
from sima_demo.steps import Problem, Step, kind_of, own_identity
from sima_demo_board.server import KEY_FILE

if TYPE_CHECKING:
    from sima_demo.context import Context
    from sima_demo.parts import Page

VALID_DAYS = 825  # the most Apple's platforms accept for a TLS server certificate


def _ip(address: str) -> ipaddress.IPv4Address | ipaddress.IPv6Address | None:
    """`address` as an IP address as a certificate names it (without its scope id), None for a
    host name."""
    try:
        return ipaddress.ip_address(without_scope_id(address))
    except ValueError:
        return None


def san_entry(address: str) -> str:
    """The certificate's name for the board, as openssl's subjectAltName takes it."""
    ip = _ip(address)
    return f"DNS:{address}" if ip is None else f"IP:{ip}"


def names_address(san: str, address: str) -> bool:
    """Whether openssl's subjectAltName text (`IP Address:10.0.0.2, DNS:board`) names `address`,
    each name compared whole: a certificate for 10.42.0.20 is not one for 10.42.0.2."""
    wanted = _ip(address)
    for name in re.split(r"[,\n]", san):
        kind, _, value = name.strip().partition(":")
        if kind == "IP Address" and wanted is not None:
            if _ip(value.strip()) == wanted:
                return True
        elif kind == "DNS" and wanted is None and value.strip().lower() == address.lower():
            return True
    return False


class _PageCertificate:
    name = "tls"
    readme = "Page"
    fixable = True

    def __init__(self, name: str | None, readme: str | None):
        self.name, self.readme = own_identity(self.name, self.readme, name, readme)

    def _paths(self, ctx: Context) -> tuple[str, str]:
        """The certificate's and the key's paths in the checkout."""
        cert = ctx.demo.page_cert
        return cert, posixpath.join(posixpath.dirname(cert), KEY_FILE)

    def check(self, ctx: Context) -> Problem | None:
        cert, key = self._paths(ctx)
        if not ((ctx.checkout / cert).is_file() and (ctx.checkout / key).is_file()):
            return Problem(f"no certificate for the page at {cert}", self.readme)
        shown = ctx.host.runner(
            ["openssl", "x509", "-noout", "-ext", "subjectAltName", "-in", str(ctx.checkout / cert)]
        )
        if shown.returncode == 127:
            return Problem("openssl is missing on this host", self.readme)
        address = ctx.board.address
        if shown.returncode != 0 or not names_address(shown.stdout, address):
            return Problem(
                f"the page's certificate is not for {address} (the board's address changed "
                "since setup)",
                self.readme,
            )
        if ctx.mode == "nfs":  # a copy is the board user's own; over nfs, the key keeps its owner
            board_key = f"{ctx.board_dir}/{key}"
            if ctx.remote.run(f"test -r {shlex.quote(board_key)}", check=False).returncode != 0:
                return Problem(f"the board cannot read the page's key ({board_key})", self.readme)
        return None

    def fix(self, ctx: Context) -> None:
        cert, key = self._paths(ctx)
        folder = (ctx.checkout / cert).parent
        folder.mkdir(parents=True, exist_ok=True)
        # The step's own two partial files, beside the files they become (`check_page_certificate`
        # keeps them apart from the certificate's own name): removed when the fix fails.
        new_key = folder / f"{KEY_FILE}{PARTIAL}"
        new_cert = folder / f"{posixpath.basename(cert)}{PARTIAL}"
        try:
            ctx.run_logged(
                ["openssl", "req", "-x509", "-newkey", "ec", "-pkeyopt", "ec_paramgen_curve:P-256"]
                + ["-nodes", "-days", str(VALID_DAYS), "-subj", f"/CN={ctx.demo.name}"]
                + ["-addext", f"subjectAltName={san_entry(ctx.board.address)}"]
                + ["-keyout", str(new_key), "-out", str(new_cert)]
            )
            new_key.chmod(0o600)
            new_cert.chmod(0o644)
            os.replace(new_key, ctx.checkout / key)
            os.replace(new_cert, ctx.checkout / cert)
        except BaseException:
            for partial in (new_key, new_cert):
                partial.unlink(missing_ok=True)
            raise
        # The board's user reads them over nfs: root's are not its own (nothing changes
        # otherwise). The files only: the folder stays root's, who writes the next ones there.
        ctx.give_to_board(key, cert)


def page_certificate(*, name: str | None = None, readme: str | None = None):
    """The page's certificate (the demo's `page_cert`) and its key beside it (`key.pem`), for
    the board's address: made by setup, and again when the board's address changed. Over nfs,
    the board's user must be able to read the key. A Demo with this step but no `page_cert`, or
    one named `key.pem` or ending in `.partial`, is refused when it is made. `name` and `readme`
    (default `tls` and `Page`) name the step and the README section its problems point to."""
    return _PageCertificate(name, readme)


def check_page_certificate(steps: Sequence[Step], page: Page | None) -> None:
    """ValueError when a `page_certificate` step is among `steps` but the demo's page has no
    certificate, or one whose name is the key's (`key.pem`) or one of the step's partial files'
    (`.partial`)."""
    if not any(isinstance(kind_of(step), _PageCertificate) for step in steps):
        return
    if page is None or page.cert is None:
        raise ValueError(
            "page_certificate makes the page's page_cert: give the demo one "
            '(Demo(..., page_cert="tls/cert.pem"))'
        )
    name = posixpath.basename(page.cert)
    if name == KEY_FILE or name.endswith(PARTIAL):
        raise ValueError(
            f"page_certificate puts the key beside the page's page_cert as {KEY_FILE}, and writes "
            f"both through {PARTIAL} files: page_cert {page.cert!r} is named as one of them"
        )
