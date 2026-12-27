"""The `page_certificate` step (`sima_demo.steps.tls`): made with the host's real openssl for the
fake board's address, checked against it."""

import shutil
import subprocess
from pathlib import Path

import pytest

from sima_demo import Demo, StepFailed
from sima_demo.boards import Board
from sima_demo.steps.board import checkout
from sima_demo.steps.tls import names_address, page_certificate, san_entry
from sima_demo.testing import FakeBoard, make_context, stub_executables

needs_openssl = pytest.mark.skipif(shutil.which("openssl") is None, reason="needs openssl")


def make_demo(page_cert: str | None = "tls/cert.pem") -> Demo:
    return Demo(
        "voice-demo",
        "voice_app",
        steps=[checkout(), page_certificate()],
        page_port=8443,
        page_cert=page_cert,
    )


def context(tmp_path: Path, *, nfs: bool = True, board: Board | None = None, demo=None):
    """The demo's context on a fake board that sees the checkout over nfs (or not), its step and
    the fake."""
    fake = FakeBoard()
    if not nfs:
        fake.on("test -f ", returncode=1)
    demo = demo or make_demo()
    ctx = make_context(demo, tmp_path / "checkout", fake=fake, board=board)
    return demo.steps[1], ctx, fake


def san(cert: Path) -> str:
    return subprocess.run(
        ["openssl", "x509", "-noout", "-ext", "subjectAltName", "-in", str(cert)],
        capture_output=True,
        text=True,
        check=True,
    ).stdout


def subject(cert: Path) -> str:
    """The certificate's subject in RFC 2253 form (`CN=voice-demo`), which every OpenSSL prints
    the same way (its default form's spacing differs between versions)."""
    line = subprocess.run(
        ["openssl", "x509", "-noout", "-subject", "-nameopt", "RFC2253", "-in", str(cert)],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    return line.strip().removeprefix("subject=").strip()


@needs_openssl
def test_the_certificate_is_made_for_the_boards_address(tmp_path):
    step, ctx, _ = context(tmp_path, nfs=False)
    assert ctx.mode == "copy"
    assert step.check(ctx).message == "no certificate for the page at tls/cert.pem"
    assert step.check(ctx).readme == "Page"
    step.fix(ctx)
    folder = ctx.checkout / "tls"
    assert "IP Address:192.0.2.10" in san(folder / "cert.pem")
    assert subject(folder / "cert.pem") == "CN=voice-demo"  # the demo's name
    assert (folder / "key.pem").stat().st_mode & 0o777 == 0o600
    assert (folder / "cert.pem").stat().st_mode & 0o777 == 0o644
    assert sorted(path.name for path in folder.iterdir()) == ["cert.pem", "key.pem"]
    assert step.check(ctx) is None


@needs_openssl
def test_the_certificate_lies_where_page_cert_says_the_key_beside_it(tmp_path):
    step, ctx, _ = context(tmp_path, nfs=False, demo=make_demo("board/keys/page.pem"))
    step.fix(ctx)
    folder = ctx.checkout / "board" / "keys"
    assert sorted(path.name for path in folder.iterdir()) == ["key.pem", "page.pem"]
    assert step.check(ctx) is None


@needs_openssl
def test_a_certificate_for_another_address_is_made_again(tmp_path):
    step, ctx, _ = context(tmp_path, nfs=False, board=Board(host="192.0.2.1"))
    step.fix(ctx)
    step, other, _ = context(tmp_path, nfs=False, board=Board(host="192.0.2.10"))
    assert step.check(other).message == (
        "the page's certificate is not for 192.0.2.10 (the board's address changed since setup)"
    )
    step.fix(other)
    assert step.check(other) is None


@needs_openssl
def test_a_board_named_by_its_host_name_gets_a_dns_name(tmp_path):
    step, ctx, _ = context(tmp_path, nfs=False, board=Board(host="devkit.example"))
    step.fix(ctx)
    assert "DNS:devkit.example" in san(ctx.checkout / "tls" / "cert.pem")
    assert step.check(ctx) is None


@needs_openssl
def test_a_link_local_board_gets_its_address_without_the_scope_id(tmp_path):
    step, ctx, _ = context(tmp_path, nfs=False, board=Board(host="fe80::1%eth0"))
    step.fix(ctx)
    assert "IP Address:FE80:0:0:0:0:0:0:1" in san(ctx.checkout / "tls" / "cert.pem")
    assert step.check(ctx) is None


@needs_openssl
@pytest.mark.parametrize("nfs", [True, False])
def test_as_root_over_nfs_the_certificate_is_given_to_the_board_user(tmp_path, nfs):
    step, ctx, fake = context(tmp_path, nfs=nfs)
    ctx.host.euid = lambda: 0  # the SDK container
    fake.on("id -u", stdout="1000\n1000\n")
    step.fix(ctx)
    tls = ctx.checkout / "tls"
    given = [(str(tls / "key.pem"), 1000, 1000), (str(tls / "cert.pem"), 1000, 1000)]
    assert ctx.host.chown.given == (given if nfs else [])  # a copy is the board user's own


@needs_openssl
def test_over_nfs_the_board_must_read_the_key(tmp_path):
    step, ctx, fake = context(tmp_path)
    assert ctx.mode == "nfs"
    step.fix(ctx)
    key = f"{ctx.checkout}/tls/key.pem"
    fake.on(f"test -r {key}", returncode=1)
    assert step.check(ctx).message == f"the board cannot read the page's key ({key})"


def test_a_host_without_openssl_is_a_problem(tmp_path):
    step, ctx, _ = context(tmp_path, nfs=False)
    (ctx.checkout / "tls").mkdir()
    (ctx.checkout / "tls" / "cert.pem").write_text("x")
    (ctx.checkout / "tls" / "key.pem").write_text("x")
    ctx.host.runner.environ = {"PATH": str(tmp_path / "empty")}
    assert step.check(ctx).message == "openssl is missing on this host"


def test_a_demo_with_the_step_needs_its_page_cert():
    with pytest.raises(ValueError, match="page_certificate makes the page's page_cert"):
        make_demo(page_cert=None)


@pytest.mark.parametrize("page_cert", ["tls/key.pem", "key.pem", "tls/cert.pem.partial"])
def test_a_page_cert_named_as_the_key_or_a_partial_file_is_refused(page_cert):
    with pytest.raises(ValueError, match=f"page_cert '{page_cert}' is named as one of them"):
        make_demo(page_cert=page_cert)


# Writes what openssl was asked for, as openssl would begin to, and fails.
FAILING_OPENSSL = """#!/bin/sh
while [ $# -gt 0 ]; do
  case "$1" in -keyout|-out) echo half > "$2"; shift ;; esac
  shift
done
echo "openssl: out of entropy" >&2
exit 1
"""


def test_a_failed_openssl_leaves_no_partial_and_the_old_files_as_they_were(tmp_path):
    environ = stub_executables(tmp_path / "stub", {"openssl": FAILING_OPENSSL})
    demo = make_demo()
    ctx = make_context(demo, tmp_path / "checkout", environ=environ, fake=FakeBoard())
    folder = ctx.checkout / "tls"
    folder.mkdir()
    (folder / "cert.pem").write_text("old cert")
    (folder / "key.pem").write_text("old key")
    with pytest.raises(StepFailed, match="openssl failed with exit status 1: openssl: out of"):
        demo.steps[1].fix(ctx)
    assert sorted(path.name for path in folder.iterdir()) == ["cert.pem", "key.pem"]
    assert (folder / "cert.pem").read_text() == "old cert"
    assert (folder / "key.pem").read_text() == "old key"


@pytest.mark.parametrize(
    "address, entry",
    [
        ("192.0.2.10", "IP:192.0.2.10"),
        ("fd00::1", "IP:fd00::1"),
        ("fe80::1%eth0", "IP:fe80::1"),
        ("devkit.example", "DNS:devkit.example"),
    ],
)
def test_san_entry(address, entry):
    assert san_entry(address) == entry


SAN = "X509v3 Subject Alternative Name: \n    "  # how openssl starts the extension's text


@pytest.mark.parametrize(
    "san_text, address, names",
    [
        (SAN + "IP Address:10.42.0.20\n", "10.42.0.2", False),
        (SAN + "IP Address:10.42.0.2\n", "10.42.0.2", True),
        (SAN + "DNS:board, IP Address:10.42.0.2\n", "board", True),
        (SAN + "DNS:board.lab\n", "board", False),
        (SAN + "IP Address:FD00:0:0:0:0:0:0:1\n", "fd00::1", True),
        (SAN + "IP Address:FE80:0:0:0:0:0:0:1\n", "fe80::1%eth0", True),
        (SAN + "DNS:10.42.0.2\n", "10.42.0.2", False),
    ],
)
def test_names_are_compared_whole(san_text, address, names):
    assert names_address(san_text, address) is names
