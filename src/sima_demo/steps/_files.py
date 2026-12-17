"""Files the ready-made steps check and fetch: paths inside the checkout, sha256 hashes and
public downloads."""

from __future__ import annotations

import re
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING

from sima_demo.steps.stamp import hash_files, sha256_of  # noqa: F401  (their old home)

if TYPE_CHECKING:
    from sima_demo.context import Context

SHA256 = re.compile(r"[0-9a-f]{64}")


def checkout_file(path: str, what: str) -> str:
    """`path`, when it names a file inside the checkout: relative, without `..`."""
    parts = PurePosixPath(path).parts if isinstance(path, str) else ()
    if not parts or path.startswith("/") or ".." in parts or "\\" in path:
        raise ValueError(f"the {what} {path!r} is not a path inside the checkout")
    return path


def refuse_nested(paths: Iterable[str]) -> None:
    """Raise ValueError when a path of `paths` (relative, names joined by single `/`) is the
    folder of another: the two cannot both be files."""
    given = set(paths)
    for path in sorted(given):
        parts = path.split("/")
        for depth in range(1, len(parts)):
            if (folder := "/".join(parts[:depth])) in given:
                raise ValueError(f"{folder!r} is a file and the folder of {path!r} at once")


def public_download(ctx: Context, url: str, out: Path, *, max_size: int | None = None) -> None:
    """Download `url` to `out` on the host with curl, following redirects, the URL taken as it
    is (no globbing); no credentials. With `max_size`, curl stops at a file bigger than that
    many bytes."""
    limit = ["--max-filesize", str(max_size)] if max_size is not None else []
    ctx.run_logged(["curl", "-fsSL", "-g", "--max-time", "1800", *limit, "-o", str(out), url])


@contextmanager
def fresh_folder(ctx: Context, name: str) -> Iterator[Path]:
    """A fresh, empty folder `name` in the checkout's `.demo` for the block, deleted after it
    whatever happens (through the guarded delete)."""
    folder = ctx.host_state / name
    ctx.delete_host_if_present(folder)
    folder.mkdir(parents=True)
    try:
        yield folder
    finally:
        ctx.delete_host_if_present(folder)
