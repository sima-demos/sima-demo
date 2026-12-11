"""Files the ready-made steps check: paths inside the checkout and sha256 hashes."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Iterable
from pathlib import Path, PurePosixPath

SHA256 = re.compile(r"[0-9a-f]{64}")
CHUNK = 1 << 20


def checkout_file(path: str, what: str) -> str:
    """`path`, when it names a file inside the checkout: relative, without `..`."""
    parts = PurePosixPath(path).parts if isinstance(path, str) else ()
    if not parts or path.startswith("/") or ".." in parts or "\\" in path:
        raise ValueError(f"the {what} {path!r} is not a path inside the checkout")
    return path


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        while chunk := file.read(CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def hash_files(folder: Path, paths: Iterable[Path]) -> str:
    """One hash of the files' paths (inside `folder`) and contents; missing files are left out."""
    digest = hashlib.sha256()
    for path in sorted({path for path in paths if path.is_file()}):
        entry = f"{path.relative_to(folder).as_posix()}\0{sha256_of(path)}\n"
        digest.update(entry.encode("utf-8", errors="surrogateescape"))
    return digest.hexdigest()


def read_value(path: Path) -> str | None:
    """The one-line value (a hash) a step kept in `path`, None when there is none."""
    return path.read_text().strip() if path.is_file() else None


def write_value(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(value + "\n")
