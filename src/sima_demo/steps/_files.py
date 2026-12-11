"""Files the ready-made steps check: paths inside the checkout and sha256 hashes."""

from __future__ import annotations

import hashlib
import re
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
