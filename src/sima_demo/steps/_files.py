"""Files the ready-made steps check: paths inside the checkout and sha256 hashes."""

from __future__ import annotations

import re
from pathlib import PurePosixPath

from sima_demo.steps.stamp import hash_files, sha256_of  # noqa: F401  (their old home)

SHA256 = re.compile(r"[0-9a-f]{64}")


def checkout_file(path: str, what: str) -> str:
    """`path`, when it names a file inside the checkout: relative, without `..`."""
    parts = PurePosixPath(path).parts if isinstance(path, str) else ()
    if not parts or path.startswith("/") or ".." in parts or "\\" in path:
        raise ValueError(f"the {what} {path!r} is not a path inside the checkout")
    return path
