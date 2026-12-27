"""Ready-made steps for the demo's models: one package from SiMa's Model Browser, or the packages
a manifest pins (name, size, sha256) from a release of the demo's GitHub repository or from a
commit of a Hugging Face model or dataset repository. From Hugging Face, the files may also come
from the demo's own list (`ModelFile`s, which may lie in folders), read from a manifest of its own
format.

Downloads go to the checkout's `.demo/download`, which is made fresh for each fix and deleted
after it (through the guarded delete); a package moves into place only once it is complete.
"""

from __future__ import annotations

import json
import os
import posixpath
import re
import tarfile
import zipfile
from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

from sima_demo.context import demo_code
from sima_demo.steps import Problem, StepFailed, own_identity
from sima_demo.steps._files import (
    SHA256,
    checkout_file,
    fresh_folder,
    public_download,
    refuse_nested,
    sha256_of,
)

if TYPE_CHECKING:
    from sima_demo.context import Context

NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")  # a model id, variant, tag or package name
REPO = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*/[A-Za-z0-9][A-Za-z0-9_.-]*")
COMMIT = re.compile(r"[0-9a-f]{40}")  # a full git commit id
DOWNLOAD = "download"  # in the checkout's .demo
# The kinds of Hugging Face repository (each is the noun the messages use), and where each kind's
# files are on huggingface.co: a model repository's at the root, a dataset repository's below
# /datasets.
HF_KINDS = {"model": "", "dataset": "datasets/"}


def _name(value: str, what: str) -> str:
    if not isinstance(value, str) or not NAME.fullmatch(value):
        raise ValueError(f"{value!r} is not a {what}")
    return value


def _repo(value: str, what: str) -> str:
    if not isinstance(value, str) or not REPO.fullmatch(value):
        raise ValueError(f"{value!r} is not a {what} (owner/name)")
    return value


def download_folder(ctx: Context) -> AbstractContextManager[Path]:
    """A fresh, empty `.demo/download` for the block, deleted after it whatever happens."""
    return fresh_folder(ctx, DOWNLOAD)


# --- the Model Browser ----------------------------------------------------------------------------


def _is_package(path: Path) -> bool:
    """`path` is a whole gzip-compressed tar archive (every member can be read)."""
    if not path.is_file():
        return False
    try:
        with tarfile.open(path, "r:gz") as archive:
            for _ in archive:
                pass
    except (OSError, EOFError, tarfile.TarError):
        return False
    return True


def _sima_cli_error(stdout: str) -> str | None:
    """The message of sima-cli's JSON error answer, if that is what it printed."""
    try:
        error = json.loads(stdout).get("error")
    except (ValueError, AttributeError):
        return None
    message = error.get("message") if isinstance(error, dict) else None
    return " ".join(message.split()) if isinstance(message, str) else None


class _ModelBrowser:
    name = "model"
    readme = "Models"
    fixable = True

    def __init__(
        self, model_id: str, variant: str, file: str, name: str | None, readme: str | None
    ):
        self.name, self.readme = own_identity(self.name, self.readme, name, readme)
        self.model_id = _name(model_id, "model id")
        self.variant = _name(variant, "model variant")
        self.file = checkout_file(file, "model file")

    def check(self, ctx: Context) -> Problem | None:
        if _is_package(ctx.checkout / self.file):
            return None
        return Problem(f"{self.file} is missing", self.readme)

    def fix(self, ctx: Context) -> None:
        target = ctx.checkout / self.file
        package = target.name
        with download_folder(ctx) as download:
            ctx.say(f"  downloading {self.model_id} {self.variant} from the Model Browser")
            argv = ["sima-cli", "models", "download", "--id", self.model_id]
            argv += ["--variant", self.variant, "-o", ".", "--json"]
            result = ctx.run_logged(argv, cwd=download, check=False)
            if result.returncode != 0:
                why = _sima_cli_error(result.stdout) or f"exit status {result.returncode}"
                raise StepFailed(
                    f"sima-cli could not download {self.model_id} {self.variant}: {why}"
                )
            archive = self._archive(result.stdout, download)
            # The archive holds the package and its licence (licenses/LICENSE); extractall keeps
            # every member inside `unpacked`.
            unpacked = download / "unpacked"
            try:
                with zipfile.ZipFile(archive) as files:
                    files.extractall(unpacked)
            except zipfile.BadZipFile as error:
                raise StepFailed(
                    f"the Model Browser's {archive.name} is damaged: {error}"
                ) from None
            if not (unpacked / package).is_file():
                raise StepFailed(f"the Model Browser's {archive.name} has no {package}")
            target.parent.mkdir(parents=True, exist_ok=True)
            os.replace(unpacked / package, target)
            licence = unpacked / "licenses" / "LICENSE"
            if licence.is_file():
                os.replace(licence, target.parent / f"LICENSE.{self.model_id}")

    def _archive(self, stdout: str, download: Path) -> Path:
        """The zip sima-cli names in its JSON answer, when it is a file in `download`."""
        try:
            path = json.loads(stdout)["path"]
        except (ValueError, KeyError, TypeError):
            path = None
        if not isinstance(path, str):
            raise StepFailed(f"sima-cli did not say where it put the download: {stdout[:200]!r}")
        archive = (download / path).resolve()
        if not archive.is_relative_to(download.resolve()) or not archive.is_file():
            raise StepFailed(f"sima-cli's download {path!r} is not a file in the download folder")
        return archive


def model_browser(
    model_id: str,
    variant: str,
    file: str,
    *,
    name: str | None = None,
    readme: str | None = None,
):
    """The model package `file` (a path in the checkout, e.g. `models/<name>_mpk.tar.gz`) from the
    Model Browser's `model_id` `variant` (`sima-cli models download`), with its licence beside it
    as `LICENSE.<model_id>`. `name` and `readme` (default `model` and `Models`) name the step and
    the README section its problems point to."""
    return _ModelBrowser(model_id, variant, file, name, readme)


# --- a release ------------------------------------------------------------------------------------


@dataclass(frozen=True)
class ModelFile:
    """A model file a step pins: `path` relative to the folder it lands in (names of letters,
    digits, `.`, `_` and `-`, each starting with a letter or digit, joined by single `/`: no
    `..`, no absolute path), its size in bytes and its sha256. Anything else is a ValueError."""

    path: str
    size: int
    sha256: str

    def __post_init__(self):
        if not (
            isinstance(self.path, str) and all(NAME.fullmatch(p) for p in self.path.split("/"))
        ):
            raise ValueError(
                f"the model file {self.path!r} is not a relative path of names (letters, digits, "
                "'.', '_' and '-', each starting with a letter or digit) joined by '/'"
            )
        if isinstance(self.size, bool) or not isinstance(self.size, int) or self.size < 0:
            raise ValueError(
                f"the model file {self.path}'s size is a number of bytes, not {self.size!r}"
            )
        if not (isinstance(self.sha256, str) and SHA256.fullmatch(self.sha256)):
            raise ValueError(
                f"the model file {self.path}'s sha256 is 64 hex digits, not {self.sha256!r}"
            )

    def is_at(self, path: Path) -> bool:
        """`path` is this file: of its size and with its sha256."""
        return _pinned_at(path, self.size, self.sha256)


@dataclass(frozen=True)
class Package:
    """A line of a manifest `read_manifest` reads: a package beside the manifest."""

    name: str
    size: int
    sha256: str

    def is_at(self, path: Path) -> bool:
        """`path` is this package: of its size and with its sha256."""
        return _pinned_at(path, self.size, self.sha256)


def _pinned_at(path: Path, size: int, sha256: str) -> bool:
    """`path` is a file of `size` bytes with the sum `sha256`."""
    return path.is_file() and path.stat().st_size == size and sha256_of(path) == sha256


def read_manifest(path: Path) -> list[Package]:
    """The packages a manifest pins: one `name size sha256` per line, `#` starts a comment.
    Raises ValueError naming the line that is not one."""
    packages = []
    for number, line in enumerate(path.read_text().splitlines(), start=1):
        words = line.split("#", 1)[0].split()
        if not words:
            continue
        if (
            len(words) != 3
            or not NAME.fullmatch(words[0])
            or not words[1].isascii()
            or not words[1].isdigit()
            or not SHA256.fullmatch(words[2])
        ):
            raise ValueError(f"line {number}: {line.strip()!r} is not 'name size sha256'")
        packages.append(Package(words[0], int(words[1]), words[2]))
    return packages


Files = str | Callable[["Context"], Sequence[ModelFile]]  # a manifest, or the demo's own list


class _ManifestModels(ABC):
    """The files a manifest pins, beside it (or in `into`), or the files a function of the
    context gives, in `into`; a subclass says where they come from."""

    name = "models"
    readme = "Models"
    fixable = True
    kind = "model"  # what the files are, as messages call them ("model files"); a HF_KINDS key

    def __init__(
        self,
        manifest: Files,
        into: str | None = None,
        name: str | None = None,
        readme: str | None = None,
    ):
        self.name, self.readme = own_identity(self.name, self.readme, name, readme)
        if callable(manifest):
            if into is None:
                raise ValueError(
                    f"{self.kind} files a function gives need the folder they go into (into=)"
                )
            self.manifest: str | None = None
            self.listed = manifest
        else:
            self.manifest = checkout_file(manifest, "manifest")
        self.into = None if into is None else checkout_file(into, f"{self.kind} folder")

    @property
    def _list(self) -> str:
        """A function's list, as messages call it (after "the demo's")."""
        return f"list of {self.kind} files"

    @property
    def _pinned_by(self) -> str:
        return self.manifest if self.manifest is not None else f"the demo's {self._list}"

    def _files(self, ctx: Context) -> list[ModelFile]:
        """The files, each checked to land inside the folder: the manifest's (OSError,
        UnicodeDecodeError or ValueError when it cannot be read), or the function's (StepFailed
        naming it when it fails or gives anything but distinct ModelFiles, or one that is the folder
        of another)."""
        if self.manifest is not None:
            files = [
                ModelFile(package.name, package.size, package.sha256)
                for package in read_manifest(ctx.checkout / self.manifest)
            ]
        else:
            with demo_code(f"{self._list} ({self.name})"):
                files = list(self.listed(ctx))
                for file in files:
                    if not isinstance(file, ModelFile):
                        raise TypeError(f"{file!r} is not a ModelFile")
                if len({file.path for file in files}) != len(files):
                    raise ValueError("it names a file more than once")
                refuse_nested(file.path for file in files)
        folder = self._folder(ctx)
        real = Path(os.path.realpath(folder))
        for file in files:
            if not Path(os.path.realpath(folder / file.path)).is_relative_to(real):
                raise StepFailed(
                    f"the {self.kind} file {file.path} leads out of {self._folder_name} "
                    "(a symlink?)"
                )
        return files

    @property
    def _folder_name(self) -> str:
        return self.into if self.into is not None else posixpath.dirname(self.manifest) or "."

    def _folder(self, ctx: Context) -> Path:
        if self.into is not None:
            return ctx.checkout / self.into
        return (ctx.checkout / self.manifest).parent

    @abstractmethod
    def _source(self, ctx: Context) -> _Source:
        """Where the packages come from."""

    def check(self, ctx: Context) -> Problem | None:
        try:
            files = self._files(ctx)
        except FileNotFoundError:
            return Problem(
                f"{self.manifest} is missing: check out the whole repository", self.readme
            )
        except (OSError, UnicodeDecodeError, ValueError) as error:
            return Problem(f"{self.manifest} is damaged: {error}", self.readme)
        folder = self._folder(ctx)
        missing = [file.path for file in files if not file.is_at(folder / file.path)]
        if not missing:
            return None
        return Problem(
            f"missing or not as {self._pinned_by} pins it: {' '.join(missing)}", self.readme
        )

    def fix(self, ctx: Context) -> None:
        try:
            files = self._files(ctx)
        except (OSError, UnicodeDecodeError, ValueError) as error:
            raise StepFailed(f"{self.manifest} cannot be read: {error}") from None
        source = self._source(ctx)
        folder = self._folder(ctx)
        with download_folder(ctx) as download:
            for file in files:
                target = folder / file.path
                if file.is_at(target):
                    continue
                ctx.say(f"  downloading {file.path} ({file.size // 1_000_000} MB)")
                downloaded = download / file.path
                downloaded.parent.mkdir(parents=True, exist_ok=True)
                source.download(file.path, downloaded)
                if not file.is_at(downloaded):
                    raise StepFailed(f"{file.path} is not as {self._pinned_by} pins it")
                target.parent.mkdir(parents=True, exist_ok=True)
                os.replace(downloaded, target)


class _Source(Protocol):
    def download(self, name: str, out: Path) -> None:
        """Download the file `name` (a path in the source) to `out`; raises StepFailed or
        CommandFailed."""
        ...


class _ReleaseModels(_ManifestModels):
    def __init__(self, manifest: str, repo: str, tag: str, name: str | None, readme: str | None):
        # a release's assets lie flat
        super().__init__(checkout_file(manifest, "manifest"), None, name, readme)
        self.repo = _repo(repo, "GitHub repository")
        self.tag = _name(tag, "release tag")

    def _source(self, ctx: Context) -> _Source:
        token = ctx.host.environ.get("GH_TOKEN") or None
        if token is not None and not token.isprintable():
            raise StepFailed("GH_TOKEN contains a line break or another control character")
        return _Release(ctx, self.repo, self.tag, token, readme=self.readme)


class _Release:
    """Downloads from one release: through GitHub's API with the token while the repository is
    private (the token goes to curl on stdin, never on its command line), else from its public
    download URL."""

    API = "https://api.github.com"

    def __init__(self, ctx: Context, repo: str, tag: str, token: str | None, *, readme: str):
        self.ctx = ctx
        self.repo = repo
        self.tag = tag
        self.readme = readme
        self.header = None if token is None else f"Authorization: Bearer {token}\n".encode()
        self._assets: dict[str, str] | None = None

    def download(self, name: str, out: Path) -> None:
        try:
            self._download(name, out)
        except StepFailed as error:
            if self.header is None:
                raise StepFailed(
                    f"{error} (while {self.repo} is private, the download needs GH_TOKEN in the "
                    f"environment: README.md, Requirements: {self.readme})"
                ) from None
            raise

    def _download(self, name: str, out: Path) -> None:
        if self.header is None:
            url = f"https://github.com/{self.repo}/releases/download/{self.tag}/{name}"
            public_download(self.ctx, url, out)
            return
        url = self.assets().get(name)
        if url is None:
            raise StepFailed(f"the release {self.tag} of {self.repo} has no {name}")
        argv = ["curl", "-fsSL", "--max-time", "1800", "-H", "@-"]
        argv += ["-H", "Accept: application/octet-stream", "-o", str(out), url]
        self.ctx.run_logged(argv, input=self.header)

    def assets(self) -> dict[str, str]:
        """The release's assets by name: their API URLs (asked once)."""
        if self._assets is None:
            url = f"{self.API}/repos/{self.repo}/releases/tags/{self.tag}"
            # GitHub's answer is not logged (it says more about the account than setup needs):
            # only the assets' names are.
            answer = self.ctx.run_logged(
                ["curl", "-fsS", "--max-time", "60", "-H", "@-", url],
                input=self.header,
                log_stdout=False,
            )
            try:
                assets = json.loads(answer.stdout)["assets"]
                self._assets = {
                    asset["name"]: asset["url"]
                    for asset in assets
                    if isinstance(asset.get("url"), str) and asset["url"].startswith(f"{self.API}/")
                }
            except (ValueError, KeyError, TypeError, AttributeError):
                raise StepFailed(
                    f"GitHub's answer for the release {self.tag} of {self.repo} has no assets"
                ) from None
            self.ctx.log_setup(f"the release's assets: {' '.join(self._assets)}")
        return self._assets


def release_models(
    manifest: str, repo: str, tag: str, *, name: str | None = None, readme: str | None = None
):
    """The packages `manifest` (a path in the checkout, e.g. `models/manifest`) pins, beside it,
    from the release `tag` of the GitHub repository `repo` (`owner/name`). While the repository is
    private, the download needs GH_TOKEN in the environment. `name` and `readme` (default `models`
    and `Models`) name the step and the README section its problems point to: a demo with two
    model steps gives each its own."""
    return _ReleaseModels(manifest, repo, tag, name, readme)


class _HuggingFaceModels(_ManifestModels):
    def __init__(
        self,
        manifest: Files,
        repo: str,
        revision: str,
        into: str | None,
        kind: str,
        name: str | None,
        readme: str | None,
    ):
        if not isinstance(kind, str) or kind not in HF_KINDS:
            raise ValueError(
                f"{kind!r} is not a kind of Hugging Face repository "
                f"({' or '.join(repr(known) for known in HF_KINDS)})"
            )
        self.kind = kind
        super().__init__(manifest, into, name, readme)
        self.repo = _repo(repo, f"Hugging Face {kind} repository")
        if not isinstance(revision, str) or not COMMIT.fullmatch(revision):
            raise ValueError(f"{revision!r} is not a full commit id (40 lowercase hex digits)")
        self.revision = revision

    def _source(self, ctx: Context) -> _Source:
        return _HuggingFace(ctx, self.kind, self.repo, self.revision)


@dataclass(frozen=True)
class _HuggingFace:
    """Downloads from one commit of a public Hugging Face model or dataset repository."""

    ctx: Context
    kind: str  # a key of HF_KINDS
    repo: str
    revision: str

    def download(self, name: str, out: Path) -> None:
        url = f"https://huggingface.co/{HF_KINDS[self.kind]}{self.repo}/resolve/{self.revision}/{name}"
        try:
            public_download(self.ctx, url, out)
        except StepFailed as error:
            raise StepFailed(f"{name} from {self.repo} at {self.revision[:12]}: {error}") from None


def hf_models(
    manifest: Files,
    repo: str,
    revision: str,
    *,
    into: str | None = None,
    kind: str = "model",
    name: str | None = None,
    readme: str | None = None,
):
    """The model files from the commit `revision` (its full id) of the public Hugging Face
    repository `repo` (`owner/name`; a model repository, or with `kind="dataset"` a dataset
    repository), each at its path in the repository: those `manifest` pins
    (a path in the checkout, e.g. `models/manifest`), beside it or in the checkout's folder
    `into`; or those a function of the context gives (`manifest(ctx)`, a list of `ModelFile`s
    whose paths may hold folders: the demo reads a manifest of its own format), in `into`, which
    it then needs. A path that leads out of the folder (through a symlink) fails the step before
    anything is downloaded. `name` and `readme` (default `models` and `Models`) name the step and
    the README section its problems point to: a demo with two model steps gives each its own."""
    return _HuggingFaceModels(manifest, repo, revision, into, kind, name, readme)
