"""Bounded metadata reader shared by lifecycle previews and immutable fork origins."""

import hashlib
import importlib
import json
import os
import platform
from itertools import islice
from pathlib import Path
from typing import Any, cast

from .generation_publication_io import require

MAX_FILES = 65536


class Metadata:
    """Limit the whole preview, including source fingerprints and metadata joins."""

    def __init__(self) -> None:
        """Initialize the per-preview byte allowance."""
        self.remaining = 64 * 2**20

    def data(self, path: Path, maximum: int = 4 * 2**20) -> bytes:
        """Refuse symlinks/oversize inputs before reading bounded bytes."""
        require(path.is_file() and not path.is_symlink(), f"Missing metadata: {path}")
        size = path.stat().st_size
        require(
            size <= min(maximum, self.remaining), "Preview metadata budget exceeded."
        )
        with path.open("rb") as stream:
            data = stream.read(min(maximum, self.remaining) + 1)
        require(len(data) == size, "Metadata changed during preview.")
        self.remaining -= len(data)
        return data

    def read(self, path: Path) -> dict[str, Any]:
        """Read finite object metadata only."""
        value = json.loads(self.data(path), parse_constant=_invalid_constant)
        require(isinstance(value, dict), f"Expected metadata object: {path}")
        return cast("dict[str, Any]", value)

    def digest(self, path: Path) -> str:
        """Hash small metadata, never scientific payloads."""
        return hashlib.sha256(self.data(path)).hexdigest()


def _invalid_constant(value: str) -> None:
    require(False, f"Nonfinite JSON metadata: {value}")


def entries(path: Path, maximum: int = 2048) -> list[Path]:
    """Bound a metadata directory listing before traversal."""
    values = list(islice(path.iterdir(), maximum + 1))
    require(len(values) <= maximum, "Preview directory bound exceeded.")
    return values


def source_identity(
    producer: dict[str, Any],
    metadata: Metadata,
    *,
    changed_packages: frozenset[str] = frozenset(),
) -> dict[str, str]:
    """Use the native Python fingerprint format with explicit preview bounds."""
    import torch

    require(
        producer.get("python_version") == platform.python_version()
        and producer.get("torch_version") == str(torch.__version__),
        "Python/Torch runtime differs from the prepared workspace.",
    )
    actual = {}
    for name in ("chipiron", "anemone", "coral", "atomheart", "valanga", "parsley"):
        module = importlib.import_module(name)
        require(module.__file__ is not None, "Missing installed source origin.")
        assert module.__file__ is not None
        root = Path(module.__file__).parent
        digest = hashlib.sha256()
        count = 0
        for _directory, _, names in os.walk(root):
            for filename in names:
                if filename.endswith(".py"):
                    count += 1
                    require(count <= 4096, "Preview source membership bound exceeded.")
        # Membership was bounded before sorting; identical to package_fingerprint.
        for path in sorted(root.rglob("*.py")):
            digest.update(str(path.relative_to(root)).encode())
            digest.update(b"\0")
            digest.update(metadata.data(path))
        key = "revision" if name == "chipiron" else name + "_source_sha256"
        actual[key] = digest.hexdigest()
        require(
            name in changed_packages or producer.get(key) == actual[key],
            f"Installed {name} source differs.",
        )
    if producer.get("search_backend") == "rust":
        from .backend_selection import native_producer_fields

        native = native_producer_fields()
        require(
            all(producer.get(key) == value for key, value in native.items()),
            "Optional native bridge differs from the prepared workspace.",
        )
        actual.update(native)
    return actual


def regular_files(root: Path) -> list[Path]:
    """Bound traversal before hashing/copy; reject links and special files."""
    files: list[Path] = []
    pending = [root]
    visited = 0
    while pending:
        path = pending.pop()
        require(not path.is_symlink(), "Symlinked fork closure.")
        visited += 1
        require(visited <= MAX_FILES, "Fork file-count ceiling exceeded.")
        if path.is_dir():
            pending.extend(entries(path, MAX_FILES - visited))
        else:
            require(path.is_file(), "Nonregular fork input.")
            files.append(path)
    return sorted(files)
