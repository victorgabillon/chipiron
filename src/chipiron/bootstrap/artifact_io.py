"""POSIX durability primitives shared by domain-owned bootstrap artifacts.

Callers own admission, schemas and acceptance. These functions only flush files
and directories and atomically replace a small JSON pointer.
"""

import json
import os
import tempfile
from pathlib import Path
from typing import Any

from .observation import count, observed


@observed("io.atomic_json", detail=False)
def atomic_json(path: Path, data: dict[str, Any]) -> None:
    """Commit a small journal or pointer only after flushing its complete payload."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", dir=path.parent, delete=False, encoding="utf-8"
    ) as handle:
        temporary = Path(handle.name)
        json.dump(data, handle, indent=2, sort_keys=True)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
        count("sync.file_calls")
    os.replace(temporary, path)
    directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


@observed("io.sync_checkpoint")
def sync_checkpoint(directory: Path) -> None:
    """Flush a complete checkpoint before committing the journal's restore pointer."""
    if directory.is_file():
        with directory.open("rb") as handle:
            os.fsync(handle.fileno())
            count("sync.file_calls")
        descriptor = os.open(directory.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(descriptor)
            count("sync.directory_calls")
        finally:
            os.close(descriptor)
        return
    for path in directory.rglob("*"):
        if path.is_file():
            with path.open("rb") as handle:
                os.fsync(handle.fileno())
                count("sync.file_calls")
    for path in [
        *sorted((p for p in directory.rglob("*") if p.is_dir()), reverse=True),
        directory,
        directory.parent,
    ]:
        descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(descriptor)
            count("sync.directory_calls")
        finally:
            os.close(descriptor)
