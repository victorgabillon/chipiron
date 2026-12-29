"""Leaf integrity and durability primitives shared by scientific publications."""

import hashlib
import json
import os
from typing import TYPE_CHECKING, Any

from .identity import object_digest as object_digest  # pylint: disable=useless-import-alias,unused-import
from .observation import count, hashed, observed

if TYPE_CHECKING:
    from pathlib import Path


class GenerationPublicationError(ValueError):
    """Missing transaction evidence or a conflicting immutable artifact."""


def require(condition: bool, message: str) -> None:
    """Reject ambiguity before applying, acknowledging or deleting scientific data."""
    if not condition:
        raise GenerationPublicationError(message)


@observed("io.json_read", detail=False)
def read_object(path: Path) -> dict[str, Any]:
    """Read a required object without supplying transaction defaults."""
    raw = path.read_bytes()
    count("json.logical_bytes", len(raw))
    value = json.loads(raw)
    require(isinstance(value, dict), f"Expected transaction object: {path}")
    assert isinstance(value, dict)
    return value


@observed("io.hash", detail=False)
def file_digest(path: Path) -> str:
    """Hash bytes with bounded RAM."""
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
        hashed(path, stream, digest)
        return digest


@observed("io.directory_sync", detail=False)
def sync_directory(path: Path) -> None:
    """Require local POSIX directory durability; never silently skip a failure."""
    descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)
