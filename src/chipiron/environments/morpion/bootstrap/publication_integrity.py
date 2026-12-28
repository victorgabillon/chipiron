"""Leaf integrity and durability primitives shared by scientific publications."""

import hashlib
import json
import os
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from pathlib import Path


class GenerationPublicationError(ValueError):
    """Missing transaction evidence or a conflicting immutable artifact."""


def require(condition: bool, message: str) -> None:
    """Reject ambiguity before applying, acknowledging or deleting scientific data."""
    if not condition:
        raise GenerationPublicationError(message)


def read_object(path: Path) -> dict[str, Any]:
    """Read a required object without supplying transaction defaults."""
    value = json.loads(path.read_bytes())
    require(isinstance(value, dict), f"Expected transaction object: {path}")
    assert isinstance(value, dict)
    return value


def file_digest(path: Path) -> str:
    """Hash bytes with bounded RAM."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def sync_directory(path: Path) -> None:
    """Require local POSIX directory durability; never silently skip a failure."""
    descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def object_digest(value: object) -> str:
    """Bind an explicit JSON identity without discarding any provenance fields."""
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()
