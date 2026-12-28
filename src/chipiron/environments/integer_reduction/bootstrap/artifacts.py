"""Small Integer artifact codecs over production immutable publication primitives."""

import hashlib
import json
from typing import TYPE_CHECKING, Any, cast

from chipiron.bootstrap.bounded_contract import Ref, require
from chipiron.bootstrap.coordination import file_reference, publish_bytes
from chipiron.bootstrap.result_reference import read_verified_result

if TYPE_CHECKING:
    from pathlib import Path

MAX_BYTES = 1_048_576


def put_bytes(root: Path, payload: bytes, suffix: str) -> Ref:
    """Content-address a tiny model, population or evidence artifact."""
    digest = hashlib.sha256(payload).hexdigest()
    ref = Ref(f"objects/{digest}.{suffix}", digest, len(payload))
    return publish_bytes(root, ref, payload, max_bytes=MAX_BYTES)


def put_json(root: Path, value: object) -> Ref:
    """Publish finite canonical JSON using the same immutable byte owner."""
    return put_bytes(
        root,
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode(),
        "json",
    )


def read_bytes(root: Path, ref: Ref) -> bytes:
    """Validate size, containment and digest before decoding application data."""
    require(ref.bytes <= MAX_BYTES, "Integer artifact exceeds fixture bound.")
    path = root / ref.path
    require(file_reference(root, path) == ref, "Integer artifact changed.")
    return read_verified_result(path, ref.sha256, decode=lambda payload: payload)


def read_json(root: Path, ref: Ref) -> dict[str, Any]:
    """Decode only authenticated JSON objects."""
    value = json.loads(read_bytes(root, ref))
    require(isinstance(value, dict), "Expected Integer artifact object.")
    return cast("dict[str, Any]", value)
