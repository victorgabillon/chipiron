"""Small Bootstrap artifact codecs over production immutable publication primitives."""

import fcntl
import hashlib
import json
from contextlib import contextmanager
from contextvars import ContextVar
from typing import TYPE_CHECKING, Any, cast

from chipiron.bootstrap.bounded_contract import Ref, require
from chipiron.bootstrap.coordination import file_reference, publish_bytes
from chipiron.bootstrap.result_reference import read_verified_result

if TYPE_CHECKING:
    from collections.abc import Iterator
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
    require(ref.bytes <= MAX_BYTES, "Bootstrap artifact exceeds fixture bound.")
    path = root / ref.path
    require(file_reference(root, path) == ref, "Bootstrap artifact changed.")
    return read_verified_result(path, ref.sha256, decode=lambda payload: payload)


def read_json(root: Path, ref: Ref) -> dict[str, Any]:
    """Decode only authenticated JSON objects."""
    value = json.loads(read_bytes(root, ref))
    require(isinstance(value, dict), "Expected Bootstrap artifact object.")
    return cast("dict[str, Any]", value)


ROOT_NAME = "accepted.json"
_OWNED: ContextVar[Path | None] = ContextVar("compact_bootstrap_owner", default=None)


def is_owned(root: Path) -> bool:
    """Require the actual enclosing exclusive ordinary owner."""
    return _OWNED.get() == root.resolve()


def root_digest(root: Path) -> str | None:
    """Observe the sole accepted pointer; orphan artifacts cannot select state."""
    path = root / ROOT_NAME
    if not path.exists():
        return None
    return file_reference(root, path).sha256


@contextmanager
def ownership(root: Path) -> Iterator[None]:
    """Keep one ordinary process responsible for graph mutation and acceptance."""
    root.mkdir(parents=True, exist_ok=True)
    require(
        not any(p.is_symlink() for p in (root, *root.parents)), "Unsafe workspace path."
    )
    require(not (root / ".owner.lock").is_symlink(), "Symlinked owner lock.")
    with (root / ".owner.lock").open("a+") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        token = _OWNED.set(root.resolve())
        try:
            yield
        finally:
            _OWNED.reset(token)
            fcntl.flock(stream, fcntl.LOCK_UN)
