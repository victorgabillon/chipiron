"""Resolve an immutable result reference before any domain decoding or reuse."""

import hashlib
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path


class ResultIntegrityError(ValueError):
    """The published descriptor no longer matches the supplied reference."""


def read_verified_result[Result](
    path: Path,
    expected_sha256: str,
    *,
    decode: Callable[[bytes], Result],
) -> Result:
    """Verify a small descriptor, then decode those same bytes exactly once.

    Morpion uses this operation both before acceptance and during replay. The
    caller owns the reference's authority, safe path, locks and domain codec;
    an unaccepted reference is not promoted by reading it. Large payloads remain
    the codec's responsibility and are never materialized by this operation.
    """
    payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != expected_sha256:
        message = "Result descriptor changed."
        raise ResultIntegrityError(message)
    return decode(payload)
