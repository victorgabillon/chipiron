"""A result reference gates the domain codec, not just later deserialization."""

import hashlib
import json
from typing import TYPE_CHECKING

import pytest

from chipiron.bootstrap.result_reference import (
    ResultIntegrityError,
    read_verified_result,
)

if TYPE_CHECKING:
    from pathlib import Path


def test_codec_receives_the_verified_bytes_even_if_the_path_changes(
    tmp_path: Path,
) -> None:
    """The codec must not reopen an object replaced after its digest was checked."""
    path = tmp_path / "proposal.json"
    payload = b'{"result": "published"}'
    path.write_bytes(payload)
    calls: list[bytes] = []

    def decode(verified: bytes) -> str:
        calls.append(verified)
        path.write_bytes(b'{"result": "replacement"}')
        return str(json.loads(verified)["result"])

    assert (
        read_verified_result(path, hashlib.sha256(payload).hexdigest(), decode=decode)
        == "published"
    )
    assert calls == [payload]


@pytest.mark.parametrize("missing", [False, True])
def test_missing_or_changed_descriptor_never_enters_codec(
    tmp_path: Path, *, missing: bool
) -> None:
    """Absent or changed evidence must fail before any domain side effects."""
    path = tmp_path / "proposal.json"
    if not missing:
        path.write_bytes(b"not even valid JSON")

    def decode(_payload: bytes) -> None:
        pytest.fail("Unauthenticated descriptor reached the codec")

    with pytest.raises(FileNotFoundError if missing else ResultIntegrityError):
        read_verified_result(
            path, hashlib.sha256(b"published").hexdigest(), decode=decode
        )


def test_codec_failure_is_not_a_cache_miss(tmp_path: Path) -> None:
    """Matching bytes can still violate the game's contract; propagate its error."""
    path = tmp_path / "proposal.json"
    payload = b'{"recipe": "foreign"}'
    path.write_bytes(payload)
    error = ValueError("different game recipe")

    def decode(_payload: bytes) -> None:
        raise error

    with pytest.raises(ValueError) as caught:
        read_verified_result(path, hashlib.sha256(payload).hexdigest(), decode=decode)
    assert caught.value is error
