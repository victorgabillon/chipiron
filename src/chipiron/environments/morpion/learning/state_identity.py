"""Native compact D4 identity and stable membership shared before/after sampling."""

import hashlib
import json
from typing import TYPE_CHECKING, Any

from atomheart.games.morpion.canonical import canonical_move_set_tag
from atomheart.games.morpion.checkpoints import (
    _COMPACT_CODE_TO_VARIANT,
    _decode_move_code,
)

POLICY = "canonical_state_sha256_v1"

if TYPE_CHECKING:
    from collections.abc import Iterable

    from atomheart.games.morpion.canonical import Move


def canonical_key(payload: Any) -> str:
    """Match native rooted D4 identity from an authenticated compact reference."""
    variant, codes = payload
    return canonical_moves_key(
        _COMPACT_CODE_TO_VARIANT[variant].value,
        frozenset(_decode_move_code(c) for c in codes),
    )


def canonical_moves_key(variant: str, moves: Iterable[Move]) -> str:
    """Use the same rooted identity for reached-state geometry and compact anchors."""
    tag = canonical_move_set_tag(frozenset(moves))
    encoded = json.dumps([variant, tag], separators=(",", ":"))
    return hashlib.sha256(encoded.encode()).hexdigest()


def is_validation_identity(identity: str, *, fraction: float, seed: int) -> bool:
    """Share the unchanged canonical membership rule with preselection."""
    bucket = hashlib.sha256(f"{POLICY}:{seed}:{identity}".encode()).digest()
    return int.from_bytes(bucket, "big") < int(fraction * 2**256)
