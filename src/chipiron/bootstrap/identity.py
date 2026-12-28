"""Canonical JSON identity shared by existing Bootstrap publications."""

import hashlib
import json


def object_digest(value: object) -> str:
    """Bind an explicit JSON identity without discarding any provenance fields."""
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()
