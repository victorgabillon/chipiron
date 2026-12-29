"""Optional binary identity for metadata readers, independent of graph construction."""

import os
from pathlib import Path

from .generation_publication_io import artifact_digest, require


def native_extension() -> Path:
    """Require the operator's explicit existing bridge, without installing it."""
    value = os.environ.get("ANEMONE_NATIVE_EXTENSION")
    require(
        bool(value),
        "Rust search requires ANEMONE_NATIVE_EXTENSION pointing to its optional bridge.",
    )
    path = Path(value or "").resolve()
    require(path.is_file(), "The selected native Anemone bridge does not exist.")
    return path


def native_producer_fields() -> dict[str, str]:
    """Bind the actual optional binary and its explicit observation contract."""
    return {
        "search_backend": "rust",
        "native_bridge_sha256": artifact_digest(native_extension()),
        "native_search_contract": "morpion-native-bootstrap-2",
    }
