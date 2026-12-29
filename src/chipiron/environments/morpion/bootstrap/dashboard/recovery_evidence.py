"""Authenticated failed-session credit observations, never recovery permission."""

import hashlib
import math
import re
from typing import TYPE_CHECKING, Any

from chipiron.environments.morpion.bootstrap import managed_sessions
from chipiron.environments.morpion.bootstrap.bootstrap_paths import (
    MorpionBootstrapPaths,
)
from chipiron.environments.morpion.bootstrap.config import bootstrap_config_from_dict
from chipiron.environments.morpion.bootstrap.generation_publication_io import (
    object_digest,
    require,
)
from chipiron.environments.morpion.bootstrap.run_state import _run_state_from_dict

from .formatting import object_mapping as mapping
from .performance_evidence import MAX_AUTHORITY_BYTES
from .performance_timeline import number
from .scientific_history import continuation_context

if TYPE_CHECKING:
    from .performance_evidence import EvidenceReader


def _snapshot(
    reader: EvidenceReader, config: dict[str, Any]
) -> tuple[str, dict[str, Any]]:
    """Fingerprint only named bounded metadata; reject a stale selected root."""
    managed = mapping(
        mapping(reader.authority.get("metadata")).get("managed_sessions_v1")
    )
    active = mapping(managed.get("active"))
    identifier = active.get("id")
    require(
        isinstance(identifier, str)
        and re.fullmatch(r"launch-[0-9]{1,32}", identifier) is not None,
        "No named active managed launch",
    )
    assert isinstance(identifier, str)
    session = identifier.removeprefix("launch-")
    names = (
        "run_state.json",
        "bootstrap_config.json",
        "pipeline/live_checkpoint_v1/live.json",
        "resource_monitor/usage.json",
        f"resource_monitor/decision_{session}.json",
        f"resource_monitor/session_{session}.json",
        f"resource_monitor/managed_v1/objects/{identifier}/record.json",
    )
    digests, values = {}, {}
    for name in names:
        path = reader.root / name
        require(
            path.resolve().is_relative_to(reader.root) and not path.is_symlink(),
            "Credit metadata escapes workspace",
        )
        with path.open("rb") as stream:
            raw = stream.read(MAX_AUTHORITY_BYTES + 1)
        require(len(raw) <= MAX_AUTHORITY_BYTES, "Oversized credit metadata")
        digest = hashlib.sha256(raw).hexdigest()
        value = reader.read(path, limit=MAX_AUTHORITY_BYTES, digest=digest)
        require(bool(value), "Missing or changing credit metadata")
        digests[name], values[name] = digest, value
    require(
        values["run_state.json"] == reader.authority
        and values["bootstrap_config.json"] == config,
        "Selected root or configuration changed",
    )
    return object_digest({"workspace": str(reader.root), "files": digests}), values[
        f"resource_monitor/session_{session}.json"
    ]


def load_recovery_credit(
    reader: EvidenceReader,
    config: dict[str, Any],
    *,
    previous: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Observe failed credit; reuse only this adapter's private session-state result.

    ``previous`` must be an unmodified successful result held by this dashboard,
    never an imported receipt. Every call revalidates sealed managed references.
    Only new evidence invokes the native termination proof and its process scan.
    A successful result records accounting, not cold restoration or launch approval.
    """
    try:
        key, receipt = _snapshot(reader, config)
        managed = mapping(
            mapping(reader.authority.get("metadata")).get("managed_sessions_v1")
        )
        if managed.get("live_continuation"):
            origin, _parent = continuation_context(reader)
            require(bool(origin), "Continuation ancestry unavailable")
        paths = MorpionBootstrapPaths.from_work_dir(reader.root)
        parsed_config = bootstrap_config_from_dict(config)
        state = _run_state_from_dict(reader.authority)
        data = managed_sessions.validate(paths, parsed_config, state)
        require(data is not None and data == managed, "Managed authority unavailable")
        assert data is not None
        reused = bool(
            previous
            and previous.get("status") == "authenticated"
            and previous.get("evidence_key") == key
        )
        if not reused:
            endpoint = managed_sessions.failed_live_endpoint(
                paths, parsed_config, state
            )
            require(
                endpoint["data"] == data
                and endpoint["close"]["consumed_seconds"]
                == receipt.get("budget_elapsed_seconds"),
                "Native accounting changed during authentication",
            )
        authorized = number(data.get("authorized_seconds"))
        consumed = number(receipt.get("budget_elapsed_seconds"))
        require(
            authorized is not None
            and consumed is not None
            and 0 <= consumed < authorized,
            "Remaining credit is unknown or exhausted",
        )
        assert authorized is not None and consumed is not None
        after, _receipt = _snapshot(reader, config)
        require(after == key, "Credit evidence changed during authentication")
    except (OSError, ValueError, TypeError, KeyError, RecursionError) as exc:
        return {
            "status": "unknown",
            "reason": str(exc),
            "remaining_seconds": None,
            "remaining_cap_seconds": None,
            "evidence_key": None,
        }
    return {
        "status": "authenticated",
        "reason": "Native failed-session accounting; not recovery or launch permission",
        "authorized_seconds": authorized,
        "consumed_seconds": consumed,
        "remaining_seconds": authorized - consumed,
        "remaining_cap_seconds": math.floor(authorized - consumed),
        "evidence_key": key,
        "reused": reused,
    }
