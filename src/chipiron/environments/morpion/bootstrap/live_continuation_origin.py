"""Explicit operational ancestry for an unchanged complete live checkpoint.

Historical Sources and origin events retain their original producers. Only new
work uses the reviewed target producer; ordinary resume remains exact-source.
"""

from typing import TYPE_CHECKING, Any

from .derived.provenance import inside
from .generation_publication_io import file_digest, object_digest, read_object, require

if TYPE_CHECKING:
    from .bootstrap_paths import MorpionBootstrapPaths
    from .run_state import MorpionBootstrapRunState

KEY = "live_continuation"
MANAGED = "managed_sessions_v1"
CONTRACT = "failed-live-checkpoint-continuation-v1"


def read_origin(
    paths: MorpionBootstrapPaths, state: MorpionBootstrapRunState
) -> dict[str, Any] | None:
    """Authenticate explicit ancestry without changing the saved scientific frame."""
    data = state.metadata.get(MANAGED, {})
    ref = data.get(KEY)
    if ref is None:
        return None
    require(
        isinstance(ref, dict) and set(ref) == {"path", "sha256"},
        "Malformed live continuation reference.",
    )
    path = inside(paths.work_dir, ref["path"])
    require(
        ref["path"].startswith("genesis/live-continuation/")
        and file_digest(path) == ref["sha256"],
        "Live continuation origin changed.",
    )
    origin = read_object(path)
    require(
        origin.get("contract") == CONTRACT
        and origin["target"] == str(paths.work_dir.resolve())
        and origin["enrollment"]["enrollment_id"] == data["enrollment_id"]
        and origin["enrollment"]["work_dir"] == origin["target"]
        and origin["config_hash"] == state.metadata["bootstrap_config_hash"],
        "Live continuation workspace/configuration differs.",
    )
    request = origin["request"]
    require(
        object_digest(request) == origin["request_sha256"],
        "Continuation request changed.",
    )
    require(
        origin["target"] == request["target"]
        and origin["target_producer"] == request["target_producer"]
        and origin["source_producer"] == request["source_producer"]
        and origin["credit"] == request["credit"],
        "Continuation request binding differs.",
    )
    credit = origin["credit"]
    require(
        isinstance(credit["remaining_seconds"], int)
        and not isinstance(credit["remaining_seconds"], bool)
        and 0 < credit["remaining_seconds"] <= 43200
        and isinstance(credit["authorized_seconds"], int)
        and not isinstance(credit["authorized_seconds"], bool)
        and 0
        <= credit["parent_consumed_seconds"]
        <= credit["charged_seconds"]
        == credit["authorized_seconds"] - credit["remaining_seconds"],
        "Continuation would renew or misattribute consumed credit.",
    )
    for ref in origin["evidence"]:
        require(
            file_digest(inside(paths.work_dir, ref["path"])) == ref["sha256"],
            "Continuation parent evidence changed.",
        )
    parent_root = path.parent / "parent"
    parent = read_object(parent_root / "run_state.json")
    config = read_object(parent_root / "bootstrap_config.json")
    endpoint = request["endpoint"]
    session = endpoint["native_session"]
    receipt = read_object(parent_root / f"resource_monitor/session_{session}.json")
    require(
        file_digest(parent_root / "run_state.json") == request["parent_root_sha256"]
        and parent["metadata"][MANAGED]["active"] == request["launch"]
        and config["metadata"][MANAGED] == origin["parent_capability"]
        and parent["metadata"][MANAGED]["authorized_seconds"]
        == credit["authorized_seconds"]
        and receipt["budget_elapsed_seconds"]
        == credit["parent_consumed_seconds"]
        == endpoint["consumed_seconds"]
        and receipt["reason"] == endpoint["reason"] == "persistent_worker_failed",
        "Continuation ancestry or credit differs from its failed parent.",
    )
    return origin


def effective_producer(
    paths: MorpionBootstrapPaths,
    state: MorpionBootstrapRunState,
    producer: dict[str, str],
) -> dict[str, str]:
    """Select reviewed code for new writes, never rewrite historical evidence."""
    origin = read_origin(paths, state)
    if origin is None:
        return producer
    before, after = origin["source_producer"], origin["target_producer"]
    require(
        {k: v for k, v in before.items() if k != "revision"}
        == {k: v for k, v in after.items() if k != "revision"}
        and producer["revision"] in {before["revision"], after["revision"]}
        and {k: v for k, v in producer.items() if k not in {"revision", "evaluator"}}
        == {k: v for k, v in before.items() if k not in {"revision", "evaluator"}},
        "Unsupported continuation producer or scientific identity.",
    )
    return {**producer, "revision": after["revision"]}
