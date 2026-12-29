"""Explicit operational ancestry for an unchanged complete live checkpoint.

Historical Sources and origin events retain their original producers. Only new
work uses the reviewed target producer; ordinary resume remains exact-source.
"""

import math
from typing import TYPE_CHECKING, Any

from .derived.provenance import inside
from .generation_publication_io import file_digest, object_digest, read_object, require

if TYPE_CHECKING:
    from .bootstrap_paths import MorpionBootstrapPaths
    from .run_state import MorpionBootstrapRunState

KEY = "live_continuation"
MANAGED = "managed_sessions_v1"
CONTRACT = "failed-live-checkpoint-continuation-v1"


def confirmed_forced_shutdown(launch: dict[str, Any], receipt: dict[str, Any]) -> None:
    """Authenticate completed forced-stop accounting, never a last usage sample.

    This proves the charged endpoint, not a clean scientific checkpoint. The
    caller must additionally fence the former boot and restore only the cut.
    """
    decision = receipt["decision"]
    require(
        receipt["reason"] == decision["reason"] == "operator_SIGTERM"
        and receipt.get("shutdown_confirmed") is True
        and receipt.get("admission_closed") is True
        and receipt.get("forced_group_cleanup") is True
        and receipt.get("shutdown_grace_expired") is False
        and isinstance(receipt.get("supervisor_exit_code"), int)
        and not isinstance(receipt["supervisor_exit_code"], bool)
        and receipt["supervisor_exit_code"] in {-15, 143}
        and decision.get("worker_failures") == []
        and decision.get("control_failure") is None,
        "Forced shutdown lacks confirmed termination and accounting.",
    )
    values: list[Any] = [
        launch["started_monotonic_s"],
        launch["consumed_seconds"],
        decision["monotonic_s"],
        receipt.get("cleanup_confirmed_monotonic_s"),
        receipt.get("elapsed_seconds"),
        receipt["budget_elapsed_seconds"],
    ]
    require(
        all(
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and math.isfinite(value)
            and value >= 0
            for value in values
        ),
        "Forced shutdown accounting is incomplete or non-finite.",
    )
    started, consumed, decisive, stopped, elapsed, charged = values
    require(
        started <= decisive <= stopped
        and math.isclose(elapsed, stopped - started, rel_tol=0, abs_tol=1e-5)
        and math.isclose(charged, consumed + elapsed, rel_tol=0, abs_tol=1e-7),
        "Forced shutdown cleanup/cumulative clocks differ.",
    )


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
    recovery = endpoint.get("reboot_recovery")
    if recovery is not None:
        launch_path = (
            parent_root
            / "resource_monitor/managed_v1/objects"
            / request["launch"]["id"]
            / "record.json"
        )
        launch = read_object(launch_path)
        require(
            object_digest(launch) == request["launch"]["sha256"]
            and recovery["prior_boot"] == launch["owner"]["boot"]
            and recovery["recovery_boot"] != recovery["prior_boot"],
            "Forced-shutdown recovery boot/launch binding differs.",
        )
        confirmed_forced_shutdown(launch, receipt)
    require(
        file_digest(parent_root / "run_state.json") == request["parent_root_sha256"]
        and parent["metadata"][MANAGED]["active"] == request["launch"]
        and config["metadata"][MANAGED] == origin["parent_capability"]
        and parent["metadata"][MANAGED]["authorized_seconds"]
        == credit["authorized_seconds"]
        and receipt["budget_elapsed_seconds"]
        == credit["parent_consumed_seconds"]
        == endpoint["consumed_seconds"]
        and receipt["reason"]
        == endpoint["reason"]
        == ("persistent_worker_failed" if recovery is None else "operator_SIGTERM"),
        "Continuation ancestry or credit differs from its failed parent.",
    )
    transition = request.get("checkpoint_reserve")
    prior_ref = parent["metadata"][MANAGED].get(KEY)
    prior = config["runtime"]["live_checkpoint_reserve_seconds"]
    if prior_ref is not None:
        prior_path = inside(paths.work_dir, prior_ref["path"])
        require(
            file_digest(prior_path) == prior_ref["sha256"],
            "Parent continuation origin changed.",
        )
        prior_origin = read_object(prior_path)
        prior = (
            prior_origin["request"].get("checkpoint_reserve", {}).get("after", prior)
        )
    if transition is not None:
        require(
            isinstance(transition, dict)
            and set(transition) == {"before", "after"}
            and transition["before"] == prior,
            "Continuation checkpoint reserve ancestry differs.",
        )
        validate_reserve(
            prior,
            transition["after"],
            config["runtime"]["live_checkpoint_seconds"],
            credit["remaining_seconds"],
        )
    else:
        require(
            prior == config["runtime"]["live_checkpoint_reserve_seconds"],
            "Continuation dropped its inherited checkpoint reserve.",
        )
    return origin


def checkpoint_reserve(
    paths: MorpionBootstrapPaths,
    state: MorpionBootstrapRunState,
    configured: int,
) -> int:
    """Use only the authenticated operational override, never rewrite the recipe."""
    origin = read_origin(paths, state)
    if origin is None:
        return configured
    value = origin["request"].get("checkpoint_reserve", {}).get("after", configured)
    require(
        isinstance(value, int) and not isinstance(value, bool),
        "Invalid checkpoint reserve type.",
    )
    assert isinstance(value, int)
    return value


def validate_reserve(
    before: int, after: int, horizon: int | None, seconds: int
) -> None:
    """Allow a larger construction allowance inside the unchanged loss/credit limits."""
    require(
        all(
            isinstance(value, int) and not isinstance(value, bool)
            for value in (before, after, horizon, seconds)
        )
        and horizon is not None
        and 0 < before <= after < horizon <= 3600
        and after < seconds,
        "Invalid continuation checkpoint reserve or insufficient remaining credit.",
    )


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
