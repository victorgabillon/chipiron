"""Bounded immutable lookahead; only the existing Growth receipt commits progress.

Chunks form a cursor chain. Growth folds a contiguous prefix into ONE ordinary
proposal, retaining the tail's identity/cursor. The existing native validation,
EMA, backup, checkpoint and receipt machinery remains authoritative. Queue files
are removed only after that proposal has a durable receipt.
"""

import fcntl
import hashlib
import json
import re
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .generation_publication_io import require, sync_directory
from .pipeline_artifacts import (
    MorpionReevaluationPatch,
    load_reevaluation_patch,
    reevaluation_patch_to_dict,
)
from .reevaluation_publication import publish_reevaluation_patch_if_absent
from .reevaluation_transaction import (
    TRANSACTION_KEY,
    complete_cursor,
    cursor_digest,
    transaction_state,
    validate_proposal,
)

if TYPE_CHECKING:
    from collections.abc import Iterator

    from .bootstrap_paths import MorpionBootstrapPaths
    from .run_state import MorpionBootstrapRunState
    from .sharded_training_reader import ShardedTrainingGenerationView

KEY = "reevaluation_queue_v1"
GROUP_KEY = "reevaluation_queue_group_v1"
DEFAULT_POLICY = {
    "schema_version": 1,
    "capacity_rows": 16384,
    "capacity_bytes": 16 * 1024 * 1024,
    "chunk_rows": 2048,
    "prediction_cache_bytes": 256 * 1024 * 1024,
}


def configured_policy(metadata: dict[str, Any]) -> dict[str, int] | None:
    """Read the same bounded policy from the sealed config and run-state copy."""
    data = metadata.get(KEY)
    if data is None:
        return None
    require(
        isinstance(data, dict)
        and set(data) == set(DEFAULT_POLICY)
        and data["schema_version"] == 1
        and all(type(value) is int and value > 0 for value in data.values())  # pylint: disable=unidiomatic-typecheck
        and data["chunk_rows"] <= data["capacity_rows"],
        "Malformed Reevaluation queue policy.",
    )
    return dict(data)


def policy(state: MorpionBootstrapRunState) -> dict[str, int] | None:
    """Require explicit recorded opt-in; never change a historical run implicitly."""
    data = configured_policy(state.metadata)
    if data is None:
        return None
    tx = transaction_state(state)
    require(
        tx is not None and tx["schema_version"] == 3,
        "Queued Reevaluation requires the finite rolling protocol.",
    )
    return data


def directory(paths: MorpionBootstrapPaths) -> Path:
    """Return this run's bounded producer-owned spool, not a second tree."""
    return paths.pipeline_dir / KEY


@contextmanager
def producer_ownership(
    paths: MorpionBootstrapPaths, *, enabled: bool
) -> Iterator[None]:
    """Serialize producers and fence model activation; acquire BEFORE Growth locks."""
    if not enabled:
        yield
        return
    paths.pipeline_dir.mkdir(parents=True, exist_ok=True)
    with (paths.pipeline_dir / ".reevaluation_producer.lock").open("a+b") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


@dataclass(frozen=True)
class Chunk:
    """An immutable producer packet, including its exact disk identity."""

    path: Path
    patch: MorpionReevaluationPatch
    sha256: str
    size: int


@dataclass(frozen=True)
class Plan:
    """Speculative continuation, explicitly distinct from committed run state."""

    transaction: dict[str, Any]
    chunks: tuple[Chunk, ...]
    reason: str | None = None


def _chunks(paths: MorpionBootstrapPaths, settings: dict[str, int]) -> list[Chunk]:
    chunks: list[Chunk] = []
    total_bytes = 0
    require(not directory(paths).is_symlink(), "Queue directory must not be a symlink.")
    for path in sorted(directory(paths).glob("*.json")):
        require(not path.is_symlink(), "Queue chunk must not be a symlink.")
        total_bytes += path.stat().st_size
        require(
            total_bytes <= settings["capacity_bytes"]
            and len(chunks) < settings["capacity_rows"],
            "Queue exceeds its recorded storage budget.",
        )
        payload = path.read_bytes()
        patch = load_reevaluation_patch(path)
        require(
            path.name == f"{patch.patch_id}.json"
            and re.fullmatch(r"[A-Za-z0-9_-]+", patch.patch_id) is not None
            and GROUP_KEY not in patch.metadata,
            "Malformed queue chunk identity.",
        )
        chunks.append(
            Chunk(path, patch, hashlib.sha256(payload).hexdigest(), len(payload))
        )
    return chunks


def _envelope(patch: MorpionReevaluationPatch) -> dict[str, Any]:
    """Narrow untrusted metadata before traversing a speculative cursor chain."""
    envelope = patch.metadata.get(TRANSACTION_KEY)
    require(isinstance(envelope, dict), "Malformed queue transaction envelope.")
    assert isinstance(envelope, dict)
    return envelope


def virtual_state(
    state: MorpionBootstrapRunState, queued_plan: Plan
) -> MorpionBootstrapRunState:
    """Validation-only state; NEVER save this speculative cursor to run_state."""
    return replace(
        state, metadata={**state.metadata, TRANSACTION_KEY: queued_plan.transaction}
    )


def plan(paths: MorpionBootstrapPaths, state: MorpionBootstrapRunState) -> Plan:
    """Read a coherent queue under Growth ownership; reject forks and missing links."""
    # Defer access to the consumer-owned ledger; never duplicate receipt parsing.
    from .checkpoint_patch_receipts import receipt_ledger  # pylint: disable=cyclic-import

    settings = policy(state)
    require(settings is not None, "Queue is not enabled.")
    tx = transaction_state(state)
    assert settings is not None and tx is not None
    chunks = _chunks(paths, settings)
    # Live acceptance owns its cursor independently of physical checkpoints.
    # A retained mailbox at the accepted cursor still needs acknowledgement;
    # native Growth separately rejects every previously observed application.
    # Ordinary recovery keeps its complete checkpoint-receipt validation.
    if state.metadata.get("live_checkpoint_v1", {}).get("mode") == "live":
        cursor = tx["accepted_cursor"]
        accepted_ids = set() if cursor is None else {cursor["last_patch_id"]}
    else:
        accepted_ids = set(receipt_ledger(state))
    pending = (
        load_reevaluation_patch(paths.pipeline_reevaluation_patch_path)
        if paths.pipeline_reevaluation_patch_path.exists()
        else None
    )
    if pending is not None and pending.patch_id in accepted_ids:
        # Activation deliberately retains a receipted mailbox until cutover.
        return Plan(tx, (), "queue_acknowledgement_pending")
    cursor = tx["accepted_cursor"]
    if pending is not None and GROUP_KEY not in pending.metadata:
        # A legacy singleton may still be outstanding when an explicit upgrade
        # enables the queue. Its continuation is an anchor, never an acknowledgement.
        envelope = validate_proposal(state, pending, work_dir=paths.work_dir)
        cursor = envelope["next_cursor"]
    ordered: list[Chunk] = []
    while chunks:
        matches = [
            c
            for c in chunks
            if _envelope(c.patch).get("expected_cursor_sha256") == cursor_digest(cursor)
        ]
        require(
            len(matches) == 1, "Reevaluation queue has a fork or a missing cursor link."
        )
        chunk = matches[0]
        envelope = _envelope(chunk.patch)
        require(
            all(envelope.get(k) == v for k, v in tx.items() if k != "accepted_cursor"),
            "Queue chunk belongs to another workspace/epoch/producer.",
        )
        next_cursor = complete_cursor(envelope["next_cursor"])
        require(
            next_cursor.last_patch_id == chunk.patch.patch_id,
            "Queue tail does not identify its chunk.",
        )
        if ordered:
            first = _envelope(ordered[0].patch)
            require(
                envelope["source"] == first["source"]
                and envelope["model"] == first["model"],
                "Queue must not cross a source or model boundary.",
            )
        ordered.append(chunk)
        chunks.remove(chunk)
        cursor = envelope["next_cursor"]
    result = Plan({**tx, "accepted_cursor": cursor}, tuple(ordered))
    rows = sum(len(c.patch.rows) for c in ordered)
    size = sum(c.size for c in ordered)
    require(
        rows <= settings["capacity_rows"] and size <= settings["capacity_bytes"],
        "Reevaluation queue exceeded its recorded capacity.",
    )
    if ordered and cursor["next_node_cursor"] is None:
        return replace(result, reason="queued_pass_awaiting_commit")
    if pending is not None and not ordered and cursor["next_node_cursor"] is None:
        return replace(result, reason="queued_pass_awaiting_commit")
    if rows + settings["chunk_rows"] > settings["capacity_rows"]:
        return replace(result, reason="queue_full")
    return result


def publish(
    paths: MorpionBootstrapPaths,
    state: MorpionBootstrapRunState,
    patch: MorpionReevaluationPatch,
    *,
    reader: ShardedTrainingGenerationView | None = None,
) -> bool:
    """Append a durable chunk under Growth ownership; no accepted cursor mutation."""
    settings = policy(state)
    assert settings is not None
    current = plan(paths, state)
    if current.reason is not None:
        return False
    validate_proposal(
        virtual_state(state, current), patch, work_dir=paths.work_dir, reader=reader
    )
    size = len(
        (
            json.dumps(reevaluation_patch_to_dict(patch), indent=2, sort_keys=True)
            + "\n"
        ).encode()
    )
    require(
        size <= settings["capacity_bytes"], "One queue chunk exceeds the byte capacity."
    )
    if sum(c.size for c in current.chunks) + size > settings["capacity_bytes"]:
        return False
    require(
        len(patch.rows) <= settings["chunk_rows"],
        "Producer exceeded the recorded chunk size.",
    )
    return publish_reevaluation_patch_if_absent(
        patch, directory(paths) / f"{patch.patch_id}.json"
    )


def promote(paths: MorpionBootstrapPaths, state: MorpionBootstrapRunState) -> None:
    """Growth captures all currently queued chunks as one ordinary native proposal."""
    if policy(state) is None or paths.pipeline_reevaluation_patch_path.exists():
        return
    current = plan(paths, state)
    if not current.chunks:
        return
    first, last = current.chunks[0].patch, current.chunks[-1].patch
    first_envelope = _envelope(first)
    last_envelope = _envelope(last)
    rows = tuple(row for chunk in current.chunks for row in chunk.patch.rows)
    group = [{"id": c.patch.patch_id, "sha256": c.sha256} for c in current.chunks]
    combined = replace(
        last,
        rows=rows,
        start_cursor=first.start_cursor,
        metadata={
            **last.metadata,
            "max_nodes_per_patch": len(rows),
            TRANSACTION_KEY: {
                **last_envelope,
                "expected_cursor_sha256": first_envelope["expected_cursor_sha256"],
            },
            GROUP_KEY: group,
        },
    )
    validate_proposal(state, combined, work_dir=paths.work_dir)
    require(
        publish_reevaluation_patch_if_absent(
            combined, paths.pipeline_reevaluation_patch_path
        ),
        "Mailbox changed under Growth ownership.",
    )


def acknowledge(paths: MorpionBootstrapPaths, patch: MorpionReevaluationPatch) -> None:
    """Remove chunks ONLY after native receipt verification, before their mailbox."""
    group = patch.metadata.get(GROUP_KEY)
    if group is None:
        return
    require(isinstance(group, list) and bool(group), "Malformed queue receipt group.")
    assert isinstance(group, list)
    for entry in group:
        require(
            isinstance(entry, dict)
            and set(entry) == {"id", "sha256"}
            and isinstance(entry["id"], str)
            and re.fullmatch(r"[A-Za-z0-9_-]+", entry["id"]) is not None,
            "Malformed queue acknowledgement identity.",
        )
        path = directory(paths) / f"{entry['id']}.json"
        if path.exists():
            require(
                not path.is_symlink()
                and hashlib.sha256(path.read_bytes()).hexdigest() == entry["sha256"],
                "Committed queue chunk changed before acknowledgement.",
            )
            path.unlink()
    sync_directory(directory(paths))
