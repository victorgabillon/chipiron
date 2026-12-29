"""Bounded accepted graph snapshots in the existing diagnostic performance sink.

One existing Growth owner writes after acceptance; no new lock, graph read,
payload hash or fsync. This is observational retention, never recovery authority.
"""

import json
import logging
import math
import os
import time
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any, Literal

from chipiron.bootstrap.integrity import require

from .performance import process_identity
from .runtime_performance import _write

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

    from .bootstrap_paths import MorpionBootstrapPaths
    from .dashboard.performance_evidence import EvidenceReader
    from .run_state import MorpionBootstrapRunState

LOGGER = logging.getLogger(__name__)
FORMAT = "accepted_graph_history_v2"
JOURNAL = "graph-history.jsonl"
GAP = "graph-history-gap"
LIMIT_ENV = "CHIPIRON_BOOTSTRAP_GRAPH_HISTORY_MAX_BYTES"
# Reader safety ceiling, not a scientific run storage allocation.
MAX_JOURNAL_BYTES = 64 * 1024 * 1024
MAX_BYTES = 4096
KINDS = ("live", "checkpoint", "restored")
type Kind = Literal["live", "checkpoint", "restored"]


def _integer(value: object) -> int | None:
    return (
        value
        if isinstance(value, int) and not isinstance(value, bool) and value >= 0
        else None
    )


def _elapsed(value: object, evidence: str | None) -> float | None:
    if not isinstance(evidence, str) or not evidence:
        return None
    if (
        isinstance(value, int | float)
        and not isinstance(value, bool)
        and math.isfinite(value)
        and value >= 0
    ):
        return float(value)
    return None


def record_graph(
    paths: MorpionBootstrapPaths,
    state: MorpionBootstrapRunState,
    *,
    kind: Kind,
    incarnation: str,
    revision: int,
    job_id: str | None = None,
    barrier_id: str | None = None,
    active_elapsed_s: float | None = None,
    active_clock_evidence: str | None = None,
    charged_elapsed_s: float | None = None,
    charged_clock_evidence: str | None = None,
) -> None:
    """Record already accepted scalars; optional established clocks belong to C.

    Call under existing Growth publication ownership, AFTER its successful write.
    Caller-supplied clock evidence must identify an established authoritative
    mapping. No scientific time is inferred from wall age, file mtime or offsets.
    A reused event identity preserves its first observation timestamp.
    """
    if os.environ.get("CHIPIRON_BOOTSTRAP_GRAPH_HISTORY") == "0":
        return
    try:
        metadata = state.metadata
        tree = metadata.get("tree", {})
        nodes = (
            _integer(tree.get("node_count"))
            if kind == "live"
            else _integer(state.tree_size_at_last_save)
        )
        if (
            kind not in KINDS
            or nodes is None
            or _integer(state.generation) is None
            or _integer(revision) is None
            or not incarnation
        ):
            return
        managed = metadata.get("managed_sessions_v1", {})
        identity = managed.get("identity", {})
        publication = metadata.get("durable_generation_publication_v1", {})
        sample_id = [
            kind,
            incarnation,
            revision,
            state.generation,
            state.latest_runtime_checkpoint_path,
        ]
        before = time.monotonic()
        wall = time.time()
        mono = time.monotonic()
        active = _elapsed(active_elapsed_s, active_clock_evidence)
        charged = _elapsed(charged_elapsed_s, charged_clock_evidence)
        clock_anchor = None
        clock_gap = None
        session_elapsed = None
        if (
            charged is None
            and isinstance(managed.get("active"), dict)
            and managed.get("enrollment_id")
        ):
            try:
                from .managed_sessions import observation_clock_anchor

                require(
                    managed.get("work_dir") == str(paths.work_dir.resolve()),
                    "Observation workspace differs from managed enrollment",
                )
                reference = managed["active"]
                started, consumed, authorized, proof = observation_clock_anchor(
                    paths.work_dir,
                    incarnation,
                    managed["enrollment_id"],
                    (reference["id"], reference["sha256"]),
                    (
                        os.environ.get("MORPION_RESOURCE_MONITOR_SESSION", ""),
                        os.environ.get("MORPION_RESOURCE_MONITOR_PID", ""),
                        os.environ.get("MORPION_RESOURCE_MONITOR_START_TICKS", ""),
                    ),
                )
                require(mono >= started, "Observation precedes managed launch")
                charged = consumed + mono - started
                session_elapsed = mono - started
                charged_clock_evidence = proof
                clock_anchor = {
                    "started_monotonic_s": started,
                    "consumed_seconds": consumed,
                    "authorized_seconds": authorized,
                    "scope": "managed-launch-monotonic-observation",
                }
            except (OSError, KeyError, TypeError, ValueError) as exc:
                clock_gap = str(exc)[:256]
        row: dict[str, Any] = {
            "format": FORMAT,
            "stage": "accepted_graph_snapshot",
            "sample_id": sample_id,
            "kind": kind,
            "workspace": str(paths.work_dir),
            "workspace_id": identity.get("workspace_id"),
            "epoch_id": identity.get("epoch_id"),
            "enrollment_id": managed.get("enrollment_id"),
            "managed_launch": managed.get("active"),
            "incarnation": incarnation,
            "revision": revision,
            "job_id": job_id,
            "barrier_id": barrier_id,
            "generation": state.generation,
            "cycle": state.cycle_index,
            "nodes": nodes,
            "branches": _integer(tree.get("branch_count")),
            "count_scope": "observed graph snapshot; not operations, rollouts or discoveries",
            "checkpoint_path": state.latest_runtime_checkpoint_path,
            "checkpoint_relationship": "last_durable_ancestor"
            if kind == "live"
            else "selected_cut",
            "publication_id": publication.get("head_id"),
            "publication_scope": "existing durable generation head; not live acceptance ID",
            "outcome": "accepted_live"
            if kind == "live"
            else "restored_start"
            if kind == "restored"
            else "published_checkpoint",
            "observed_utc": datetime.fromtimestamp(wall, UTC).isoformat(),
            "observed_unix_s": wall,
            "monotonic_s": mono,
            "clock_uncertainty_s": mono - before,
            "clock_domain": "host_monotonic qualified by process boot identity",
            "process_identity": process_identity(),
            "boot_id": process_identity().split(":", 1)[0]
            if ":import-" not in process_identity()
            else None,
            "session_id": os.environ.get("MORPION_RESOURCE_MONITOR_SESSION"),
            "source_identity": os.environ.get("CHIPIRON_BOOTSTRAP_TRACE_SOURCE"),
            "clock_anchor": clock_anchor,
            "clock_gap": clock_gap,
            "session_elapsed_s": session_elapsed,
            "active_elapsed_s": active,
            "active_clock_evidence": active_clock_evidence
            if active is not None
            else None,
            "charged_elapsed_s": charged,
            "charged_clock_evidence": charged_clock_evidence
            if charged is not None
            else None,
            "time_scope": "UTC/monotonic are observations after acceptance, not exact discovery time; active and charged unknown unless owner established",
            "retention": "append-only; no rotation; incomplete if gap marker or missing observations",
        }
        _append(paths.work_dir, row)
    except Exception as exc:  # pylint: disable=broad-exception-caught
        # Failed telemetry must not change accepted progress or mask its failure.
        _gap(paths.work_dir, str(exc))


def _paths(work_dir: Path) -> tuple[Path, Path]:
    directory = work_dir / "pipeline/performance/runtime"
    journal, gap = directory / JOURNAL, directory / (GAP + ".json")
    if any(p.is_symlink() for p in (journal, gap, directory, *directory.parents)):
        message = "linked graph history refused"
        raise ValueError(message)
    return journal, gap


def _gap(work_dir: Path, reason: str) -> None:
    """Retain the first loss marker; disk failure still reaches the ordinary log."""
    try:
        LOGGER.warning("Graph history incomplete: %s", reason)
        _, path = _paths(work_dir)
        if not path.exists():
            _write(
                work_dir,
                GAP,
                {"format": FORMAT, "incomplete": True, "reason": reason[:256]},
                bounded_temporary=True,
            )
    except Exception:  # pylint: disable=broad-exception-caught
        # Even a failing log handler must not alter scientific acceptance.
        pass


def _valid(row: dict[str, Any]) -> bool:
    sample = row.get("sample_id")
    expected = [
        row.get(k)
        for k in ("kind", "incarnation", "revision", "generation", "checkpoint_path")
    ]
    counts = all(
        _integer(row.get(k)) is not None
        for k in ("nodes", "generation", "revision", "sequence")
    )
    identities = (
        row.get("kind") in KINDS
        and isinstance(row.get("incarnation"), str)
        and bool(row.get("incarnation"))
        and isinstance(sample, list)
        and sample == expected
    )
    try:
        stamp = datetime.fromisoformat(row["observed_utc"])
        clocks = (
            stamp.utcoffset() is not None
            and _elapsed(row.get("observed_unix_s"), "observation") is not None
            and abs(stamp.timestamp() - row["observed_unix_s"]) < 0.000002
            and _elapsed(row.get("monotonic_s"), "observation") is not None
            and _elapsed(row.get("clock_uncertainty_s"), "observation") is not None
        )
    except KeyError, TypeError, ValueError, OverflowError, OSError:
        clocks = False
    limit = _integer(row.get("limit_bytes"))
    if limit is None or not 0 < limit <= MAX_JOURNAL_BYTES:
        return False
    return row.get("format") == FORMAT and counts and identities and clocks


def _append(work_dir: Path, row: dict[str, Any]) -> None:
    """Append under existing Growth ownership; byte offset is the stable sequence."""
    limit = int(os.environ.get(LIMIT_ENV, "0"))
    if not 0 < limit <= MAX_JOURNAL_BYTES:
        message = f"Set {LIMIT_ENV} to an approved bound in 1..{MAX_JOURNAL_BYTES}"
        raise ValueError(message)
    path, _ = _paths(work_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(
        path, os.O_APPEND | os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600
    )
    with os.fdopen(descriptor, "a+b", buffering=0) as stream:
        size = stream.seek(0, os.SEEK_END)
        if size:
            stream.seek(max(0, size - MAX_BYTES - 1))
            tail = stream.read(MAX_BYTES + 1)
            if not tail.endswith(b"\n"):
                message = (
                    "partial trailing graph record; append refused, bytes preserved"
                )
                raise ValueError(message)
            previous_raw = tail.splitlines()[-1]
            previous = json.loads(previous_raw)
            if not isinstance(previous, dict) or not _valid(previous):
                message = "malformed trailing graph record; append refused"
                raise ValueError(message)
            if previous["limit_bytes"] != limit:
                message = "graph history limit changed across sessions; append refused"
                raise ValueError(message)
            if previous["sample_id"] == row["sample_id"]:
                return
        row.update(sequence=size, limit_bytes=limit)
        raw = (json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n").encode()
        if len(raw) > MAX_BYTES or size + len(raw) > limit:
            message = "graph history capacity exhausted; earlier samples retained"
            raise ValueError(message)
        if stream.write(raw) != len(raw):
            message = "partial graph history append; bytes preserved"
            raise OSError(message)


def _records(path: Path) -> Iterator[dict[str, Any]]:
    """Validate complete bounded records without consuming the scientific graph."""
    if path.stat().st_size > MAX_JOURNAL_BYTES:
        message = "graph history exceeds reader byte bound"
        raise ValueError(message)
    limit = None
    with path.open("rb") as stream:
        for _ in range(65536):
            offset = stream.tell()
            raw = stream.readline(MAX_BYTES + 1)
            if not raw:
                return
            if len(raw) > MAX_BYTES or not raw.endswith(b"\n"):
                message = "partial or oversized graph record; later history withheld"
                raise ValueError(message)
            row = json.loads(raw)
            if not isinstance(row, dict) or not _valid(row):
                message = "malformed graph history"
                raise ValueError(message)
            if limit is None:
                limit = row["limit_bytes"]
            if (
                row["sequence"] != offset
                or row["limit_bytes"] != limit
                or offset + len(raw) > limit
            ):
                message = "graph history sequence or capacity mismatch"
                raise ValueError(message)
            yield row
        message = "graph history exceeds reader record bound"
        raise ValueError(message)


def load_graph_history(reader: EvidenceReader) -> list[dict[str, Any]]:
    """Read retained points in append order; all losses remain explicit warnings."""
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    try:
        path, gap = _paths(reader.root)
        if gap.exists():
            status = reader.read(gap, limit=MAX_BYTES)
            reader.warnings.append(
                f"Graph history incomplete: {status.get('reason', 'unreadable loss marker')}"
            )
        if not path.exists():
            return rows
        for row in _records(path):
            key = json.dumps(row["sample_id"])
            if key in seen:
                reader.warnings.append(
                    "Duplicate graph observation omitted; first timestamp retained"
                )
                continue
            seen.add(key)
            for name in ("active", "charged"):
                value = _elapsed(
                    row.get(name + "_elapsed_s"), row.get(name + "_clock_evidence")
                )
                row[name + "_elapsed_s"] = value
                if value is None:
                    row[name + "_clock_evidence"] = None
            row["evidence_path"] = str(path.relative_to(reader.root))
            row["evidence_status"] = (
                "diagnostic observation; recovery disposition unverified"
            )
            rows.append(row)
    except (OSError, ValueError, TypeError, RecursionError, OverflowError) as exc:
        reader.warnings.append(f"Graph history incomplete: {exc}")
    return rows
