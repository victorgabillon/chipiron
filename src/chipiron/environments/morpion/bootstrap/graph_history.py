"""Bounded accepted graph snapshots in the existing diagnostic performance sink.

One existing Growth owner writes after acceptance; no new lock, graph read,
payload hash or fsync. This is observational retention, never recovery authority.
"""

import json
import math
import os
import time
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any, Literal

from .performance import process_identity
from .runtime_performance import RUNTIME_SLOTS, _write

if TYPE_CHECKING:
    from .bootstrap_paths import MorpionBootstrapPaths
    from .dashboard.performance_evidence import EvidenceReader
    from .run_state import MorpionBootstrapRunState

FORMAT = "accepted_graph_history_v1"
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
        name = f"graph-{kind}-{state.generation % RUNTIME_SLOTS}"
        target = paths.work_dir / "pipeline/performance/runtime" / (name + ".json")
        if target.is_symlink():
            return
        try:
            with target.open("rb") as stream:
                previous = json.loads(stream.read(MAX_BYTES + 1))
            if isinstance(previous, dict) and previous.get("sample_id") == sample_id:
                return
        except OSError, ValueError:
            pass
        before = time.monotonic()
        wall = time.time()
        mono = time.monotonic()
        active = _elapsed(active_elapsed_s, active_clock_evidence)
        charged = _elapsed(charged_elapsed_s, charged_clock_evidence)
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
            "session_id": os.environ.get("MORPION_RESOURCE_MONITOR_SESSION"),
            "source_identity": os.environ.get("CHIPIRON_BOOTSTRAP_TRACE_SOURCE"),
            "active_elapsed_s": active,
            "active_clock_evidence": active_clock_evidence
            if active is not None
            else None,
            "charged_elapsed_s": charged,
            "charged_clock_evidence": charged_clock_evidence
            if charged is not None
            else None,
            "time_scope": "UTC/monotonic are observations after acceptance, not exact discovery time; active and charged unknown unless owner established",
            "retention": "latest generation residue per kind,256 slots; restart/rollback may replace older samples; incomplete history",
        }
        if len(json.dumps(row, allow_nan=False).encode()) <= MAX_BYTES - 128:
            _write(paths.work_dir, name, row, bounded_temporary=True)
    except Exception:  # pylint: disable=broad-exception-caught
        # Failed telemetry must not change accepted progress or mask its failure.
        return


def load_graph_history(reader: EvidenceReader) -> list[dict[str, Any]]:
    """Read fixed slots with the existing bounded reader; points are not intervals."""
    rows = []
    seen: set[str] = set()
    root = reader.root / "pipeline/performance/runtime"
    for kind in KINDS:
        for slot in range(RUNTIME_SLOTS):
            path = root / f"graph-{kind}-{slot}.json"
            if path.is_symlink():
                reader.warnings.append(f"{path.name}: linked graph history refused")
                continue
            row = reader.read(path, limit=MAX_BYTES)
            if not row:
                continue
            sample_id = row.get("sample_id")
            valid_sample_id = (
                isinstance(sample_id, list)
                and len(sample_id) == 5
                and sample_id[:4]
                == [
                    kind,
                    row.get("incarnation"),
                    row.get("revision"),
                    row.get("generation"),
                ]
            )
            valid_counts = all(
                _integer(row.get(field)) is not None
                for field in ("nodes", "generation", "revision")
            )
            if (
                row.get("format") != FORMAT
                or row.get("kind") != kind
                or not valid_sample_id
                or not valid_counts
                or not isinstance(row.get("incarnation"), str)
            ):
                reader.warnings.append(f"{path.name}: malformed graph history")
                continue
            key = json.dumps(sample_id, sort_keys=True)
            if key in seen:
                reader.warnings.append(
                    f"{path.name}: duplicate graph history sample omitted"
                )
                continue
            seen.add(key)
            row["evidence_path"] = str(path.relative_to(reader.root))
            row["evidence_status"] = (
                "diagnostic observation; recovery disposition unverified"
            )
            rows.append(row)
    # UTC provides display ordering only. Revisions compare within incarnation;
    # no elapsed interval is inferred between these point observations.
    rows.sort(
        key=lambda row: (
            row.get("incarnation", ""),
            row.get("revision", 0),
            str(row.get("kind", "")),
        )
    )
    if rows:
        reader.warnings.append(
            "Graph history is bounded diagnostic point evidence; active time, completeness and recovery acceptance are not inferred."
        )
    return rows
