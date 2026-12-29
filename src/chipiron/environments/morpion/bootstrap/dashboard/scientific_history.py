"""Read-only scientific observations shared by all dashboard pages.

A live observation is not a recovery root. Independent records survive rollback;
training acceptance is resolved only through the selected source references.
"""

from datetime import UTC, datetime
from itertools import pairwise
from pathlib import Path
from typing import Any

from chipiron.bootstrap.integrity import require

from .accepted_training_history import load_accepted_training
from .archive_history import load_archive_history
from .formatting import object_mapping as mapping
from .performance_evidence import MAX_AUTHORITY_BYTES, MAX_OBSERVATIONS, EvidenceReader
from .performance_timeline import number


def continuation_context(
    reader: EvidenceReader,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Authenticate the copied parent metadata, never follow an external parent path."""
    managed = mapping(
        mapping(reader.authority.get("metadata")).get("managed_sessions_v1")
    )
    ref = mapping(managed.get("live_continuation"))
    if not ref:
        return {}, {}
    try:
        path = reader.root / ref["path"]
        origin = reader.read(path, digest=ref["sha256"])
        evidence = origin.get("evidence", [])
        require(
            bool(origin) and isinstance(evidence, list) and 1 <= len(evidence) <= 16,
            "Missing or oversized continuation ancestry",
        )
        # Bound all inputs before reusing the scientific ancestry verifier, whose
        # callers normally own these local files. It does not open the graph.
        for item in evidence:
            require(
                bool(
                    reader.read(
                        reader.root / item["path"],
                        limit=MAX_AUTHORITY_BYTES,
                        digest=item["sha256"],
                    )
                ),
                "Incomplete continuation ancestry",
            )
        from chipiron.environments.morpion.bootstrap.bootstrap_paths import (
            MorpionBootstrapPaths,
        )
        from chipiron.environments.morpion.bootstrap.live_continuation_origin import (
            read_origin,
        )
        from chipiron.environments.morpion.bootstrap.run_state import (
            _run_state_from_dict,
        )

        verified = read_origin(
            MorpionBootstrapPaths.from_work_dir(reader.root),
            _run_state_from_dict(reader.authority),
        )
        require(verified == origin, "Continuation changed during observation")
        parent = reader.read(
            path.parent / "parent/run_state.json",
            limit=MAX_AUTHORITY_BYTES,
            digest=origin["request"]["parent_root_sha256"],
        )
    except (OSError, ValueError, TypeError, KeyError, RecursionError) as exc:
        reader.warnings.append(f"Continuation history withheld: {exc}")
        return {}, {}
    return origin, parent


def _live_metadata(state: dict[str, Any]) -> dict[str, Any]:
    return mapping(mapping(state.get("metadata")).get("live_checkpoint_v1"))


def _instant(value: object) -> str | None:
    seconds = number(value)
    if seconds is None:
        return None
    try:
        return datetime.fromtimestamp(seconds, UTC).isoformat()
    except ValueError, OverflowError, OSError:
        return None


def _frame(state: dict[str, Any], kind: str) -> dict[str, Any]:
    tree = mapping(mapping(state.get("metadata")).get("tree"))
    return {
        "kind": kind,
        "generation": number(state.get("generation")),
        "nodes": number(
            tree.get("node_count")
            if kind == "Current live observation"
            else state.get("tree_size_at_last_save")
        ),
        "time": None
        if kind == "Current live observation"
        else _instant(state.get("last_save_unix_s")),
        "source": "live.json"
        if kind == "Current live observation"
        else "run_state.json",
    }


def _activations(
    reader: EvidenceReader, state: dict[str, Any]
) -> tuple[dict[str, Any], ...]:
    rows = {}
    sources = _live_metadata(state).get("sources", [])
    for item in sources[-MAX_OBSERVATIONS:] if isinstance(sources, list) else []:
        source = mapping(mapping(item).get("source"))
        epoch = source.get("incumbent_epoch")
        if not isinstance(epoch, int) or epoch in rows:
            continue
        ref = mapping(mapping(item).get("descriptor"))
        if not isinstance(ref.get("path"), str) or not isinstance(
            ref.get("sha256"), str
        ):
            continue
        descriptor = reader.read(reader.root / ref["path"], digest=ref["sha256"])
        if (
            not descriptor
            or any(
                descriptor.get(k) != source.get(k)
                for k in ("generation", "cycle", "incumbent_epoch")
            )
            or descriptor.get("id") != source.get("publication_id")
        ):
            reader.warnings.append("Active model source identity mismatch")
            continue
        model = mapping(descriptor.get("model"))
        rows[epoch] = {
            "epoch": epoch,
            "first_retained_generation": source.get("generation"),
            "evaluator": model.get("name"),
            "model_generation": model.get("generation"),
            "model_sha256": model.get("sha256"),
            "model_path": model.get("path"),
            "source": model.get("source"),
            "source_generation": model.get("source_generation"),
            "time": None,
        }
    if isinstance(sources, list) and len(sources) > MAX_OBSERVATIONS:
        reader.warnings.append(
            "Activation coverage limited to bounded retained sources"
        )
    return tuple(rows.values())


def _ancestor_observations(
    reader: EvidenceReader, clock: dict[str, Any], selected: tuple[dict[str, Any], ...]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Inspect retained sibling ancestors only after their sealed root agrees.

    An ancestor's later live state is historical evidence, never authority for the
    descendant. Refuse relocated, changed or escaping roots. Read only bounded
    state/proposal metadata; no restoration, graph payload or weights.
    """
    known = {row["_dashboard"]["attempt_id"] for row in selected}
    training, graph = [], []
    for item in clock.get("lineage", ()):
        state = item["state"]
        managed = mapping(mapping(state.get("metadata")).get("managed_sessions_v1"))
        root = Path(str(managed.get("work_dir", "")))
        if root == reader.root:
            continue
        if root.parent != reader.root.parent or root.resolve() != root:
            continue
        warnings: list[str] = []
        ancestor = EvidenceReader(root, warnings)
        if ancestor.authority != state:
            reader.warnings.append(
                f"Ancestor {root.name}: sealed checkpoint changed or missing; later history withheld"
            )
            continue
        envelope = ancestor.read(
            root / "pipeline/live_checkpoint_v1/live.json", limit=MAX_AUTHORITY_BYTES
        )
        live = mapping(envelope.get("state"))
        incarnation = _live_metadata(state).get("incarnation")
        if (
            not incarnation
            or envelope.get("work_dir") != str(root)
            or envelope.get("incarnation") != incarnation
            or _live_metadata(live).get("incarnation") != incarnation
            or mapping(live.get("metadata")).get("bootstrap_config_hash")
            != mapping(state.get("metadata")).get("bootstrap_config_hash")
        ):
            reader.warnings.extend(warnings)
            continue
        for row in load_accepted_training(ancestor, live, set()):
            provenance = row["_dashboard"]
            if provenance["attempt_id"] in known:
                continue
            known.add(provenance["attempt_id"])
            provenance.update(
                branch="rolled-back",
                inherited=True,
                run=str(root),
                source=str(root / provenance["source"]),
            )
            training.append(row)
        frame = _frame(live, "Historical live observation · rolled back")
        frame["nodes"] = number(
            mapping(mapping(live.get("metadata")).get("tree")).get("node_count")
        )
        frame.update(
            time=None,
            source=str(root / "pipeline/live_checkpoint_v1/live.json"),
            incarnation=incarnation,
        )
        segments = [s for s in clock.get("segments", ()) if s.get("run") == str(root)]
        if segments:
            segment = segments[-1]
            frame["display_budget_seconds"] = (
                segment["budget_start_seconds"] + segment["elapsed_seconds"]
            )
            frame["position_note"] = (
                "Estimated position at session end (upper bound); observation date not retained"
            )
        if frame["nodes"] is not None:
            graph.append(frame)
        reader.warnings.extend(warnings)
    return training, graph


def load_scientific_history(
    reader: EvidenceReader, live_state: dict[str, Any]
) -> dict[str, Any]:
    """Join metadata without changing scientific authority or inventing samples."""
    origin, parent = continuation_context(reader)
    from .timeline_reader import load_timeline

    clock = load_timeline(reader, origin, parent)
    parent_live = _live_metadata(parent)
    inherited = (
        {parent_live["incarnation"]}
        if isinstance(parent_live.get("incarnation"), str)
        else set()
    )
    inherited.update(
        segment["incarnation"]
        for segment in clock["segments"]
        if segment.get("incarnation") and segment.get("run") != str(reader.root)
    )
    parent_sources = parent_live.get("sources", [])
    attempts = {
        ref["attempt_id"]
        for item in (parent_sources if isinstance(parent_sources, list) else [])
        if isinstance(
            (ref := mapping(mapping(item).get("accepted_training"))).get("attempt_id"),
            str,
        )
    }
    state = live_state or reader.authority
    training = load_accepted_training(reader, state, attempts)
    historical_training, historical_graph = _ancestor_observations(
        reader, clock, training
    )
    records = load_archive_history(reader, inherited)
    if not origin and mapping(
        mapping(reader.authority.get("metadata")).get("managed_sessions_v1")
    ).get("live_continuation"):
        for row in records:
            row["inherited"] = None
        for row in training:
            row["_dashboard"]["inherited"] = None
    graph = [
        {
            **_frame(item["state"], "Restored parent checkpoint"),
            "source": item["base"] + "/run_state.json",
            "incarnation": _live_metadata(item["state"]).get("incarnation"),
        }
        for item in clock.get("lineage", ())
        if item["base"] != str(reader.root)
    ]
    if not graph and parent:
        graph.append(_frame(parent, "Restored parent checkpoint"))
    lineage = clock.get("lineage", ())
    for previous, current in pairwise(lineage):
        run = mapping(
            mapping(current["state"].get("metadata")).get("managed_sessions_v1")
        ).get("work_dir")
        segments = [
            segment
            for segment in clock.get("segments", ())
            if segment.get("run") == run
        ]
        if segments:
            graph.append({
                **_frame(previous["state"], "Restored graph at continuation"),
                "time": None,
                "source": previous["base"] + "/run_state.json",
                "display_budget_seconds": segments[0]["budget_start_seconds"],
                "position_note": "Restored checkpoint at restart · display position from supervisor budget receipt",
            })
    graph.append(_frame(reader.authority, "Durable checkpoint"))
    if live_state:
        graph.append(_frame(live_state, "Current live observation"))
    graph.extend(historical_graph)
    from chipiron.environments.morpion.bootstrap.graph_history import load_graph_history

    labels = {
        "live": "Accepted live graph observation",
        "checkpoint": "Completed checkpoint observation",
        "restored": "Restored graph observation",
    }
    graph.extend(
        {
            **row,
            "journal_kind": row["kind"],
            "kind": labels[row["kind"]],
            "time": row["observed_utc"],
            "source": row["evidence_path"],
            "history_segment": repr((
                row["incarnation"],
                row.get("session_id"),
                row.get("process_identity"),
                row["kind"],
            )),
            "observation_series": True,
        }
        for row in load_graph_history(reader)
    )
    # Immutable manifests retain additional real counts even when no historical
    # timestamp/generation was saved. Keep those in a table, never date by mtime.
    closure = _live_metadata(reader.authority).get("closure", [])
    seen = set()
    for ref in closure if isinstance(closure, list) else []:
        ref = mapping(ref)
        path = ref.get("path", "")
        if (
            not isinstance(path, str)
            or not path.endswith("/checkpoint/manifest.json")
            or path in seen
            or not isinstance(ref.get("sha256"), str)
        ):
            continue
        seen.add(path)
        if len(seen) > 64:
            reader.warnings.append("Checkpoint manifest coverage limited to 64")
            break
        value = reader.read(reader.root / path, digest=ref.get("sha256"))
        if number(value.get("total_node_count")) is not None:
            graph.append({
                "kind": "Retained checkpoint manifest · time unknown",
                "nodes": value["total_node_count"],
                "generation": None,
                "time": None,
                "source": path,
            })
    timeline = []
    if origin:
        timeline.extend([
            {
                "event": "Inherited recovery checkpoint",
                **_frame(parent, "Restored parent checkpoint"),
            },
            {
                "event": "Parent interrupted; later ordinary progress rolled back",
                "reason": mapping(origin["request"].get("endpoint")).get("reason"),
                "consumed_seconds": origin["credit"]["parent_consumed_seconds"],
                "parent": origin["request"]["parent"],
                "time": None,
            },
            {
                "event": "Derived continuation · same scientific credit",
                **origin["credit"],
                "time": None,
            },
        ])
    timeline.extend(
        {"event": row["kind"], **row}
        for row in graph
        if row["generation"] is not None and row["kind"] != "Restored parent checkpoint"
    )
    managed = mapping(
        mapping(reader.authority.get("metadata")).get("managed_sessions_v1")
    )
    usage = reader.read(reader.root / "resource_monitor/usage.json") if managed else {}
    capability = mapping(usage.get("managed_session"))
    consumed = number(usage.get("elapsed_seconds"))
    authorized = number(managed.get("authorized_seconds"))
    if (
        consumed is not None
        and authorized is not None
        and capability.get("launch") == managed.get("active")
        and capability.get("enrollment_id") == managed.get("enrollment_id")
        and capability.get("authorized_seconds") == authorized
    ):
        timeline.append({
            "event": "Latest native credit observation · not finalized",
            "consumed_seconds": consumed,
            "remaining_seconds": max(0, authorized - consumed),
            "authorized_seconds": authorized,
            "source": "resource_monitor/usage.json",
        })
    return {
        "clock": clock,
        "training": training,
        "historical_training": tuple(historical_training),
        "records": records,
        "graph": tuple(row for row in graph if row["nodes"] is not None),
        "timeline": tuple(timeline),
        "origin": origin,
        "activations": _activations(reader, state),
    }
