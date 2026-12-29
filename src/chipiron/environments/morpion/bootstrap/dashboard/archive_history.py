"""Bounded independent record history, never recovered graph membership."""

import hashlib
import json
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any

from chipiron.environments.morpion.bootstrap.record_archive import (
    MAX_MOVES,
    MAX_WITNESS_BYTES,
    NAMESPACE,
    read_record_witness,
)

if TYPE_CHECKING:
    from .performance_evidence import EvidenceReader


@lru_cache(maxsize=MAX_MOVES)
def _verify(path: str, envelope: str) -> None:
    """Reuse legal replay only for the same exact immutable witness contents."""
    value = json.loads(envelope)
    body = value["record"]
    canonical = json.dumps(
        body, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()
    expected = hashlib.sha256(canonical).hexdigest()
    if value["sha256"] != expected:
        msg = "Record witness hash mismatch."
        raise ValueError(msg)
    if Path(path).name != f"{body['moves_since_start']:06d}.json":
        msg = "Record filename differs from its certified score."
        raise ValueError(msg)
    checked = read_record_witness(Path(path), run_id=body["run_id"])
    if checked.witness_sha256 != expected:
        msg = "Record changed during verification; refresh before retrying."
        raise ValueError(msg)


def load_archive_history(
    reader: EvidenceReader, inherited: set[str]
) -> tuple[dict[str, Any], ...]:
    """Read certified records; inherited contains verified ancestor incarnations.

    This is independent discovery history, including records newer than a restored
    checkpoint. No source graph, model, archive writer or external parent is opened.
    Missing archives are normal for older experiments; invalid witnesses are visible
    warnings and never contribute a score or replay.
    """
    directory = reader.root / NAMESPACE
    if directory.is_symlink():
        reader.warnings.append(f"{directory}: record archive must not be a symlink")
        return ()
    identities = {
        record.get("rollout_outcomes", {}).get("run_id")
        for record in reader.publications.values()
        if isinstance(record.get("rollout_outcomes"), dict)
    } - {None}
    rows = []
    for path in reader.paths(directory, "*.json", MAX_MOVES):
        if path.is_symlink():
            reader.warnings.append(f"{path}: record witness must not be a symlink")
            continue
        value = reader.read(path, limit=MAX_WITNESS_BYTES)
        if not value:
            continue
        try:
            _verify(str(path), json.dumps(value, sort_keys=True, allow_nan=False))
            body = value["record"]
            if identities and body["run_id"] not in identities:
                reader.warnings.append(
                    f"{path}: certified record belongs to another scientific run"
                )
                continue
            moves = body["moves_since_start"]
            rows.append({
                "time": body["timestamp_utc"],
                "moves": moves,
                "total_points": body["total_points"],
                "sha256": value["sha256"],
                "run_id": body["run_id"],
                "origin": body["origin"],
                "state_ref_payload": body["state_ref_payload"],
                "is_terminal": body["is_terminal"],
                "inherited": body["origin"]["incarnation"] in inherited,
                "graph_membership": "unverified",
            })
        except (OSError, ValueError, TypeError, KeyError, RecursionError) as exc:
            reader.warnings.append(f"{path}: invalid certified record: {exc}")
    return tuple(rows)
