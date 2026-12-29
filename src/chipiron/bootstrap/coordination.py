"""Publish bounded-policy proposals under a caller's existing state owner.

Records precede the accepted-state save. Publishing a record grants no authority;
the adapter authenticates inputs and commits the proposed frame with its science.
"""

import hashlib
import os
import uuid
from typing import TYPE_CHECKING

from . import bounded_transitions as transitions
from .bounded_contract import (
    Context,
    ControlRecord,
    JobRecord,
    Opportunity,
    Population,
    ReadyRecord,
    Ref,
    Reservation,
    encode_record,
    record_ref,
    require,
)
from .observation import hashed, observed

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Mapping
    from pathlib import Path

    from .bounded_contract import Record


@observed("io.closure_reference", detail=False)
def file_reference(root: Path, path: Path) -> Ref:
    """Describe a contained file; reject symlinked paths before opening."""
    require(
        path.is_relative_to(root)
        and not any(p.is_symlink() for p in (path, *path.parents)),
        "Symlinked or escaping publication path.",
    )
    require(path.is_file(), "Expected regular evidence file.")
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
        hashed(path, stream, digest)
    return Ref(path.relative_to(root).as_posix(), digest, path.stat().st_size)


def put_record(root: Path, record: Record, *, max_bytes: int) -> Ref:
    """Fsync and install the existing canonical envelope without overwriting."""
    ref = record_ref(record)
    return publish_bytes(root, ref, encode_record(record), max_bytes=max_bytes)


def publish_bytes(root: Path, ref: Ref, body: bytes, *, max_bytes: int) -> Ref:
    """Install exactly referenced immutable bytes before any authority is saved."""
    require(len(body) <= max_bytes, "Continuous descriptor exceeds bound.")
    require(
        len(body) == ref.bytes and hashlib.sha256(body).hexdigest() == ref.sha256,
        "Proposed publication bytes differ from reference.",
    )
    final = root / ref.path
    require(
        not any(p.is_symlink() for p in (final, *final.parents)),
        "Symlinked continuous publication path.",
    )
    final.parent.mkdir(parents=True, exist_ok=True)
    if final.exists():
        require(file_reference(root, final) == ref, "Conflicting continuous object.")
        return ref
    temporary = final.parent / (".pending-" + uuid.uuid4().hex)
    try:
        with temporary.open("xb") as output:
            output.write(body)
            output.flush()
            os.fsync(output.fileno())
        try:
            os.link(temporary, final)
        except FileExistsError:
            require(
                file_reference(root, final) == ref, "Conflicting continuous object."
            )
        descriptor = os.open(final.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
    finally:
        temporary.unlink(missing_ok=True)
    return ref


def publish_transition(
    root: Path,
    frame: transitions.Frame,
    boundary: transitions.Boundary,
    action: transitions.Transition,
    records: Mapping[Ref, Record],
    *,
    max_bytes: int,
) -> transitions.Change | transitions.NoWork:
    """Apply the shared transition and durably publish its immutable records."""
    result = transitions.transition(frame, boundary, action, records)
    if isinstance(result, transitions.Change):
        for record in result.records:
            put_record(root, record, max_bytes=max_bytes)
    return result


def prepared_dataset_roots(records: Iterable[Record]) -> frozenset[str]:
    """Retain admitted readers and pending/reserved comparison populations.

    Historical acceptance alone is not an operational reader. Recovery cuts may
    independently retain bytes after these roots disappear (Morpion PR199).
    """
    roots: set[str] = set()
    for record in records:
        payload = record.payload
        if isinstance(record, (JobRecord, ReadyRecord)):
            accepted = record.payload.accepted_dataset
            if accepted is not None:
                roots.add(accepted.descriptor_sha256)
        elif isinstance(payload, (Opportunity, Population)):
            roots.add(payload.accepted_dataset.descriptor_sha256)
    return frozenset(roots)


def slot_records(
    frame: transitions.Frame, read_record: Callable[[Ref, Context], Record]
) -> dict[Ref, Record]:
    """Resolve only active slot dependencies through the adapter's verified decoder."""
    result: dict[Ref, Record] = {}
    pending = [
        r
        for r in (
            frame.state.dataset_job,
            frame.state.ready,
            frame.state.cohort,
            frame.state.reserved_promotion,
            frame.state.pending_promotion,
        )
        if r is not None
    ]
    while pending:
        ref = pending.pop()
        if ref in result:
            continue
        require(len(result) < 20, "Continuous live closure exceeds slot bound.")
        record = read_record(ref, frame.context)
        result[ref] = record
        if isinstance(record, JobRecord) and record.payload.ready is not None:
            pending.append(record.payload.ready)
        if isinstance(record, ControlRecord) and isinstance(
            record.payload, Reservation
        ):
            value = record.payload
            pending.extend(
                r
                for r in (
                    value.opportunity,
                    value.population,
                    value.comparison_job,
                    value.comparison,
                )
                if r is not None
            )
    return result
