"""Same-Dataset disposable recovery and durable first-consumption evidence."""

import os
import shutil
from dataclasses import replace
from typing import TYPE_CHECKING, Any

from . import continuous_publication as publication
from . import prepared_dataset_storage as storage
from .continuous_contract import JobRecord, ReadyRecord, Ref, record_ref, require
from .continuous_lifecycle import remaining
from .generation_publication_io import growth_receipt_ownership
from .live_state import KEY as LIVE_KEY
from .worker_result_io import publication_record, with_source_reference

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from .bootstrap_args import MorpionBootstrapArgs
    from .bootstrap_paths import MorpionBootstrapPaths
    from .run_state import MorpionBootstrapRunState


def _metadata_refs(ready: ReadyRecord) -> tuple[Ref, ...]:
    """Small original native descriptors, including nondeterministic build metadata."""
    files = dict(ready.payload.files)
    return (
        files["flat.manifest.json"],
        files["relational.manifest.json"],
        ready.payload.native_complete,
    )


def _metadata_backup(ref: Ref) -> Ref:
    return Ref(
        f"pipeline/continuous_v1/proofs/{ref.sha256}.json", ref.sha256, ref.bytes
    )


def preserve_recovery_metadata(
    paths: MorpionBootstrapPaths, ready: ReadyRecord
) -> None:
    """Freeze exact small descriptors before Ready; its existing hashes authenticate them."""
    for ref in _metadata_refs(ready):
        value = publication.read_ref(paths, ref)
        require(
            publication.put_proof(paths, value) == _metadata_backup(ref),
            "Native metadata must use canonical JSON for exact recovery.",
        )


def has_consumed(
    paths: MorpionBootstrapPaths,
    state: MorpionBootstrapRunState,
    ready: ReadyRecord,
    job: JobRecord | None = None,
) -> bool:
    """Read authenticated compact evidence without requiring retired tensor payloads."""
    record = publication_record(state, ready.payload.source.generation)
    for raw in record.get("continuous_consumed", []):
        proof = publication.read_ref(paths, Ref.from_metadata(raw))
        if proof["ready"] == record_ref(ready).to_metadata() and (
            job is None or proof["job_id"] == job.payload.id
        ):
            return True
    return False


def consumed_update(
    paths: MorpionBootstrapPaths,
    state: MorpionBootstrapRunState,
    job: JobRecord,
    ready: ReadyRecord,
) -> MorpionBootstrapRunState:
    """Propose a proof after the caller validates its active, leased reader."""
    require(job.payload.ready == record_ref(ready), "Reader Ready binding changed.")
    publication.authenticate_job(paths, state, job)
    if has_consumed(paths, state, ready, job):
        return state
    proof = publication.put_proof(
        paths,
        {
            "job_id": job.payload.id,
            "job": record_ref(job).to_metadata(),
            "ready": record_ref(ready).to_metadata(),
        },
    ).to_metadata()
    return with_source_reference(
        state, job.payload.source.generation, "continuous_consumed", proof
    )


def consumed_owned(
    paths: MorpionBootstrapPaths,
    job: JobRecord,
    ready: ReadyRecord,
    *,
    deadline: float,
    read_current: Callable[[], MorpionBootstrapRunState] | None = None,
    publish_owned: Callable[[MorpionBootstrapRunState], None] | None = None,
) -> None:
    """Commit before yielding a native reader; caller already holds artifact/native leases."""
    # Deferred runtime import: both modules are initialized before consumption.
    from .prepared_dataset import (  # pylint: disable=cyclic-import
        _continuous_reader_state,
        _state_access,
    )

    read_current, publish_owned = _state_access(paths, read_current, publish_owned)
    with growth_receipt_ownership(paths, wait=True, wait_until=deadline):
        state = _continuous_reader_state(
            paths, job, ready, deadline=deadline, state=read_current()
        )
        proposed = consumed_update(paths, state, job, ready)
        if proposed is not state:
            publish_owned(proposed)


def recover_before_consumption(
    paths: MorpionBootstrapPaths,
    args: MorpionBootstrapArgs,
    job: JobRecord,
    ready: ReadyRecord,
    record: dict[str, Any],
    root: Path,
    *,
    deadline: float,
    read_current: Callable[[], MorpionBootstrapRunState] | None = None,
    publish_owned: Callable[[MorpionBootstrapRunState], None] | None = None,
) -> None:
    """Rebuild only disposable bytes at the same stable path, under the reader allowance."""
    from chipiron.environments.morpion.players.evaluators.neural_networks.training import (
        MorpionTrainingArgs,
    )
    from chipiron.environments.morpion.players.evaluators.neural_networks.training.shared_preparation import (
        _Budget,
        _ownership,
        prepare_shared_inputs,
    )

    from .generation_publication_io import file_digest, sync_artifact
    from .prepared_dataset import _read_unowned, _state_access
    from .prepared_dataset_recipe import dataset_recipe

    read_current, publish_owned = _state_access(paths, read_current, publish_owned)
    # Accepted rows are permanent scientific evidence, never a repair target.
    source = storage.verify_reference(paths, ready.payload.accepted_rows.to_metadata())
    state = _read_unowned(paths, read_current, deadline=deadline)
    native = root / ".rows.jsonl.shared-preparation-v1"
    expected = (
        ready.payload.rows,
        ready.payload.native_complete,
        *(ref for _, ref in ready.payload.files),
    )
    invalid = False
    for ref in expected:
        path = paths.work_dir / ref.path
        require(
            not path.is_symlink() and not any(p.is_symlink() for p in path.parents),
            "Symlinked continuous input.",
        )
        if (
            not path.is_file()
            or path.stat().st_size != ref.bytes
            or file_digest(path) != ref.sha256
        ):
            invalid = True
    if not invalid:
        return
    require(
        state.metadata.get(LIVE_KEY, {}).get("mode") != "live",
        "Corrupt live inputs fence the incarnation; legacy input repair is unsupported.",
    )
    consumed = has_consumed(paths, state, ready)
    # Record the failed disposable input before repair or refusal. Scientific
    # acceptance and the admitted job remain unchanged and pinned.
    from .continuous_contract import Disposition

    with growth_receipt_ownership(paths, wait=True, wait_until=deadline):
        current = read_current()
        publication.authenticate_job(paths, current, job)
        current = publication.attach_disposition(
            paths,
            current,
            Disposition(
                record_ref(job),
                "failed_incomplete",
                None if consumed else record_ref(ready),
                publication.load_frame(paths, current).state.learning_debt,
            ),
        )
        publish_owned(current)
    require(not consumed, "Corrupt input after consumption is not recoverable.")
    # Never reconstruct timestamps/timings or replace the immutable Ready record.
    # Missing or altered backups fail closed before deleting any disposable input.
    metadata = {
        ref: publication.read_ref(paths, _metadata_backup(ref))
        for ref in _metadata_refs(ready)
    }
    relational = metadata[dict(ready.payload.files)["relational.manifest.json"]]
    rows_mtime_ns = relational["source_rows_mtime_ns"]
    require(
        type(rows_mtime_ns) is int  # pylint: disable=unidiomatic-typecheck
        and rows_mtime_ns > 0,
        "Invalid original row mtime.",
    )
    budget = remaining(paths, job)
    clock = publication.read_ref(paths, budget.clock_evidence)
    deadline = min(deadline, clock["deadline"])
    from .continuous_resources import COMMIT_HEADROOM, logical_bytes, reserve_recovery

    assert args.continual_learning is not None
    key = ready.payload.accepted_dataset.descriptor_sha256
    with growth_receipt_ownership(paths, wait=True, wait_until=deadline):
        current = read_current()
        publication.authenticate_job(paths, current, job)
        require(
            not has_consumed(paths, current, ready),
            "Corrupt input after consumption is not recoverable.",
        )
        current = reserve_recovery(paths, current, args.continual_learning, key)
        record = storage.entries(current)[key]
        publish_owned(current)
    native.mkdir(exist_ok=True)
    with _ownership(native, deadline=deadline):
        entry = native / "entry"
        if entry.exists():
            require(
                entry.is_dir()
                and not entry.is_symlink()
                and not any(p.is_symlink() for p in entry.rglob("*")),
                "Unsafe disposable native entry.",
            )
            shutil.rmtree(entry)
        rows = root / "rows.jsonl"
        if rows.exists():
            rows.unlink()
        shutil.copyfile(source, rows)
        sync_artifact(rows, paths.work_dir)
    recipe = dataset_recipe(args, rows)
    require(
        recipe is not None and recipe.identity() == record["recipe"],
        "Recovery recipe changed.",
    )
    assert recipe is not None
    limits = replace(
        _Budget.configured(),
        scratch_bytes=record["reserved_bytes"] - ready.payload.rows.bytes,
    )
    with prepare_shared_inputs(
        rows,
        fraction=recipe.fraction,
        seed=recipe.seed,
        max_rows=recipe.max_rows,
        row_chunk_size=recipe.row_chunk_size,
        budget=limits,
        deadline=deadline,
    ) as prepared:
        require(prepared is not None, "Recovery cannot use private fallback.")
        assert prepared is not None
        prepared.prepare_split(
            MorpionTrainingArgs(
                dataset_file=rows,
                output_dir=root / "unused",
                model_kind="linear",
                stable_validation_split=True,
                validation_fraction=recipe.fraction,
                validation_seed=recipe.seed,
            ),
            recipe.max_rows,
        )
    with _ownership(native, deadline=deadline):
        # Restore descriptive metadata only after every rebuilt scientific payload
        # (accepted rows, both tensors and split) matches the original Ready bytes.
        for ref in expected:
            if ref not in metadata:
                storage.verify_reference(paths, ref.to_metadata())
        os.utime(rows, ns=(rows.stat().st_atime_ns, rows_mtime_ns))
        sync_artifact(rows, paths.work_dir)
        for ref in metadata:
            backup = storage.verify_reference(
                paths, _metadata_backup(ref).to_metadata()
            )
            destination = paths.work_dir / ref.path
            temporary = destination.with_name(".restore-" + destination.name)
            require(not temporary.is_symlink(), "Symlinked metadata recovery path.")
            shutil.copyfile(backup, temporary)
            sync_artifact(temporary, paths.work_dir)
            os.replace(temporary, destination)
            sync_artifact(destination, paths.work_dir)
        for ref in expected:
            storage.verify_reference(paths, ref.to_metadata())
    remaining(paths, job)
    materialized = logical_bytes(root) + COMMIT_HEADROOM
    require(materialized <= record["reserved_bytes"], "Recovery exceeded reservation.")
    with growth_receipt_ownership(paths, wait=True, wait_until=deadline):
        current = read_current()
        publication.authenticate_job(paths, current, job)
        data = storage.entries(current)
        data[key] = {**data[key], "reserved_bytes": materialized}
        publish_owned(storage.updated(current, data))
