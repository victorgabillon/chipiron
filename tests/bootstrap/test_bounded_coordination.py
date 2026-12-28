"""Repeated bounded interactions consume slots without retaining historical readers."""

from typing import TYPE_CHECKING

import pytest

from chipiron.bootstrap import bounded_transitions as t
from chipiron.bootstrap.bounded_contract import (
    Accepted,
    ContractError,
    Job,
    JobRecord,
    Ready,
    ReadyRecord,
    Ref,
    Source,
    record_ref,
)
from chipiron.bootstrap.coordination import prepared_dataset_roots, publish_transition

if TYPE_CHECKING:
    from pathlib import Path

    from chipiron.bootstrap.bounded_contract import Record


def test_four_interactions_release_consumed_work(tmp_path: Path) -> None:
    """Four rounds reuse the same bounded slots; history does not keep them full."""
    frame = t.initialize("a" * 64, "b" * 64)
    records: dict[Ref, Record] = {}
    proof = Ref("proof.json", "c" * 64, 10)
    history: list[Accepted] = []

    def apply(action: t.Transition, cycle: int) -> None:
        nonlocal frame
        result = publish_transition(
            tmp_path,
            frame,
            t.Boundary(frame.context, frame.state.revision, cycle),
            action,
            records,
            max_bytes=65536,
        )
        assert isinstance(result, t.Change)
        frame = result.frame
        records.update((record_ref(r), r) for r in result.records)

    for generation in range(1, 5):
        selected = Source(str(generation), generation, "d" * 64, generation, 0)
        apply(t.Offer(selected), generation)
        job = JobRecord(
            frame.context,
            Job(
                str(generation),
                "EXTRACT",
                selected,
                proof,
                proof,
                proof,
                "ADMITTED",
                None,
                None,
                None,
                None,
                None,
                None,
            ),
        )
        apply(t.AdmitDataset(job), generation)
        accepted = Accepted(str(generation), f"{generation:064x}")
        history.append(accepted)
        apply(t.BindDataset(job, accepted), generation)
        assert frame.state.dataset_job is not None
        prepared = records[frame.state.dataset_job]
        assert isinstance(prepared, JobRecord)
        root = f"pipeline/prepared_inputs_v1/{accepted.descriptor_sha256}"
        entry = f"{root}/.rows.jsonl.shared-preparation-v1/entry"
        split = Ref(f"{entry}/split.json", "c" * 64, 10)
        ready = ReadyRecord(
            frame.context,
            Ready(
                accepted,
                selected,
                proof,
                Ref(f"{root}/rows.jsonl", "c" * 64, 10),
                "e" * 64,
                Ref(f"{entry}/complete.json", "f" * 64, 10),
                split,
                (("split.json", split),),
                str(generation),
            ),
        )
        apply(t.PublishReady(prepared, ready), generation)
        assert frame.state.dataset_job is None
        assert prepared_dataset_roots([ready]) == {accepted.descriptor_sha256}
        training = JobRecord(
            frame.context,
            Job(
                f"train-{generation}",
                "TRAIN",
                selected,
                proof,
                proof,
                proof,
                "ADMITTED",
                accepted,
                record_ref(ready),
                proof,
                str(generation),
                generation,
                None,
            ),
        )
        apply(t.AdmitCohort(training, ready, 1), generation)
        assert frame.state.ready is None
        assert prepared_dataset_roots([training]) == {accepted.descriptor_sha256}
        apply(t.AcceptCohort(training, accepted, None, None), generation)
        assert frame.state.cohort is None
        assert frame.state.learning_debt is None
        assert frame.state.last_accepted_round == generation
        assert frame.state.last_consumed_generation == generation
        assert prepared_dataset_roots([]) == frozenset()
        assert len(history) == generation
        with pytest.raises(ContractError, match="revision"):
            t.transition(
                frame,
                t.Boundary(frame.context, 0, generation),
                t.Admission(True),
                records,
            )


def test_morpion_ready_keeps_its_original_inventory() -> None:
    """The generic inventory does not weaken existing Morpion decoders."""
    from chipiron.environments.morpion.bootstrap.continuous_contract import (
        Ready as MorpionReady,
    )
    from chipiron.environments.morpion.bootstrap.continuous_contract import (
        ReadyRecord as MorpionReadyRecord,
    )
    from tests.environments.test_morpion_continuous_contract import ready_frame

    _, record = ready_frame()
    metadata = record.payload.to_metadata()
    assert MorpionReady.from_metadata(metadata).to_metadata() == metadata
    del metadata["files"]["relational.pt"]
    with pytest.raises(ContractError, match="inventory"):
        MorpionReady.from_metadata(metadata)

    generic = Ready.from_metadata(metadata)
    with pytest.raises(ContractError, match="inventory"):
        MorpionReadyRecord(record.context, generic)
