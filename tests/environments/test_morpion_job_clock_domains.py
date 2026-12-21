"""Training acceptance keeps immutable bounds across modest wall-clock slewing."""

import time
from typing import TYPE_CHECKING, Any

import pytest

from chipiron.environments.morpion.bootstrap import (
    continuous_publication as publication,
)
from chipiron.environments.morpion.bootstrap import training_publication as training
from chipiron.environments.morpion.bootstrap.continuous_contract import (
    Budget,
    ControlRecord,
    JobRecord,
)
from chipiron.environments.morpion.bootstrap.pipeline.stages import (
    run_pipeline_training_stage,
)
from chipiron.environments.morpion.bootstrap.run_state import load_bootstrap_run_state
from tests.environments.morpion_fenced_dataset_helpers import run_dataset
from tests.environments.test_morpion_continual_publication import grow
from tests.environments.test_morpion_continuous_runtime import continuous as continuous
from tests.environments.test_morpion_continuous_runtime import fixture
from tests.environments.test_morpion_learning_schedule import monitored as monitored

if TYPE_CHECKING:
    from pathlib import Path


@pytest.mark.fast
@pytest.mark.usefixtures("continuous")
@pytest.mark.parametrize(
    ("ttl", "wall_shift", "extension", "error"),
    [
        (120, 1.0, 0, None),
        (120, -1.0, 0, None),
        (120, 6.0, 0, "Preparation allowance exhausted or clock changed"),
        (120, 121.0, 0, "Job claim expired"),
        (120, 0.0, 10, "Job clock exceeds original dispatch or claim"),
        (50000, 0.0, 10, "Job clock exceeds original dispatch or claim"),
    ],
)
def test_native_training_acceptance_clock_domains(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    ttl: int,
    wall_shift: float,
    extension: int,
    error: str | None,
) -> None:
    """Use actual admission, training and acceptance; never renew the stored proof."""
    args, paths = fixture(tmp_path / "run")
    generation = grow(args).generation
    run_dataset(args, generation=generation)
    accept = training.accept_training
    read_ref = publication.read_ref
    wall = time.time
    observed = []

    def accept_with_clock(p: Any, reference: Any) -> Any:
        state = load_bootstrap_run_state(paths.run_state_path)
        frame = publication.load_frame(paths, state)
        assert frame.state.cohort is not None
        job = publication.read_record(paths, frame.state.cohort, frame.context)
        assert isinstance(job, JobRecord)
        budget = publication.read_record(paths, job.payload.budget, frame.context)
        assert isinstance(budget, ControlRecord) and isinstance(budget.payload, Budget)
        proof = budget.payload.clock_evidence
        proof_path = paths.work_dir / proof.path
        original = proof_path.read_bytes()

        def altered_ref(root: Any, ref: Any) -> Any:
            value = read_ref(root, ref)
            if extension and ref == proof:
                # Exercise deadline validation independently of content hashing:
                # even a verified proof must not exceed either original bound.
                return {
                    **value,
                    "deadline": value["deadline"] + extension,
                    "utc_deadline": value["utc_deadline"] + extension,
                }
            return value

        with monkeypatch.context() as shifted:
            shifted.setattr(time, "time", lambda: wall() + wall_shift)
            shifted.setattr(publication, "read_ref", altered_ref)
            try:
                return accept(p, reference)
            finally:
                assert proof_path.read_bytes() == original
                observed.append(True)

    monkeypatch.setattr(training, "accept_training", accept_with_clock)
    if error is not None:
        with pytest.raises(ValueError, match=error):
            run_pipeline_training_stage(
                args, generation=generation, claim_ttl_seconds=ttl
            )
    else:
        result = run_pipeline_training_stage(
            args, generation=generation, claim_ttl_seconds=ttl
        )
        assert result.training_status == "done"
    state = load_bootstrap_run_state(paths.run_state_path)
    assert publication.load_frame(paths, state).state.last_accepted_round == (
        1 if error is None else 0
    )
    assert observed == [True]
