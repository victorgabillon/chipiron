"""Actual live consumer dispatch uses compact sources and a single authority.

Reuse the four legal rows, real monitored launch and native preparation fixture.
Only kernel participant registration is replaced by that fixture; no authority,
claim, proposal, numerical computation or acceptance lookup is mocked here.
"""

import time
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import pytest

from chipiron.environments.morpion.bootstrap import (
    continuous_dataset,
    continuous_publication,
    continuous_training,
    dataset_publication,
    live_state,
    managed_sessions,
    prepared_dataset,
    run_state,
    training_publication,
)
from chipiron.environments.morpion.bootstrap.checkpoint_patch_receipts import (
    CheckpointPatchReceiptError,
    receipt_ledger,
)
from chipiron.environments.morpion.bootstrap.derived.provenance import atomic_json
from chipiron.environments.morpion.bootstrap.generation_publication_io import (
    growth_receipt_ownership,
)
from chipiron.environments.morpion.bootstrap.pipeline_artifacts import (
    MorpionReevaluationCursor,
    reevaluation_cursor_to_dict,
)
from chipiron.environments.morpion.bootstrap.reevaluation_transaction import (
    TRANSACTION_KEY,
)
from chipiron.environments.morpion.bootstrap.worker_result_io import publication_record
from tests.environments.test_morpion_live_consumer_authority import _commit
from tests.environments.test_morpion_live_consumer_authority import consumer as consumer
from tests.environments.test_morpion_live_consumer_authority import (
    live_fixture as live_fixture,
)
from tests.environments.test_morpion_live_consumer_authority import (
    monitored as monitored,
)

if TYPE_CHECKING:
    from types import SimpleNamespace


def _running(fixture: SimpleNamespace, role: str) -> None:
    """Use the dispatch clock actually consumed by the ordinary native reader."""
    atomic_json(
        fixture.paths.pipeline_dir / "worker_processes" / f"{role}.json",
        {
            "identity": fixture.identity,
            "phase": "running",
            "job_started_monotonic_s": time.monotonic(),
        },
    )


@pytest.mark.parametrize("cursor_ahead_of_cut", [False, True])
def test_live_dispatch_prepares_trains_and_accepts_without_recovery(
    consumer: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
    cursor_ahead_of_cut: bool,
) -> None:
    """Exercise both actual entrypoints, native preparation and real model results."""
    f = consumer
    if cursor_ahead_of_cut:
        # A routing fixture, not a numerical EMA witness: install a complete
        # accepted cursor through its existing owner while recovery stays old.
        cursor = MorpionReevaluationCursor(
            evaluator_generation=1,
            evaluator_name="fixture",
            model_bundle_path="model",
            next_node_cursor=None,
            updated_at_utc="2026-12-27T00:00:00Z",
            tree_generation=2,
            completed_full_pass_count=1,
            last_patch_id="live-patch",
        )
        proposed = replace(
            f.state,
            metadata={
                **f.state.metadata,
                TRANSACTION_KEY: {
                    **f.state.metadata[TRANSACTION_KEY],
                    "accepted_cursor": reevaluation_cursor_to_dict(cursor),
                },
            },
        )
        with growth_receipt_ownership(f.paths):
            f.state = _commit(f, proposed, role="growth")
        with pytest.raises(CheckpointPatchReceiptError, match="accepted cursor"):
            receipt_ledger(f.state)

    def no_recovery(*_args: Any, **_kwargs: Any) -> Any:
        pytest.fail("Live dispatch read the recovery head")

    for module in (
        dataset_publication,
        training_publication,
        prepared_dataset,
        managed_sessions,
        run_state,
        continuous_publication,
    ):
        monkeypatch.setattr(module, "load_bootstrap_run_state", no_recovery)
    _running(f, "training_worker")
    assert not continuous_training.run_live_training(
        f.args, f.paths, f.incarnation, f.identity
    )
    _running(f, "dataset_worker")
    assert continuous_dataset.run_live_dataset(
        f.args, f.paths, f.incarnation, f.identity
    )
    assert not f.paths.pipeline_dataset_claim_path_for_generation(2).exists()
    _running(f, "training_worker")
    assert continuous_training.run_live_training(
        f.args, f.paths, f.incarnation, f.identity
    )
    assert not f.paths.pipeline_training_claim_path_for_generation(2).exists()
    with growth_receipt_ownership(f.paths):
        root = live_state.read_owned(f.paths, f.incarnation)
        state = live_state.scientific_state(root)
        record = publication_record(state, 2)
        assert record["accepted_dataset"]
        assert record["accepted_training"]
        assert len(record["continuous_consumed"]) == 1
        assert root["workers"]["dataset_worker"]["job"] is None
        assert root["workers"]["training_worker"]["job"] is None
        frame = continuous_publication.load_frame(f.paths, state)
        assert frame.state.last_accepted_round == 1
        assert frame.state.cohort is None
        assert state.active_evaluator_name == f.state.active_evaluator_name
    assert f.paths.run_state_path.read_bytes() == f.recovery


def test_live_dispatch_does_not_readmit_an_uncertain_publication(
    consumer: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failure after immutable publish cannot be reported as no-work or retried."""
    f = consumer
    _running(f, "dataset_worker")
    publish = dataset_publication.publish_dataset

    def uncertain(*args: Any, **kwargs: Any) -> Any:
        publish(*args, **kwargs)
        message = "publication response lost"
        raise OSError(message)

    monkeypatch.setattr(dataset_publication, "publish_dataset", uncertain)
    with pytest.raises(OSError, match="publication response lost"):
        continuous_dataset.run_live_dataset(f.args, f.paths, f.incarnation, f.identity)
    with growth_receipt_ownership(f.paths):
        root = live_state.read_owned(f.paths, f.incarnation)
        assert root["workers"]["dataset_worker"]["job"] is not None
        state = live_state.scientific_state(root)
        assert "accepted_dataset" not in publication_record(state, 2)
    assert not f.paths.pipeline_dataset_claim_path_for_generation(2).exists()
    with pytest.raises(ValueError, match="already has a live job"):
        continuous_dataset.run_live_dataset(f.args, f.paths, f.incarnation, f.identity)
    assert f.paths.run_state_path.read_bytes() == f.recovery


def test_live_dispatch_obeys_closed_barrier_before_creating_a_claim(
    consumer: SimpleNamespace,
) -> None:
    """A pending Source is not permission to start new work during a cut."""
    f = consumer
    with growth_receipt_ownership(f.paths):
        live_state.request_barrier_owned(f.paths, f.incarnation, reason="periodic")
    assert not continuous_dataset.run_live_dataset(
        f.args, f.paths, f.incarnation, f.identity
    )
    assert not continuous_training.run_live_training(
        f.args, f.paths, f.incarnation, f.identity
    )
    assert not f.paths.pipeline_dataset_claim_path_for_generation(2).exists()
    assert not f.paths.pipeline_training_claim_path_for_generation(2).exists()
    assert f.paths.run_state_path.read_bytes() == f.recovery
