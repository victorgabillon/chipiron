"""A retained accepted drain agrees with the independent native cold reader."""

from typing import TYPE_CHECKING, Any

import pytest
import torch

from chipiron.environments.morpion.bootstrap import model_activation as activation
from chipiron.environments.morpion.bootstrap.generation_publication_io import (
    artifact_digest,
    capsule_lease,
    committed_evaluator,
    publication_records,
)
from chipiron.environments.morpion.bootstrap.run_state import load_bootstrap_run_state
from chipiron.environments.morpion.bootstrap.runtime.runner import (
    AnemoneMorpionSearchRunner,
)
from tests.environments.morpion_activation_helpers import setup_activation
from tests.environments.morpion_fenced_dataset_helpers import local_leaderboard
from tests.environments.test_morpion_model_activation_edges import propose
from tests.environments.test_morpion_unique_node_budget import payload

if TYPE_CHECKING:
    from pathlib import Path


@pytest.mark.parametrize("layout", ["sharded", "json-zst"])
def test_retained_drain_matches_cold_and_next_selection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, layout: str
) -> None:
    """Keep exact graph/origins/RNG, lazy input pins and one EMA application."""
    local_leaderboard(monkeypatch, tmp_path)
    args, paths, before = setup_activation(
        tmp_path / "work", layout=layout, model_only_activation=True, blend_alpha=0.1
    )
    request = activation.prepare_model_activation_request(paths, training_generation=1)
    candidate = paths.work_dir / request["candidate"]["path"]
    candidate_digest = artifact_digest(candidate)
    assert propose(args).patch_written
    first_head = publication_records(before.metadata)[-1]["id"]
    accept = AnemoneMorpionSearchRunner.accept_activation_drain
    references: list[AnemoneMorpionSearchRunner] = []
    retained: list[AnemoneMorpionSearchRunner] = []

    def accepted(
        self: AnemoneMorpionSearchRunner, generation: int, digest: str
    ) -> None:
        runtime = self._require_runtime()
        identities = {
            key: id(node) for key, node in runtime._nodes_by_public_id().items()
        }
        state = load_bootstrap_run_state(paths.run_state_path)
        assert state.generation == generation == before.generation + 1
        # Publication.committed has closed its own pins by this point. The
        # transaction's independent pin still protects original lazy payloads.
        with (
            pytest.raises(BlockingIOError),
            capsule_lease(
                paths.work_dir, first_head, version=3, exclusive=True, nonblocking=True
            ),
        ):
            pytest.fail("Live runtime source was unpinned")
        reference, effective = activation._runner(paths, state)
        assert isinstance(reference, AnemoneMorpionSearchRunner)
        references.append(reference)
        _, model = committed_evaluator(paths.work_dir, state)
        with torch.random.fork_rng(devices=[]):
            reference.load_or_create(
                paths.work_dir / state.latest_runtime_checkpoint_path, model, effective
            )
        accept(self, generation, digest)
        assert self._require_runtime() is runtime
        assert identities == {
            key: id(node) for key, node in runtime._nodes_by_public_id().items()
        }
        assert payload(self) == payload(reference)
        warm, cold = self.prediction_origins(), reference.prediction_origins()
        assert warm is not None and cold is not None
        assert (
            warm.current,
            warm.creation,
            warm.parent_checkpoint,
            warm.generation,
        ) == (cold.current, cold.creation, cold.parent_checkpoint, cold.generation)
        assert warm.writes == {} and warm.patch is None and warm.blend_evidence is None
        for origin in warm.current.values():
            assert (
                warm.evidence[origin.evidence_sha256]
                == cold.evidence[origin.evidence_sha256]
            )
        reference.switch_model_evaluator(candidate)
        retained.append(self)

    monkeypatch.setattr(AnemoneMorpionSearchRunner, "accept_activation_drain", accepted)
    rng = torch.get_rng_state().clone()
    try:
        after = activation.activate_model(paths, request)
        assert torch.equal(rng, torch.get_rng_state())
        assert len(retained) == len(references) == 1
        assert retained[0]._runtime is None  # Final acceptance ends warm lifetime.
        assert artifact_digest(candidate) == candidate_digest
        actual, effective = activation._runner(paths, after)
        assert isinstance(actual, AnemoneMorpionSearchRunner)
        references.append(actual)
        _, model = committed_evaluator(paths.work_dir, after)
        actual.load_or_create(
            paths.work_dir / after.latest_runtime_checkpoint_path, model, effective
        )
        assert payload(actual) == payload(references[0])
        actual.grow(1)
        references[0].grow(1)
        assert payload(actual) == payload(references[0])
        with capsule_lease(
            paths.work_dir, first_head, version=3, exclusive=True, nonblocking=True
        ):
            pass
        authority = paths.run_state_path.read_bytes()
        assert activation.activate_model(paths, request) == after
        assert paths.run_state_path.read_bytes() == authority
    finally:
        for reference in references:
            reference.discard_uncommitted_runtime()


def test_old_model_proposal_after_private_preparation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Sealing M2 does not consume late M1 work; its drain is accepted exactly once."""
    from chipiron.environments.morpion.bootstrap.checkpoint_patch_receipts import (
        GrowthPatchReceiptSession,
        receipt_ledger,
    )

    local_leaderboard(monkeypatch, tmp_path)
    args, paths, before = setup_activation(
        tmp_path / "work", model_only_activation=True
    )
    request = activation.prepare_model_activation_request(paths, training_generation=1)
    prepare = GrowthPatchReceiptSession.prepare_activation
    before = load_bootstrap_run_state(paths.run_state_path)
    proposed = []

    def prepare_then_propose(self: Any, previous: Any, result: Any) -> None:
        prepare(self, previous, result)
        if self.publication.activation is not None and not proposed:
            assert load_bootstrap_run_state(paths.run_state_path) == before
            proposed.append(propose(args))
            assert proposed[0].patch_written

    monkeypatch.setattr(
        GrowthPatchReceiptSession, "prepare_activation", prepare_then_propose
    )
    after = activation.activate_model(paths, request)
    assert after.generation == before.generation + 2
    [receipt] = receipt_ledger(after).values()
    assert receipt.committed_generation == before.generation + 1
    assert committed_evaluator(paths.work_dir, after)[0] == request["candidate"]
    assert not paths.pipeline_reevaluation_patch_path.exists()
    authority = paths.run_state_path.read_bytes()
    assert activation.activate_model(paths, request) == after
    assert paths.run_state_path.read_bytes() == authority


@pytest.mark.parametrize("damage", ["generation", "hash", "revision", "invalid"])
def test_unknown_checkpoint_cannot_rebase_origins(damage: str) -> None:
    """Only the exact saved observations can advance a warm transaction."""
    from chipiron.environments.morpion.bootstrap.prediction_origin_tracking import (
        GrowthPredictionOrigins,
    )

    tracker = GrowthPredictionOrigins(generation=2, revision=3, saved=("a" * 64, 3))
    if damage == "revision":
        tracker.revision += 1
    if damage == "invalid":
        tracker.valid = False
    with pytest.raises(ValueError, match="Retained observations differ"):
        tracker.accept_checkpoint(
            3 if damage == "generation" else 2, ("b" if damage == "hash" else "a") * 64
        )
    assert tracker.generation == 2
    assert tracker.saved == ("a" * 64, 3)
