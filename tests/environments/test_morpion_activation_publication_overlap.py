"""Dataset/Training acceptance during activation and exact mailbox/cursor recovery."""

import json
import multiprocessing
import os
import signal
from contextlib import contextmanager, suppress
from typing import TYPE_CHECKING, Any

import pytest

from chipiron.environments.morpion.bootstrap import model_activation as activation
from chipiron.environments.morpion.bootstrap.checkpoint_patch_receipts import (
    receipt_ledger,
)
from chipiron.environments.morpion.bootstrap.generation_publication_io import (
    GrowthOwnershipBlockingIOError,
    committed_evaluator,
    growth_receipt_ownership,
    growth_tree_ownership,
    publication_records,
)
from chipiron.environments.morpion.bootstrap.pipeline_artifacts import (
    load_reevaluation_patch,
)
from chipiron.environments.morpion.bootstrap.run_state import load_bootstrap_run_state
from chipiron.environments.morpion.bootstrap.runtime.runner import (
    AnemoneMorpionSearchRunner,
)
from chipiron.learning.torch_runtime import torch_execution_profile_info
from tests.environments.activation_publication_workload import worker
from tests.environments.morpion_activation_helpers import setup_activation
from tests.environments.morpion_fenced_dataset_helpers import local_leaderboard
from tests.environments.test_morpion_continual_publication import grow
from tests.environments.test_morpion_continuous_runtime import continuous as continuous
from tests.environments.test_morpion_learning_schedule import monitored as monitored
from tests.environments.test_morpion_model_activation_edges import propose

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path


@contextmanager
def workers(args: Any, root: Path) -> Iterator[tuple[Any, Any, Any]]:
    """Spawn without inherited flock descriptors; retain logs and kill owned groups."""
    context = multiprocessing.get_context("spawn")
    entered, release = context.Event(), context.Event()
    profile = torch_execution_profile_info()
    children = []

    def start(stage: str) -> Any:
        child = context.Process(
            target=worker, args=(args, root, stage, entered, release, profile)
        )
        child.start()
        children.append(child)
        return child

    try:
        yield start, entered, release
    finally:
        # A SIGKILLed Event waiter cannot acknowledge Condition.notify_all().
        # Never signal it during cleanup; terminate and reap the owned groups.
        for child in children:
            with suppress(ProcessLookupError):
                os.killpg(child.pid, signal.SIGKILL)
            child.join(timeout=10)
            assert not child.is_alive()
            child.close()


def finished(child: Any) -> None:
    """One bounded join, no retry; the child's log preserves the first error."""
    child.join(timeout=120)
    assert child.exitcode == 0, "See retained worker log"


def setup(
    root: Path, monkeypatch: pytest.MonkeyPatch, *, progressive: bool = False
) -> Any:
    """Train G1, then publish an unlearned G2 with the same real tree/seed."""
    local_leaderboard(monkeypatch, root)
    args, paths, _ = setup_activation(root / "work", model_only_activation=progressive)
    if progressive:
        from tests.environments.test_morpion_prediction_origin_writes import (
            grow as tracked_grow,
        )

        state = tracked_grow(args, paths)
    else:
        state = grow(args)
    assert state.generation == 2
    request = activation.prepare_model_activation_request(paths, training_generation=1)
    (root / "request.json").write_text(json.dumps(request))
    return args, paths, request


def assert_accepted(paths: Any, root: Path, request: Any) -> None:
    """Match exact worker references and the independently restored new evaluator."""
    evidence = json.loads((root / "worker-acceptance-receipt.json").read_text())
    state = load_bootstrap_run_state(paths.run_state_path)
    record = next(
        r
        for r in publication_records(state.metadata)
        if r["generation"] == evidence["source_generation"]
    )
    assert record["accepted_dataset"] == evidence["dataset"]
    assert record.get("accepted_training") == evidence["training"]
    assert record.get("continuous_ready") == evidence["ready"]
    assert committed_evaluator(paths.work_dir, state)[0] == request["candidate"]
    cold = load_bootstrap_run_state(root / "c72-cold-state.json")
    assert cold == state
    restored = json.loads((root / "c72-cold-runtime.json").read_text())
    assert restored["evaluator"] == request["candidate"]
    assert restored["restored_nodes"] == state.tree_size_at_last_save
    assert restored["pid"] != evidence["pid"]


@pytest.mark.parametrize("stage", ["dataset", "training"])
@pytest.mark.parametrize("progressive", [False, True])
def test_worker_accepts_during_private_activation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stage: str, progressive: bool
) -> None:
    """Real accepted rows precede refresh completion and survive cutover/cold restore."""
    args, paths, request = setup(tmp_path, monkeypatch, progressive=progressive)
    lock = paths.pipeline_dir / ".growth_tree_owner.lock"
    inode = lock.stat().st_ino
    with workers(args, tmp_path) as (start, entered, release):
        active = start("activation")
        assert entered.wait(120), "Activation did not reach actual evaluator work"
        with (
            pytest.raises(GrowthOwnershipBlockingIOError),
            growth_tree_ownership(paths),
        ):
            pytest.fail("Tree owner released during activation")
        finished(start(stage))
        evidence = json.loads((tmp_path / "worker-acceptance-receipt.json").read_text())
        paused = json.loads((tmp_path / "private-work-receipt.json").read_text())
        assert evidence["evaluator"] == request["previous_model"]
        assert paused["pid"] != evidence["pid"]
        assert evidence["at_ns"] > paused["at_ns"]
        if stage == "training":
            assert evidence["training"] is not None
        assert (
            active.is_alive()
            and not (tmp_path / "activation-finished-receipt.json").exists()
        )
        release.set()
        finished(active)
        if not progressive:
            refresh = json.loads(
                (tmp_path / "refresh-finished-receipt.json").read_text()
            )
            assert evidence["at_ns"] < refresh["at_ns"]
        finished(start("cold"))
        assert_accepted(paths, tmp_path, request)
    assert lock.stat().st_ino == inode


@pytest.mark.parametrize("drain", [False, True])
def test_interruption_preserves_accepted_dataset_and_drain(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, drain: bool
) -> None:
    """Real process death loses only private M2 RAM; exact accepted work survives."""
    args, paths, request = setup(tmp_path, monkeypatch)
    pending = None
    if drain:
        assert propose(args).patch_written
        pending = load_reevaluation_patch(paths.pipeline_reevaluation_patch_path)
    with workers(args, tmp_path) as (start, entered, _release):
        active = start("activation")
        assert entered.wait(120)
        finished(start("dataset"))
        accepted = load_bootstrap_run_state(paths.run_state_path)
        assert (
            committed_evaluator(paths.work_dir, accepted)[0]
            == request["previous_model"]
        )
        if pending is not None:
            assert pending.patch_id in receipt_ledger(accepted)
            assert paths.pipeline_reevaluation_patch_path.exists()
            assert (
                accepted.metadata["atomic_reevaluation"]["accepted_cursor"]
                == pending.metadata["atomic_reevaluation"]["next_cursor"]
            )
        os.killpg(active.pid, signal.SIGKILL)
        active.join(timeout=10)
        assert active.exitcode == -signal.SIGKILL
        finished(start("cold"))
        assert load_bootstrap_run_state(tmp_path / "c72-cold-state.json") == accepted
    if drain:
        with growth_receipt_ownership(paths):
            request = activation._renew_automatic_request_after_drain(
                paths, accepted, request
            )
    after = activation.activate_model(paths, request)
    assert receipt_ledger(after) == receipt_ledger(accepted)
    assert not paths.pipeline_reevaluation_patch_path.exists()
    with workers(args, tmp_path) as (start, _entered, _release):
        finished(start("cold"))
    assert_accepted(paths, tmp_path, request)


def test_late_old_model_proposal_drains_once_before_cutover(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A second process publishes M1 during real M2 inference; drain precedes cutover."""
    args, paths, request = setup(tmp_path, monkeypatch)
    before = load_bootstrap_run_state(paths.run_state_path)
    with workers(args, tmp_path) as (start, entered, release):
        active = start("activation")
        assert entered.wait(120)
        finished(start("reevaluation"))
        pending = load_reevaluation_patch(paths.pipeline_reevaluation_patch_path)
        assert pending.model_bundle_path == request["previous_model"]["path"]
        assert load_bootstrap_run_state(paths.run_state_path) == before
        assert pending.patch_id not in receipt_ledger(before)
        release.set()
        finished(active)
        finished(start("cold"))
    after = load_bootstrap_run_state(paths.run_state_path)
    observations = json.loads((tmp_path / "refresh-finished-receipt.json").read_text())
    first, second = observations["refreshes"]
    assert first["generation"] == before.generation and not first["receipts"]
    assert first["pending_patch_id"] == second["pending_patch_id"] == pending.patch_id
    assert second["generation"] == before.generation + 1
    assert second["receipts"] == [pending.patch_id]
    assert after.generation == before.generation + 2
    assert set(receipt_ledger(after)) == {pending.patch_id}
    assert (
        receipt_ledger(after)[pending.patch_id].committed_generation
        == before.generation + 1
    )
    assert (
        after.metadata["atomic_reevaluation"]["accepted_cursor"]
        == pending.metadata["atomic_reevaluation"]["next_cursor"]
    )
    assert not paths.pipeline_reevaluation_patch_path.exists()
    [cost] = [
        json.loads(p.read_text())
        for p in (paths.pipeline_dir / "performance").rglob(
            "activation.discarded-*.json"
        )
    ]
    assert cost["reason"] == "old_model_proposal_arrived" and not cost["committed"]
    assert cost["elapsed_s"] > 0
    assert committed_evaluator(paths.work_dir, after)[0] == request["candidate"]
    authority = paths.run_state_path.read_bytes()
    assert activation.activate_model(paths, request) == after
    assert paths.run_state_path.read_bytes() == authority
    assert load_bootstrap_run_state(tmp_path / "c72-cold-state.json") == after


@pytest.mark.usefixtures("continuous")
def test_reserved_promotion_preserves_concurrent_ready_and_training(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The actual managed flat/relational pipeline retains new worker slots at cutover."""
    from chipiron.environments.morpion.bootstrap import (
        continuous_publication as publication,
    )
    from chipiron.environments.morpion.bootstrap import promotion
    from tests.environments.test_morpion_continuous_races import (
        activation_fixture,
        learn,
    )

    # The one-action endgame is exhausted at G2; use the existing branching
    # fixture so G3 is real new work available to the concurrent publishers.
    # Bound this 128-row/two-model fixture's workspace so admission reserves
    # capacity appropriate to the test. Keep the 20 GiB disk floor and 4 GiB scratch.
    args, paths = activation_fixture(
        tmp_path / "work",
        monkeypatch,
        supervisor_limit_seconds=600,
        workspace_mb=8192,
    )
    generation = learn(args, paths)
    learned = load_bootstrap_run_state(paths.run_state_path)
    before = grow(
        args
    )  # No reservation yet: G3 is offered without activating G2's candidate.
    assert before.generation == generation + 1
    assert before.tree_size_at_last_save > learned.tree_size_at_last_save
    promotion.service(paths, args, ttl_seconds=60, owner=None)
    assert promotion.reservation(paths, load_bootstrap_run_state(paths.run_state_path))
    request = activation.prepare_model_activation_request(
        paths, training_generation=generation
    )
    (tmp_path / "request.json").write_text(json.dumps(request))
    with workers(args, tmp_path) as (start, entered, release):
        active = start("continuous")
        assert entered.wait(120)
        finished(start("training"))
        receipt = json.loads((tmp_path / "worker-acceptance-receipt.json").read_text())
        assert receipt["ready"] is not None and receipt["training"] is not None
        state = load_bootstrap_run_state(paths.run_state_path)
        during = publication.load_frame(paths, state)
        assert during.state.last_accepted_round == 2
        assert (
            committed_evaluator(paths.work_dir, state)[0] == request["previous_model"]
        )
        release.set()
        finished(active)
        finished(start("cold"))
        assert_accepted(paths, tmp_path, request)
    after = load_bootstrap_run_state(paths.run_state_path)
    final = publication.load_frame(paths, after)
    assert final.state.last_accepted_round == during.state.last_accepted_round
    assert final.state.incumbent_epoch == during.state.incumbent_epoch + 1
    assert final.state.pending_promotion == during.state.pending_promotion


@pytest.mark.parametrize("damage", ["config", "candidate", "checkpoint"])
def test_private_activation_rechecks_scientific_inputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, damage: str
) -> None:
    """A changed input cannot acquire an activation receipt or advance a cursor."""
    _args, paths, request = setup(tmp_path, monkeypatch)
    original = AnemoneMorpionSearchRunner.refresh_model_estimates
    injected = []
    authority = paths.run_state_path.read_bytes()
    before = load_bootstrap_run_state(paths.run_state_path)

    def corrupt(runner: Any, model: Path) -> Any:
        result = original(runner, model)
        if damage == "config":
            value = json.loads(paths.bootstrap_config_path.read_text())
            value["metadata"]["unexpected_activation_change"] = True
            paths.bootstrap_config_path.write_text(json.dumps(value))
        elif damage == "candidate":
            target = next((paths.work_dir / request["candidate"]["path"]).glob("*.pt"))
            target.write_bytes(b"corrupt candidate after real refresh")
        else:
            target = (
                paths.work_dir / before.latest_runtime_checkpoint_path / "manifest.json"
            )
            target.write_bytes(b"corrupt source after real refresh")
        injected.append(damage)
        return result

    monkeypatch.setattr(AnemoneMorpionSearchRunner, "refresh_model_estimates", corrupt)
    with pytest.raises(ValueError):
        activation.activate_model(paths, request)
    assert injected == [damage]
    assert paths.run_state_path.read_bytes() == authority
    assert receipt_ledger(
        load_bootstrap_run_state(paths.run_state_path)
    ) == receipt_ledger(before)
