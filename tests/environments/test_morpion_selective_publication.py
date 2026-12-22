"""Native selective evidence follows Growth authority, rollback and retention."""

import hashlib
from contextlib import ExitStack
from dataclasses import replace
from typing import TYPE_CHECKING, Any, cast

import pytest

from chipiron.environments.morpion.bootstrap import (
    MorpionBootstrapPaths,
    run_pipeline_growth_stage,
)
from chipiron.environments.morpion.bootstrap.action_comparison_publication import (
    CHUNK_PATH,
    iter_committed_action_chunks,
)
from chipiron.environments.morpion.bootstrap.action_comparisons import (
    iter_action_pairs,
    read_action_comparison_chunk,
)
from chipiron.environments.morpion.bootstrap.checkpoint_patch_receipts import (
    receipt_ledger,
)
from chipiron.environments.morpion.bootstrap.config import (
    MorpionBootstrapRolloutConfig,
    MorpionBootstrapSearchConfig,
    bootstrap_config_from_args,
)
from chipiron.environments.morpion.bootstrap.control import (
    MorpionBootstrapControl,
    save_bootstrap_control,
)
from chipiron.environments.morpion.bootstrap.generation_publication_io import (
    capsule_path,
    committed_evaluator,
    publication_records,
    read_committed_descriptor,
    validate_capsule,
)
from chipiron.environments.morpion.bootstrap.model_activation import (
    _runner,
    activate_model,
    prepare_model_activation_request,
)
from chipiron.environments.morpion.bootstrap.run_state import load_bootstrap_run_state
from chipiron.environments.morpion.bootstrap.runtime.runner import (
    AnemoneMorpionSearchRunner,
    AnemoneMorpionSearchRunnerArgs,
    default_search_args,
)
from chipiron.environments.morpion.bootstrap.scientific_publication_initialization import (
    initialize_scientific_experiment,
)
from tests.environments.morpion_activation_helpers import setup_activation
from tests.environments.morpion_durable_v2_helpers import scientific_args
from tests.environments.morpion_fenced_dataset_helpers import local_leaderboard
from tests.environments.test_morpion_activation_completion import cold_state
from tests.environments.test_morpion_anemone_runner import _make_model_bundle
from tests.environments.test_morpion_growth_admission_contention import (
    held_by_another_process,
)
from tests.environments.test_morpion_prediction_origin_writes import grow
from tests.environments.test_morpion_reevaluation_queue import queued
from tests.environments.test_morpion_rolling_recovery_report import report_module
from tests.environments.test_morpion_rolling_reevaluation import propose
from tests.environments.test_morpion_unique_node_budget import payload

if TYPE_CHECKING:
    from pathlib import Path

    from chipiron.environments.morpion.bootstrap.action_comparisons import (
        ActionComparisonChunk,
    )


def _recipe() -> MorpionBootstrapRolloutConfig:
    """Use a tiny bounded witness; the owner diagnostic uses the proposed 128."""
    return MorpionBootstrapRolloutConfig(
        enabled=True,
        max_extra_steps=2,
        random_seed=11,
        allocation_count=2,
        allocation_random_seed=29,
    )


def _chunks(paths: MorpionBootstrapPaths) -> tuple[ActionComparisonChunk, ...]:
    """Authenticate only the committed corpus through its production reader."""
    return tuple(
        iter_committed_action_chunks(
            paths.work_dir, load_bootstrap_run_state(paths.run_state_path)
        )
    )


def _chunk_bytes(paths: MorpionBootstrapPaths) -> tuple[bytes, ...]:
    """Compare immutable raw returns and replay witnesses, not later tree values."""
    return tuple(chunk.to_bytes() for chunk in _chunks(paths))


def _run(args: Any, paths: MorpionBootstrapPaths, *, max_cycles: int = 1) -> Any:
    """One ordinary cold native Growth invocation with the real receipt session."""
    before = load_bootstrap_run_state(paths.run_state_path)
    runner, _ = _runner(paths, before)
    producer = publication_records(before.metadata)[-1]["scientific_identity"][
        "producer"
    ]["identity"]
    try:
        after = run_pipeline_growth_stage(
            args,
            runner,
            max_cycles=max_cycles,
            checkpoint_bound_receipts=True,
            durable_generation_publication=True,
            scientific_v2_producer=producer,
            closed_scientific_snapshot=True,
        )
        return after, runner.last_growth_steps
    finally:
        runner.discard_uncommitted_runtime()


def test_fresh_scientific_factory_commits_native_genesis_and_growth(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The actual scientific entry point binds fresh evidence before any relaunch."""
    local_leaderboard(monkeypatch, tmp_path)
    root = tmp_path / "work"
    seed = _make_model_bundle(tmp_path / "seed")
    args = replace(
        scientific_args(root),
        runtime_checkpoint_format="sharded",
        tree_branch_limit=100000,
        max_growth_steps_per_cycle=1,
        save_after_seconds=0.0,
        reevaluation_blend_alpha=1.0,
        dataset_target_source="effective",
        use_backed_up_value=None,
        search=MorpionBootstrapSearchConfig(rollout=_recipe()),
    )
    before = initialize_scientific_experiment(
        args,
        bootstrap_config_from_args(args),
        seed_model=seed,
        initial_nodes=2,
    )
    paths = MorpionBootstrapPaths.from_work_dir(root)
    first = _chunks(paths)
    assert before.generation == 1 and len(first) == 1
    assert first[0].observations
    assert dict(first[0].source_identity)["initial_search_seed"] == "4"
    assert dict(first[0].source_identity)["anemone_source_sha256"]
    assert all(len(row.selected_actions) == 2 for row in first[0].observations)
    assert all(row.status == "incomplete" for row in first[0].observations)
    assert not tuple(iter_action_pairs(first))
    saved = first[0].to_bytes()
    after, steps = _run(args, paths)
    chunks = _chunks(paths)
    assert steps == 1 and after.generation == 2
    assert len(chunks) == 2 and chunks[0].to_bytes() == saved
    assert chunks[-1].observations
    records = publication_records(after.metadata)
    for record, chunk in zip(records, chunks, strict=True):
        descriptor = validate_capsule(root, record)
        assert descriptor["action_comparisons"]["sha256"] == chunk.sha256
        assert all(row.generation == record["generation"] for row in chunk.observations)
    ids = [row.observation_id for chunk in chunks for row in chunk.observations]
    assert len(ids) == len(set(ids))


@pytest.mark.parametrize("failure", ["exception", "contention"])
def test_unsaved_growth_and_failed_publication_never_leak_or_duplicate(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    failure: str,
) -> None:
    """A sealed orphan remains non-authoritative; retry publishes identical evidence once."""
    from chipiron.environments.morpion.bootstrap import generation_publication

    local_leaderboard(monkeypatch, tmp_path)
    args, paths, _ = setup_activation(tmp_path / "work", rollout=_recipe())
    original = _chunk_bytes(paths)
    before = load_bootstrap_run_state(paths.run_state_path)
    config_bytes = paths.bootstrap_config_path.read_bytes()
    # Save cadence is a live control; relaunch args bind the sealed configuration.
    save_bootstrap_control(
        MorpionBootstrapControl(
            save_after_seconds=1e15, save_after_tree_growth_factor=1e6
        ),
        paths.control_path,
    )
    try:
        after_unsaved, steps = _run(args, paths, max_cycles=2)
    finally:
        save_bootstrap_control(MorpionBootstrapControl(), paths.control_path)
    assert steps == 1
    assert after_unsaved.generation == before.generation
    assert after_unsaved.cycle_index == before.cycle_index + 2
    assert paths.bootstrap_config_path.read_bytes() == config_bytes
    assert (
        after_unsaved.metadata["bootstrap_config_hash"]
        == before.metadata["bootstrap_config_hash"]
    )
    assert _chunk_bytes(paths) == original
    authority = paths.run_state_path.read_bytes()
    failed: list[bytes] = []
    publish = generation_publication.publish_directory_if_absent

    with ExitStack() as locks, monkeypatch.context() as fault:

        def reject_after_seal(staging: Path, final: Path, root: Path) -> None:
            publish(staging, final, root)
            chunk_path = final / CHUNK_PATH
            if chunk_path.is_file():
                failed.append(chunk_path.read_bytes())
                if failure == "contention":
                    locks.enter_context(
                        held_by_another_process(
                            paths.pipeline_dir / ".growth_patch_consumer.lock"
                        )
                    )
                else:
                    message = "injected publication failure after capsule seal"
                    raise RuntimeError(message)

        fault.setattr(
            generation_publication, "publish_directory_if_absent", reject_after_seal
        )
        if failure == "exception":
            with pytest.raises(RuntimeError, match="injected publication failure"):
                _run(args, paths)
        else:
            deferred, _ = _run(args, paths)
            assert deferred.generation == before.generation
    assert len(failed) == 1
    assert paths.run_state_path.read_bytes() == authority
    assert _chunk_bytes(paths) == original
    after, _ = _run(args, paths)
    chunks = _chunks(paths)
    assert after.generation == before.generation + 1
    assert tuple(chunk.to_bytes() for chunk in chunks[:-1]) == original
    assert chunks[-1].to_bytes() == failed[0]
    ids = [row.observation_id for chunk in chunks for row in chunk.observations]
    assert len(ids) == len(set(ids))


def _budget_runner(layout: str, maximum: int | None) -> AnemoneMorpionSearchRunner:
    """Native runner with identical source/seed context for a safe-prefix oracle."""
    runner = AnemoneMorpionSearchRunner(
        AnemoneMorpionSearchRunnerArgs(
            search_args=default_search_args(rollout=_recipe()),
            random_seed=4,
            max_tree_nodes=maximum,
            runtime_checkpoint_format=layout,
        )
    )
    runner.load_or_create(None, None)
    runner.configure_action_comparisons(
        run_id="selective-budget-oracle",
        source_identity={"source": "fresh-native-budget-oracle"},
        generation=1,
    )
    return runner


def _continuation_state(runner: AnemoneMorpionSearchRunner) -> dict[str, object]:
    """Compare semantic continuation state, excluding incidental DAG parent choice."""
    state = cast("dict[str, Any]", payload(runner))
    return {
        field: state[field]
        for field in (
            "evaluator_version",
            "rng_state",
            "rollout_rng_state",
            "allocation_rng_state",
            "selector_state",
        )
    }


@pytest.mark.parametrize("layout", ["json-zst", "sharded"])
def test_unique_node_rollback_replays_safe_evidence_exactly_once(layout: str) -> None:
    """Compare checkpoint and every retained witness against unrestricted Growth."""
    reference = _budget_runner(layout, None)
    bounded = None
    try:
        reference.grow(1)
        expected = _continuation_state(reference)
        expected_chunk = reference.action_comparison_chunk()
        assert expected_chunk is not None
        first_size = reference.current_tree_size()
        reference.grow(1)
        second_size = reference.current_tree_size()
        next_expected = _continuation_state(reference)
        next_chunk = reference.action_comparison_chunk()
        assert second_size > first_size + 1
        maximum = (first_size + second_size) // 2
        bounded = _budget_runner(layout, maximum)
        bounded.grow(3)
        assert bounded.last_node_budget_stop_reason == (
            "next_complete_expansion_exceeds_unique_node_budget"
        )
        assert bounded.last_growth_steps == 1
        assert bounded.current_tree_size() == first_size <= maximum
        assert _continuation_state(bounded) == expected
        assert bounded.action_comparison_chunk() == expected_chunk
        chunk = read_action_comparison_chunk(
            expected_chunk, expected_sha256=hashlib.sha256(expected_chunk).hexdigest()
        )
        assert chunk.observations
        assert {observation.step for observation in chunk.observations} == {0}
        assert len({
            observation.observation_id for observation in chunk.observations
        }) == len(chunk.observations)
        bounded.grow(1)
        assert _continuation_state(bounded) == expected
        assert bounded.action_comparison_chunk() == expected_chunk
        bounded._args = replace(bounded._args, max_tree_nodes=None)
        bounded.grow(1)
        assert bounded.current_tree_size() == second_size
        assert _continuation_state(bounded) == next_expected
        assert bounded.action_comparison_chunk() == next_chunk
    finally:
        if bounded is not None:
            bounded.discard_uncommitted_runtime()
        reference.discard_uncommitted_runtime()


def test_queued_ema_and_model_only_activation_preserve_accumulated_evidence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Real queued native updates and M2 activation neither relabel nor lose returns."""
    local_leaderboard(monkeypatch, tmp_path)
    args, paths, _ = setup_activation(
        tmp_path / "work",
        rollout=_recipe(),
        model_only_activation=True,
        blend_alpha=0.1,
        queued_reevaluation=True,
    )
    initial = _chunk_bytes(paths)
    assert propose(args, 1).patch_written
    assert propose(args, 1).patch_written
    assert len(queued(paths).chunks) == 2
    grown = grow(args, paths)
    assert not queued(paths).chunks
    assert (
        sum(receipt.rows_requested for receipt in receipt_ledger(grown).values()) == 2
    )
    collected = _chunk_bytes(paths)
    assert collected[: len(initial)] == initial
    assert len(collected) == len(initial) + 1
    before_switch = cold_state(paths)
    request = prepare_model_activation_request(paths, training_generation=1)
    switched = activate_model(paths, request)
    after_switch = cold_state(paths)
    assert {
        key for key in before_switch if before_switch[key] != after_switch[key]
    } == {"evaluator_version"}
    assert committed_evaluator(paths.work_dir, switched)[0] == request["candidate"]
    chunks = _chunks(paths)
    assert tuple(chunk.to_bytes() for chunk in chunks[:-1]) == collected
    assert not chunks[-1].observations
    assert receipt_ledger(switched) == receipt_ledger(grown)
    stable = _chunk_bytes(paths)
    assert activate_model(paths, request) == switched
    assert _chunk_bytes(paths) == stable
    continued = grow(args, paths)
    assert continued.generation == switched.generation + 1
    assert _chunk_bytes(paths)[: len(stable)] == stable
    assert _chunks(paths)[-1].observations


def test_committed_evidence_remains_replayable_after_native_payload_retirement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Retirement removes old checkpoint/science payloads while retaining raw evidence."""
    local_leaderboard(monkeypatch, tmp_path)
    args, paths, _ = setup_activation(tmp_path / "work", rollout=_recipe())
    for _ in range(4):
        grow(args, paths)
    before = _chunk_bytes(paths)
    state = load_bootstrap_run_state(paths.run_state_path)
    record = publication_records(state.metadata)[1]
    assert record["generation"] == 2
    descriptor = read_committed_descriptor(paths.work_dir, record)
    root = capsule_path(paths.work_dir, record["id"], 3)
    evidence_path = root / CHUNK_PATH
    evidence = evidence_path.read_bytes()
    checkpoint = paths.work_dir / record["checkpoint_path"]
    assert checkpoint.exists()
    plan = report_module.analyze(paths, retirement_plan=True)
    assert plan["validated"], plan
    assert 2 in plan["conditional_candidates"]
    retired = report_module.retire(paths, generations=(2,))
    assert retired["removed_files"]
    assert evidence_path.read_bytes() == evidence
    assert _chunk_bytes(paths) == before
    assert any(entry["path"] == CHUNK_PATH for entry in descriptor["files"])
    assert not any(path.is_file() for path in checkpoint.rglob("*"))
    assert _chunks(paths)[1].parents and _chunks(paths)[1].observations
    grow(args, paths)
    assert _chunk_bytes(paths)[: len(before)] == before
