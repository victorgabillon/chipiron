"""Accepted live graphs agree with independent cold recovery across real jobs."""

import shutil
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import pytest
import torch

from chipiron.environments.morpion.bootstrap import model_activation as activation
from chipiron.environments.morpion.bootstrap.accepted_growth_runtime import (
    AcceptedGrowthRuntime,
    persistent_growth_runtime,
)
from chipiron.environments.morpion.bootstrap.config import MorpionBootstrapRolloutConfig
from chipiron.environments.morpion.bootstrap.generation_publication_io import (
    artifact_digest,
    capsule_lease,
    committed_evaluator,
    growth_receipt_ownership,
    growth_tree_ownership,
    publication_records,
    read_object,
)
from chipiron.environments.morpion.bootstrap.pipeline.stages import (
    run_pipeline_growth_stage,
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


def grow_cached(args: Any, paths: Any, cache: AcceptedGrowthRuntime) -> Any:
    """Use ordinary bounded admission/publication and the selected native runner."""
    state = load_bootstrap_run_state(paths.run_state_path)
    runner = cache.select(paths)
    if runner is None:
        runner, _ = activation._runner(paths, state)
    if args.search.rollout.evidence_mode == "value_only":
        runner.set_unique_node_budget(1000)
    return run_pipeline_growth_stage(
        args,
        runner,
        max_cycles=1,
        checkpoint_bound_receipts=True,
        durable_generation_publication=True,
        scientific_v2_producer=publication_records(state.metadata)[-1][
            "scientific_identity"
        ]["producer"]["identity"],
        closed_scientific_snapshot=True,
    )


def cold(paths: Any, state: Any) -> AnemoneMorpionSearchRunner:
    """Construct an independent native cold reader, even inside warm scope."""
    runner, effective = activation._runner(paths, state)
    assert isinstance(runner, AnemoneMorpionSearchRunner)
    _, model = committed_evaluator(paths.work_dir, state)
    with torch.random.fork_rng(devices=[]):
        runner.load_or_create(
            paths.work_dir / state.latest_runtime_checkpoint_path, model, effective
        )
    return runner


@pytest.mark.parametrize("layout", ["sharded", "json-zst"])
def test_growth_activation_and_cold_recovery_match(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, layout: str
) -> None:
    """Keep graph identity, three RNGs, EMA and next actual expansion across jobs."""
    local_leaderboard(monkeypatch, tmp_path)
    args, paths, genesis = setup_activation(
        tmp_path / "work",
        layout=layout,
        model_only_activation=True,
        blend_alpha=0.1,
        queued_reevaluation=True,
        rollout=MorpionBootstrapRolloutConfig(
            enabled=True,
            max_extra_steps=2,
            random_seed=13,
            allocation_count=1 if layout == "sharded" else None,
            allocation_random_seed=17 if layout == "sharded" else None,
        ),
    )
    initial = publication_records(genesis.metadata)[-1]["id"]
    references = []
    try:
        with persistent_growth_runtime() as cache:
            first = grow_cached(args, paths, cache)
            assert cache.runner is not None
            native = cache.runner._require_runtime()
            nodes = native._nodes_by_public_id()
            assert cache.select(paths) is cache.runner
            assert cache.state == load_bootstrap_run_state(paths.run_state_path)
            rng = torch.get_rng_state().clone()
            second = grow_cached(args, paths, cache)
            assert torch.equal(rng, torch.get_rng_state())
            assert second.generation == first.generation + 1
            assert cache.runner._require_runtime() is native
            assert all(
                native._nodes_by_public_id()[key] is node for key, node in nodes.items()
            )
            reference = cold(paths, second)
            references.append(reference)
            assert payload(cache.runner) == payload(reference)
            request = activation.prepare_model_activation_request(
                paths, training_generation=1
            )
            assert propose(args).patch_written
            rng = torch.get_rng_state().clone()
            activated = activation.activate_model(paths, request)
            assert torch.equal(rng, torch.get_rng_state())
            assert activated.generation == second.generation + 2
            assert cache.runner._require_runtime() is native
            assert cache.state == load_bootstrap_run_state(paths.run_state_path)
            after = grow_cached(args, paths, cache)
            assert after.generation == activated.generation + 1
            assert cache.runner._require_runtime() is native
            reference = cold(paths, after)
            references.append(reference)
            assert payload(cache.runner) == payload(reference)
            warm_origins = cache.runner.prediction_origins()
            cold_origins = reference.prediction_origins()
            assert warm_origins is not None and cold_origins is not None
            assert (
                warm_origins.current,
                warm_origins.creation,
                warm_origins.parent_checkpoint,
            ) == (
                cold_origins.current,
                cold_origins.creation,
                cold_origins.parent_checkpoint,
            )
            assert warm_origins.writes == {} and warm_origins.patch is None
            assert warm_origins.evidence == cold_origins.evidence
            # Idle graph retention owns no mutation/publication lease.
            with growth_tree_ownership(paths), growth_receipt_ownership(paths):
                pass
            with (
                pytest.raises(BlockingIOError),
                capsule_lease(
                    paths.work_dir, initial, version=3, exclusive=True, nonblocking=True
                ),
            ):
                pytest.fail("Original state source was released while live")
            # Intermediate model/source pins must not accumulate each generation.
            with capsule_lease(
                paths.work_dir,
                publication_records(first.metadata)[-1]["id"],
                version=3,
                exclusive=True,
                nonblocking=True,
            ):
                pass
            cache.runner.grow(1)
            reference.grow(1)
            assert payload(cache.runner) == payload(reference)
            expected_next = payload(cache.runner)
        assert cache.runner is None
        with capsule_lease(
            paths.work_dir, initial, version=3, exclusive=True, nonblocking=True
        ):
            pass
        # Closing the worker never publishes its last speculative comparison step.
        assert (
            load_bootstrap_run_state(paths.run_state_path).generation
            == after.generation
        )
        resumed = cold(paths, load_bootstrap_run_state(paths.run_state_path))
        references.append(resumed)
        resumed.grow(1)
        assert payload(resumed) == expected_next
    finally:
        for reference in references:
            reference.discard_uncommitted_runtime()


@pytest.fixture(scope="module")
def accepted_source(tmp_path_factory: pytest.TempPathFactory) -> Any:
    """Earn a real cohort once; every case mutates its own copy."""
    root = tmp_path_factory.mktemp("accepted-source")
    with pytest.MonkeyPatch.context() as patch:
        local_leaderboard(patch, root)
        args, _, _ = setup_activation(
            root / "work", model_only_activation=True, blend_alpha=0.1
        )
    return args


@pytest.fixture
def private_source(
    accepted_source: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Any:
    """Do not share writable fixture inodes or authority across regression cases."""
    from chipiron.environments.morpion.bootstrap.bootstrap_paths import (
        MorpionBootstrapPaths,
    )

    local_leaderboard(monkeypatch, tmp_path)
    work = shutil.copytree(accepted_source.work_dir, tmp_path / "work")
    return replace(accepted_source, work_dir=work), MorpionBootstrapPaths.from_work_dir(
        work
    )


def test_independent_training_preserves_nine_adam_lineages(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Worker-only acceptance keeps the graph and each candidate's own Adam parent."""
    from chipiron.environments.morpion.bootstrap import training_publication as training
    from chipiron.environments.morpion.bootstrap.evaluator_family import (
        canonical_value_v1_morpion_evaluator_family_config,
    )
    from chipiron.environments.morpion.bootstrap.pipeline.stages import (
        run_pipeline_training_stage,
    )
    from tests.environments.morpion_fenced_dataset_helpers import run_dataset
    from tests.environments.test_morpion_continual_publication import setup_continual

    local_leaderboard(monkeypatch, tmp_path)
    catalog = canonical_value_v1_morpion_evaluator_family_config(
        preserve_legacy_subsets=True
    )
    catalog = replace(
        catalog,
        evaluators={
            name: replace(spec, num_epochs=1, batch_size=4)
            for name, spec in catalog.evaluators.items()
        },
    )
    args, paths = setup_continual(
        tmp_path / "work", evaluators=catalog, memory_floor_mb=1
    )
    with persistent_growth_runtime() as cache:
        first = grow_cached(args, paths, cache)
        assert cache.runner is not None
        graph = cache.runner._require_runtime()
        run_dataset(args, generation=first.generation)
        assert (
            run_pipeline_training_stage(
                args, generation=first.generation
            ).training_status
            == "done"
        )
        accepted = load_bootstrap_run_state(paths.run_state_path)
        old_ref = publication_records(accepted.metadata)[-1][training.ACCEPTED]
        old = training._proposal(paths, old_ref)
        second = grow_cached(args, paths, cache)
        assert cache.runner._require_runtime() is graph
        run_dataset(args, generation=second.generation)
        result = run_pipeline_training_stage(args, generation=second.generation)
        assert result.training_status == "done"
        accepted = load_bootstrap_run_state(paths.run_state_path)
        ref = publication_records(accepted.metadata)[-1][training.ACCEPTED]
        new = training._proposal(paths, ref)
        assert len(new["models"]) == len(old["models"]) == 9
        identities = {}
        assert new["models"].keys() == old["models"].keys()
        for name, model in new["models"].items():
            parent = new["admission"]["parents"][name]
            assert parent["accepted_training"] == old_ref
            assert parent["model"] == old["models"][name]
            bundle = paths.work_dir / model["path"]
            continued = read_object(bundle / "morpion_manifest.json")["metadata"][
                "continuation"
            ]
            assert continued["optimizer_state_loaded"]
            assert continued["starting_optimizer_step_count"] > 0
            identities[name] = artifact_digest(bundle)
        after = grow_cached(args, paths, cache)
        assert cache.runner._require_runtime() is graph
        request = activation.prepare_model_activation_request(
            paths, training_generation=second.generation
        )
        activation.activate_model(paths, request)
        assert cache.runner._require_runtime() is graph
        for name, model in new["models"].items():
            assert artifact_digest(paths.work_dir / model["path"]) == identities[name]
        assert publication_records(after.metadata)[-2][training.ACCEPTED] == ref


def test_accepted_refresh_releases_superseded_in_memory_evidence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Keep current authentication and immutable history without a growing RAM log."""
    local_leaderboard(monkeypatch, tmp_path)
    args, paths, _ = setup_activation(tmp_path / "work", blend_alpha=0.1)
    with persistent_growth_runtime() as cache:
        grow_cached(args, paths, cache)
        assert cache.runner is not None
        tracker = cache.runner.prediction_origins()
        assert tracker is not None
        earlier = set(tracker.evidence)
        request = activation.prepare_model_activation_request(
            paths, training_generation=1
        )
        state = activation.activate_model(paths, request)
        assert set(tracker.evidence) == {
            origin.evidence_sha256 for origin in tracker.current.values()
        }
        assert not earlier.intersection(tracker.evidence)
        reference = cold(paths, state)
        try:
            assert reference.prediction_origins().evidence == tracker.evidence
            assert payload(reference) == payload(cache.runner)
        finally:
            reference.discard_uncommitted_runtime()


@pytest.mark.parametrize("boundary", ["before_commit", "after_commit"])
def test_failed_or_uncertain_commit_never_keeps_private_graph(
    private_source: Any, monkeypatch: pytest.MonkeyPatch, boundary: str
) -> None:
    """Only a later cold admission repairs durable acceptance; no in-job retry."""
    from chipiron.environments.morpion.bootstrap import (
        checkpoint_patch_receipts as receipts,
    )

    args, paths = private_source
    with persistent_growth_runtime() as cache:
        before = grow_cached(args, paths, cache)
        runner = cache.runner
        save = receipts.save_bootstrap_run_state
        calls = []

        def uncertain(state: Any, path: Path, **options: Any) -> None:
            calls.append(state.generation)
            if boundary == "after_commit":
                save(state, path, **options)
            message = "uncertain publication fixture"
            raise OSError(message)

        with monkeypatch.context() as fault:
            fault.setattr(receipts, "save_bootstrap_run_state", uncertain)
            with pytest.raises(OSError, match="uncertain publication"):
                grow_cached(args, paths, cache)
        assert calls == [before.generation + 1]
        assert cache.runner is None and cache.state is None
        assert runner._runtime is None
        accepted = load_bootstrap_run_state(paths.run_state_path)
        assert accepted.generation == before.generation + (boundary == "after_commit")
        recovered = grow_cached(args, paths, cache)
        assert recovered.generation == accepted.generation + 1
        reference = cold(paths, recovered)
        try:
            assert payload(cache.runner) == payload(reference)
        finally:
            reference.discard_uncommitted_runtime()


def test_external_activation_and_resource_eviction_require_cold_source(
    private_source: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A different owner's legal cutover invalidates idle RAM without a retry."""
    from chipiron.environments.morpion.bootstrap import (
        accepted_growth_runtime as runtime,
    )

    args, paths = private_source
    with persistent_growth_runtime() as cache:
        grow_cached(args, paths, cache)
        assert cache.runner is not None
        old_graph = cache.runner._require_runtime()
        with persistent_growth_runtime():
            request = activation.prepare_model_activation_request(
                paths, training_generation=1
            )
            activation.activate_model(paths, request)
        current = grow_cached(args, paths, cache)
        assert cache.runner._require_runtime() is not old_graph
        reference = cold(paths, current)
        try:
            assert payload(cache.runner) == payload(reference)
        finally:
            reference.discard_uncommitted_runtime()
        runner = cache.runner
        monkeypatch.setattr(runtime, "log_available_ram_guard", lambda **_: False)
        cache.evict_if_needed(8192)
        assert cache.runner is None and runner._runtime is None
        assert (
            load_bootstrap_run_state(paths.run_state_path).generation
            == current.generation
        )


def test_corrupt_source_and_changed_configuration_are_not_trusted(
    private_source: Any,
) -> None:
    """Hash checks still run with warm RAM; changed configuration discards it."""
    args, paths = private_source
    with persistent_growth_runtime() as cache:
        state = grow_cached(args, paths, cache)
        original = paths.bootstrap_config_path.read_bytes()
        paths.bootstrap_config_path.write_bytes(original + b"\n")
        assert cache.select(paths) is None
        paths.bootstrap_config_path.write_bytes(original)
        grow_cached(args, paths, cache)
        head = publication_records(cache.state.metadata)[-1]
        from chipiron.environments.morpion.bootstrap.generation_publication_io import (
            capsule_path,
        )

        (
            capsule_path(paths.work_dir, head["id"], 3) / "bootstrap_config.json"
        ).write_text("{}")
        with pytest.raises(ValueError, match="changed"):
            grow_cached(args, paths, cache)
        assert cache.runner is None
        assert (
            load_bootstrap_run_state(paths.run_state_path).generation
            == state.generation + 1
        )


def test_value_only_resources_and_original_deadline_across_jobs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Natural continuations reset collectors, never the original finalization clock."""
    from chipiron.environments.morpion.bootstrap import (
        generation_publication as publication,
    )
    from chipiron.environments.morpion.bootstrap.bootstrap_paths import (
        MorpionBootstrapPaths,
    )
    from chipiron.environments.morpion.bootstrap.config import (
        MorpionBootstrapSearchConfig,
        bootstrap_config_from_args,
    )
    from chipiron.environments.morpion.bootstrap.rollout_outcomes import (
        iter_committed_rollout_outcomes,
    )
    from chipiron.environments.morpion.bootstrap.runtime import rollout_resources
    from chipiron.environments.morpion.bootstrap.runtime.rollout_resources import (
        RolloutResources,
    )
    from chipiron.environments.morpion.bootstrap.scientific_publication_initialization import (
        initialize_scientific_experiment,
    )
    from tests.environments.morpion_durable_v2_helpers import scientific_args
    from tests.environments.test_morpion_anemone_runner import _make_model_bundle
    from tests.environments.test_morpion_value_only_rollouts import recipe

    local_leaderboard(monkeypatch, tmp_path)
    now = [0.0]
    bound = []

    def resources() -> RolloutResources:
        value = RolloutResources(100, 10, clock=lambda: now[0])
        bound.append(value)
        return value

    monkeypatch.setattr(rollout_resources, "managed_rollout_resources", resources)
    args = replace(
        scientific_args(tmp_path / "work"),
        runtime_checkpoint_format="sharded",
        tree_branch_limit=100000,
        max_growth_steps_per_cycle=1,
        save_after_seconds=0.0,
        reevaluation_blend_alpha=0.1,
        dataset_target_source="effective",
        use_backed_up_value=None,
        search=MorpionBootstrapSearchConfig(rollout=recipe()),
    )
    initialize_scientific_experiment(
        args,
        bootstrap_config_from_args(args),
        seed_model=_make_model_bundle(tmp_path / "seed"),
        initial_nodes=1,
    )
    paths = MorpionBootstrapPaths.from_work_dir(args.work_dir)
    with persistent_growth_runtime() as cache:
        first = grow_cached(args, paths, cache)
        assert cache.runner is not None
        graph = cache.runner._require_runtime()
        after = grow_cached(args, paths, cache)
        assert cache.runner._require_runtime() is graph
        assert (
            cache.runner._rollout_resources is None
            and cache.runner._rollout_outcomes is None
        )
        assert len(bound) == 2 and bound[0] is not bound[1]
        events = [
            row["event_id"]
            for batch in iter_committed_rollout_outcomes(paths.work_dir, after)
            for row in batch["selections"]
        ]
        assert len(set(events)) == len(events) == 2
        assert after.generation == first.generation + 1
        authority = paths.run_state_path.read_bytes()
        publish = publication.publish_directory_if_absent

        def expire(*args: Any, **kwargs: Any) -> None:
            publish(*args, **kwargs)
            now[0] = 100.0

        monkeypatch.setattr(publication, "publish_directory_if_absent", expire)
        with pytest.raises(ValueError, match="hard deadline expired"):
            grow_cached(args, paths, cache)
        assert paths.run_state_path.read_bytes() == authority
        assert cache.runner is None


def test_late_old_model_proposal_with_persistent_owner(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Reuse the real late-publication witness under the new worker lifetime."""
    from tests.environments.test_morpion_activation_warm_drain import (
        test_old_model_proposal_after_private_preparation,
    )

    with persistent_growth_runtime() as cache:
        test_old_model_proposal_after_private_preparation(tmp_path, monkeypatch)
        assert cache.runner is not None and cache.state is not None
    assert cache.runner is None


@pytest.mark.parametrize("ending", ["complete", "interrupt", "failure"])
def test_worker_lifetime_closes_cache_on_every_exit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ending: str
) -> None:
    """Exercise the actual dispatcher scope independently of graph correctness."""
    import os
    from contextlib import contextmanager
    from types import SimpleNamespace

    from chipiron.environments.morpion.bootstrap import launcher, persistent_worker
    from chipiron.environments.morpion.bootstrap import (
        persistent_worker_state as status,
    )
    from chipiron.environments.morpion.bootstrap.accepted_growth_runtime import (
        active_growth_runtime,
    )
    from tests.environments.test_morpion_persistent_workers import (
        _identity,
        _launcher,
        _unmanaged_configuration,
    )

    _unmanaged_configuration(tmp_path)
    (tmp_path / "run_state.json").write_text("{}")
    monkeypatch.setattr(status, "monitored_identity", _identity)
    monkeypatch.setattr(
        persistent_worker,
        "monitored_identity",
        lambda: {**_identity(), "session": os.getpid()},
    )

    @contextmanager
    def execution(args: Any) -> Any:
        yield args

    closed = []
    seen = []

    def job(_args: Any, *, _job_id: int) -> int:
        cache = active_growth_runtime()
        assert cache is not None and not closed
        seen.append(cache)
        if _job_id == 1:
            cache.runner = SimpleNamespace(
                discard_uncommitted_runtime=lambda: closed.append(True)
            )
        else:
            assert cache is seen[0]
        if ending == "interrupt":
            persistent_worker._interrupt(15, None)
        if ending == "failure":
            message = "private job failed"
            raise ValueError(message)
        return 0

    monkeypatch.setattr(persistent_worker, "launcher_execution", execution)
    monkeypatch.setattr(persistent_worker, "_cleanup", lambda: None)
    monkeypatch.setattr(launcher, "_run_launcher_cli", job)
    args = _launcher(tmp_path, pipeline_stage="growth")
    if ending == "complete":
        assert persistent_worker.run_persistent_worker(args) == 0
        assert len(seen) == 2
    else:
        with pytest.raises(SystemExit if ending == "interrupt" else ValueError):
            persistent_worker.run_persistent_worker(args)
        assert len(seen) == 1
    assert closed == [True] and seen[0].runner is None
    assert active_growth_runtime() is None


@pytest.mark.parametrize("new_nodes", [False, True])
def test_feedback_boundary_keeps_an_accepted_graph_even_without_new_nodes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, new_nodes: bool
) -> None:
    """Publish an early-yield batch, including controlled existing-graph-only work."""
    from chipiron.environments.morpion.bootstrap.pipeline import stages
    from tests.environments import morpion_activation_helpers as fixture

    original = fixture.scientific_args
    monkeypatch.setattr(
        fixture,
        "scientific_args",
        lambda root: replace(original(root), growth_batch_new_nodes=5000),
    )
    local_leaderboard(monkeypatch, tmp_path)
    args, paths, _ = setup_activation(tmp_path / "work", model_only_activation=True)
    with persistent_growth_runtime() as cache:
        before = grow_cached(args, paths, cache)
        assert cache.runner is not None
        graph = cache.runner._require_runtime()
        with monkeypatch.context() as boundary:
            boundary.setattr(
                stages,
                "growth_batch_feedback",
                lambda *_: lambda: "batch_learning_ready",
            )
            if not new_nodes:
                # Isolate a completed step with no new node. Publication, native
                # checkpoint/authentication and subsequent expansion remain real.
                boundary.setattr(graph, "step", lambda: None)
            after = grow_cached(args, paths, cache)
        assert after.generation == before.generation + 1
        observed = after.metadata["tree"]["growth_batch"]
        assert observed["selections"] == 1
        assert observed["reason"] == "batch_learning_ready"
        assert bool(observed["nodes_added"]) == new_nodes
        assert cache.runner._require_runtime() is graph
        assert cache.runner._growth_batch_feedback is None
        reference = cold(paths, after)
        try:
            assert payload(reference) == payload(cache.runner)
            reference.grow(1)
            cache.runner.grow(1)
            assert payload(reference) == payload(cache.runner)
        finally:
            reference.discard_uncommitted_runtime()
