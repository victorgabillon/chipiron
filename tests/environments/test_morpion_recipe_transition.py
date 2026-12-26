"""Allowed scientific deltas and native restoration across an explicit fork."""

import copy
import json
from dataclasses import asdict, replace
from random import Random
from typing import TYPE_CHECKING, Any

import pytest
from anemone.checkpoints import checkpoint_payload_to_jsonable

from chipiron.environments.morpion.bootstrap.bootstrap_args import MorpionBootstrapArgs
from chipiron.environments.morpion.bootstrap.config import (
    MorpionBootstrapRolloutConfig,
    MorpionBootstrapSearchConfig,
    bootstrap_config_from_args,
    bootstrap_config_to_dict,
    save_bootstrap_config,
)
from chipiron.environments.morpion.bootstrap.control import (
    MorpionBootstrapEffectiveRuntimeConfig,
)
from chipiron.environments.morpion.bootstrap.evaluator_family import (
    canonical_value_v1_morpion_evaluator_family_config,
)
from chipiron.environments.morpion.bootstrap.fork_origin import KEY
from chipiron.environments.morpion.bootstrap.generation_publication_io import (
    artifact_digest,
    copy_artifact,
)
from chipiron.environments.morpion.bootstrap.learning_policy import (
    MorpionContinualLearningPolicy,
)
from chipiron.environments.morpion.bootstrap.managed_sessions import KEY as MANAGED
from chipiron.environments.morpion.bootstrap.recipe_transition import (
    CONTRACT,
    RecipeChanges,
    apply_recipe,
    describe_recipe,
    prepare_checkpoint,
    verify_transition,
)
from chipiron.environments.morpion.bootstrap.runtime.runner import (
    AnemoneMorpionSearchRunner,
    AnemoneMorpionSearchRunnerArgs,
    default_search_args,
)
from tests.environments.test_morpion_checkpoint_parity import _selection_signature
from tests.environments.test_morpion_committed_evaluator_restore import (
    fingerprint,
    link_iteration_digest,
)
from tests.environments.test_morpion_selective_config import _next_rng_choices, _payload
from tests.environments.test_morpion_unique_node_budget import payload

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.fast


def config(root: Path) -> Any:
    """Nine saved specifications, including the actual v1 Transformer family."""
    catalog = canonical_value_v1_morpion_evaluator_family_config(
        preserve_legacy_subsets=True
    )
    catalog = replace(
        catalog,
        evaluators={
            name: replace(spec, batch_size=4 + index, num_epochs=1)
            for index, (name, spec) in enumerate(catalog.evaluators.items())
        },
    )
    args = MorpionBootstrapArgs(
        root,
        evaluators_config=catalog,
        continual_learning=MorpionContinualLearningPolicy(
            max_elapsed_seconds=300, max_tree_nodes=10000
        ),
        reevaluation_blend_alpha=0.1,
        queued_reevaluation=True,
        search=MorpionBootstrapSearchConfig(
            rollout=MorpionBootstrapRolloutConfig(
                enabled=True, max_extra_steps=2, random_seed=19
            )
        ),
    )
    return bootstrap_config_from_args(args)


def cut() -> dict[str, Any]:
    """Return a bounded immutable source-cut identity for recipe algebra tests."""
    return {
        "run_state_sha256": "a" * 64,
        "config_sha256": "b" * 64,
        "head": {"id": "parent", "descriptor_sha256": "c" * 64},
    }


@pytest.mark.parametrize(
    "batch,selective", [(None, False), (8, False), (None, True), (8, True)]
)
def test_independent_composable_patches(
    tmp_path: Path, batch: int | None, selective: bool
) -> None:
    """Only requested fields change; names, architectures, LR, epochs and EMA persist."""
    source = config(tmp_path)
    before = bootstrap_config_to_dict(source)
    target, provenance = apply_recipe(
        source, RecipeChanges(batch, selective, 41 if selective else None), cut()
    )
    assert len(target.evaluators.evaluators) == 9
    expected: dict[str, Any] = copy.deepcopy(before)
    if batch is not None:
        for spec in expected["evaluators"]["evaluators"].values():
            spec["batch_size"] = 8
    if selective:
        assert provenance is not None
        expected["search"]["rollout"].update(
            max_extra_steps=128,
            allocation_count=2,
            allocation_random_seed=provenance["seed"],
            action_selector_kind="random_legal_prefer_openable",
            stop_on_existing_node=False,
        )
    else:
        assert provenance is None
    assert bootstrap_config_to_dict(target) == expected
    assert bootstrap_config_to_dict(source) == before
    if batch is not None and selective:
        trained, _ = apply_recipe(source, RecipeChanges(8), cut())
        collected, allocation = apply_recipe(
            source, RecipeChanges(None, True, 41), cut()
        )
        left, first_rng = apply_recipe(trained, RecipeChanges(None, True, 41), cut())
        right, _ = apply_recipe(collected, RecipeChanges(8), cut())
        assert left == right == target and first_rng == allocation == provenance


@pytest.mark.parametrize(
    "kwargs",
    [
        {"training_batch_size": 0},
        {"training_batch_size": True},
        {"training_batch_size": 1.5},
        {"selective_rollouts": True},
        {"allocation_seed_material": 1},
        {"selective_rollouts": True, "allocation_seed_material": False},
    ],
)
def test_invalid_or_implicit_options_fail(kwargs: dict[str, Any]) -> None:
    """Missing seed material and malformed values cannot opt into a transition."""
    with pytest.raises(ValueError):
        RecipeChanges(**kwargs)


def test_absent_evidence_mode_preserves_pre_b2_transition_identity(
    tmp_path: Path,
) -> None:
    """The additive mode field cannot reseed an existing finite recipe contract."""
    source = config(tmp_path)
    target, allocation = apply_recipe(source, RecipeChanges(8, True, 41), cut())
    assert allocation is not None
    # Derived from the seven-field rollout at b6fd4316, before evidence_mode.
    expected_digest = "acb47bbf32c10410d82052dc59427c3a1a86daabedf8eb23d57956426c53c62e"
    assert allocation["sha256"] == expected_digest
    assert allocation["seed"] == int(expected_digest, 16)
    assert target.search.rollout.allocation_random_seed == int(expected_digest, 16)
    assert "evidence_mode" not in allocation["material"]["rollout"]
    description = describe_recipe(source, RecipeChanges(8, True, 41), cut())
    assert "evidence_mode" not in description["rollout"]["before"]
    assert "evidence_mode" not in description["rollout"]["after"]


def _runner(configured: Any) -> AnemoneMorpionSearchRunner:
    """Use native Linoo, opening, checkpoint and restore services."""
    return AnemoneMorpionSearchRunner(
        AnemoneMorpionSearchRunnerArgs(
            runtime_checkpoint_format="sharded",
            random_seed=7,
            search_args=default_search_args(rollout=configured.search.rollout),
        )
    )


def fixture(root: Path, *, selective: bool = True) -> tuple[Any, Any, Any, Any, Path]:
    """Real native graph/RNG bytes; fake authority is confined to this delta unit test."""
    source = config(root)
    target, _ = apply_recipe(
        source, RecipeChanges(8, selective, 41 if selective else None), cut()
    )
    evidence = root / "genesis/fork/evidence"
    evidence.mkdir(parents=True)
    save_bootstrap_config(source, evidence / "bootstrap_config.json")
    original = evidence / "checkpoint"
    runner = _runner(source)
    try:
        runner.load_or_create(None, None)
        runner.grow(1)
        runner.save_checkpoint(original)
    finally:
        runner.discard_uncommitted_runtime()
    head = {
        "checkpoint_path": "checkpoint",
        "scientific_identity": {"checkpoint_sha256": artifact_digest(original)},
    }
    checkpoint = root / "input/checkpoint"
    copy_artifact(original, checkpoint)
    upgrade = {
        "contract": CONTRACT,
        "scientific_recipe": describe_recipe(
            source, RecipeChanges(8, selective, 41 if selective else None), cut()
        ),
    }
    proof = prepare_checkpoint(root, checkpoint, source, target, upgrade)
    origin = {
        "upgrade": upgrade,
        "parent": cut(),
        "checkpoint_transition": proof,
        "budget": {"seconds": 300, "nodes": 10000},
    }
    save_bootstrap_config(
        replace(target, metadata={**target.metadata, MANAGED: {}, KEY: {}}),
        root / "bootstrap_config.json",
    )
    return source, target, head, origin, checkpoint


@pytest.mark.parametrize("selective", [False, True])
def test_exact_graph_and_rng_delta_and_restored_execution(
    tmp_path: Path, selective: bool
) -> None:
    """Native restore remains strict; transformed descendants replay the same next work."""
    source, target, head, origin, checkpoint = fixture(tmp_path, selective=selective)
    verify_transition(tmp_path, origin, head, checkpoint=checkpoint)
    old, live, restored = _runner(source), _runner(target), _runner(target)
    runtime_config = MorpionBootstrapEffectiveRuntimeConfig(tree_branch_limit=4096)
    try:
        original = tmp_path / "genesis/fork/evidence/checkpoint"
        old.load_or_create(original, None, runtime_config)
        if selective:
            with pytest.raises(ValueError, match=r"(?i)(allocation|selective|policy)"):
                live.load_or_create(original, None, runtime_config)
        live.load_or_create(checkpoint, None, runtime_config)
        assert fingerprint(old) == fingerprint(live)
        before, after = asdict(_payload(old)), asdict(_payload(live))
        expected = copy.deepcopy(before)
        if selective:
            expected["allocation_rng_state"] = Random(
                origin["upgrade"]["scientific_recipe"]["allocation_rng"]["seed"]
            ).getstate()
        assert checkpoint_payload_to_jsonable(after) == checkpoint_payload_to_jsonable(
            expected
        )
        # Consume the new allocation stream before a normal checkpoint restore.
        live.grow(1)
        assert live.last_growth_steps == 1
        saved = tmp_path / "descendant-checkpoint"
        live.save_checkpoint(saved)
        restored.load_or_create(saved, None, runtime_config)
        # The default 128-branch limit can already be spent by one rollout.
        # Give this fixture room for real replay; never compare a stale report
        # to a cold executor that has not performed any work.
        assert restored._require_runtime().tree_manager.latest_rollout_report is None
        for _ in range(2):
            assert payload(live) == payload(restored)
            assert fingerprint(live) == fingerprint(restored)
            assert link_iteration_digest(live) == link_iteration_digest(restored)
            if selective:
                assert _next_rng_choices(live) == _next_rng_choices(restored)
            live.grow(1)
            restored.grow(1)
            assert live.last_growth_steps == restored.last_growth_steps == 1
            assert live.last_growth_stop_reason == restored.last_growth_stop_reason
            assert _selection_signature(live) == _selection_signature(restored)
            assert payload(live) == payload(restored)
            assert fingerprint(live) == fingerprint(restored)
            assert link_iteration_digest(live) == link_iteration_digest(restored)
            assert (
                live._require_runtime().tree_manager.latest_rollout_report is not None
            )
            assert (
                live._require_runtime().tree_manager.latest_rollout_report
                == restored._require_runtime().tree_manager.latest_rollout_report
            )
    finally:
        for runner in (old, live, restored):
            runner.discard_uncommitted_runtime()


@pytest.mark.parametrize("selective", [False, True])
@pytest.mark.parametrize("requested_steps", [0, 1])
def test_stopped_restore_preserves_state_without_replaying_observations(
    tmp_path: Path, selective: bool, requested_steps: int
) -> None:
    """No work consumes no RNG or graph state and does not invent a cold report."""
    _, target, _, _, checkpoint = fixture(tmp_path, selective=selective)
    live, restored = _runner(target), _runner(target)
    try:
        live.load_or_create(checkpoint, None)
        live.grow(1)
        assert live.last_growth_steps == 1
        report = live._require_runtime().tree_manager.latest_rollout_report
        assert report is not None
        saved = tmp_path / "stopped-checkpoint"
        live.save_checkpoint(saved)
        # Bind the same exhausted criterion explicitly; do not rely on how many
        # branches a particular seed happens to produce.
        stopped = MorpionBootstrapEffectiveRuntimeConfig(
            tree_branch_limit=live._require_runtime().tree.branch_count
        )
        live.apply_effective_runtime_config(stopped)
        restored.load_or_create(saved, None, stopped)
        before = payload(live)
        assert payload(restored) == before
        for _ in range(2):
            live.grow(requested_steps)
            restored.grow(requested_steps)
            assert live.last_growth_steps == restored.last_growth_steps == 0
            expected_reason = (
                "stopping_criterion_reached" if requested_steps else "max_steps_reached"
            )
            assert live.last_growth_stop_reason == expected_reason
            assert restored.last_growth_stop_reason == expected_reason
            assert payload(live) == payload(restored) == before
            assert fingerprint(live) == fingerprint(restored)
            assert link_iteration_digest(live) == link_iteration_digest(restored)
            if selective:
                assert _next_rng_choices(live) == _next_rng_choices(restored)
            assert live._require_runtime().tree_manager.latest_rollout_report is report
            assert (
                restored._require_runtime().tree_manager.latest_rollout_report is None
            )
    finally:
        live.discard_uncommitted_runtime()
        restored.discard_uncommitted_runtime()


@pytest.mark.parametrize(
    "damage",
    [
        "graph",
        "extra_file",
        "learning_rate",
        "ema",
        "seed",
        "proof",
        "manifest",
        "old_rng",
    ],
)
def test_resealed_claims_cannot_authorize_other_scientific_changes(
    tmp_path: Path, damage: str
) -> None:
    """Rehashing an attacker-controlled claim cannot replace the independent delta proof."""
    _, _, head, origin, checkpoint = fixture(tmp_path)
    if damage in {"learning_rate", "ema"}:
        path = tmp_path / "bootstrap_config.json"
        data = json.loads(path.read_bytes())
        if damage == "learning_rate":
            next(iter(data["evaluators"]["evaluators"].values()))["learning_rate"] = 0.9
        else:
            data["runtime"]["reevaluation_blend_alpha"] = 0.5
        path.write_text(json.dumps(data))
    elif damage == "seed":
        origin["upgrade"]["scientific_recipe"]["allocation_rng"]["seed"] += 1
    elif damage in {"proof", "manifest", "old_rng"}:
        proof = tmp_path / origin["checkpoint_transition"]["path"]
        manifest_path = proof / "manifest.json"
        if damage == "proof":
            (proof / "extra.json").write_text("{}")
        elif damage == "manifest":
            manifest = json.loads(manifest_path.read_bytes())
            manifest["total_node_count"] += 1
            manifest_path.write_text(json.dumps(manifest))
        else:
            from anemone.checkpoints.io import write_checkpoint_json_payload

            from chipiron.environments.morpion.bootstrap.generation_publication_io import (
                file_digest,
            )
            from chipiron.environments.morpion.bootstrap.recipe_transition import (
                _metadata,
            )

            _, shard, payload, _ = _metadata(proof)
            payload["rng_state"] = checkpoint_payload_to_jsonable(
                Random(999).getstate()
            )
            stats = write_checkpoint_json_payload(payload, proof / shard.path)
            manifest = json.loads(manifest_path.read_bytes())
            entry = next(s for s in manifest["shards"] if s["kind"] == "metadata")
            entry.update(
                compressed_bytes=stats.compressed_bytes,
                uncompressed_bytes=stats.uncompressed_bytes,
                sha256=file_digest(proof / shard.path),
            )
            manifest_path.write_text(json.dumps(manifest))
        origin["checkpoint_transition"]["sha256"] = artifact_digest(proof)
    else:
        if damage == "extra_file":
            (checkpoint / "unexpected.json").write_text("{}")
        else:
            manifest = json.loads((checkpoint / "manifest.json").read_bytes())
            graph = next(
                s
                for s in manifest["shards"]
                if s["kind"] not in {"metadata", "selector", "latest_expansions"}
            )
            (checkpoint / graph["path"]).write_bytes(b"changed graph")
        origin["checkpoint_transition"]["checkpoint_sha256"] = artifact_digest(
            checkpoint
        )
    with pytest.raises(ValueError):
        verify_transition(tmp_path, origin, head, checkpoint=checkpoint)


def test_training_only_selective_fork_never_reinitializes_allocation(
    tmp_path: Path,
) -> None:
    """Preserve an already advanced selective allocation stream exactly."""
    _, selective, _, _, checkpoint = fixture(tmp_path)
    live = _runner(selective)
    try:
        live.load_or_create(checkpoint, None)
        live.grow(2)
        advanced = tmp_path / "advanced"
        live.save_checkpoint(advanced)
        digest = artifact_digest(advanced)
        training, allocation = apply_recipe(selective, RecipeChanges(16), cut())
        assert allocation is None
        proof = prepare_checkpoint(
            tmp_path / "next",
            advanced,
            selective,
            training,
            {"scientific_recipe": {"allocation_rng": None}},
        )
        assert proof == {"path": None, "sha256": None, "checkpoint_sha256": digest}
        assert artifact_digest(advanced) == digest
        with pytest.raises(ValueError, match="ordinary"):
            apply_recipe(selective, RecipeChanges(None, True, 1), cut())
    finally:
        live.discard_uncommitted_runtime()
