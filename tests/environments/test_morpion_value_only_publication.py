"""Tiny native value-only capsule commit, orphan retry and retained evidence."""

import json
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import pytest

from chipiron.environments.morpion.bootstrap import (
    MorpionBootstrapPaths,
    generation_publication,
    run_pipeline_growth_stage,
)
from chipiron.environments.morpion.bootstrap.config import (
    MorpionBootstrapSearchConfig,
    bootstrap_config_from_args,
)
from chipiron.environments.morpion.bootstrap.generation_publication_io import (
    publication_records,
    validate_capsule,
)
from chipiron.environments.morpion.bootstrap.model_activation import _runner
from chipiron.environments.morpion.bootstrap.rollout_outcomes import (
    PATH,
    iter_committed_rollout_outcomes,
)
from chipiron.environments.morpion.bootstrap.run_state import load_bootstrap_run_state
from chipiron.environments.morpion.bootstrap.runtime import rollout_resources
from chipiron.environments.morpion.bootstrap.runtime.rollout_resources import (
    RolloutResources,
)
from chipiron.environments.morpion.bootstrap.runtime.runner import (
    AnemoneMorpionSearchRunner,
)
from chipiron.environments.morpion.bootstrap.scientific_publication_initialization import (
    initialize_scientific_experiment,
)
from tests.environments.morpion_durable_v2_helpers import scientific_args
from tests.environments.morpion_fenced_dataset_helpers import local_leaderboard
from tests.environments.test_morpion_anemone_runner import _make_model_bundle
from tests.environments.test_morpion_value_only_rollouts import recipe

if TYPE_CHECKING:
    from pathlib import Path

    from chipiron.environments.morpion.bootstrap.bootstrap_args import (
        MorpionBootstrapArgs,
    )
    from chipiron.environments.morpion.bootstrap.run_state import (
        MorpionBootstrapRunState,
    )


def _grow(
    args: MorpionBootstrapArgs, paths: MorpionBootstrapPaths
) -> MorpionBootstrapRunState:
    """One tiny cold native attempt using the real owned capsule publication."""
    before = load_bootstrap_run_state(paths.run_state_path)
    runtime, _ = _runner(paths, before)
    assert isinstance(runtime, AnemoneMorpionSearchRunner)
    runtime.set_unique_node_budget(1000)
    try:
        return run_pipeline_growth_stage(
            args,
            runtime,
            max_cycles=1,
            checkpoint_bound_receipts=True,
            durable_generation_publication=True,
            scientific_v2_producer=publication_records(before.metadata)[-1][
                "scientific_identity"
            ]["producer"]["identity"],
            closed_scientific_snapshot=True,
        )
    finally:
        runtime.discard_uncommitted_runtime()


@pytest.mark.parametrize("failure", ["orphan", "hard_deadline"])
def test_value_only_orphan_retry_commits_exactly_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    """An orphan has no authority; retry commits identical compact evidence once."""
    local_leaderboard(monkeypatch, tmp_path)
    now = [0.0]
    monkeypatch.setattr(
        rollout_resources,
        "managed_rollout_resources",
        lambda: RolloutResources(100, 10, clock=lambda: now[0]),
    )
    root = tmp_path / "work"
    args = replace(
        scientific_args(root),
        runtime_checkpoint_format="sharded",
        tree_branch_limit=100000,
        max_growth_steps_per_cycle=1,
        save_after_seconds=0.0,
        reevaluation_blend_alpha=0.1,
        dataset_target_source="effective",
        use_backed_up_value=None,
        search=MorpionBootstrapSearchConfig(rollout=recipe()),
    )
    seed = _make_model_bundle(tmp_path / "seed")
    before = initialize_scientific_experiment(
        args, bootstrap_config_from_args(args), seed_model=seed, initial_nodes=1
    )
    paths = MorpionBootstrapPaths.from_work_dir(root)
    initial = list(iter_committed_rollout_outcomes(root, before))
    assert len(initial) == 1 and initial[0]["selections"] == []
    authority = paths.run_state_path.read_bytes()
    publish = generation_publication.publish_directory_if_absent
    failed: list[dict[str, Any]] = []

    def reject_after_seal(staging: Path, final: Path, work_dir: Path) -> None:
        publish(staging, final, work_dir)
        failed.append(json.loads((final / PATH).read_bytes()))
        if failure == "orphan":
            message = "injected orphan"
            raise RuntimeError(message)
        now[0] = 100.0

    with monkeypatch.context() as fault:
        fault.setattr(
            generation_publication, "publish_directory_if_absent", reject_after_seal
        )
        with pytest.raises(
            RuntimeError if failure == "orphan" else ValueError,
            match="injected orphan" if failure == "orphan" else "hard deadline expired",
        ):
            _grow(args, paths)
    assert paths.run_state_path.read_bytes() == authority
    assert (
        list(
            iter_committed_rollout_outcomes(
                root, load_bootstrap_run_state(paths.run_state_path)
            )
        )
        == initial
    )
    if failure == "hard_deadline":
        assert now[0] == 100.0
        return
    after = _grow(args, paths)
    evidence = list(iter_committed_rollout_outcomes(root, after))
    assert len(failed) == 1 and evidence[-1] == failed[0]
    assert after.generation == before.generation + 1
    assert len(evidence[-1]["selections"]) == 1
    assert len(evidence[-1]["selections"][0]["paths"]) == 1
    for record in publication_records(after.metadata):
        descriptor = validate_capsule(root, record)
        assert (
            "rollout_outcomes" in descriptor and "action_comparisons" not in descriptor
        )
    continued = _grow(args, paths)
    retained = list(iter_committed_rollout_outcomes(root, continued))
    assert retained[: len(evidence)] == evidence
    ids = [row["event_id"] for batch in retained for row in batch["selections"]]
    assert len(ids) == len(set(ids)) == 2
