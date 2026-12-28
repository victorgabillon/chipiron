"""Rust scalar reports enter the existing scientific authority without a graph copy."""

import copy
import os
from typing import Any

import pytest

from chipiron.environments.morpion.bootstrap.rollout_outcomes import (
    RolloutOutcomes,
    validate_outcomes,
)
from chipiron.environments.morpion.bootstrap.runtime.runner import (
    AnemoneMorpionSearchRunnerArgs,
    default_search_args,
)
from chipiron.environments.morpion.bootstrap.runtime.selective_rollouts import (
    selective_policy,
)
from tests.environments.test_morpion_value_only_rollouts import recipe


def test_native_scalar_projection_uses_existing_outcome_validation() -> None:
    """K64 is passive evidence; interrupted paths never claim a terminal return."""
    policy = selective_policy(
        AnemoneMorpionSearchRunnerArgs(
            search_args=default_search_args(rollout=recipe()),
            rollout_evidence_mode="value_only",
        )
    )
    assert policy is not None
    outcomes = RolloutOutcomes(
        run_id="detached-native",
        source_identity={"parent_descriptor_sha256": "0" * 64},
        generation=2,
        policy=policy,
        root_moves=0,
        active_model_sha256=None,
    )
    action = [0, 0, 0, 0]
    report: dict[str, Any] = {
        "selection": {
            "parent_id": "0",
            "parent_depth": 0,
            "ordinal": 1,
            "parity": "odd",
            "rank": 1,
            "frontier_count": 1,
            "direct_value": 0.0,
            "effective_value": 0.0,
            "value_source": "direct_self",
        },
        "requested_initial_count": 2,
        "executed_initial_count": 2,
        "created_node_count": 66,
        "extra_edge_count": 64,
        "traversal_count": 0,
        "allocations": [
            {"candidate_actions": [action, [1, 0, 0, 0]], "selected_actions": [action]}
        ],
        "paths": [
            {
                "allocation_index": 0,
                "initial_action": action,
                "initial_child_id": "1",
                "extra_decisions": 64,
                "created_node_count": 65,
                "extra_edge_count": 64,
                "traversal_count": 0,
                "endpoint_id": "65",
                "endpoint_depth": 65,
                "is_terminal": False,
                "stop_reason": "resource_interrupted",
                "resource_stop_reason": "managed_deadline_finalization_reserve",
                "k64": {"node_id": "65", "depth": 65, "is_terminal": False},
            }
        ],
    }
    original = copy.deepcopy(report)
    outcomes.capture_native(report, None)
    assert report == original
    evidence = outcomes.snapshot()
    validate_outcomes(evidence)
    path = evidence["selections"][0]["paths"][0]
    assert path["inclusion_probability"] == 0.5
    assert path["terminal_moves"] is None
    assert path["terminal_total_points"] is None
    path["k64"] = None
    with pytest.raises(ValueError, match="K64"):
        validate_outcomes(evidence)


@pytest.mark.skipif(
    not os.environ.get("ANEMONE_NATIVE_EXTENSION"),
    reason="optional native bridge",
)
def test_native_natural_rollout_and_original_resource_callback(tmp_path: Any) -> None:
    """The real bridge returns natural and interrupted scientific reports."""
    from pathlib import Path

    from chipiron.environments.morpion.bootstrap.runtime.native_runner import (
        NativeMorpionSearchRunner,
    )
    from chipiron.environments.morpion.bootstrap.runtime.native_search import (
        NativeRecipe,
    )
    from chipiron.environments.morpion.bootstrap.runtime.rollout_resources import (
        RolloutResources,
    )
    from chipiron.environments.morpion.players.evaluators.neural_networks import (
        MorpionRegressorArgs,
        build_morpion_regressor,
        save_morpion_model_bundle,
    )

    args = MorpionRegressorArgs(model_kind="linear")
    model = build_morpion_regressor(args)
    bundle = tmp_path / "model"
    save_morpion_model_bundle(model, bundle, model_args=args)
    for variant, interrupt in (("5T", False), ("5D", True)):
        runner = NativeMorpionSearchRunner(
            AnemoneMorpionSearchRunnerArgs(
                search_args=default_search_args(rollout=recipe()),
                rollout_evidence_mode="value_only",
                runtime_checkpoint_format="native-v1",
                prediction_origin_tracking=True,
                random_seed=7,
                max_tree_nodes=3000,
            ),
            extension=Path(os.environ["ANEMONE_NATIVE_EXTENSION"]),
            recipe=NativeRecipe(
                variant=variant, opening="selective_natural", max_nodes=3000
            ),
        )
        try:
            runner.load_or_create(None, bundle)
            calls = 0

            def clock(interrupted: bool = interrupt) -> float:
                nonlocal calls
                calls += 1
                return 95.0 if interrupted and calls >= 10 else 0.0

            runner.bind_rollout_resources(RolloutResources(100, 10, clock=clock))
            runner.configure_rollout_outcomes(
                run_id="bridge-case",
                source_identity={"parent_descriptor_sha256": "0" * 64},
                generation=2,
            )
            runner.grow(1)
            evidence = runner.rollout_outcome_batch()
            assert evidence is not None
            validate_outcomes(evidence)
            selection = evidence["selections"][0]
            assert (
                selection["requested_initial_count"]
                == selection["executed_initial_count"]
            )
            assert len(selection["paths"]) == 1
            path = selection["paths"][0]
            assert path["extra_decisions"] > 0
            assert path["is_terminal"] is not interrupt
            assert path["stop_reason"] == (
                "resource_interrupted" if interrupt else "terminal"
            )
            if interrupt:
                assert (
                    path["resource_stop_reason"]
                    == "managed_deadline_finalization_reserve"
                )
            else:
                assert (path["k64"] is not None) == (path["extra_decisions"] >= 64)
        finally:
            runner.discard_uncommitted_runtime()


@pytest.mark.skipif(
    not os.environ.get("ANEMONE_NATIVE_EXTENSION"), reason="optional native bridge"
)
def test_native_live_selective_growth_commits_existing_outcomes(
    tmp_path: Any, monkeypatch: Any
) -> None:
    """One accepted Growth operation crosses the existing live scientific authority."""
    from chipiron.environments.morpion.bootstrap import live_state
    from chipiron.environments.morpion.bootstrap.generation_publication_io import (
        growth_receipt_ownership,
    )
    from tests.environments.test_morpion_live_continuation import _close
    from tests.environments.test_morpion_live_runtime import native_cut, native_runtime

    with native_runtime(tmp_path / "rust-live", monkeypatch, backend="rust") as runtime:
        _, paths, growth, _, owner, advance = runtime
        assert advance()
        assert owner.runner.current_tree_size() > 5
        with growth_receipt_ownership(paths):
            accepted = live_state.read_owned(paths, growth.incarnation)
        assert live_state.scientific_state(accepted).generation > 1
        native_cut(runtime, reason="pause")
    _close(paths, failed=False)


def test_native_constructor_refuses_unallocated_rollout_before_graph_creation(
    tmp_path: Any,
) -> None:
    """The public runner cannot reinterpret an unsupported rollout as one ply."""
    from dataclasses import replace

    from chipiron.environments.morpion.bootstrap.runtime.native_runner import (
        NativeMorpionSearchRunner,
    )
    from chipiron.environments.morpion.bootstrap.runtime.native_search import (
        NativeRecipe,
    )

    unsupported = replace(
        recipe(),
        evidence_mode=None,
        allocation_count=None,
        allocation_random_seed=None,
        max_extra_steps=4,
    )
    with pytest.raises(ValueError, match="one uniformly allocated"):
        NativeMorpionSearchRunner(
            AnemoneMorpionSearchRunnerArgs(
                search_args=default_search_args(rollout=unsupported)
            ),
            extension=tmp_path / "not-loaded",
            recipe=NativeRecipe("5T"),
        )


def test_native_preflight_rejects_old_application_abi_before_workspace(
    tmp_path: Any, monkeypatch: Any
) -> None:
    """An old bridge's search class cannot pass the richer scientific capability fence."""
    import sys
    from types import SimpleNamespace

    from chipiron.environments.morpion.bootstrap.backend_selection import (
        validate_search_backend,
    )
    from chipiron.environments.morpion.bootstrap.bootstrap_args import (
        MorpionBootstrapArgs,
    )
    from chipiron.environments.morpion.bootstrap.config import (
        MorpionBootstrapSearchConfig,
    )
    from chipiron.environments.morpion.bootstrap.runtime import native_search

    extension = tmp_path / "old.so"
    extension.write_bytes(b"not-loaded")
    monkeypatch.setenv("ANEMONE_NATIVE_EXTENSION", str(extension))
    monkeypatch.setattr(
        native_search,
        "Extension",
        lambda _: SimpleNamespace(
            module=SimpleNamespace(
                BOOTSTRAP_CONTRACT=1,
                PYTHON_ABI=f"{sys.version_info.major}.{sys.version_info.minor}",
            )
        ),
    )
    root = tmp_path / "not-created"
    with pytest.raises(ValueError, match="Bootstrap contract"):
        validate_search_backend(
            MorpionBootstrapArgs(
                root,
                search=MorpionBootstrapSearchConfig(backend="rust"),
                runtime_checkpoint_format="native-v1",
            )
        )
    assert not root.exists()
