"""Explicit value-only native execution, resource boundaries and compact evidence."""

import copy
from dataclasses import replace
from typing import TYPE_CHECKING

import pytest

from chipiron.environments.morpion.bootstrap.bootstrap_args import MorpionBootstrapArgs
from chipiron.environments.morpion.bootstrap.config import (
    MalformedMorpionBootstrapConfigError,
    MorpionBootstrapRolloutConfig,
    MorpionBootstrapSearchConfig,
    bootstrap_config_from_args,
    bootstrap_config_from_dict,
    bootstrap_config_to_dict,
)
from chipiron.environments.morpion.bootstrap.rollout_outcomes import validate_outcomes
from chipiron.environments.morpion.bootstrap.runtime.rollout_resources import (
    RolloutResources,
)
from chipiron.environments.morpion.bootstrap.runtime.runner import (
    AnemoneMorpionSearchRunner,
    AnemoneMorpionSearchRunnerArgs,
    default_search_args,
)
from tests.environments.test_morpion_unique_node_budget import payload

if TYPE_CHECKING:
    from pathlib import Path


def recipe(count: int = 1) -> MorpionBootstrapRolloutConfig:
    """Use explicit independent seeds and the approved native continuation law."""
    return MorpionBootstrapRolloutConfig(
        enabled=True,
        allocation_count=count,
        allocation_random_seed=29,
        random_seed=11,
        evidence_mode="value_only",
    )


def runner(
    maximum: int = 40, *, count: int = 1, layout: str = "json-zst"
) -> AnemoneMorpionSearchRunner:
    """Use real Morpion dynamics on a tiny graph; no training or launch."""
    return AnemoneMorpionSearchRunner(
        AnemoneMorpionSearchRunnerArgs(
            search_args=default_search_args(rollout=recipe(count)),
            random_seed=7,
            rollout_evidence_mode="value_only",
            max_tree_nodes=maximum,
            runtime_checkpoint_format=layout,
        )
    )


def bind(value: AnemoneMorpionSearchRunner) -> None:
    """Bind deterministic test resources without impersonating a live monitor."""
    value.bind_rollout_resources(RolloutResources(100, 10, clock=lambda: 0))
    value.configure_rollout_outcomes(
        run_id="fixture",
        source_identity={"parent_descriptor_sha256": "0" * 64},
        generation=2,
    )


@pytest.mark.parametrize("count", [1, 2])
def test_value_only_roundtrip(count: int, tmp_path: Path) -> None:
    """Evidence mode is explicit, hash-bound and independent of allocation count."""
    config = bootstrap_config_from_args(
        MorpionBootstrapArgs(
            work_dir=tmp_path,
            search=MorpionBootstrapSearchConfig(rollout=recipe(count)),
        )
    )
    assert bootstrap_config_from_dict(bootstrap_config_to_dict(config)) == config
    assert config.search.rollout.max_extra_steps is None


@pytest.mark.parametrize(
    "field,value",
    [
        ("allocation_count", True),
        ("max_extra_steps", True),
        ("max_extra_steps", 1.5),
        ("random_seed", False),
        ("random_seed", 1.5),
        ("allocation_random_seed", False),
        ("stop_on_existing_node", True),
        ("evidence_mode", "actor"),
    ],
)
def test_value_only_rejects_malformed_controls(field: str, value: object) -> None:
    """Natural continuations do not weaken scalar or policy admission."""
    with pytest.raises(MalformedMorpionBootstrapConfigError):
        replace(recipe(), **{field: value})


def test_value_only_requires_bound_resources() -> None:
    """None cannot become an unmonitored scientific execution path."""
    value = runner()
    try:
        value.load_or_create(None, None)
        before = payload(value)
        with pytest.raises(ValueError, match="requires managed resources"):
            value.grow(1)
        assert payload(value) == before
    finally:
        value.discard_uncommitted_runtime()


@pytest.mark.parametrize("count", [1, 2])
def test_native_compact_outcomes_without_actor_collection(count: int) -> None:
    """All initials survive while only allocated paths have honest outcomes."""
    value = runner(count=count)
    try:
        value.load_or_create(None, None)
        bind(value)
        value.grow(1)
        evidence = value.rollout_outcome_batch()
        assert evidence is not None
        validate_outcomes(evidence)
        row = evidence["selections"][0]
        assert row["executed_initial_count"] == row["requested_initial_count"]
        assert len(row["paths"]) == count
        assert value.current_tree_size() <= 40
        assert value.action_comparison_policy() is None
        assert value.action_comparison_chunk() is None
        assert value._action_comparisons is None
        assert all(
            not p.continuation_edges
            for p in value._require_runtime().tree_manager.latest_rollout_report.path_reports
        )
        for path in row["paths"]:
            assert (
                path["inclusion_probability"] == count / row["executed_initial_count"]
            )
            if not path["is_terminal"]:
                assert path["terminal_moves"] is None
        changed = copy.deepcopy(evidence)
        changed["selections"][0]["paths"].append(changed["selections"][0]["paths"][0])
        with pytest.raises(ValueError, match="dropped or duplicated"):
            validate_outcomes(changed)
    finally:
        value.discard_uncommitted_runtime()


def test_initial_refusal_preserves_native_state_and_has_no_outcome() -> None:
    """Conservative admission changes neither the graph nor any RNG/ordinal."""
    value = runner(1)
    try:
        value.load_or_create(None, None)
        bind(value)
        before = payload(value)
        value.grow(1)
        assert payload(value) == before
        assert value.last_growth_steps == 0
        evidence = value.rollout_outcome_batch()
        assert evidence is not None and evidence["selections"] == []
    finally:
        value.discard_uncommitted_runtime()


@pytest.mark.parametrize("layout", ["json-zst", "sharded"])
def test_value_only_cold_rng_continuation(tmp_path: Path, layout: str) -> None:
    """A bounded interrupted prefix restores all three streams and next choices."""
    live = runner(layout=layout)
    cold = runner(90, layout=layout)
    try:
        live.load_or_create(None, None)
        bind(live)
        live.grow(1)
        checkpoint = tmp_path / (
            "checkpoint" if layout == "sharded" else "checkpoint.json.zst"
        )
        live.save_checkpoint(checkpoint)
        cold.load_or_create(checkpoint, None)
        bind(cold)
        live.set_unique_node_budget(90)
        assert payload(live) == payload(cold)
        live.grow(1)
        cold.grow(1)
        assert payload(live) == payload(cold)
        live_evidence = live.rollout_outcome_batch()
        cold_evidence = cold.rollout_outcome_batch()
        assert live_evidence is not None and cold_evidence is not None
        assert live_evidence["selections"][-1] == cold_evidence["selections"][-1]
    finally:
        live.discard_uncommitted_runtime()
        cold.discard_uncommitted_runtime()


def test_original_deadline_reserve_and_cached_cancellation() -> None:
    """Reserve is inside the original cap; repeated calls never renew it."""
    now = [89.0]
    limits = RolloutResources(100, 10, clock=lambda: now[0])
    assert limits.stop_reason() is None
    now[0] = 90
    assert limits.stop_reason() == "managed_deadline_finalization_reserve"
    limits.require_finalization_time()
    now[0] = 100
    with pytest.raises(ValueError, match="deadline expired"):
        limits.require_finalization_time()
    assert limits.hard_deadline == 100
    limits.cancellation = "cancelled"
    assert limits.stop_reason() == "cancelled"


def test_value_only_cli_and_legacy_policy_identity(tmp_path: Path) -> None:
    """The operator option reaches persistence; absent mode preserves the v1 envelope."""
    from chipiron.environments.morpion.bootstrap.launcher import launcher_args_from_cli
    from chipiron.environments.morpion.bootstrap.runtime.selective_rollouts import (
        selective_policy,
    )

    parsed = launcher_args_from_cli([
        "--work-dir",
        str(tmp_path),
        "--rollout-after-opening",
        "--rollout-max-extra-steps",
        "none",
        "--rollout-evidence-mode",
        "value_only",
        "--rollout-random-seed",
        "11",
        "--rollout-allocation-count",
        "1",
        "--rollout-allocation-random-seed",
        "29",
    ])
    assert parsed.rollout_config_explicit
    assert parsed.bootstrap_args.search.rollout == recipe()
    old = AnemoneMorpionSearchRunnerArgs(
        search_args=default_search_args(
            rollout=replace(recipe(2), evidence_mode=None, max_extra_steps=128)
        )
    )
    policy = selective_policy(old)
    assert policy is not None and policy["contract"] == "morpion_selective_rollouts_v1"
    assert "evidence_mode" not in policy and "complete_initial_admission" not in policy


def test_signal_interrupts_a_coherent_native_prefix() -> None:
    """First cancellation is cached per decision; the prefix remains checkpointable."""
    import signal

    value = runner(1000)
    sent = False

    def clock() -> float:
        nonlocal sent
        if value.current_tree_size() >= 10 and not sent:
            sent = True
            signal.raise_signal(signal.SIGTERM)
        return 0

    try:
        value.load_or_create(None, None)
        bind(value)
        value.bind_rollout_resources(RolloutResources(100, 10, clock=clock))
        value.grow(1)
        assert sent and value.last_growth_steps == 1
        evidence = value.rollout_outcome_batch()
        assert evidence is not None
        validate_outcomes(evidence)
        path = evidence["selections"][0]["paths"][0]
        assert path["stop_reason"] == "resource_interrupted"
        assert path["resource_stop_reason"] == "operator_or_monitor_SIGTERM"
        assert path["terminal_moves"] is None
        assert value.current_tree_size() < 1000
        assert payload(value)
    finally:
        value.discard_uncommitted_runtime()


def test_managed_binding_preserves_original_deadline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A new worker context intersects existing bounds rather than renewing time."""
    from chipiron.environments.morpion.bootstrap import persistent_worker_state
    from chipiron.environments.morpion.bootstrap.runtime.rollout_resources import (
        managed_rollout_resources,
    )

    identities = []
    monkeypatch.setattr(
        persistent_worker_state,
        "monitored_identity",
        lambda: identities.append("validated"),
    )
    monkeypatch.setenv("MORPION_RESOURCE_MONITOR_SESSION", "fixture")
    monkeypatch.setenv("MORPION_GROWTH_HARD_DEADLINE", "100")
    monkeypatch.setenv("MORPION_GROWTH_FINALIZATION_SECONDS", "10")
    monkeypatch.setenv("MORPION_GROWTH_JOB_DEADLINE", "95")
    one = managed_rollout_resources()
    two = managed_rollout_resources()
    assert one.hard_deadline == two.hard_deadline == 95
    assert one.finalization_seconds == 10 and len(identities) == 2
    monkeypatch.delenv("MORPION_GROWTH_HARD_DEADLINE")
    with pytest.raises(ValueError, match="original managed deadline"):
        managed_rollout_resources()
