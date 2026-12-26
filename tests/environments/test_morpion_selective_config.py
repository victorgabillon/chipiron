"""Selective recipe identity and the actual Morpion checkpoint RNG adapters."""

from dataclasses import replace
from random import Random
from typing import TYPE_CHECKING, cast

import pytest
from anemone.checkpoints import (
    build_search_checkpoint_payload,
    checkpoint_payload_to_jsonable,
    load_sharded_search_checkpoint,
    write_checkpoint_json_payload,
    write_sharded_search_checkpoint,
)

from chipiron.environments.morpion.bootstrap.bootstrap_args import MorpionBootstrapArgs
from chipiron.environments.morpion.bootstrap.config import (
    IncompatibleStageBootstrapConfigError,
    MalformedMorpionBootstrapConfigError,
    MorpionBootstrapRolloutConfig,
    MorpionBootstrapSearchConfig,
    UnsafeMorpionBootstrapConfigChangeError,
    bootstrap_config_from_args,
    bootstrap_config_from_dict,
    bootstrap_config_sha256,
    bootstrap_config_to_dict,
    load_bootstrap_config,
    save_bootstrap_config,
    validate_bootstrap_config_change,
    validate_stage_bootstrap_config_compatibility,
)
from chipiron.environments.morpion.bootstrap.launcher import (
    _adopt_growth_rollout_config_if_requested,
    _collect_launcher_startup_status,
    launcher_args_from_cli,
)
from chipiron.environments.morpion.bootstrap.runtime.checkpoint_codec import (
    load_morpion_search_checkpoint_payload,
)
from chipiron.environments.morpion.bootstrap.runtime.runner import (
    AnemoneMorpionSearchRunner,
    AnemoneMorpionSearchRunnerArgs,
    default_search_args,
)
from chipiron.environments.morpion.bootstrap.runtime.selective_rollouts import (
    save_checkpoint_policy,
    selective_policy,
)

if TYPE_CHECKING:
    from pathlib import Path
    from typing import Any

    from anemone.checkpoints import SearchRuntimeCheckpointPayload

    from chipiron.environments.morpion.bootstrap.config import MorpionBootstrapConfig


def _recipe() -> MorpionBootstrapRolloutConfig:
    """Return the bounded experiment with independent explicit RNG seeds."""
    return MorpionBootstrapRolloutConfig(
        enabled=True,
        max_extra_steps=128,
        random_seed=11,
        allocation_count=2,
        allocation_random_seed=29,
    )


def _config(
    root: Path, rollout: MorpionBootstrapRolloutConfig
) -> MorpionBootstrapConfig:
    """Create a complete config using the existing default evaluator family."""
    return bootstrap_config_from_args(
        MorpionBootstrapArgs(
            work_dir=root, search=MorpionBootstrapSearchConfig(rollout=rollout)
        )
    )


def test_selective_cli_persistence_and_native_config(tmp_path: Path) -> None:
    """All operator controls survive serialization and reach Anemone unchanged."""
    args = launcher_args_from_cli([
        "--work-dir",
        str(tmp_path),
        "--rollout-after-opening",
        "--rollout-max-extra-steps",
        "128",
        "--rollout-random-seed",
        "11",
        "--rollout-allocation-count",
        "2",
        "--rollout-allocation-random-seed",
        "29",
    ])
    assert args.rollout_config_explicit
    assert args.bootstrap_args.search.rollout == _recipe()
    config = bootstrap_config_from_args(args.bootstrap_args)
    path = tmp_path / "bootstrap_config.json"
    save_bootstrap_config(config, path)
    loaded = load_bootstrap_config(path)
    assert loaded == config
    native = default_search_args(rollout=loaded.search.rollout)
    assert native.opening_type.value == "all_children"
    assert native.opening_expansion.rollout.max_extra_steps == 128
    assert native.opening_expansion.rollout.stop_on_existing_node is False
    assert native.opening_expansion.rollout.action_selector_kind.value == (
        "random_legal_prefer_openable"
    )
    assert native.opening_expansion.rollout.allocation is not None
    assert native.opening_expansion.rollout.allocation.count == 2
    assert native.opening_expansion.rollout.allocation.random_seed == 29


def test_legacy_serialization_and_hash_have_no_allocation_fields(
    tmp_path: Path,
) -> None:
    """Reading a historical config cannot silently opt in or change its identity."""
    config = _config(tmp_path, MorpionBootstrapRolloutConfig())
    payload = bootstrap_config_to_dict(config)
    search = cast("dict[str, Any]", payload["search"])
    assert search["rollout"] == {
        "enabled": False,
        "max_extra_steps": None,
        "action_selector_kind": "random_legal_prefer_openable",
        "random_seed": 0,
        "stop_on_existing_node": False,
    }
    restored = bootstrap_config_from_dict(payload)
    assert bootstrap_config_to_dict(restored) == payload
    assert bootstrap_config_sha256(restored) == bootstrap_config_sha256(config)
    native = default_search_args(rollout=restored.search.rollout)
    assert native.opening_expansion.kind.value == "one_ply"


@pytest.mark.parametrize(
    "changes",
    [
        {"enabled": False},
        {"max_extra_steps": None},
        {"allocation_count": 0},
        {"allocation_count": -1},
        {"allocation_count": True},
        {"allocation_random_seed": None},
        {"allocation_random_seed": True},
        {"allocation_random_seed": 11},
        {"random_seed": None},
        {"allocation_count": None},
    ],
)
def test_selective_recipe_requires_bounded_reproducible_controls(
    changes: dict[str, Any],
) -> None:
    """Malformed opt-in settings never silently become legacy or nondeterministic."""
    with pytest.raises(MalformedMorpionBootstrapConfigError):
        replace(_recipe(), **changes)


@pytest.mark.parametrize(
    "replacement",
    [
        MorpionBootstrapRolloutConfig(),
        replace(_recipe(), allocation_count=3),
        replace(_recipe(), allocation_random_seed=31),
        replace(_recipe(), random_seed=13),
        replace(_recipe(), evidence_mode="value_only"),
        replace(_recipe(), max_extra_steps=64),
        replace(_recipe(), stop_on_existing_node=True),
        replace(_recipe(), action_selector_kind="first_openable"),
    ],
)
def test_selective_policy_changes_require_a_new_run(
    tmp_path: Path, replacement: MorpionBootstrapRolloutConfig
) -> None:
    """Neither direct config validation nor explicit Growth adoption can drift."""
    persisted = _config(tmp_path, _recipe())
    requested = replace(
        persisted, search=MorpionBootstrapSearchConfig(rollout=replacement)
    )
    path = tmp_path / "bootstrap_config.json"
    save_bootstrap_config(persisted, path)
    before = path.read_bytes()
    with pytest.raises(
        UnsafeMorpionBootstrapConfigChangeError, match=r"search\.rollout"
    ):
        validate_bootstrap_config_change(persisted, requested)
    with pytest.raises(IncompatibleStageBootstrapConfigError):
        validate_stage_bootstrap_config_compatibility(
            stage="growth", persisted_config=persisted, requested_config=requested
        )
    with pytest.raises(
        UnsafeMorpionBootstrapConfigChangeError, match=r"search\.rollout"
    ):
        _adopt_growth_rollout_config_if_requested(
            persisted_config=persisted,
            requested_config=requested,
            stage="growth",
            rollout_config_explicit=True,
            config_path=path,
        )
    assert path.read_bytes() == before


def test_scientific_resume_rejects_explicit_selective_migration(tmp_path: Path) -> None:
    """The scientific launcher must reject before replacing requested saved args."""
    save_bootstrap_config(
        _config(tmp_path, _recipe()), tmp_path / "bootstrap_config.json"
    )
    args = launcher_args_from_cli([
        "--scientific",
        "--work-dir",
        str(tmp_path),
        "--rollout-after-opening",
        "--rollout-max-extra-steps",
        "128",
        "--rollout-random-seed",
        "11",
        "--rollout-allocation-count",
        "3",
        "--rollout-allocation-random-seed",
        "29",
    ])
    with pytest.raises(
        UnsafeMorpionBootstrapConfigChangeError, match="allocation_count"
    ):
        _collect_launcher_startup_status(args)


def _runner(layout: str) -> AnemoneMorpionSearchRunner:
    """Keep the real native integration witness small with two continuation edges."""
    return AnemoneMorpionSearchRunner(
        AnemoneMorpionSearchRunnerArgs(
            search_args=default_search_args(
                rollout=replace(_recipe(), max_extra_steps=2)
            ),
            random_seed=7,
            runtime_checkpoint_format=layout,
        )
    )


def _payload(live: AnemoneMorpionSearchRunner) -> SearchRuntimeCheckpointPayload:
    """Use Chipiron's concrete codec and native live search checkpoint writer."""
    return build_search_checkpoint_payload(
        cast("Any", live._runtime), state_codec=live._state_codec
    )


def _next_rng_choices(live: AnemoneMorpionSearchRunner) -> tuple[list[int], ...]:
    """Clone actual streams and compare their next choices without consuming them."""
    runtime = cast("Any", live._runtime)
    executor = runtime.tree_manager.opening_expansion_executor
    streams = (
        runtime.node_selector.base.random_generator,
        executor.rollout_action_selector.random_generator,
        executor.allocation_random_generator,
    )
    assert len({id(stream) for stream in streams}) == 3
    result: list[list[int]] = []
    for stream in streams:
        clone = Random()
        clone.setstate(stream.getstate())
        result.append(clone.sample(range(1000), 8))
    return tuple(result)


@pytest.mark.parametrize("layout", ["json-zst", "sharded"])
def test_native_selective_checkpoint_preserves_all_rng_and_next_choices(
    tmp_path: Path,
    layout: str,
) -> None:
    """Exercise the actual JSON adapter and streaming sharded runner boundaries."""
    live = _runner(layout)
    live.load_or_create(None, None)
    live.grow(2)
    before = _payload(live)
    assert before.rng_state is not None
    assert before.rollout_rng_state is not None
    assert before.allocation_rng_state is not None
    path = tmp_path / ("checkpoint" if layout == "sharded" else "checkpoint.json.zst")
    live.save_checkpoint(path)
    decoded = (
        load_sharded_search_checkpoint(path)
        if layout == "sharded"
        else load_morpion_search_checkpoint_payload(path)
    )
    assert checkpoint_payload_to_jsonable(decoded) == checkpoint_payload_to_jsonable(
        before
    )
    restored = _runner(layout)
    restored.load_or_create(path, None)
    for _ in range(3):
        assert _next_rng_choices(restored) == _next_rng_choices(live)
        left_payload, right_payload = _payload(live), _payload(restored)
        for field in ("rng_state", "rollout_rng_state", "allocation_rng_state"):
            assert checkpoint_payload_to_jsonable(
                getattr(left_payload, field)
            ) == checkpoint_payload_to_jsonable(getattr(right_payload, field))
        live.grow(1)
        restored.grow(1)
        left = cast("Any", live._runtime).tree_manager.latest_rollout_report
        right = cast("Any", restored._runtime).tree_manager.latest_rollout_report
        assert left == right
        assert left.allocation_reports
        assert all(
            len(event.selected_actions) <= 2 for event in left.allocation_reports
        )


def test_missing_allocation_rng_is_not_seed_reinitialized(tmp_path: Path) -> None:
    """A selective checkpoint lacking its allocation stream fails closed."""
    live = _runner("json-zst")
    live.load_or_create(None, None)
    live.grow(1)
    payload = replace(_payload(live), allocation_rng_state=None)
    path = tmp_path / "missing-rng.json.zst"
    write_checkpoint_json_payload(payload, path)
    save_checkpoint_policy(path, selective_policy(live._args))
    decoded = load_morpion_search_checkpoint_payload(path)
    assert decoded.allocation_rng_state is None
    restored = _runner("json-zst")
    with pytest.raises(ValueError, match=r"(?i)(allocation|selective|policy)"):
        restored.load_or_create(path, None)


def test_restore_uses_saved_rng_instead_of_unused_constructor_seed(
    tmp_path: Path,
) -> None:
    """An allocation seed of zero remains valid across ordinary constructor defaults."""
    args = AnemoneMorpionSearchRunnerArgs(
        search_args=default_search_args(
            rollout=replace(_recipe(), max_extra_steps=2, allocation_random_seed=0)
        ),
        random_seed=4,
        runtime_checkpoint_format="sharded",
    )
    live = AnemoneMorpionSearchRunner(args)
    restored = AnemoneMorpionSearchRunner(replace(args, random_seed=0))
    try:
        live.load_or_create(None, None)
        live.grow(1)
        checkpoint = tmp_path / "checkpoint"
        live.save_checkpoint(checkpoint)
        restored.load_or_create(checkpoint, None)
        assert _next_rng_choices(restored) == _next_rng_choices(live)
        live.grow(1)
        restored.grow(1)
        assert cast("Any", live._runtime).tree_manager.latest_rollout_report == (
            cast("Any", restored._runtime).tree_manager.latest_rollout_report
        )
    finally:
        live.discard_uncommitted_runtime()
        restored.discard_uncommitted_runtime()
    fresh = AnemoneMorpionSearchRunner(replace(args, random_seed=0))
    with pytest.raises(ValueError, match="initial search seed"):
        fresh.load_or_create(None, None)


@pytest.mark.parametrize("layout", ["json-zst", "sharded"])
def test_missing_search_rng_is_not_seed_reinitialized(
    tmp_path: Path, layout: str
) -> None:
    """Selective restore must not silently reset search while preserving rollout."""
    live = _runner(layout)
    live.load_or_create(None, None)
    live.grow(1)
    payload = replace(_payload(live), rng_state=None)
    path = tmp_path / ("checkpoint" if layout == "sharded" else "checkpoint.json.zst")
    if layout == "sharded":
        write_sharded_search_checkpoint(payload, path, layout="split")
    else:
        write_checkpoint_json_payload(payload, path)
        with pytest.raises(ValueError, match=r"(?i)search RNG"):
            load_morpion_search_checkpoint_payload(path)
    save_checkpoint_policy(path, selective_policy(live._args))
    restored = _runner(layout)
    with pytest.raises(ValueError, match=r"(?i)search RNG"):
        restored.load_or_create(path, None)


@pytest.mark.parametrize("layout", ["json-zst", "sharded"])
@pytest.mark.parametrize(
    "replacement",
    [
        MorpionBootstrapRolloutConfig(),
        replace(_recipe(), max_extra_steps=2, allocation_count=3),
        replace(_recipe(), max_extra_steps=2, allocation_random_seed=31),
        replace(_recipe(), max_extra_steps=2, random_seed=13),
        replace(_recipe(), max_extra_steps=3),
    ],
)
def test_selective_checkpoint_refuses_changed_policy(
    tmp_path: Path,
    layout: str,
    replacement: MorpionBootstrapRolloutConfig,
) -> None:
    """Direct runner restoration also binds policy before applying saved RNGs."""
    live = _runner(layout)
    live.load_or_create(None, None)
    path = tmp_path / ("checkpoint" if layout == "sharded" else "checkpoint.json.zst")
    live.save_checkpoint(path)
    changed = AnemoneMorpionSearchRunner(
        replace(live._args, search_args=default_search_args(rollout=replacement))
    )
    with pytest.raises(ValueError, match=r"(?i)(selective|policy)"):
        changed.load_or_create(path, None)
