"""Soft publication boundaries preserve full native steps and durable work."""

from dataclasses import replace
from typing import TYPE_CHECKING, Any

import pytest

from chipiron.environments.morpion.bootstrap.bootstrap_args import MorpionBootstrapArgs
from chipiron.environments.morpion.bootstrap.config import (
    bootstrap_config_from_args,
    bootstrap_config_from_dict,
    bootstrap_config_sha256,
    bootstrap_config_to_dict,
)
from chipiron.environments.morpion.bootstrap.launcher import (
    _bootstrap_args_with_persisted_config,
)
from chipiron.environments.morpion.bootstrap.pipeline.growth_budget import (
    growth_batch_feedback,
)
from chipiron.environments.morpion.bootstrap.run_state import load_bootstrap_run_state
from chipiron.environments.morpion.bootstrap.runtime import runner as native
from tests.environments import morpion_durable_v2_helpers as fixture
from tests.environments.morpion_durable_closed_helpers import (
    ClosedPublicationRunner,
    run_closed_publication,
    setup_closed_baseline,
)
from tests.environments.test_morpion_unique_node_budget import payload, runner

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.fast


def test_recipe_roundtrip_and_historical_identity(tmp_path: Path) -> None:
    """Inactive options preserve config bytes; explicit options survive stage adoption."""
    args = MorpionBootstrapArgs(work_dir=tmp_path, pipeline_mode="artifact_pipeline")
    old = bootstrap_config_from_args(args)
    raw = bootstrap_config_to_dict(old)
    assert isinstance(raw["runtime"], dict)
    assert "growth_batch_new_nodes" not in raw["runtime"]
    assert "growth_batch_seconds" not in raw["runtime"]
    assert bootstrap_config_from_dict(raw) == old
    new = bootstrap_config_from_args(
        replace(args, growth_batch_new_nodes=5000, growth_batch_seconds=30.0)
    )
    assert bootstrap_config_sha256(new) != bootstrap_config_sha256(old)
    assert bootstrap_config_from_dict(bootstrap_config_to_dict(new)) == new
    resumed = _bootstrap_args_with_persisted_config(args, persisted_config=new)
    assert (resumed.growth_batch_new_nodes, resumed.growth_batch_seconds) == (
        5000,
        30.0,
    )


@pytest.mark.parametrize(
    "field,bad",
    [
        ("growth_batch_new_nodes", True),
        ("growth_batch_new_nodes", 1.5),
        ("growth_batch_new_nodes", 0),
        ("growth_batch_new_nodes", "5"),
        ("growth_batch_seconds", False),
        ("growth_batch_seconds", float("nan")),
        ("growth_batch_seconds", float("inf")),
        ("growth_batch_seconds", -1),
        ("growth_batch_seconds", "30"),
    ],
)
def test_recipe_rejects_ambiguous_targets(field: str, bad: Any, tmp_path: Path) -> None:
    """Reject wrong JSON types and nonfinite timers before search."""
    args = MorpionBootstrapArgs(work_dir=tmp_path, pipeline_mode="artifact_pipeline")
    with pytest.raises(ValueError):
        replace(args, **{field: bad})
    raw = bootstrap_config_to_dict(bootstrap_config_from_args(args))
    assert isinstance(raw["runtime"], dict)
    raw["runtime"][field] = bad
    with pytest.raises(ValueError):
        bootstrap_config_from_dict(raw)


def test_unsupported_loop_refuses_explicit_batching(tmp_path: Path) -> None:
    """Never silently ignore a publication policy in the legacy loop."""
    with pytest.raises(ValueError, match="artifact_pipeline"):
        MorpionBootstrapArgs(work_dir=tmp_path, growth_batch_new_nodes=5000)


@pytest.mark.parametrize("kind", ["nodes", "time", "feedback"])
def test_complete_native_step_before_yield(
    monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    """A 31-second complete step passes a 30-second target without truncation."""
    actual, oracle = runner(2, None, "json-zst"), runner(2, None, "json-zst")
    clock = [0.0]
    native_step = actual._require_runtime().step

    def step(*args: Any, **kwargs: Any) -> Any:
        result = native_step(*args, **kwargs)
        clock[0] += 31.0
        return result

    monkeypatch.setattr(actual._require_runtime(), "step", step)
    monkeypatch.setattr(native, "perf_counter", lambda: clock[0])
    actual.configure_growth_batch(
        1 if kind == "nodes" else None,
        30.0 if kind == "time" else None,
        (lambda: "batch_learning_ready") if kind == "feedback" else None,
    )
    try:
        actual.grow(128)
        oracle.grow(1)
        assert payload(actual) == payload(oracle)
        assert actual.last_growth_steps == 1
        assert actual.current_tree_size() > 2  # Soft node target may be crossed.
        assert actual.last_growth_expansion_seconds == 31.0
        assert (
            actual.last_growth_stop_reason
            == {
                "nodes": "batch_new_nodes",
                "time": "batch_expansion_seconds",
                "feedback": "batch_learning_ready",
            }[kind]
        )
    finally:
        actual.discard_uncommitted_runtime()
        oracle.discard_uncommitted_runtime()


def test_deterministic_batches_and_cold_recovery(tmp_path: Path) -> None:
    """One three-step call equals three batches, including a real intermediate restore."""
    actual, oracle = runner(2, None, "json-zst"), runner(2, None, "json-zst")
    try:
        oracle.grow(3)
        actual.configure_growth_batch(1, None)
        actual.grow(128)
        checkpoint = tmp_path / "checkpoint.json.zst"
        actual.save_checkpoint(checkpoint)
        actual.load_or_create(checkpoint, None)
        actual.grow(128)
        actual.grow(128)
        assert payload(actual) == payload(oracle)
    finally:
        actual.discard_uncommitted_runtime()
        oracle.discard_uncommitted_runtime()


def test_hard_node_limit_still_wins() -> None:
    """Soft targets cannot turn the global node cap into a soft limit."""
    value = runner(2, 5, "json-zst")
    try:
        value.configure_growth_batch(5000, 30.0)
        value.grow(128)
        assert value.current_tree_size() <= 5
        assert value.last_node_budget_stop_reason is not None
    finally:
        value.discard_uncommitted_runtime()


@pytest.mark.parametrize("new_node", [False, True])
def test_batch_is_durable_even_without_new_nodes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, new_node: bool
) -> None:
    """Existing-edge/search-state work must not enter the no-new-nodes discard path."""
    original = fixture.scientific_args
    monkeypatch.setattr(
        fixture,
        "scientific_args",
        lambda root: replace(
            original(root),
            growth_batch_new_nodes=5000,
            save_after_seconds=1e12,
            save_after_tree_growth_factor=1e9,
        ),
    )
    args, paths, before = setup_closed_baseline(tmp_path)

    class BatchRunner(ClosedPublicationRunner):
        def configure_growth_batch(self, *values: Any) -> None:
            self.batch = values

        def grow(self, max_growth_steps: int) -> None:
            super().grow(max_growth_steps)
            self.last_growth_steps = 1
            self.last_growth_expansion_seconds = 0.01
            self.last_growth_stop_reason = "batch_learning_ready"

    search = BatchRunner()
    search.grow_delta = int(new_node)
    run_closed_publication(args, search)
    after = load_bootstrap_run_state(paths.run_state_path)
    assert after.generation == before.generation + 1
    observation = after.metadata["tree"]["growth_batch"]
    assert observation["selections"] == 1
    assert observation["nodes_added"] == int(new_node)
    assert observation["reason"] == "batch_learning_ready"
    assert observation["source_generation"] == before.generation
    assert search.batch == (None, None)
    assert search.values is None  # Ordinary accepted jobs still discard RAM.


def test_feedback_does_not_consume_proposals(tmp_path: Path) -> None:
    """Mailbox arrival requests a yield; validation/application remains with its owner."""
    _, paths, state = setup_closed_baseline(tmp_path)
    pending = paths.pipeline_reevaluation_patch_path
    pending.write_text("existing unacknowledged bytes")
    feedback = growth_batch_feedback(paths, state, None)
    assert feedback() is None
    pending.write_text("a newly arrived proposal; untrusted until owned validation")
    assert feedback() == "batch_reevaluation_arrived"
    assert pending.read_text().startswith("a newly arrived")


@pytest.mark.parametrize("event", ["memory", "source", "learning"])
def test_feedback_reuses_existing_gates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, event: str
) -> None:
    """Hints request a boundary, without granting new source or learning authority."""
    from chipiron.environments.morpion.bootstrap import (
        learning_schedule,
        pipeline_memory,
        run_state,
    )

    _, paths, state = setup_closed_baseline(tmp_path)
    feedback = growth_batch_feedback(paths, state, None)
    if event == "memory":
        monkeypatch.setattr(pipeline_memory, "has_min_available_ram", lambda _: False)
        # Capture the substituted existing gate, just as a new invocation would.
        feedback = growth_batch_feedback(paths, state, None)
    elif event == "source":
        monkeypatch.setattr(
            run_state,
            "load_bootstrap_run_state",
            lambda _: replace(state, generation=state.generation + 1),
        )
        feedback = growth_batch_feedback(paths, state, None)
    else:
        ready = [False]
        monkeypatch.setattr(
            learning_schedule,
            "wait_reason",
            lambda *_: "await_learning_resolution" if ready[0] else None,
        )
        feedback = growth_batch_feedback(paths, state, None)
        ready[0] = True
    assert (
        feedback()
        == {
            "memory": "batch_low_available_ram",
            "source": "batch_source_changed",
            "learning": "batch_learning_ready",
        }[event]
    )
    assert load_bootstrap_run_state(paths.run_state_path) == state
