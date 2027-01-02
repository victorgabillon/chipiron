"""Controlled direct writes qualify delta provenance against the full oracle."""

import json
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import pytest
from anemone.trees.descendants import PopulationCursor
from valanga.evaluations import Certainty, Value

from chipiron.environments.morpion.bootstrap.prediction_origin_tracking import (
    GrowthPredictionOrigins,
)
from tests.environments.test_morpion_public_node_lookup import _capture, tracked_runner
from tests.environments.test_morpion_selected_projection import (
    bind_origins,
    owned_population,
)

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.fast


@pytest.mark.parametrize("minimum", [128, 384])
def test_real_fresh_scopes_no_origin_scan_and_full_audit_negative_control(
    monkeypatch: pytest.MonkeyPatch, minimum: int
) -> None:
    """Test real fresh scopes no origin scan and full audit negative control."""
    owner = owned_population(minimum)
    try:
        runtime = owner.scientific_runtime()
        tracker = owner._prediction_origins
        keys = tuple(runtime._nodes_by_public_id())[:100]
        expected = owner.observations(selective=True).project(keys).rows
        tracker.enable_owned_audit(runtime, shadow=False)
        audits = 0
        checks = 0
        mapping_type = type(tracker.expected_values)
        get = mapping_type.__getitem__

        def counted_values(mapping: Any, key: Any) -> Any:
            """Count validation reads of actual expected values, including hidden scans."""
            nonlocal checks
            checks += 1
            return get(mapping, key)

        monkeypatch.setattr(mapping_type, "__getitem__", counted_values)
        original = GrowthPredictionOrigins.audit

        def full(self: Any, source: Any) -> None:
            """Full."""
            nonlocal audits
            audits += 1
            original(self, source)

        monkeypatch.setattr(GrowthPredictionOrigins, "audit", full)
        for _ in range(2):
            assert owner.observations(selective=True).project(keys).rows == expected
        assert audits == checks == 0
        tracker._owned_shadow = True
        assert owner.observations(selective=True).project(keys).rows == expected
        assert checks == owner.current_tree_size()
        with pytest.raises(AssertionError):
            assert audits == checks == 0
    finally:
        owner.discard_uncommitted_runtime()


@pytest.mark.parametrize("alpha", [1.0, 0.1])
@pytest.mark.parametrize("shadow", [True, False])
def test_direct_and_ema_use_same_values_origins_and_row_bytes(
    tmp_path: Path, alpha: float, shadow: bool
) -> None:
    """Test direct and ema use same values origins and row bytes."""
    results = []
    for incremental in (False, True):
        owner, patch = tracked_runner(alpha)
        try:
            runtime = owner.scientific_runtime()
            runtime.tree.descendants.enable_strict_public_ids()
            tracker = owner._prediction_origins
            if incremental:
                tracker.enable_owned_audit(runtime, shadow=shadow)
            count = owner.apply_reevaluation_patch(patch)
            keys = tuple(runtime._nodes_by_public_id())
            rows = owner.observations(selective=True).project(keys).rows
            tracker.audit(runtime)  # Independent full oracle after the real consumer.
            results.append((
                count,
                rows,
                dict(tracker.writes),
                dict(tracker.expected_values),
                _capture(owner, tmp_path / str(incremental)),
            ))
        finally:
            owner.discard_uncommitted_runtime()
    assert results[0] == results[1]


@pytest.mark.parametrize(
    "damage",
    ["direct", "origin", "expected", "binding", "delete", "model", "container"],
)
def test_unrequested_public_mutations_are_observed_or_refused(damage: str) -> None:
    """Test unrequested public mutations are observed or refused."""
    owner = owned_population(128)
    try:
        runtime = owner.scientific_runtime()
        tracker = owner._prediction_origins
        tracker.enable_owned_audit(runtime, shadow=False)
        source = owner.observations(selective=True)
        nodes = runtime._nodes_by_public_id()
        key = next(reversed(nodes))
        node = nodes[key]
        if damage in {"binding", "delete"}:
            with pytest.raises(AttributeError, match="Observed"):
                if damage == "binding":
                    node.tree_evaluation = runtime.tree.root_node.tree_evaluation
                else:
                    del node.tree_evaluation.direct_value
        elif damage == "model":
            tracker.model_sha256 = "f" * 64
            with pytest.raises(ValueError, match="changed"):
                source.validate()
        elif damage == "container":
            tracker.expected_values = dict(tracker.expected_values)
            assert not tracker._owned_valid
            node.tree_evaluation.direct_value = Value(71, Certainty.ESTIMATE)
            with pytest.raises(ValueError, match="outside observed"):
                owner.prediction_origins()
        else:
            if damage == "direct":
                node.tree_evaluation.direct_value = Value(71, Certainty.ESTIMATE)
            elif damage == "origin":
                tracker.current.pop(key)
            else:
                tracker.expected_values[key] = Value(71, Certainty.ESTIMATE)
            with pytest.raises(ValueError):
                source.validate()
            with pytest.raises(ValueError):
                owner.prediction_origins()
            assert not tracker._owned_valid
    finally:
        owner.discard_uncommitted_runtime()


def test_real_growth_tracks_births_and_overflow_falls_back_to_full_audit() -> None:
    """Test real growth tracks births and overflow falls back to full audit."""
    owner = owned_population(128)
    try:
        runtime = owner.scientific_runtime()
        tracker = owner._prediction_origins
        tracker.attach(runtime, rollback=True)
        tracker.enable_owned_audit(runtime, shadow=True, max_dirty=1000)
        before = owner.current_tree_size()
        owner.grow(1)
        assert owner.current_tree_size() > before
        tracker.audit_owned(runtime)
        tracker.audit(runtime)
        tracker._owned_dirty_limit = 1
        keys = tuple(runtime._nodes_by_public_id())[:2]
        for key in keys:
            tracker.expected_values[key] = tracker.expected_values[key]
        assert not tracker._owned_valid
        tracker.audit_owned(runtime)
    finally:
        owner.discard_uncommitted_runtime()


def test_shadow_oracle_detects_omitted_notification() -> None:
    """Test shadow oracle detects omitted notification."""
    owner = owned_population(128)
    try:
        runtime = owner.scientific_runtime()
        tracker = owner._prediction_origins
        tracker.enable_owned_audit(runtime)  # Shadow is the opt-in default.
        node = next(reversed(runtime._nodes_by_public_id().values()))
        # Intentional private bypass: never claim it can be detected in O(K).
        object.__setattr__(
            node.tree_evaluation, "direct_value", Value(71, Certainty.ESTIMATE)
        )
        assert not tracker._owned_dirty
        with pytest.raises(ValueError, match="outside observed"):
            tracker.audit_owned(runtime)
        assert not tracker._owned_valid
    finally:
        owner.discard_uncommitted_runtime()


def test_real_page_projection_retry_and_cold_owner_reconstruction(
    tmp_path: Path,
) -> None:
    """Use owner positions with actual row encoding; cold restore discards authority."""
    owner = owned_population(128)
    try:
        runtime = owner.scientific_runtime()
        tracker = owner._prediction_origins
        tracker.enable_owned_audit(runtime)
        registry = runtime.tree.descendants
        registry.enable_population_cursor(capacity=512)
        cursor = PopulationCursor(registry)
        page = cursor.page(limit=100, max_bytes=4096)
        keys = tuple(key for _, key in page.entries if key is not None)
        source = owner.observations(selective=True)
        response = source.project(keys)
        assert source.project(keys) == response
        assert cursor.page(limit=100, max_bytes=4096) is page
        cursor.acknowledge(page)  # Test admission only; no accepted Dataset protocol.
        owner._prediction_origins = None
        checkpoint = tmp_path / "owned.json.zst"
        owner.save_checkpoint(checkpoint)
        owner.load_or_create(checkpoint, None)
        bind_origins(owner, tracker)
        cold = owner.scientific_runtime()
        assert not cold.tree.descendants.strict_public_ids
        assert owner._prediction_origins._owned_runtime is None
        with pytest.raises(ValueError, match="changed"):
            source.validate()
        cold.tree.descendants.enable_strict_public_ids()
        owner._prediction_origins.enable_owned_audit(cold)
        cold.tree.descendants.enable_population_cursor(capacity=512)
        with pytest.raises(ValueError, match="epoch"):
            cold.tree.descendants.population_page(
                epoch=page.epoch,
                start=0,
                high_water=page.high_water,
                limit=100,
                max_bytes=4096,
            )
        assert owner.observations(selective=True).project(keys).rows == response.rows
        assert (
            PopulationCursor(cold.tree.descendants)
            .page(limit=100, max_bytes=4096)
            .start
            == 0
        )
    finally:
        owner.discard_uncommitted_runtime()


def test_interrupted_membership_never_reuses_partial_origin_authority(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failure after registration invalidates the existing strict registry."""
    owner = owned_population(128)
    try:
        runtime = owner.scientific_runtime()
        tracker = owner._prediction_origins
        tracker.attach(runtime, rollback=True)
        tracker.enable_owned_audit(runtime)
        registry = runtime.tree.descendants
        observer = registry._membership_observer

        def interrupted(node: Any, present: bool) -> None:
            """Fail after the real owner observation, preserving partial state."""
            observer(node, present)
            message = "membership notification interrupted"
            raise OSError(message)

        monkeypatch.setattr(registry, "_membership_observer", interrupted)
        with pytest.raises(OSError, match="interrupted"):
            owner.grow(1)
        with pytest.raises(
            (ValueError, RuntimeError), match=r"invalidated|interrupted"
        ):
            tracker.audit_owned(runtime)
    finally:
        owner.discard_uncommitted_runtime()


def test_real_population_consumer_fairness_retry_and_runtime_loss(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Actual page responses remain bounded and finish old work despite new births."""
    owner = owned_population(128)
    try:
        runtime = owner.scientific_runtime()
        tracker = owner._prediction_origins
        tracker.attach(runtime, rollback=True)
        tracker.enable_owned_audit(runtime, shadow=False, max_dirty=1000)
        registry = runtime.tree.descendants
        registry.enable_population_cursor(capacity=1000)
        reader = owner.population_reader()
        high = registry.population_high_water()[1]
        positions = []
        keys = tuple(runtime._nodes_by_public_id())[:3]
        for _ in range(5):
            with pytest.raises(ValueError, match="byte limit"):
                reader.request(limit=96, max_bytes=1, hints=keys)
            batch = reader.request(limit=96, hints=keys)
            assert reader.request(limit=96, hints=keys) is batch
            assert len(batch.source) + sum(map(len, batch.rows)) <= 1048576
            metadata = json.loads(batch.source)
            positions.extend(n for n, _ in metadata["background"]["entries"])
            with pytest.raises(ValueError, match="acknowledgement"):
                reader.acknowledge(replace(batch, rows=()))
            reader.acknowledge(batch)
            with pytest.raises(ValueError, match="acknowledgement"):
                reader.acknowledge(batch)
            if metadata["background"]["stop"] == high:
                break
            owner.grow(1)
        assert positions == list(range(high))
        # Replacement is refused through the real reader even if old graph remains alive.
        original = owner.scientific_runtime
        monkeypatch.setattr(owner, "scientific_runtime", lambda: object())
        with pytest.raises(ValueError, match="runtime changed"):
            reader.request()
        monkeypatch.setattr(owner, "scientific_runtime", original)
    finally:
        owner.discard_uncommitted_runtime()


@pytest.mark.parametrize(
    "mutation",
    [
        "set",
        "update",
        "pop",
        "popitem",
        "clear",
        "delete",
        "union",
        "replace",
        "remove-field",
    ],
)
def test_origin_container_mutators_cannot_hide_behind_delta_proof(
    mutation: str,
) -> None:
    """Supported mapping operations invalidate actual keys or revoke fast authority."""
    owner = owned_population(128)
    try:
        runtime = owner.scientific_runtime()
        tracker = owner._prediction_origins
        tracker.enable_owned_audit(runtime, shadow=False)
        key = next(reversed(tracker.expected_values))
        if mutation == "set":
            tracker.expected_values[key] = None
        elif mutation == "update":
            tracker.expected_values.update({key: None})
        elif mutation == "pop":
            tracker.expected_values.pop(key)
        elif mutation == "popitem":
            tracker.expected_values.popitem()
        elif mutation == "clear":
            tracker.expected_values.clear()
        elif mutation == "delete":
            del tracker.expected_values[key]
        elif mutation == "union":
            tracker.expected_values |= {key: None}
        elif mutation == "replace":
            tracker.expected_values = {}
        else:
            del tracker.expected_values
        with pytest.raises((ValueError, AttributeError)):
            owner.prediction_origins()
    finally:
        owner.discard_uncommitted_runtime()


def test_owned_admission_detaches_aliases_and_refuses_custom_evaluation() -> None:
    """Cold all-node preflight refuses excluded custom slots before binding observers."""
    from types import SimpleNamespace

    owner = owned_population(128)
    try:
        runtime = owner.scientific_runtime()
        tracker = owner._prediction_origins
        nodes = runtime._nodes_by_public_id()
        excluded = next(reversed(nodes.values()))
        previous = excluded.tree_evaluation
        excluded.tree_evaluation = SimpleNamespace(direct_value=previous.direct_value)
        with pytest.raises(ValueError, match="concrete owned"):
            tracker.enable_owned_audit(runtime)
        assert not runtime.tree.root_node.tree_evaluation.direct_value_observed
        excluded.tree_evaluation = previous
        alias = tracker.expected_values
        tracker.enable_owned_audit(runtime, shadow=False)
        alias.clear()
        tracker.audit_owned(runtime)
        tracker.audit(runtime)
    finally:
        owner.discard_uncommitted_runtime()


def test_partial_ack_refuses_further_progress_and_restarts_from_zero(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An interrupted two-lane ACK cannot publish a partly advanced reader as complete."""
    owner = owned_population(128)
    try:
        runtime = owner.scientific_runtime()
        runtime.tree.descendants.enable_population_cursor(capacity=512)
        reader = owner.population_reader()
        batch = reader.request()

        def stop(_page: Any) -> None:
            """Interrupt after creation acknowledgement but before background commit."""
            message = "ack interrupted"
            raise OSError(message)

        monkeypatch.setattr(reader._background, "acknowledge", stop)
        with pytest.raises(OSError, match="ack interrupted"):
            reader.acknowledge(batch)
        with pytest.raises(ValueError, match="reader interrupted"):
            reader.request()
        restart = owner.population_reader().request()
        assert json.loads(restart.source)["creations"]["start"] == 0
    finally:
        owner.discard_uncommitted_runtime()


def test_real_consumer_restarting_background_fails_progress_guard() -> None:
    """Detect the realistic always-restart bypass through actual immutable responses."""
    owner = owned_population(128)
    try:
        runtime = owner.scientific_runtime()
        registry = runtime.tree.descendants
        registry.enable_population_cursor(capacity=512)
        high = registry.population_high_water()[1]
        results = []
        for restart in (False, True):
            reader = owner.population_reader()
            positions = []
            for _ in range(5):
                if restart:
                    reader._background = PopulationCursor(registry)
                response = reader.request(limit=96)
                metadata = json.loads(response.source)
                positions.extend(n for n, _ in metadata["background"]["entries"])
                reader.acknowledge(response)
                if metadata["background"]["stop"] == high:
                    break
            results.append(positions)
        assert results[0] == list(range(high))
        with pytest.raises(AssertionError):
            assert results[1] == list(range(high))
    finally:
        owner.discard_uncommitted_runtime()
