"""Real tracked patch consumers share the owner's audited public-ID registry."""

import copy
import gc
from dataclasses import asdict, replace
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

import pytest

from chipiron.environments.morpion.bootstrap.pipeline_artifacts import (
    MorpionReevaluationPatch,
    MorpionReevaluationPatchRow,
)
from chipiron.environments.morpion.bootstrap.prediction_lineage import PredictionOrigin
from chipiron.environments.morpion.bootstrap.prediction_origin_tracking import (
    GrowthPredictionOrigins,
)
from chipiron.environments.morpion.bootstrap.reevaluation_transaction import (
    GROWTH_NUMERIC_POLICY,
)
from tests.environments.test_morpion_checkpoint_format3 import graph
from tests.environments.test_morpion_value_certainty import values
from tests.environments.test_python_population_proofs import observed_runner
from tests.environments.test_python_population_sampling import extract

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.fast


def _capture(owner: Any, path: Path) -> bytes:
    """Use the existing complete Dataset consumer without a shadow candidate."""
    return extract(observed_runner(owner), path, deferred=True)


def _prior_lookup(runtime: Any) -> dict[str, Any]:
    """Test-only former caller, bypassing every retained-registry helper."""
    nodes = {}
    for node in runtime._all_nodes_in_tree_order():
        key = str(node.id)
        if key in nodes:
            message = f"Live tree contains duplicate public node id {key!r}."
            raise RuntimeError(message)
        nodes[key] = node
    return nodes


def tracked_runner(alpha: float) -> tuple[Any, MorpionReevaluationPatch]:
    """Use explicit fixture provenance with real nodes, tracker, EMA and propagation."""
    owner = graph()
    owner._last_applied_runtime_config = replace(
        owner._last_applied_runtime_config, reevaluation_blend_alpha=alpha
    )
    nodes = list(owner.iter_scientific_nodes())
    tracker = GrowthPredictionOrigins(
        ema_alpha=alpha if alpha < 1 else None,
        parent_checkpoint="f" * 64,
        model_sha256="9" * 64,
        inference_sha256="9" * 64,
        expected_values={str(n.id): n.tree_evaluation.direct_value for n in nodes},
    )
    origin = PredictionOrigin(
        "genesis", "a" * 64, "b" * 64, "c" * 64, tracker.native_recipe(), "d" * 64
    )
    tracker.current = {
        str(n.id): origin for n in nodes if n.tree_evaluation.direct_value is not None
    }
    tracker.evidence = {origin.evidence_sha256: {"inference_sha256": "a" * 64}}
    owner._prediction_origins = tracker
    selected = [n for n in nodes if not n.child_link_count()][:2]
    patch = MorpionReevaluationPatch(
        "lookup",
        "now",
        2,
        "model",
        "bundle",
        tuple(
            MorpionReevaluationPatchRow(
                str(n.id),
                43.0,
                is_exact=False,
                is_terminal=False,
                metadata={
                    "source": "active_model_reevaluation",
                    "numeric_policy": GROWTH_NUMERIC_POLICY,
                    "tree_depth": n.tree_depth,
                },
            )
            for n in selected
        ),
        metadata={
            "atomic_reevaluation": {"model": {"sha256": "9" * 64, "generation": 2}}
        },
    )
    return owner, patch


@pytest.mark.parametrize("alpha", [1.0, 0.1])
@pytest.mark.parametrize("warm", [False, True])
def test_real_tracked_consumers_reuse_index_and_old_rebuild_fails_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, alpha: float, warm: bool
) -> None:
    """Both paths keep full values, origins and JSONL while eliminating two builds."""
    results = []
    for old in (False, True):
        owner, patch = tracked_runner(alpha)
        try:
            runtime = owner.scientific_runtime()
            if warm:
                runtime._nodes_by_public_id()
            index = runtime.tree.descendants._public_id_nodes
            lookup = runtime._nodes_by_public_id
            borrowed: list[Any] = []

            def observed_lookup(
                runtime: Any = runtime,
                old: bool = old,
                lookup: Any = lookup,
                borrowed: list[Any] = borrowed,
            ) -> Any:
                result = _prior_lookup(runtime) if old else lookup()
                borrowed.append(result)
                return result

            monkeypatch.setattr(runtime, "_nodes_by_public_id", observed_lookup)
            assert owner.apply_reevaluation_patch(patch) == 2
            assert len(borrowed) == 2
            # Inspect the actual returned containers, not a bypassable helper count.
            backing = [
                gc.get_referents(view)[0]
                if isinstance(view, MappingProxyType)
                else view
                for view in borrowed
            ]
            work = len({id(mapping) for mapping in backing if mapping is not index})
            allowed = 0 if warm else 1
            if old:
                with pytest.raises(AssertionError):
                    assert work <= allowed
                assert work == 2
            else:
                assert work == allowed
                if warm:
                    assert runtime.tree.descendants._public_id_nodes is index
            tracker = owner.prediction_origins()
            results.append((
                values(owner),
                asdict(tracker.disposition),
                copy.deepcopy(tracker.blend_evidence),
                _capture(owner, tmp_path / str(old)),
            ))
        finally:
            owner.discard_uncommitted_runtime()
    assert results[0] == results[1]


@pytest.mark.parametrize("alpha", [1.0, 0.1])
def test_real_tracked_consumer_refuses_unrequested_corruption_before_mutation(
    alpha: float,
) -> None:
    """Excluded/unrequested IDs remain part of the preflight integrity boundary."""
    owner, patch = tracked_runner(alpha)
    try:
        runtime = owner.scientific_runtime()
        runtime._nodes_by_public_id()
        requested = {row.node_id for row in patch.rows}
        other = next(
            n for n in owner.iter_scientific_nodes() if str(n.id) not in requested
        )
        old_id = other.tree_node.id_
        before = values(owner)
        other.tree_node.id_ = int(patch.rows[0].node_id)
        with pytest.raises(RuntimeError, match="duplicate public node id"):
            owner.apply_reevaluation_patch(patch)
        other.tree_node.id_ = old_id
        assert values(owner) == before
        assert owner.prediction_origins().valid
    finally:
        owner.discard_uncommitted_runtime()


def test_registry_is_cold_after_actual_checkpoint_restore_and_runtime_replacement(
    tmp_path: Path,
) -> None:
    """The derived map is neither checkpoint authority nor retained across owners."""
    owner = graph()
    try:
        runtime = owner.scientific_runtime()
        runtime._nodes_by_public_id()
        old = runtime.tree.descendants._public_id_nodes
        before = values(owner)
        path = tmp_path / "lookup.json.zst"
        owner.save_checkpoint(path)
        owner.load_or_create(path, None)
        restored = owner.scientific_runtime()
        assert restored is not runtime
        assert restored.tree.descendants._public_id_nodes is None
        assert values(owner) == before
        restored._nodes_by_public_id()
        assert restored.tree.descendants._public_id_nodes is not old
        owner.grow(1)
        assert set(restored._nodes_by_public_id()) == {
            str(n.id) for n in owner.iter_scientific_nodes()
        }
    finally:
        owner.discard_uncommitted_runtime()


@pytest.mark.parametrize("alpha", [1.0, 0.1])
def test_strict_real_consumers_are_bounded_and_full_audit_bypass_is_detected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, alpha: float
) -> None:
    """The real direct/EMA pair preserves bytes while both lookups avoid N visits."""
    results = []
    for old in (False, True):
        owner, patch = tracked_runner(alpha)
        try:
            runtime = owner.scientific_runtime()
            descendants = runtime.tree.descendants
            descendants.enable_strict_public_ids()
            original = descendants._iter_public_nodes
            visits = 0

            def counted(original: Any = original) -> Any:
                nonlocal visits
                for node in original():
                    visits += 1
                    yield node

            monkeypatch.setattr(descendants, "_iter_public_nodes", counted)
            if old:
                descendants._strict_public_ids = False
            assert owner.apply_reevaluation_patch(patch) == 2
            if old:
                assert visits == 2 * descendants.get_count()
                with pytest.raises(AssertionError):
                    assert visits == 0
            else:
                assert visits == 0
            tracker = owner.prediction_origins()
            results.append((
                values(owner),
                asdict(tracker.disposition),
                copy.deepcopy(tracker.blend_evidence),
                _capture(owner, tmp_path / str(old)),
            ))
        finally:
            owner.discard_uncommitted_runtime()
    assert results[0] == results[1]


def test_strict_cold_restore_reacquires_authority_without_resolving_states(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A restored/replaced runtime independently seals its own already validated tree."""
    from anemone.nodes.tree_node import TreeNode

    owner = graph()
    try:
        runtime = owner.scientific_runtime()
        runtime.tree.descendants.enable_strict_public_ids()
        old = runtime.tree.descendants._public_id_nodes
        before = values(owner)
        path = tmp_path / "strict.json.zst"
        owner.save_checkpoint(path)
        owner.load_or_create(path, None)
        restored = owner.scientific_runtime()
        assert restored is not runtime
        assert not restored.tree.descendants._strict_public_ids
        assert restored.tree.descendants._public_id_nodes is None

        def forbidden_state(_node: Any) -> Any:
            message = "ID sealing must not reconstruct physical states"
            raise AssertionError(message)

        with monkeypatch.context() as scoped:
            scoped.setattr(TreeNode, "state", property(forbidden_state))
            restored.tree.descendants.enable_strict_public_ids()
        assert values(owner) == before
        assert restored.tree.descendants._public_id_nodes is not old
        owner.grow(1)
        assert set(restored._nodes_by_public_id()) == {
            str(n.id) for n in owner.iter_scientific_nodes()
        }
    finally:
        owner.discard_uncommitted_runtime()
