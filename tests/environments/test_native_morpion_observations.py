"""Detached native observations feed the ordinary scientific value contract."""

import os
from dataclasses import fields, replace
from pathlib import Path

import pytest
from anemone.node_evaluation.common.value_candidate import ValueCandidateSource
from anemone.node_evaluation.common.value_snapshot import NodeValueSnapshot
from anemone.training_export import TrainingNodeSnapshot
from valanga.evaluations import Certainty, Value

from chipiron.environments.morpion.bootstrap.sharded_training_v2 import (
    ScientificExportError,
    observed_value_contract,
)


@pytest.mark.fast
def test_detached_value_contract_preserves_absence_proof_and_rejects_mismatch() -> None:
    """The shared validator must not infer exact tree evidence from an exact flag."""
    direct, tree = Value(8, Certainty.ESTIMATE), Value(4, Certainty.FORCED)
    node = TrainingNodeSnapshot(
        "0",
        (),
        ("1",),
        0,
        None,
        8,
        4,
        4,
        "tree_child",
        4,
        False,
        True,
    )
    slots = NodeValueSnapshot(direct, tree, tree, ValueCandidateSource.TREE_CHILD)
    result = observed_value_contract(node, slots, True)
    assert result["certainties"] == {
        "direct": "ESTIMATE",
        "tree": "FORCED",
        "effective": "FORCED",
        "target": "FORCED",
    }
    assert result["all_branches_generated"]
    with pytest.raises(ScientificExportError, match="inconsistent direct"):
        observed_value_contract(replace(node, direct_value_scalar=7), slots, True)
    absent = replace(node, direct_value_scalar=None)
    slots = replace(slots, direct_value=None)
    assert observed_value_contract(absent, slots, False)["values"]["direct"] is None


@pytest.mark.fast
@pytest.mark.skipif(
    not os.environ.get("ANEMONE_NATIVE_EXTENSION")
    or not os.environ.get("ANEMONE_NATIVE_SOURCE"),
    reason="Explicit built bridge/source required; ordinary Python needs no Rust",
)
@pytest.mark.parametrize("variant", ["5T", "5D"])
def test_native_projection_matches_python_values_and_physical_references(
    tmp_path: Path,
    variant: str,
) -> None:
    """Compare a bounded detached source, without calling whole-graph observe."""
    from examples.native_shadow.support import reference_source

    reference_source(Path(os.environ["ANEMONE_NATIVE_SOURCE"]))
    from anemone.node_evaluation.common.value_snapshot import NodeTargetSource

    from chipiron.environments.morpion.bootstrap.sharded_training_v2 import (
        _value_contract,
    )
    from chipiron.learning.torch_runtime import torch_execution_profile
    from examples.native_shadow.adapter import (
        NativePeer,
        Shadow,
        same,
        synthetic_bundles,
    )
    from examples.native_shadow.observations import NativeObservations

    with torch_execution_profile("strict_math"):
        bundle = synthetic_bundles(tmp_path / "models", "linear")[0]
        shadow = Shadow(variant, "all_children", bundle)
        for _ in range(3):
            shadow.grow()
        draws = {name: stream.events for name, stream in shadow.runner.streams.items()}
        peer = NativePeer(
            Path(os.environ["ANEMONE_NATIVE_EXTENSION"]), shadow, draws, bundle, True
        )
        for _ in range(3):
            peer.grow()
        source = NativeObservations(peer.transport.search, window=3)
        expected = list(shadow.runner.iter_scientific_nodes())
        assert source.ids == tuple(str(node.id) for node in expected)
        for native, node in zip(source, expected, strict=True):
            python = shadow.runner.training_node_snapshot(node)
            same(
                [
                    getattr(native, field.name)
                    for field in fields(native)
                    if field.name != "metadata"
                ],
                [
                    getattr(python, field.name)
                    for field in fields(python)
                    if field.name != "metadata"
                ],
            )
            same(
                source.contract(native.node_id),
                _value_contract(node, python, NodeTargetSource.TREE_VALUE),
            )
        assert next(source.selected((source.ids[-1],))).node_id == source.ids[-1]
        selected_ids = (source.ids[-1], source.ids[0])
        selective = NativeObservations(peer.transport.search, selective=True)
        assert selective._ids is None
        assert selective.project(selected_ids) == source.project(selected_ids)
        assert selective._ids is None
        with pytest.raises(ValueError, match="exceeds"):
            source.observe(limit=len(source) - 1)
        peer.activate(bundle)
        with pytest.raises(ValueError, match="source changed"):
            source.validate()
        with pytest.raises(ValueError, match="source changed"):
            selective.project(selected_ids)
