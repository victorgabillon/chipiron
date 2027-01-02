"""Optional real-bridge recovery refuses changed application evidence."""

import json
import os
from dataclasses import fields
from pathlib import Path

import pytest


def test_learning_cut_preserves_origins_and_refuses_changed_inputs(
    tmp_path: Path,
) -> None:
    """Cold ownership is fresh; persistent scientific and numerical state is exact."""
    extension, donor = (
        os.getenv("ANEMONE_NATIVE_EXTENSION"),
        os.getenv("ANEMONE_NATIVE_SOURCE"),
    )
    if not extension or not donor:
        pytest.skip("explicit optional bridge and comparison source required")
    from examples.native_shadow.support import reference_source

    reference_source(Path(donor))
    from chipiron.environments.morpion.bootstrap.generation_publication_io import (
        object_digest,
    )
    from chipiron.learning.torch_runtime import torch_execution_profile
    from examples.native_shadow.adapter import NativeRecipe, synthetic_bundles
    from examples.native_shadow.learning_recovery import restore, save
    from examples.native_shadow.learning_search import LearningSearch

    with torch_execution_profile("strict_math"):
        bundle = synthetic_bundles(tmp_path / "models", "linear")[0]
        owner = LearningSearch(
            Path(extension), NativeRecipe("5T"), bundle, {"test": "recovery"}
        )
        owner.grow(2)
        evidence = tmp_path / "evidence.json"
        evidence.write_text('{"round": 0}')
        cut = save(owner, tmp_path / "cut", {"evidence": str(evidence)}, {"round": 0})
        # Volatile owner bindings/cursors must be reconstructed, never serialized.
        volatile = {f.name for f in fields(owner.tracker) if not f.init}
        if "shadow_sha256" in json.loads(cut.read_text())["data"]:
            observer = json.loads((cut.parent / "python/shadow.json").read_text())[
                "observer"
            ]
        else:
            observer = json.loads(cut.read_text())["data"]["observer"]
        assert volatile.isdisjoint(observer)
        cold, artifacts, state = restore(cut, Path(extension))
        assert cold.tracker._owned_runtime is None
        assert not cold.tracker._owned_valid
        assert cold.tracker.mutation_revision == 0
        assert state == {"round": 0} and artifacts == {"evidence": str(evidence)}
        assert owner.source.fence["epoch"] != cold.source.fence["epoch"]
        assert owner.tracker.current == cold.tracker.current
        assert owner.tracker.evidence == cold.tracker.evidence
        assert owner.tracker.expected_values == cold.tracker.expected_values
        assert owner.tracker.direct_revisions == cold.tracker.direct_revisions
        with pytest.raises(ValueError, match="stale"):
            cold.peer.transport.search.observation_page(
                owner.source.fence["epoch"], owner.source.fence["revision"], 0, 1
            )
        assert owner.grow(2) == cold.grow(2)
        assert list(owner.source.records(owner.source.ids)) == list(
            cold.source.records(cold.source.ids)
        )
        assert owner.peer.transport.call("recommendation") == cold.peer.transport.call(
            "recommendation"
        )
        evidence.write_text('{"round": 1}')
        with pytest.raises(ValueError, match="artifact changed"):
            restore(cut, Path(extension))
        evidence.write_text('{"round": 0}')
        damaged = json.loads(cut.read_text())
        damaged["data"]["observer"]["direct_revisions"]["0"] += 1
        damaged["sha256"] = object_digest(damaged["data"])
        corrupt = cut.parent / "changed-receipt.json"
        corrupt.write_text(json.dumps(damaged))
        with pytest.raises(ValueError, match="revisions differ"):
            restore(corrupt, Path(extension))


def test_python_comparison_cut_preserves_actual_observer_and_rejects_artifact_change(
    tmp_path: Path,
) -> None:
    """The baseline uses actual Python codec objects and equally fenced artifacts."""
    extension, donor = (
        os.getenv("ANEMONE_NATIVE_EXTENSION"),
        os.getenv("ANEMONE_NATIVE_SOURCE"),
    )
    if not extension or not donor:
        pytest.skip("explicit optional bridge and comparison source required")
    from examples.native_shadow.support import reference_source

    reference_source(Path(donor))
    from chipiron.learning.torch_runtime import torch_execution_profile
    from examples.native_shadow.adapter import NativeRecipe, same, synthetic_bundles
    from examples.native_shadow.python_learning import PythonLearningSearch
    from examples.native_shadow.python_learning_recovery import restore, save

    with torch_execution_profile("strict_math"):
        bundle = synthetic_bundles(tmp_path / "models", "linear")[0]
        owner = PythonLearningSearch(
            Path(extension),
            NativeRecipe("5D"),
            bundle,
            {"args": {"work_dir": str(tmp_path)}, "test": "python-recovery"},
        )
        owner.grow(2)
        evidence = tmp_path / "evidence.json"
        evidence.write_text('{"round": 0}')
        cut = save(owner, tmp_path / "cut", {"evidence": str(evidence)}, {"round": 0})
        # Volatile owner bindings/cursors must be reconstructed, never serialized.
        volatile = {f.name for f in fields(owner.tracker) if not f.init}
        if "shadow_sha256" in json.loads(cut.read_text())["data"]:
            observer = json.loads((cut.parent / "python/shadow.json").read_text())[
                "observer"
            ]
        else:
            observer = json.loads(cut.read_text())["data"]["observer"]
        assert volatile.isdisjoint(observer)
        cold, artifacts, state = restore(cut, Path(extension))
        assert cold.tracker._owned_runtime is None
        assert not cold.tracker._owned_valid
        assert cold.tracker.mutation_revision == 0
        assert state == {"round": 0} and artifacts == {"evidence": str(evidence)}
        assert owner.tracker.current == cold.tracker.current
        assert owner.tracker.evidence == cold.tracker.evidence
        assert owner.tracker.expected_values == cold.tracker.expected_values
        assert owner.grow(2) == cold.grow(2)
        same(owner.runner.observe(), cold.runner.observe())
        evidence.write_text('{"round": 1}')
        with pytest.raises(ValueError, match="artifact changed"):
            restore(cut, Path(extension))
