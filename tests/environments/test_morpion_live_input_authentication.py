"""Domain parity and C's real accepted-source gate for compact consumer inputs.

Domain fixtures alone confer no authority. The final cases exercise the committed
live_source adapter and its exact accepted record with no graph reconstruction.
"""

import copy
from dataclasses import replace
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest

from chipiron.environments.morpion.bootstrap import live_inputs
from chipiron.environments.morpion.bootstrap.bootstrap_paths import (
    MorpionBootstrapPaths,
)
from chipiron.environments.morpion.bootstrap.closed_scientific_snapshot import (
    load_closed_scientific_snapshot,
)
from chipiron.environments.morpion.bootstrap.continuous_publication import reference
from chipiron.environments.morpion.bootstrap.dataset_publication import dataset_options
from chipiron.environments.morpion.learning.mixed_source import (
    LIVE_SOURCE_CONTRACT,
    validate_source_policy,
)
from chipiron.environments.morpion.learning.target_confidence import (
    DatasetConfidenceContext,
)
from chipiron.environments.morpion.learning.tree_to_dataset import (
    iter_morpion_supervised_rows_from_path,
    load_morpion_supervised_rows_metadata,
)
from tests.environments.test_morpion_closed_scientific_snapshot import closed
from tests.environments.test_morpion_live_inputs import _args, _compact
from tests.environments.test_morpion_mixed_dataset_training import mixed_source

if TYPE_CHECKING:
    from pathlib import Path


@pytest.fixture
def live_fixture(tmp_path: Path) -> SimpleNamespace:
    """Four legal states with observed-origin fixtures, no live publication claims."""
    source = load_closed_scientific_snapshot(closed(tmp_path / "source"))
    durable = mixed_source(source)
    args = _args(tmp_path, max_rows=4)
    context = {
        "contract": LIVE_SOURCE_CONTRACT,
        "incarnation": "synthetic-owner-incarnation",
        "generation": 1,
        "cycle": 2,
        "incumbent_epoch": 3,
        "producer": {
            "revision": "fixture",
            "evaluator": "a" * 64,
            "config_sha256": "b" * 64,
        },
        "bootstrap_config_hash": "b" * 64,
        "model": {"sha256": "a" * 64},
    }
    mixed = live_inputs.live_dataset_source(
        context,
        args,
        current_origins=durable.current,
        origins=durable.origins,
        creation_generations=source.creation_generations,
    )
    return SimpleNamespace(
        source=source,
        durable=durable,
        args=args,
        mixed=mixed,
        context=context,
        paths=MorpionBootstrapPaths.from_work_dir(tmp_path),
        target=tmp_path / "cohort.jsonl",
    )


def _prepare(fixture: SimpleNamespace, **overrides: Any) -> Any:
    by_id = {node.node_id: node for node in fixture.source.snapshot.nodes}
    kwargs = {
        "load_contract": fixture.source.value_contracts.__getitem__,
        "load_selected": lambda ids: tuple(by_id[key] for key in ids),
        "validate_source": lambda: None,
        **overrides,
    }
    return live_inputs.prepare_dataset_input(
        fixture.paths,
        fixture.args,
        fixture.source.snapshot,
        fixture.mixed,
        fixture.target,
        **kwargs,
    )


def _descriptor(fixture: SimpleNamespace, ref: Any) -> dict:
    return {
        **copy.deepcopy(fixture.context),
        "inputs": {live_inputs.INPUT_NAME: ref.to_metadata()},
    }


def test_source_owned_rows_preserve_durable_domain_targets_and_order(
    live_fixture: SimpleNamespace,
) -> None:
    """Changing the authority envelope does not change sampling, labels or origins."""
    f = live_fixture
    expected = _compact(
        f.source,
        f.args,
        provenance=f.durable.provenance,
        mixed_source=f.durable,
    )
    expected_rows = tuple(expected.rows)
    ref = _prepare(f)
    assert ref == reference(f.paths, f.target)
    assert (
        live_inputs.descriptor_dataset_input(
            f.paths,
            _descriptor(f, ref),
            dataset_options(f.args),
        )
        == f.target
    )
    assert tuple(iter_morpion_supervised_rows_from_path(f.target)) == expected_rows
    metadata = load_morpion_supervised_rows_metadata(f.target)
    # Provenance and its extraction digest must differ; all scientific fields match.
    skip = {"scientific_source_provenance", "dataset_extraction_identity"}
    assert {k: v for k, v in metadata.items() if k not in skip} == {
        k: v for k, v in expected.metadata.items() if k not in skip
    }
    assert metadata["scientific_source_provenance"] == f.mixed.provenance
    assert (
        not {"checkpoint_sha256", "capsule_id", "prediction_lineage"}
        & f.mixed.provenance.keys()
    )
    assert validate_source_policy(f.mixed.provenance)
    DatasetConfidenceContext(
        f.source.value_contracts.__getitem__, f.mixed.provenance, f.mixed
    )
    with pytest.raises(ValueError, match="origins"):
        DatasetConfidenceContext(
            f.source.value_contracts.__getitem__, f.mixed.provenance
        )


@pytest.mark.parametrize(
    "field", ["incarnation", "generation", "cycle", "incumbent_epoch", "producer"]
)
def test_domain_descriptor_rejects_context_substitution(
    live_fixture: SimpleNamespace,
    field: str,
) -> None:
    """A different well-shaped context cannot describe the frozen source rows."""
    f = live_fixture
    descriptor = _descriptor(f, _prepare(f))
    if field == "producer":
        descriptor[field]["revision"] = "different-producer"
    elif field == "incarnation":
        descriptor[field] = "different-incarnation"
    else:
        descriptor[field] += 1
    with pytest.raises(ValueError):
        live_inputs.descriptor_dataset_input(
            f.paths, descriptor, dataset_options(f.args)
        )


def test_domain_descriptor_rejects_recipe_and_reference_substitution(
    live_fixture: SimpleNamespace,
) -> None:
    """Exact recipe and immutable file reference remain independent requirements."""
    f = live_fixture
    ref = _prepare(f)
    descriptor = _descriptor(f, ref)
    options = dataset_options(f.args)
    with pytest.raises(ValueError, match="recipe"):
        live_inputs.descriptor_dataset_input(
            f.paths, descriptor, {**options, "max_rows": 3}
        )
    changed_ref = copy.deepcopy(descriptor)
    changed_ref["inputs"][live_inputs.INPUT_NAME]["sha256"] = "0" * 64
    with pytest.raises(ValueError, match="bytes changed"):
        live_inputs.descriptor_dataset_input(f.paths, changed_ref, options)
    original = f.target.read_bytes()
    f.target.write_bytes(original + b"\n")
    with pytest.raises(ValueError, match="bytes changed"):
        live_inputs.descriptor_dataset_input(f.paths, descriptor, options)


def test_preparation_refuses_recipe_drift_and_existing_output(
    live_fixture: SimpleNamespace,
) -> None:
    """Preparation never overwrites an input or changes its reviewed sampling recipe."""
    f = live_fixture
    f.args = replace(f.args, max_rows=3)
    with pytest.raises(ValueError, match="recipe changed"):
        _prepare(f)
    assert not f.target.exists()
    f.args = replace(f.args, max_rows=4)
    ref = _prepare(f)
    with pytest.raises(ValueError, match="replace an existing"):
        _prepare(f)
    assert reference(f.paths, f.target) == ref


@pytest.mark.parametrize("damage", ["reference", "value", "origin"])
def test_preparation_refuses_selected_domain_substitutions(
    live_fixture: SimpleNamespace,
    damage: str,
) -> None:
    """Source-owned materialization rechecks state, labels and observed origins."""
    f = live_fixture
    nodes = {node.node_id: node for node in f.source.snapshot.nodes}

    def selected(ids: tuple[str, ...]) -> tuple:
        rows = [nodes[key] for key in ids]
        if damage == "reference":
            other = next(node for node in nodes.values() if node.node_id != ids[0])
            rows[0] = replace(rows[0], state_ref_payload=other.state_ref_payload)
        elif damage == "value":
            rows[0] = replace(rows[0], effective_value_scalar=123.0)
        else:
            key = next(key for key in ids if key in f.mixed.current)
            f.mixed.current[key] = next(
                origin for origin in f.mixed.origins if origin != f.mixed.current[key]
            )
        return tuple(rows)

    with pytest.raises(ValueError):
        _prepare(f, load_selected=selected)
    assert not f.target.exists()


@pytest.mark.parametrize(
    "field", ["checkpoint_sha256", "capsule_id", "prediction_lineage"]
)
def test_live_provenance_cannot_impersonate_durable_checkpoint(
    live_fixture: SimpleNamespace,
    field: str,
) -> None:
    """Live inputs remain a distinct contract, never synthetic recovery evidence."""
    provenance = copy.deepcopy(live_fixture.mixed.provenance)
    provenance[field] = copy.deepcopy(live_fixture.durable.provenance[field])
    with pytest.raises(ValueError, match="impersonate"):
        validate_source_policy(provenance)


@pytest.mark.parametrize(
    "field", ["checkpoint_sha256", "capsule_descriptor_sha256", "prediction_lineage"]
)
def test_historical_durable_provenance_still_requires_original_evidence(
    live_fixture: SimpleNamespace,
    field: str,
) -> None:
    """The new live discriminator does not relax ordinary historical validation."""
    provenance = copy.deepcopy(live_fixture.durable.provenance)
    assert validate_source_policy(provenance)
    provenance.pop(field)
    with pytest.raises(ValueError):
        validate_source_policy(provenance)


def test_live_discriminator_does_not_accept_a_renamed_durable_envelope(
    live_fixture: SimpleNamespace,
) -> None:
    """Renaming an old envelope cannot satisfy the distinct live contract."""
    provenance = copy.deepcopy(live_fixture.durable.provenance)
    provenance["source_format_kind"] = LIVE_SOURCE_CONTRACT
    with pytest.raises(ValueError, match="impersonate"):
        validate_source_policy(provenance)


def test_live_model_target_binding_preserves_continuation_identity(
    live_fixture: SimpleNamespace,
) -> None:
    """Existing model metadata binds this exact source without any model execution."""
    from chipiron.environments.morpion.learning.target_policy import (
        training_source_binding,
        training_target_metadata,
        validate_model_target_provenance,
    )

    f = live_fixture
    _prepare(f)
    metadata = training_target_metadata(load_morpion_supervised_rows_metadata(f.target))
    binding = training_source_binding(metadata)
    assert binding is not None
    metadata["continuation"] = {
        "dataset_source_binding": binding,
        "dataset_target_policy": metadata["dataset_target_policy"],
    }
    validate_model_target_provenance("effective_value", metadata)
    changed = copy.deepcopy(metadata)
    changed["scientific_source_provenance"]["source_context"]["incarnation"] = "other"
    with pytest.raises(ValueError, match="source binding"):
        validate_model_target_provenance("effective_value", changed)


def _accepted(f: SimpleNamespace) -> tuple:
    from chipiron.environments.morpion.bootstrap import live_source
    from chipiron.environments.morpion.bootstrap.continuous_contract import Source
    from chipiron.environments.morpion.bootstrap.live_state import KEY
    from chipiron.environments.morpion.bootstrap.run_state import (
        initialize_bootstrap_run_state,
    )

    ref = _prepare(f)
    previous = replace(
        initialize_bootstrap_run_state(),
        metadata={
            KEY: {"mode": "live"},
            "bootstrap_config_hash": f.context["bootstrap_config_hash"],
        },
    )
    record = live_source.prepare_source(
        f.paths,
        previous,
        incarnation=f.context["incarnation"],
        producer=f.context["producer"],
        model=f.context["model"],
        inputs={live_inputs.INPUT_NAME: ref},
        cycle=f.context["cycle"],
        incumbent_epoch=f.context["incumbent_epoch"],
    )
    accepted = replace(
        previous,
        generation=1,
        cycle_index=1,
        metadata={
            **previous.metadata,
            KEY: {"mode": "live", "sources": [record]},
        },
    )
    return previous, accepted, Source.from_metadata(record["source"]), record


def test_actual_admitted_source_authenticates_training_without_graph(
    live_fixture: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Use C's real admission reader; orphan and substituted sources cannot train."""
    from chipiron.environments.morpion.bootstrap import sharded_training_reader

    f = live_fixture
    previous, state, source, _ = _accepted(f)
    options = dataset_options(f.args)
    with pytest.raises(ValueError, match="Missing or ambiguous"):
        live_inputs.accepted_dataset_input(f.paths, previous, source, options)

    def no_graph(*_args: Any, **_kwargs: Any) -> None:
        pytest.fail("Training input authentication reopened the complete graph")

    monkeypatch.setattr(
        sharded_training_reader, "ShardedTrainingGenerationView", no_graph
    )
    assert (
        live_inputs.accepted_dataset_input(f.paths, state, source, options) == f.target
    )
    rows = f.paths.work_dir / "dataset-output.jsonl"
    rows.write_bytes(f.target.read_bytes())
    live_inputs.authenticate_dataset_rows(f.paths, state, source, rows, options)
    with pytest.raises(ValueError, match="identity differs"):
        live_inputs.authenticate_dataset_rows(
            f.paths,
            state,
            replace(source, incumbent_epoch=4),
            rows,
            options,
        )
    rows.write_bytes(rows.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="differ from"):
        live_inputs.authenticate_dataset_rows(f.paths, state, source, rows, options)


def test_actual_input_authentication_never_rebases_expected_hash(
    live_fixture: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Changing both copies after reading cannot replace the descriptor's identity."""
    f = live_fixture
    _, state, source, _ = _accepted(f)
    rows = f.paths.work_dir / "dataset-output.jsonl"
    rows.write_bytes(f.target.read_bytes())
    original = live_inputs.descriptor_dataset_input

    def change_after_read(*args: Any, **kwargs: Any) -> Any:
        path = original(*args, **kwargs)
        changed = path.read_bytes() + b"\n"
        path.write_bytes(changed)
        rows.write_bytes(changed)
        return path

    monkeypatch.setattr(live_inputs, "descriptor_dataset_input", change_after_read)
    with pytest.raises(ValueError, match="differ from"):
        live_inputs.authenticate_dataset_rows(
            f.paths,
            state,
            source,
            rows,
            dataset_options(f.args),
        )


def test_actual_source_descriptor_change_refuses_consumption(
    live_fixture: SimpleNamespace,
) -> None:
    """The real accepted descriptor is checked, not only its row payload reference."""
    f = live_fixture
    _, state, source, record = _accepted(f)
    path = f.paths.work_dir / record["descriptor"]["path"]
    path.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="bytes changed"):
        live_inputs.accepted_dataset_input(
            f.paths, state, source, dataset_options(f.args)
        )


def test_preparation_preserves_dangling_temporary_symlink(
    live_fixture: SimpleNamespace,
) -> None:
    """An occupied temporary output cannot redirect preparation or be removed."""
    f = live_fixture
    temporary = f.target.with_suffix(f.target.suffix + ".tmp")
    destination = f.paths.work_dir / "unrelated"
    temporary.symlink_to(destination)
    with pytest.raises(ValueError, match="replace an existing"):
        _prepare(f)
    assert temporary.is_symlink() and not destination.exists()
