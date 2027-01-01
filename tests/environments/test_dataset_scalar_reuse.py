"""Scalar-only consumers retain validation, output bytes and independent copies."""

import copy
from collections import Counter
from dataclasses import replace
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest

from chipiron.environments.morpion.bootstrap import (
    compact_dataset,
    dataset_family_targets,
    live_inputs,
)
from chipiron.environments.morpion.bootstrap.closed_scientific_snapshot import (
    load_closed_scientific_snapshot,
)
from chipiron.environments.morpion.bootstrap.runtime import observations
from chipiron.environments.morpion.learning import (
    save_morpion_supervised_rows_streaming,
    target_confidence,
    tree_to_dataset,
)
from chipiron.environments.morpion.learning.target_confidence import (
    DatasetConfidenceContext,
    DatasetConfidenceError,
)
from chipiron.environments.morpion.learning.value_supervision import SUPERVISION_KEY
from chipiron.environments.morpion.types import MorpionState
from tests.environments.morpion_scientific_reader_helpers import ScientificFixtureNode
from tests.environments.test_morpion_closed_scientific_snapshot import closed
from tests.environments.test_morpion_live_inputs import _args
from tests.environments.test_morpion_sharded_training_v2 import nodes_fixture
from tests.environments.test_native_population_sampling import _Search
from tests.environments.test_python_population_sampling import PopulationRunner

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.fast


@pytest.fixture(scope="module")
def scalar_source(tmp_path_factory: pytest.TempPathFactory) -> Any:
    """Reuse four legal nodes with distinct direct/tree values and a certificate."""
    return load_closed_scientific_snapshot(
        closed(tmp_path_factory.mktemp("scalar-source") / "source")
    )


def _population(backend: str, source: Any) -> Any:
    if backend == "native":
        return observations.NativeObservations(_Search(source), window=2)
    nodes = [
        ScientificFixtureNode(
            str(node.id),
            node.depth,
            MorpionState.from_atomheart_state(node.state),
            node.tree_evaluation,
            tuple(map(str, node.parent_ids)),
            tuple(map(str, node.child_ids)),
            node.visit_count,
        )
        for node in nodes_fixture()
    ]
    return observations.PythonObservations(PopulationRunner(nodes))


def _stream(source: Any, population: Any, args: Any, generation: int = 1) -> Any:
    return compact_dataset.compact_dataset_stream(
        population,
        args,
        generation,
        load_contract=population.contract,
        provenance={**source.provenance, "source_generation": generation},
        load_selected=population.selected,
        validate_source=population.validate,
    )


@pytest.mark.parametrize("backend", ["python", "native"])
@pytest.mark.parametrize("supervision", [None, "A", "D"])
@pytest.mark.parametrize(
    "filters", [{}, {"min_depth": 1}, {"require_exact_or_terminal": True}]
)
def test_scalar_reuse_preserves_full_annotation_bytes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    scalar_source: Any,
    backend: str,
    supervision: str | None,
    filters: dict[str, Any],
) -> None:
    """Restoring unused copies/annotations cannot change complete ordered JSONL."""
    args = _args(
        tmp_path,
        value_supervision_policy=supervision,
        **filters,
    )
    evidence: dict[str, Any] = {}
    build = compact_dataset.build_supervision_evidence
    sample = compact_dataset.sample_dataset
    select = DatasetConfidenceContext.selected

    def full_evidence(*args: Any, **kwargs: Any) -> Any:
        result = build(*args, **kwargs)
        evidence.update(result)
        return result

    def full_copies(self: Any, *args: Any, **kwargs: Any) -> Any:
        kwargs.pop("_include_source_value_contract", None)
        return select(self, *args, **kwargs)

    def full_annotations(rows: Any, *args: Any, **kwargs: Any) -> Any:
        def annotated() -> Any:
            for row in rows():
                if supervision is not None:
                    row = replace(
                        row,
                        metadata={
                            **row.metadata,
                            **compact_dataset.supervision_metadata(supervision),
                            f"{SUPERVISION_KEY}_evidence": dict(evidence[row.node_id]),
                        },
                    )
                yield row

        return sample(annotated, *args, **kwargs)

    for generation in (1, 2):
        for full in (True, False):
            with monkeypatch.context() as patch:
                if full:
                    patch.setattr(DatasetConfidenceContext, "selected", full_copies)
                    patch.setattr(
                        compact_dataset, "build_supervision_evidence", full_evidence
                    )
                    patch.setattr(compact_dataset, "sample_dataset", full_annotations)
                stream = _stream(
                    scalar_source,
                    _population(backend, scalar_source),
                    args,
                    generation,
                )
                save_morpion_supervised_rows_streaming(
                    rows=stream.rows,
                    metadata=stream.metadata,
                    path=tmp_path / f"{generation}-{full}.jsonl",
                )
        assert (tmp_path / f"{generation}-True.jsonl").read_bytes() == (
            tmp_path / f"{generation}-False.jsonl"
        ).read_bytes()


@pytest.mark.parametrize("backend", ["python", "native"])
@pytest.mark.parametrize("supervision", [None, "A", "D"])
@pytest.mark.parametrize("min_depth", [None, 1000])
def test_population_scalar_operation_counts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    scalar_source: Any,
    backend: str,
    supervision: str | None,
    min_depth: int | None,
) -> None:
    """Every node is validated three times; only row consumers copy contracts."""
    counts: Counter[str] = Counter()
    deep_copy = target_confidence.copy.deepcopy

    def copied(value: Any) -> Any:
        if isinstance(value, dict) and "values" in value and "certainties" in value:
            counts["contract_copies"] += 1
        return deep_copy(value)

    monkeypatch.setattr(target_confidence, "copy", SimpleNamespace(deepcopy=copied))
    for module, name, key in (
        (target_confidence, "_validated_value_contract", "validations"),
        (tree_to_dataset, "_choose_target_value_and_source", "target_selections"),
        (compact_dataset, "supervision_metadata", "annotations"),
    ):
        original = getattr(module, name)

        def counted(
            *args: Any, _original: Any = original, _key: str = key, **kwargs: Any
        ) -> Any:
            counts[_key] += 1
            return _original(*args, **kwargs)

        monkeypatch.setattr(module, name, counted)
    sample = compact_dataset.sample_dataset

    def scalar_inventory(rows: Any, *args: Any, **kwargs: Any) -> Any:
        def checked() -> Any:
            for row in rows():
                assert SUPERVISION_KEY not in row.metadata
                assert f"{SUPERVISION_KEY}_evidence" not in row.metadata
                counts["eligible"] += 1
                yield row

        return sample(checked, *args, **kwargs)

    monkeypatch.setattr(compact_dataset, "sample_dataset", scalar_inventory)
    stream = _stream(
        scalar_source,
        _population(backend, scalar_source),
        _args(tmp_path, value_supervision_policy=supervision, min_depth=min_depth),
    )
    rows = tuple(stream.rows)
    n, selected = len(scalar_source.snapshot.nodes), len(rows)
    assert counts["validations"] == 3 * n + selected
    assert counts["contract_copies"] == n + selected
    assert counts["target_selections"] == 2 * n + selected
    assert counts["annotations"] == 1 + (selected if supervision else 0)
    assert counts["eligible"] == (n if min_depth is None else 0)
    if supervision is not None:
        assert stream.metadata["supervision_evidence_summary"]["count"] == n
        for row in rows:
            assert row.metadata[SUPERVISION_KEY]["policy"] == supervision
            assert row.metadata[f"{SUPERVISION_KEY}_evidence"]["node_id"] == row.node_id
            assert "source_value_contract" in row.metadata["target_confidence"]


@pytest.mark.parametrize("certainty", ["ESTIMATE", "FORCED", "TERMINAL"])
@pytest.mark.parametrize(
    "source", ["direct_value", "backed_up_value", "tree_value", "effective_value"]
)
def test_scalar_confidence_keeps_fields_and_full_copy_is_independent(
    scalar_source: Any, certainty: str, source: str
) -> None:
    """Omitting the copy preserves aliases/certainty; default output never aliases."""
    value = {"score": 3.125, "certainty": certainty}
    contract = {
        "values": dict.fromkeys(("direct", "tree", "effective", "target"), value),
        "certainties": dict.fromkeys(
            ("direct", "tree", "effective", "target"), certainty
        ),
    }
    node = replace(
        scalar_source.snapshot.nodes[0], effective_value_source="direct_self"
    )
    context = DatasetConfidenceContext(lambda _key: contract, scalar_source.provenance)
    full = context.selected(node, 3.125, source, explicit=True)
    scalar = context.selected(
        node, 3.125, source, explicit=True, _include_source_value_contract=False
    )
    copied = full.pop("source_value_contract")
    assert scalar == full
    copied["values"]["direct"]["score"] = -1
    assert contract["values"]["direct"]["score"] == 3.125


@pytest.mark.parametrize(
    "damage", ["unknown", "nonfinite", "contradiction", "score", "effective"]
)
def test_scalar_confidence_preserves_refusal(scalar_source: Any, damage: str) -> None:
    """Copy omission cannot hide malformed slots or the effective-source mismatch."""
    node = scalar_source.snapshot.nodes[0]
    contract = copy.deepcopy(scalar_source.value_contracts[node.node_id])
    if damage == "unknown":
        contract["certainties"]["target"] = "unknown"
    elif damage == "nonfinite":
        contract["values"]["direct"]["score"] = float("nan")
    elif damage == "contradiction":
        for slot in ("direct", "tree"):
            contract["certainties"][slot] = "FORCED"
            contract["values"][slot]["certainty"] = "FORCED"
    elif damage == "score":
        contract["values"]["effective"]["score"] += 1
    else:
        node = replace(node, effective_value_source="none")
    context = DatasetConfidenceContext(lambda _key: contract, scalar_source.provenance)
    failures = []
    for include in (True, False):
        with pytest.raises(DatasetConfidenceError) as error:
            context.selected(
                node,
                node.effective_value_scalar,
                "effective_value",
                explicit=True,
                _include_source_value_contract=include,
            )
        failures.append((type(error.value), str(error.value)))
    assert failures[0] == failures[1]


@pytest.mark.parametrize("consumer", ["stats", "family"])
def test_scalar_consumers_reject_excluded_contradictory_values(
    scalar_source: Any, consumer: str
) -> None:
    """Both scalar-only consumers still validate the complete selected contract."""
    contracts = copy.deepcopy(scalar_source.value_contracts)
    for slot in ("direct", "tree"):
        contracts["0"]["certainties"][slot] = "FORCED"
        contracts["0"]["values"][slot]["certainty"] = "FORCED"
    confidence = DatasetConfidenceContext(
        contracts.__getitem__, scalar_source.provenance
    )
    with pytest.raises(DatasetConfidenceError, match="same state/objective"):
        if consumer == "stats":
            tree_to_dataset.morpion_supervised_rows_metadata_from_training_snapshot(
                scalar_source.snapshot, min_depth=1000, confidence=confidence
            )
        else:
            dataset_family_targets.build_dataset_family_target_context(
                snapshot=scalar_source.snapshot,
                family_target_policy="none",
                confidence=confidence,
            )


def test_scalar_confidence_rechecks_equal_score_origin(
    tmp_path: Path, scalar_source: Any
) -> None:
    """An unchanged number must not reuse origin interpretation or missing-write proof."""
    population = _population("python", scalar_source)
    tracker = population.runner.tracker
    origin = next(iter(tracker.current.values()))
    other = replace(origin, evaluator_sha256="1" * 64, evidence_sha256="2" * 64)
    context = dict(
        contract="live_scientific_v1",
        incarnation="scalar-origin-fixture",
        generation=1,
        cycle=0,
        incumbent_epoch=0,
        producer={
            "config_sha256": origin.config_sha256,
            "evaluator": origin.evaluator_sha256,
        },
        bootstrap_config_hash=origin.config_sha256,
        model={"sha256": origin.evaluator_sha256},
    )
    mixed = live_inputs.live_dataset_source(
        context,
        _args(tmp_path),
        current_origins=tracker.current,
        origins=(origin, other),
        creation_generations=tracker.creation,
    )
    node = next(iter(population))
    contract = population.contract(node.node_id)
    confidence = DatasetConfidenceContext(
        lambda _key: contract, mixed.provenance, mixed
    )

    def select(include: bool) -> dict[str, Any]:
        return confidence.selected(
            node,
            node.direct_value_scalar,
            "direct_value",
            explicit=True,
            _include_source_value_contract=include,
        )

    assert select(False)["direct_prediction_origin"] == 0
    mixed.current[node.node_id] = other
    assert select(False)["direct_prediction_origin"] == 1
    del mixed.current[node.node_id]
    failures = []
    for include in (True, False):
        with pytest.raises(ValueError, match="write coverage") as error:
            select(include)
        failures.append(str(error.value))
    assert failures[0] == failures[1]


@pytest.mark.parametrize("scientific", [False, True])
@pytest.mark.parametrize("min_depth", [None, 1000])
def test_stats_selection_retains_filter_and_refusal_order(
    scalar_source: Any,
    monkeypatch: pytest.MonkeyPatch,
    scientific: bool,
    min_depth: int | None,
) -> None:
    """Scientific selection precedes filtering; legacy selection remains after it."""
    events = []
    choose, filters = (
        tree_to_dataset._choose_target_value_and_source,
        tree_to_dataset._passes_filters,
    )

    def selected(node: Any, **kwargs: Any) -> Any:
        events.append((node.node_id, "select"))
        return choose(node, **kwargs)

    def filtered(node: Any, **kwargs: Any) -> Any:
        events.append((node.node_id, "filter"))
        return filters(node, **kwargs)

    monkeypatch.setattr(tree_to_dataset, "_choose_target_value_and_source", selected)
    monkeypatch.setattr(tree_to_dataset, "_passes_filters", filtered)
    context = (
        DatasetConfidenceContext(
            scalar_source.value_contracts.__getitem__, scalar_source.provenance
        )
        if scientific
        else None
    )
    tree_to_dataset.morpion_supervised_rows_metadata_from_training_snapshot(
        scalar_source.snapshot, min_depth=min_depth, confidence=context
    )
    per_node = ["select", "filter"] if scientific else ["filter"]
    if not scientific and min_depth is None:
        per_node.append("select")
    assert events == [
        (node.node_id, event)
        for node in scalar_source.snapshot.nodes
        for event in per_node
    ]


def test_stats_missing_target_and_cap_counts(scalar_source: Any) -> None:
    """The reused optional selection preserves missing targets beyond the row cap."""
    metadata = tree_to_dataset.morpion_supervised_rows_metadata_from_training_snapshot(
        scalar_source.snapshot,
        max_rows=1,
        dataset_target_source="tree",
        use_backed_up_value=None,
        confidence=DatasetConfidenceContext(
            scalar_source.value_contracts.__getitem__, scalar_source.provenance
        ),
    )
    assert metadata["num_rows"] == 1
    assert metadata["skipped_no_target_count"] == 2
    assert metadata["target_source_counts"] == {
        "tree_value": 1,
        "direct_value": 0,
        "effective_value": 0,
    }
