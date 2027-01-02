"""Compact consumer preparation preserves the independent disk Dataset contract."""

import copy
from dataclasses import replace
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest

from chipiron.environments.morpion.bootstrap import compact_dataset
from chipiron.environments.morpion.bootstrap.bootstrap_args import MorpionBootstrapArgs
from chipiron.environments.morpion.bootstrap.closed_scientific_snapshot import (
    load_closed_scientific_snapshot,
)
from chipiron.environments.morpion.bootstrap.streaming_dataset import (
    DiskDatasetFamilyContext,
    IndexedDatasetNodes,
    IndexedDatasetSource,
    disk_dataset_context,
)
from chipiron.environments.morpion.learning import (
    save_morpion_supervised_rows_streaming,
)
from tests.environments.test_morpion_closed_scientific_snapshot import closed, view
from tests.environments.test_morpion_mixed_dataset_training import mixed_source
from tests.environments.test_morpion_representative_sampling import graph, policy

if TYPE_CHECKING:
    from pathlib import Path


def _args(root: Path, **changes: Any) -> MorpionBootstrapArgs:
    return replace(
        MorpionBootstrapArgs(
            root,
            dataset_confidence_policy="selected_value_v2",
            dataset_target_source="effective",
            use_backed_up_value=None,
            value_supervision_policy="D",
            max_rows=2,
            dataset_sampling_policy=policy(),
        ),
        **changes,
    )


def _old_disk(path: Path, args: MorpionBootstrapArgs) -> tuple:
    """Keep the old implementation as oracle, bypassing the new routing choice."""
    with view(path) as reader, reader.temporary_workspace() as connection:
        context = DiskDatasetFamilyContext(
            IndexedDatasetSource(reader), connection, args
        )
        try:
            stream = context.stream(1)
            return tuple(stream.rows), stream.metadata
        finally:
            context.close_rows()


def _compact(source: Any, args: MorpionBootstrapArgs, **overrides: Any) -> Any:
    by_id = {node.node_id: node for node in source.snapshot.nodes}
    kwargs = {
        "load_contract": source.value_contracts.__getitem__,
        "provenance": source.provenance,
        "load_selected": lambda ids: tuple(by_id[key] for key in ids),
        "validate_source": lambda: None,
        "creation_generation": source.creation_generations.__getitem__,
        **overrides,
    }
    return compact_dataset.compact_dataset_stream(source.snapshot, args, 1, **kwargs)


@pytest.mark.parametrize("supervision", [None, "A", "D"])
def test_compact_rows_and_header_match_disk(
    tmp_path: Path, supervision: str | None
) -> None:
    """Exact labels, provenance, sample order and complete headers remain unchanged."""
    path = closed(tmp_path / "source")
    args = _args(tmp_path, value_supervision_policy=supervision)
    expected = _old_disk(path, args)
    with (
        view(path) as reader,
        disk_dataset_context(IndexedDatasetSource(reader), args) as context,
    ):
        actual = context.stream(1)
        assert (tuple(actual.rows), actual.metadata) == expected


@pytest.mark.parametrize(
    "filters",
    [{"min_depth": 1}, {"min_visit_count": 4}, {"require_exact_or_terminal": True}],
)
def test_compact_filter_parity(tmp_path: Path, filters: dict) -> None:
    """Filtering changes eligibility without changing the full-population evidence."""
    path = closed(tmp_path / "source")
    args = _args(tmp_path, **filters)
    expected = _old_disk(path, args)
    source = load_closed_scientific_snapshot(path)
    stream = _compact(source, args)
    assert (tuple(stream.rows), stream.metadata) == expected


def test_compact_population_once_selected_only_and_canonical_quotas(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Full nodes are consumed once; only selected references are materialized again."""
    path = closed(tmp_path / "source", graph(2))
    args = _args(tmp_path, max_rows=12)
    old_passes = []
    original_iter = IndexedDatasetNodes.__iter__

    def count_old(nodes: IndexedDatasetNodes) -> Any:
        old_passes.append(nodes.node_ids is None)
        return original_iter(nodes)

    with monkeypatch.context() as patch:
        patch.setattr(IndexedDatasetNodes, "__iter__", count_old)
        expected = _old_disk(path, args)
    assert sum(old_passes) == 6  # Plus one bounded selected-node traversal.
    counts = {"passes": 0, "nodes": 0}
    selected_calls = []
    original_family = compact_dataset.build_dataset_family_target_context

    def scalar_family(**kwargs: Any) -> Any:
        assert all(node.state_ref_payload is None for node in kwargs["snapshot"].nodes)
        assert all(node.metadata == {} for node in kwargs["snapshot"].nodes)
        return original_family(**kwargs)

    monkeypatch.setattr(
        compact_dataset, "build_dataset_family_target_context", scalar_family
    )
    with view(path) as reader:

        class CountedNodes:
            def __len__(self) -> int:
                return reader.node_count()

            def __iter__(self) -> Any:
                counts["passes"] += 1
                for node in reader.iter_nodes_in_export_order():
                    counts["nodes"] += 1
                    yield node

        def selected(ids: tuple[str, ...]) -> Any:
            selected_calls.append(ids)
            return reader.load_nodes(ids)

        original = IndexedDatasetSource(reader)
        source = SimpleNamespace(
            root_node_id=original.root_node_id,
            metadata=original.metadata,
            nodes=CountedNodes(),
        )
        stream = compact_dataset.compact_dataset_stream(
            source,
            args,
            1,
            load_contract=lambda key: reader.load_value_contracts((key,))[0],
            provenance=reader.provenance,
            load_selected=selected,
            validate_source=reader.validate_source_identity,
            creation_generation=lambda key: reader.load_creation_generations((key,))[0],
        )
        rows = tuple(stream.rows)
        assert (rows, stream.metadata) == expected
        assert counts == {"passes": 1, "nodes": reader.node_count()}
    assert selected_calls == [tuple(row.node_id for row in rows)]
    assert len(rows) == args.max_rows
    receipt = stream.metadata["canonical_sampling"]
    assert receipt["duplicate_canonical_rows"] > 0
    assert len({p["canonical_sha256"] for p in receipt["positions"]}) == len(rows)
    assert len({row.depth for row in rows}) > 1


def test_compact_unselected_descendant_still_supplies_bound(tmp_path: Path) -> None:
    """The filtered-out exact descendant remains the root's certified witness."""
    path = closed(tmp_path / "source")
    source = load_closed_scientific_snapshot(path)
    # Exclude descendants by visit count without altering their scientific values.
    source = replace(
        source,
        snapshot=replace(
            source.snapshot,
            nodes=tuple(
                replace(node, visit_count=10 if node.node_id == "0" else 0)
                for node in source.snapshot.nodes
            ),
        ),
    )
    stream = _compact(source, _args(tmp_path, min_visit_count=10))
    rows = tuple(stream.rows)
    assert len(rows) == 1 and rows[0].node_id == "0"
    evidence = rows[0].metadata["value_supervision_evidence"]
    assert evidence["certified_lower"] == 4 and evidence["bound_source"] == "3"
    assert evidence["played_moves"] == 0


@pytest.mark.parametrize("damage", ["certificate", "topology", "physical_bound"])
def test_compact_rejects_bad_unselected_descendant(tmp_path: Path, damage: str) -> None:
    """Excluded descendants still undergo strict certificate and topology checks."""
    source = load_closed_scientific_snapshot(closed(tmp_path / "source"))
    contracts = copy.deepcopy(source.value_contracts)
    nodes = list(source.snapshot.nodes)
    descendant = next(index for index, node in enumerate(nodes) if node.node_id == "3")
    if damage == "certificate":
        contracts["3"]["certainties"]["effective"] = "ESTIMATE"
    elif damage == "topology":
        nodes[descendant] = replace(nodes[descendant], parent_ids=())
    else:
        # An internally consistent exact score below the physical played-move floor.
        node = nodes[descendant]
        nodes[descendant] = replace(
            node, direct_value_scalar=1, effective_value_scalar=1
        )
        for slot in ("direct", "effective"):
            contracts["3"]["values"][slot]["score"] = 1
    source = replace(
        source,
        snapshot=replace(
            source.snapshot,
            nodes=tuple(
                replace(node, visit_count=10 if node.node_id == "0" else 0)
                for node in nodes
            ),
        ),
        value_contracts=contracts,
    )
    with pytest.raises(ValueError):
        tuple(_compact(source, _args(tmp_path, min_visit_count=10)).rows)


@pytest.mark.parametrize("at_guard", [1, 2, 3, 4])
def test_compact_source_change_rejected_at_each_boundary(
    tmp_path: Path, at_guard: int
) -> None:
    """Initial admission, captured population and final materialization all fence identity."""
    source = load_closed_scientific_snapshot(closed(tmp_path / "source"))
    calls = 0

    def guard() -> None:
        nonlocal calls
        calls += 1
        if calls == at_guard:
            raise ValueError("synthetic source changed")  # noqa: TRY003

    with pytest.raises(ValueError, match="synthetic source changed"):
        tuple(_compact(source, _args(tmp_path), validate_source=guard).rows)
    assert calls == at_guard


@pytest.mark.parametrize(
    "damage",
    [
        "reference",
        "value",
        "topology",
        "metadata",
        "contract",
        "origin",
        "duplicate",
        "alien",
        "missing",
    ],
)
def test_compact_rejects_selected_substitution(tmp_path: Path, damage: str) -> None:
    """Selected rows cannot escape with changed state, scalar, certificate or origin."""
    source = load_closed_scientific_snapshot(closed(tmp_path / "source"))
    mixed = mixed_source(source)
    by_id = {node.node_id: node for node in source.snapshot.nodes}
    contracts = copy.deepcopy(source.value_contracts)

    def selected(ids: tuple[str, ...]) -> Any:
        rows = [by_id[key] for key in ids]
        key = ids[0]
        if damage == "reference":
            other = next(node for node in by_id.values() if node.node_id != key)
            rows[0] = replace(rows[0], state_ref_payload=other.state_ref_payload)
        elif damage == "value":
            rows[0] = replace(rows[0], effective_value_scalar=123.0)
        elif damage == "topology":
            rows[0] = replace(rows[0], parent_ids=("invented",))
        elif damage == "metadata":
            rows[0] = replace(rows[0], metadata={**rows[0].metadata, "injected": True})
        elif damage == "contract":
            contracts[key]["backup_exactness_compatible"] = not contracts[key][
                "backup_exactness_compatible"
            ]
        elif damage == "origin":
            # Every estimated direct prediction has one of two authenticated origins.
            key = next(key for key in ids if key in mixed.current)
            mixed.current[key] = next(
                origin for origin in mixed.origins if origin != mixed.current[key]
            )
        elif damage == "duplicate":
            rows.append(rows[0])
        elif damage == "alien":
            rows[0] = replace(rows[0], node_id="not-requested")
        else:
            rows.pop()
        return rows

    with pytest.raises(ValueError):
        tuple(
            _compact(
                source,
                _args(tmp_path, max_rows=4),
                load_contract=contracts.__getitem__,
                load_selected=selected,
                provenance=mixed.provenance,
                mixed_source=mixed,
            ).rows
        )


@pytest.mark.parametrize("mode", ["ordered", "reordered", "duplicate_request"])
def test_compact_selected_membership_does_not_scan_ordered_request(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    """Membership is bounded without changing requests, output order or receipts."""
    path = closed(tmp_path / "source", graph(2))
    source = load_closed_scientific_snapshot(path)
    args = _args(tmp_path, max_rows=12)
    expected = _compact(source, args)
    expected_rows, expected_metadata = tuple(expected.rows), expected.metadata
    assert (expected_rows, expected_metadata) == _old_disk(path, args)
    by_id = {node.node_id: node for node in source.snapshot.nodes}
    requests = []
    scans = []
    original = compact_dataset.sample_dataset

    class CountedIds(tuple):
        def __contains__(self, value: object) -> bool:
            scans.append(value)
            return super().__contains__(value)

    def sample(rows: Any, metadata: Any, **kwargs: Any) -> Any:
        selected = kwargs["selected_rows"]

        def materialize(ids: tuple[str, ...]) -> Any:
            request = CountedIds(ids + ids[:1] if mode == "duplicate_request" else ids)
            requests.append(request)
            return selected(request)

        return original(rows, metadata, **dict(kwargs, selected_rows=materialize))

    def load_selected(ids: tuple[str, ...]) -> Any:
        assert ids is requests[-1]  # The ordered request reaches the loader intact.
        keys = tuple(dict.fromkeys(ids))
        if mode == "reordered":
            keys = keys[::-1]
        return tuple(by_id[key] for key in keys)

    monkeypatch.setattr(compact_dataset, "sample_dataset", sample)
    actual = _compact(source, args, load_selected=load_selected)
    actual_rows = tuple(actual.rows)
    assert (actual_rows, actual.metadata) == (expected_rows, expected_metadata)
    expected_file, actual_file = tmp_path / "expected.jsonl", tmp_path / "actual.jsonl"
    save_morpion_supervised_rows_streaming(
        rows=expected_rows, metadata=expected_metadata, path=expected_file
    )
    save_morpion_supervised_rows_streaming(
        rows=actual_rows, metadata=actual.metadata, path=actual_file
    )
    assert actual_file.read_bytes() == expected_file.read_bytes()
    assert len(requests) == 1 and len(expected_rows) == 12
    assert scans == []  # The previous tuple membership performs one scan per row.


def test_compact_empty_selected_inventory_keeps_source_fences(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An empty selection still validates the unchanged complete source."""
    source = load_closed_scientific_snapshot(closed(tmp_path / "source"))
    requests = []
    validations = []

    def sample(rows: Any, metadata: Any, **kwargs: Any) -> Any:
        # Exercise the actual selected-row validator, including its empty boundary.
        return tuple(kwargs["selected_rows"](())), metadata

    def load_selected(ids: tuple[str, ...]) -> Any:
        requests.append(ids)
        return ()

    monkeypatch.setattr(compact_dataset, "sample_dataset", sample)
    stream = _compact(
        source,
        _args(tmp_path),
        load_selected=load_selected,
        validate_source=lambda: validations.append("validated"),
    )
    assert tuple(stream.rows) == ()
    assert requests == [()]
    assert len(validations) == 4


def test_compact_population_does_not_retain_arbitrary_metadata(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Large source annotations stay in selected output, not the scalar inventory."""
    source = load_closed_scientific_snapshot(closed(tmp_path / "source"))
    source = replace(
        source,
        snapshot=replace(
            source.snapshot,
            nodes=tuple(
                replace(node, metadata={**node.metadata, "large_note": "x" * 1024})
                for node in source.snapshot.nodes
            ),
        ),
    )
    original = compact_dataset.sample_dataset

    def sample(rows: Any, metadata: Any, **kwargs: Any) -> Any:
        for row in rows():
            assert row.state_ref_payload is None
            assert "large_note" not in row.metadata
        return original(rows, metadata, **kwargs)

    monkeypatch.setattr(compact_dataset, "sample_dataset", sample)
    rows = tuple(_compact(source, _args(tmp_path)).rows)
    assert rows and all(row.metadata["large_note"] == "x" * 1024 for row in rows)
