"""Native population analysis defers replay anchors without changing Dataset bytes."""

import copy
import json
import struct
from dataclasses import replace
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest
from atomheart.games.morpion.checkpoints import MorpionStateCheckpointCodec
from atomheart.games.morpion.dynamics import MorpionDynamics
from atomheart.games.morpion.state import Variant, initial_state

from chipiron.environments.morpion.bootstrap import compact_dataset
from chipiron.environments.morpion.bootstrap.runtime import observations
from chipiron.environments.morpion.learning import (
    save_morpion_supervised_rows_streaming,
)
from chipiron.environments.morpion.learning.state_identity import canonical_key
from chipiron.environments.morpion.learning.value_supervision import (
    SUPERVISION_KEY,
    state_reference_digest,
)
from tests.environments.test_morpion_closed_scientific_snapshot import closed
from tests.environments.test_morpion_live_inputs import _args

if TYPE_CHECKING:
    from pathlib import Path


class _Search:
    """Existing native JSON contract over independent small codec-backed fixtures."""

    def __init__(self, source: Any) -> None:
        self.revision = 1
        self.rows: dict[int, dict[str, Any]] = {}
        codec = MorpionStateCheckpointCodec()
        for node in source.snapshot.nodes:
            state = codec.load_state_ref(node.state_ref_payload)
            contract = source.value_contracts[node.node_id]

            def value(
                slot: str, bound: dict[str, Any] = contract
            ) -> dict[str, Any] | None:
                raw = bound["values"][slot]
                return (
                    None
                    if raw is None
                    else {"score": raw["score"], "certainty": raw["certainty"].lower()}
                )

            self.rows[int(node.node_id)] = {
                "id": int(node.node_id),
                "depth": node.depth,
                "physical_state": {
                    "variant": state.variant.value,
                    "points": sorted(state.points),
                    "lines": sorted(state.played_moves),
                },
                "direct": value("direct"),
                "tree": value("tree"),
                "effective": value("effective"),
                "effective_source": {
                    "none": "none",
                    "direct_self": "direct",
                    "tree_child": "tree",
                }[node.effective_value_source],
                "terminal": node.is_terminal,
                "complete": contract["all_branches_generated"],
                "opening_complete": contract["all_branches_generated"],
                "evaluator_generation": 1,
                "incoming": [{"parent": int(key)} for key in node.parent_ids],
                "outgoing": [
                    {"action": (0, index, 0, 0), "child": int(key)}
                    for index, key in enumerate(node.child_ids)
                ],
            }

    def source(self) -> str:
        return json.dumps({
            "epoch": "fixture:1",
            "revision": self.revision,
            "root": 0,
            "nodes": len(self.rows),
        })

    def observation_page(
        self, _epoch: str, _revision: int, start: int, limit: int, **_kwargs: Any
    ) -> str:
        return json.dumps({"nodes": list(self.rows.values())[start : start + limit]})

    def direct_page(self, _epoch: str, revision: int, start: int, limit: int) -> bytes:
        assert revision == self.revision
        return b"".join(
            struct.pack("<IIdBBQ", row["id"], row["depth"], 0.0, 0, row["terminal"], 0)
            for row in list(self.rows.values())[start : start + limit]
        )

    def observation_nodes(
        self, _epoch: str, revision: int, ids: list[int], *_args: Any, **_kwargs: Any
    ) -> str:
        assert revision == self.revision
        return json.dumps({"nodes": [self.rows[key] for key in ids]})


@pytest.mark.fast
@pytest.mark.parametrize("variant", [Variant.TOUCHING_5T, Variant.DISJOINT_5D])
def test_native_population_facts_match_exact_old_anchor_without_replaying(
    variant: Variant, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Identity/move facts match the old codec while geometry checks remain eager."""
    state = initial_state(variant)
    dynamics, codec = MorpionDynamics(), MorpionStateCheckpointCodec()
    for _ in range(3):
        state = dynamics.step(state, dynamics.all_legal_actions(state)[0]).next_state
    anchor = codec.dump_state_ref(state)
    row = {
        "physical_state": {
            "variant": state.variant.value,
            "points": sorted(state.points),
            "lines": sorted(state.played_moves),
        }
    }

    def forbid(_state: object) -> object:
        message = "Population must not encode a replay anchor"
        raise AssertionError(message)

    monkeypatch.setattr(observations._CODEC, "dump_state_ref", forbid)
    observed_state, facts = observations._population_state(row)
    assert observed_state == state
    assert facts.played_moves == state.moves
    assert facts.canonical_identity == canonical_key(anchor)
    assert facts.anchor_sha256 is None
    changed = copy.deepcopy(row)
    changed["physical_state"]["points"].pop()
    with pytest.raises(ValueError, match="geometry inventory"):
        observations._population_state(changed)

    changed = copy.deepcopy(row)
    points = changed["physical_state"]["points"]
    root_points = initial_state(variant).points
    extra_point = next(point for point in points if point not in root_points)
    points.remove(extra_point)
    points.append((1000, 1000))
    assert len(points) == len(state.points)
    with pytest.raises(ValueError, match="physical points differ from lines"):
        observations._population_state(changed)


@pytest.mark.fast
@pytest.mark.parametrize("supervision", [None, "A", "D"])
def test_native_scalar_population_matches_old_dataset_bytes_and_encodes_selected_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, supervision: str | None
) -> None:
    """Complete analysis/quota/provenance stay exact; only selected histories replay."""
    from chipiron.environments.morpion.bootstrap.closed_scientific_snapshot import (
        load_closed_scientific_snapshot,
    )

    source = load_closed_scientific_snapshot(closed(tmp_path / "source"))
    args = _args(tmp_path, value_supervision_policy=supervision)
    search = _Search(source)
    calls = []
    dump = observations._CODEC.dump_state_ref

    def count(state: Any) -> object:
        calls.append(state.moves)
        return dump(state)

    monkeypatch.setattr(observations._CODEC, "dump_state_ref", count)

    def extract(native: bool) -> tuple[Any, dict[str, Any]]:
        population = observations.NativeObservations(search, window=2)
        supplied = (
            population
            if native
            else SimpleNamespace(
                root_node_id=population.root_node_id,
                metadata=population.metadata,
                nodes=population,
            )
        )
        stream = compact_dataset.compact_dataset_stream(
            supplied,
            args,
            1,
            load_contract=population.contract,
            provenance=source.provenance,
            load_selected=population.selected,
            validate_source=population.validate,
            creation_generation=source.creation_generations.__getitem__,
        )
        return tuple(stream.rows), stream.metadata

    expected = extract(False)
    assert len(calls) == len(source.snapshot.nodes) + len(expected[0])
    calls.clear()
    actual = extract(True)
    assert actual == expected
    assert len(calls) == len(actual[0])
    for label, (rows, metadata) in (("old", expected), ("new", actual)):
        save_morpion_supervised_rows_streaming(
            rows=rows, metadata=metadata, path=tmp_path / f"{label}.jsonl"
        )
    assert (tmp_path / "old.jsonl").read_bytes() == (
        tmp_path / "new.jsonl"
    ).read_bytes()
    if supervision is not None:
        for row in actual[0]:
            assert row.metadata[f"{SUPERVISION_KEY}_evidence"][
                "state_reference_sha256"
            ] == state_reference_digest(row.state_ref_payload)


@pytest.mark.fast
@pytest.mark.parametrize("damage", ["geometry", "value", "topology"])
def test_native_population_rejects_malformed_unselected_nodes(
    tmp_path: Path, damage: str
) -> None:
    """Filtering must not bypass geometry, scalar certificate or DAG validation."""
    from chipiron.environments.morpion.bootstrap.closed_scientific_snapshot import (
        load_closed_scientific_snapshot,
    )

    source = load_closed_scientific_snapshot(closed(tmp_path / "source"))
    search = _Search(source)
    if damage == "geometry":
        search.rows[3]["physical_state"]["points"].pop()
    elif damage == "value":
        search.rows[3]["effective"]["score"] = -1
    else:
        search.rows[3]["incoming"] = []
    population = observations.NativeObservations(search)
    with pytest.raises(ValueError):
        compact_dataset.compact_dataset_stream(
            population,
            _args(tmp_path, min_depth=10),
            1,
            load_contract=population.contract,
            provenance=source.provenance,
            load_selected=population.selected,
            validate_source=population.validate,
        )


@pytest.mark.fast
def test_native_reference_facts_reject_stale_source_and_selected_substitution(
    tmp_path: Path,
) -> None:
    """Reference facts bind the original physical frame and actual encoded anchor."""
    from chipiron.environments.morpion.bootstrap.closed_scientific_snapshot import (
        load_closed_scientific_snapshot,
    )

    source = load_closed_scientific_snapshot(closed(tmp_path / "source"))
    search = _Search(source)
    population = observations.NativeObservations(search)
    next(population.population_nodes())
    search.revision += 1
    with pytest.raises(ValueError, match="source changed"):
        population.reference_facts("0")
    population = observations.NativeObservations(search)

    def selected(ids: tuple[str, ...]) -> Any:
        for node in population.selected(ids):
            assert population.reference_facts(
                node.node_id
            ).anchor_sha256 == state_reference_digest(node.state_ref_payload)
            yield replace(node, state_ref_payload=(0, ()))

    with pytest.raises(ValueError, match="association changed"):
        compact_dataset.compact_dataset_stream(
            population,
            _args(tmp_path),
            1,
            load_contract=population.contract,
            provenance=source.provenance,
            load_selected=selected,
            validate_source=population.validate,
            creation_generation=source.creation_generations.__getitem__,
        )
