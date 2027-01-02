"""One coherent scalar population, with full references loaded only for output.

This is preparation, never source authority. The caller owns a frozen source and
supplies its ordinary identity guard and authenticated value/origin context.
No native graph or complete collection of state payloads is retained here.
"""

import copy
from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

from anemone.checkpoints import checkpoint_payload_to_jsonable
from anemone.training_export import TrainingTreeSnapshot

from chipiron.bootstrap.observation import observed
from chipiron.environments.morpion.learning.state_identity import canonical_key
from chipiron.environments.morpion.learning.target_confidence import (
    finalize_confidence_metadata,
)
from chipiron.environments.morpion.learning.tree_to_dataset import (
    TrainingNodes,
    morpion_supervised_rows_metadata_from_training_snapshot,
    training_node_to_morpion_supervised_row,
)
from chipiron.environments.morpion.learning.value_supervision import (
    SUPERVISION_KEY,
    state_reference_digest,
    supervision_metadata,
)

from .cycle_dataset import MorpionSupervisedRowsStream, full_dataset_confidence
from .dataset_family_targets import build_dataset_family_target_context
from .dataset_sampling import sample_dataset
from .generation_publication_io import object_digest, require
from .sharded_training_v2 import _snapshot_dict, _validate_topology, _validate_update
from .value_supervision import build_supervision_evidence, supervision_evidence_summary

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator

    from anemone.training_export import TrainingNodeSnapshot

    from chipiron.environments.morpion.learning import MorpionSupervisedRow
    from chipiron.environments.morpion.learning.mixed_source import MixedDatasetSource
    from chipiron.environments.morpion.learning.tree_to_dataset import (
        TrainingTreeSource,
    )

    from .bootstrap_args import MorpionBootstrapArgs
    from .runtime.observations import PopulationFacts


@dataclass(frozen=True)
class _CaptureSource:
    root_node_id: str | None
    nodes: TrainingNodes
    metadata: Mapping[str, Any]


@runtime_checkable
class DeferredPopulation(Protocol):
    """Backend-independent reached-state facts let complete analysis defer replay anchors."""

    def population_nodes(self) -> Iterator[TrainingNodeSnapshot]:
        """Yield every scalar node in the existing depth/creation export order."""
        ...

    def reference_facts(self, key: str) -> PopulationFacts:
        """Return the current source-fenced physical/canonical association."""
        ...


@observed("dataset.population_sampling")
def compact_dataset_stream(
    source: TrainingTreeSource,
    args: MorpionBootstrapArgs,
    generation: int,
    *,
    load_contract: Callable[[str], Mapping[str, Any]],
    provenance: Mapping[str, Any],
    load_selected: Callable[[tuple[str, ...]], Iterable[TrainingNodeSnapshot]],
    validate_source: Callable[[], None],
    creation_generation: Callable[[str], int] | None = None,
    mixed_source: MixedDatasetSource | None = None,
) -> MorpionSupervisedRowsStream:
    """Reuse native policies after one full-node pass over an authenticated source.

    Compact nodes/rows contain no state references. Canonical identities and
    absolute-move/reference facts are captured while the full row is present.
    The selected loader is rechecked against that capture before output escapes.
    Population preparation preserves all-node validation before any filtering.
    """
    require(args.dataset_sampling_policy is not None, "Compact input needs sampling")
    require(args.max_rows is not None, "Compact input needs a bounded cohort")
    require(
        args.dataset_confidence_policy == "selected_value_v2",
        "Compact input requires authenticated scientific values",
    )
    validate_source()
    deferred_population = source if isinstance(source, DeferredPopulation) else None
    contracts: dict[str, Mapping[str, Any]] = {}
    confidence = full_dataset_confidence(args, contracts, provenance, mixed_source)
    assert confidence is not None
    confidence.require_generation(generation)
    nodes: list[TrainingNodeSnapshot] = []
    captured_nodes: dict[str, TrainingNodeSnapshot] = {}
    rows: dict[str, MorpionSupervisedRow] = {}
    row_metadata: dict[str, str] = {}
    identities: dict[str, str] = {}
    references: dict[str, tuple[int, str | None]] = {}
    physical_associations: dict[str, str] = {}

    def raw_row(node: TrainingNodeSnapshot) -> MorpionSupervisedRow | None:
        return training_node_to_morpion_supervised_row(
            node,
            require_exact_or_terminal=args.require_exact_or_terminal,
            min_depth=args.min_depth,
            min_visit_count=args.min_visit_count,
            use_backed_up_value=args.use_backed_up_value,
            dataset_target_source=args.dataset_target_source,
            confidence=confidence,
            _validated_state_ref_normalizer=checkpoint_payload_to_jsonable,
            _allow_missing_state_ref=deferred_population is not None,
        )

    def compact_row(row: MorpionSupervisedRow) -> MorpionSupervisedRow:
        # Arbitrary exported metadata may be large. Keep only the existing policy
        # inputs; the exact original metadata is checked when a row is selected.
        confidence_fields = dict(row.metadata["target_confidence"])
        confidence_fields["source_value_contract"] = contracts[row.node_id]
        return replace(
            row,
            state_ref_payload=None,
            metadata={
                "target_source": row.metadata["target_source"],
                "target_confidence": confidence_fields,
            },
        )

    class CaptureNodes:
        """Feed the existing extraction-statistics pass while capturing scalars."""

        def __len__(self) -> int:
            return len(source.nodes)

        def __iter__(self) -> Iterator[TrainingNodeSnapshot]:
            require(not nodes, "Population capture cannot be repeated")
            population = (
                source.nodes
                if deferred_population is None
                else deferred_population.population_nodes()
            )
            for order, node in enumerate(population):
                require(node.node_id not in contracts, "Duplicate population node")
                contracts[node.node_id] = copy.deepcopy(
                    dict(load_contract(node.node_id))
                )
                update = _snapshot_dict(replace(node, state_ref_payload=None))
                del update["state_ref_payload"]
                _validate_update(
                    dict(
                        update,
                        order_index=order,
                        value_contract=contracts[node.node_id],
                    )
                )
                if deferred_population is None:
                    payload = node.state_ref_payload
                    require(
                        isinstance(payload, (tuple, list))
                        and len(payload) == 2
                        and isinstance(payload[1], (tuple, list)),
                        "Expected authenticated compact state reference",
                    )
                    assert isinstance(payload, (tuple, list))
                    identities[node.node_id] = canonical_key(payload)
                    references[node.node_id] = (
                        len(payload[1]),
                        state_reference_digest(payload),
                    )
                else:
                    require(
                        node.state_ref_payload is None,
                        "Deferred population must not manufacture replay anchors",
                    )
                    facts = deferred_population.reference_facts(node.node_id)
                    require(
                        isinstance(facts.played_moves, int)
                        and not isinstance(facts.played_moves, bool)
                        and facts.played_moves >= 0
                        and len(facts.canonical_identity) == 64
                        and len(facts.physical_sha256) == 64,
                        "Malformed deferred population reference facts",
                    )
                    identities[node.node_id] = facts.canonical_identity
                    references[node.node_id] = facts.played_moves, None
                    physical_associations[node.node_id] = facts.physical_sha256
                scalar = replace(node, state_ref_payload=None, metadata={})
                nodes.append(scalar)
                captured_nodes[node.node_id] = scalar
                row = raw_row(node)
                if row is not None:
                    rows[node.node_id] = compact_row(row)
                    row_metadata[node.node_id] = object_digest(row.metadata)
                yield node

    metadata = morpion_supervised_rows_metadata_from_training_snapshot(
        _CaptureSource(source.root_node_id, CaptureNodes(), source.metadata),
        require_exact_or_terminal=args.require_exact_or_terminal,
        min_depth=args.min_depth,
        min_visit_count=args.min_visit_count,
        max_rows=None,
        use_backed_up_value=args.use_backed_up_value,
        dataset_target_source=args.dataset_target_source,
        metadata={"bootstrap_generation": generation},
        confidence=confidence,
        _allow_missing_state_ref=deferred_population is not None,
    )
    require(len(nodes) == len(source.nodes), "Incomplete population capture")
    require(source.root_node_id in contracts, "Population root is absent")
    _validate_topology({
        n.node_id: (list(n.parent_ids), list(n.child_ids)) for n in nodes
    })
    validate_source()
    compact = TrainingTreeSnapshot(source.root_node_id, tuple(nodes))
    evidence = None
    if args.value_supervision_policy is not None:
        evidence = build_supervision_evidence(
            compact, contracts.__getitem__, _captured_references=references
        )
        metadata["supervision_evidence_summary"] = supervision_evidence_summary(
            evidence
        )
    metadata.update(supervision_metadata(args.value_supervision_policy))
    family = build_dataset_family_target_context(
        snapshot=compact,
        family_target_policy=args.dataset_family_target_policy,
        family_prediction_blend=args.dataset_family_prediction_blend,
        use_backed_up_value=args.use_backed_up_value,
        dataset_target_source=args.dataset_target_source,
        confidence=confidence,
    )

    def adjusted(row: MorpionSupervisedRow) -> MorpionSupervisedRow:
        result = family.adjust_row(row)
        if evidence is not None:
            item = dict(evidence[row.node_id])
            if (
                item["state_reference_sha256"] is None
                and row.state_ref_payload is not None
            ):
                item["state_reference_sha256"] = state_reference_digest(
                    row.state_ref_payload
                )
            result = replace(
                result,
                metadata={
                    **result.metadata,
                    **supervision_metadata(args.value_supervision_policy),
                    f"{SUPERVISION_KEY}_evidence": item,
                },
            )
        return result

    def population() -> Iterable[MorpionSupervisedRow]:
        # Sampling reads family-adjusted certainty, depth and identity only.
        # Keep full-population evidence above and annotate every selected row.
        return (family.adjust_row(row) for row in rows.values())

    metadata.update(
        family.summary_for_rows(family.adjust_row(row) for row in rows.values())
    )
    finalize_confidence_metadata(metadata)

    def selected(ids: tuple[str, ...]) -> Iterable[MorpionSupervisedRow]:
        # Preserve the loader's ordered request while checking membership once
        # per returned row, without scanning that request for every row.
        requested = set(ids)
        loaded: set[str] = set()
        for node in load_selected(ids):
            require(
                node.node_id in requested and node.node_id not in loaded,
                "Invalid selected inventory",
            )
            loaded.add(node.node_id)
            require(
                node.state_ref_payload is not None, "Missing selected state reference"
            )
            require(
                replace(node, state_ref_payload=None, metadata={})
                == captured_nodes[node.node_id],
                "Selected scalar or topology changed",
            )
            require(
                dict(load_contract(node.node_id)) == contracts[node.node_id],
                "Selected source values changed",
            )
            if deferred_population is None:
                require(
                    state_reference_digest(node.state_ref_payload)
                    == references[node.node_id][1],
                    "Selected state association changed",
                )
            else:
                facts = deferred_population.reference_facts(node.node_id)
                require(
                    facts.physical_sha256 == physical_associations[node.node_id]
                    and facts.played_moves == references[node.node_id][0]
                    and facts.canonical_identity == identities[node.node_id]
                    and canonical_key(node.state_ref_payload)
                    == facts.canonical_identity
                    and facts.anchor_sha256 is not None
                    and state_reference_digest(node.state_ref_payload)
                    == facts.anchor_sha256,
                    "Selected physical state association changed",
                )
            row = raw_row(node)
            require(
                row is not None
                and compact_row(row) == rows[node.node_id]
                and object_digest(row.metadata) == row_metadata[node.node_id],
                "Selected row changed after population capture",
            )
            assert row is not None
            yield adjusted(row)
        require(loaded == requested, "Incomplete selected inventory")
        validate_source()

    assert args.max_rows is not None and args.dataset_sampling_policy is not None
    selected_rows, metadata = sample_dataset(
        population,
        metadata,
        policy=args.dataset_sampling_policy,
        generation=generation,
        budget=args.max_rows,
        fraction=args.validation_fraction,
        split_seed=args.validation_seed,
        creation_generation=creation_generation,
        selected_rows=selected,
        canonical_identity=lambda row: identities[row.node_id],
    )

    def verified() -> Iterable[MorpionSupervisedRow]:
        yield from selected_rows
        validate_source()

    return MorpionSupervisedRowsStream(rows=verified(), metadata=metadata)
