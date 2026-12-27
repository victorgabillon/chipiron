"""Source-owned sampled rows for the existing Dataset and Training consumers.

Growth owns coherent population/origin authentication. C's live_source.read_source
owns admission. These helpers prepare or verify the actual compact input bytes;
they never discover a source, grant a worker lease or substitute recovery roots.
"""

import copy
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Any

from chipiron.environments.morpion.learning.mixed_source import (
    LIVE_CONTEXT_FIELDS,
    LIVE_SOURCE_CONTRACT,
    SOURCE_POLICY,
    MixedDatasetSource,
    validate_live_source_context,
    validate_source_policy,
)
from chipiron.environments.morpion.learning.tree_to_dataset import (
    iter_morpion_supervised_rows_from_path,
    load_morpion_supervised_rows_metadata,
    save_morpion_supervised_rows_streaming,
)

from .compact_dataset import compact_dataset_stream
from .continuous_contract import Ref
from .continuous_publication import reference
from .derived.provenance import inside
from .generation_publication_io import require
from .prepared_dataset_recipe import dataset_options
from .sharded_training_v2_contract import MIXED_SOURCE_CONTRACT

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Mapping
    from pathlib import Path

    from anemone.training_export import TrainingNodeSnapshot

    from chipiron.environments.morpion.learning.tree_to_dataset import (
        TrainingTreeSource,
    )

    from .bootstrap_args import MorpionBootstrapArgs
    from .bootstrap_paths import MorpionBootstrapPaths
    from .continuous_contract import Source
    from .prediction_lineage import PredictionOrigin
    from .run_state import MorpionBootstrapRunState


INPUT_NAME = "dataset_rows"


def prepare_native_dataset_input(
    paths: MorpionBootstrapPaths,
    args: MorpionBootstrapArgs,
    runner: Any,
    context: dict[str, Any],
    target: Path,
    *,
    nodes: tuple[Any, ...] | None = None,
) -> Ref:
    """Stream actual owned native nodes through the existing compact sampler.

    Keep references to native nodes only. State payloads are reconstructed one at
    a time, then only the selected cohort is written; no full snapshot is built.
    The caller holds exclusive tree ownership through preparation and acceptance.
    """
    from anemone.node_evaluation.common.value_snapshot import NodeTargetSource

    from .sharded_training_v2 import _value_contract

    runtime = runner.scientific_runtime()
    tracker = runner.prediction_origins()
    require(tracker is not None and tracker.valid, "Missing observed native origins.")
    assert tracker is not None
    native_nodes = tuple(runner.iter_scientific_nodes()) if nodes is None else nodes
    by_id = {str(node.id): node for node in native_nodes}
    require(len(by_id) == len(native_nodes), "Duplicate native node identity.")
    revision = tracker.revision
    scope_generation = tracker.generation

    def stable() -> None:
        require(
            runner.scientific_runtime() is runtime
            and tracker.valid
            and tracker.revision == revision
            and tracker.generation == scope_generation
            and runner.current_tree_size() == len(native_nodes),
            "Native source mutated during consumer preparation.",
        )

    def snapshot(key: str) -> Any:
        return runner.training_node_snapshot(by_id[key])

    class Nodes:
        """Sized lazy projection required by the existing Dataset protocol."""

        def __len__(self) -> int:
            return len(native_nodes)

        def __iter__(self) -> Any:
            return (snapshot(str(node.id)) for node in native_nodes)

    @dataclass(frozen=True)
    class Population:
        """Existing Dataset population interface backed by the owned live graph."""

        root_node_id: str
        nodes: Nodes
        metadata: dict[str, Any]

    mixed = live_dataset_source(
        context,
        args,
        current_origins=tracker.current,
        origins=tuple(
            sorted(
                set(tracker.current.values()),
                key=lambda origin: (
                    origin.kind,
                    origin.evidence_sha256,
                    origin.evaluator_sha256,
                ),
            )
        ),
        creation_generations=tracker.creation,
    )
    return prepare_dataset_input(
        paths,
        args,
        Population(str(runtime.tree.root_node.id), Nodes(), {}),
        mixed,
        target,
        load_contract=lambda key: _value_contract(
            by_id[key], snapshot(key), NodeTargetSource.TREE_VALUE
        ),
        load_selected=lambda keys: (snapshot(key) for key in keys),
        validate_source=stable,
    )


def live_dataset_source(
    context: dict[str, Any],
    args: MorpionBootstrapArgs,
    *,
    current_origins: Mapping[str, PredictionOrigin],
    origins: tuple[PredictionOrigin, ...],
    creation_generations: Mapping[str, int],
) -> MixedDatasetSource:
    """Interpret the owner's observed origins without inventing write evidence.

    Call only while Growth holds its coherent source scope and after its existing
    actual-write validator. Supplied origins are not authenticated by this helper.
    """
    validate_live_source_context(context)
    indices = {origin: index for index, origin in enumerate(origins)}
    require(len(indices) == len(origins), "Duplicate observed prediction origin.")
    counts = [0] * len(origins)
    for key, origin in current_origins.items():
        require(
            key in creation_generations and origin in indices,
            "Observed origin lacks a source node or interned event.",
        )
        counts[indices[origin]] += 1
    provenance = {
        "source_format_kind": LIVE_SOURCE_CONTRACT,
        "source_format_version": 1,
        "scientific_contract": MIXED_SOURCE_CONTRACT,
        "source_policy": SOURCE_POLICY,
        "source_generation": context["generation"],
        "source_context": copy.deepcopy(context),
        "extraction_options": copy.deepcopy(dataset_options(args)),
        "prediction_origins": [asdict(origin) for origin in origins],
        "direct_origin_counts": counts,
    }
    validate_source_policy(provenance)
    return MixedDatasetSource(
        provenance, dict(current_origins), origins, dict(creation_generations)
    )


def prepare_dataset_input(
    paths: MorpionBootstrapPaths,
    args: MorpionBootstrapArgs,
    source: TrainingTreeSource,
    mixed: MixedDatasetSource,
    target: Path,
    *,
    load_contract: Callable[[str], Mapping[str, Any]],
    load_selected: Callable[[tuple[str, ...]], Iterable[TrainingNodeSnapshot]],
    validate_source: Callable[[], None],
) -> Ref:
    """Freeze one bounded cohort using the existing policies and atomic writer.

    The caller supplies an attempt-owned path and its existing output budget
    scope. The returned Ref is unaccepted until C admits its actual descriptor.
    """
    provenance = mixed.provenance
    require(
        provenance.get("source_format_kind") == LIVE_SOURCE_CONTRACT
        and provenance.get("extraction_options") == dataset_options(args),
        "Live source extraction recipe changed.",
    )
    target = paths.work_dir / paths.relative_to_work_dir(target)
    inside(paths.work_dir, paths.relative_to_work_dir(target.parent))
    temporary = target.with_suffix(target.suffix + ".tmp")
    require(
        not target.exists()
        and not target.is_symlink()
        and not temporary.exists()
        and not temporary.is_symlink(),
        "Live input cannot replace an existing artifact.",
    )
    stream = compact_dataset_stream(
        source,
        args,
        provenance["source_generation"],
        load_contract=load_contract,
        provenance=provenance,
        load_selected=load_selected,
        validate_source=validate_source,
        creation_generation=mixed.creation_generations.__getitem__,
        mixed_source=mixed,
    )
    save_morpion_supervised_rows_streaming(
        rows=stream.rows, metadata=stream.metadata, path=target
    )
    validate_source()
    return reference(paths, target)


def descriptor_dataset_input(
    paths: MorpionBootstrapPaths,
    descriptor: Mapping[str, Any],
    options: Mapping[str, Any],
) -> Path:
    """Verify rows against an ALREADY AUTHENTICATED live_source descriptor.

    This is a domain validator, not admission. Normal callers use
    accepted_dataset_input below, which requires C's exact accepted Source.
    """
    context = {key: descriptor[key] for key in LIVE_CONTEXT_FIELDS}
    validate_live_source_context(context)
    ref = Ref.from_metadata(descriptor["inputs"][INPUT_NAME])
    path = inside(paths.work_dir, ref.path)
    require(reference(paths, path) == ref, "Live Dataset input bytes changed.")
    metadata = load_morpion_supervised_rows_metadata(path)
    provenance = metadata.get("scientific_source_provenance", {})
    require(
        validate_source_policy(metadata)
        and provenance.get("source_format_kind") == LIVE_SOURCE_CONTRACT
        and provenance.get("source_context") == context
        and provenance.get("extraction_options") == options,
        "Live Dataset input contradicts its admitted source or recipe.",
    )
    receipt = metadata["canonical_sampling"]
    expected_ids = tuple(item["node_id"] for item in receipt["positions"])
    selected: list[str] = []
    for row in iter_morpion_supervised_rows_from_path(path):
        require(
            len(selected) < options["max_rows"],
            "Live Dataset exceeds its admitted cap.",
        )
        selected.append(row.node_id)
    ids = tuple(selected)
    require(
        ids == expected_ids
        and len(set(ids)) == len(ids)
        and len(ids) == metadata["num_rows"] == receipt["realized_total"]
        and len(ids) <= options["max_rows"]
        and metadata["bootstrap_generation"] == context["generation"],
        "Live Dataset selected inventory changed.",
    )
    require(reference(paths, path) == ref, "Live Dataset input changed while reading.")
    return path


def accepted_dataset_input(
    paths: MorpionBootstrapPaths,
    state: MorpionBootstrapRunState,
    source: Source,
    options: Mapping[str, Any],
) -> Path:
    """Use C's exact accepted source; no directory discovery or durable fallback."""
    return _accepted_input(paths, state, source, options)[0]


def _accepted_input(
    paths: MorpionBootstrapPaths,
    state: MorpionBootstrapRunState,
    source: Source,
    options: Mapping[str, Any],
) -> tuple[Path, Ref]:
    from .live_source import input_reference, read_source

    descriptor = read_source(paths, state, source)
    ref = input_reference(paths, state, source, INPUT_NAME)
    require(ref is not None, "Live Dataset input has not been prepared by Growth.")
    assert ref is not None
    descriptor = {
        **descriptor,
        "inputs": {**descriptor["inputs"], INPUT_NAME: ref.to_metadata()},
    }
    path = descriptor_dataset_input(paths, descriptor, options)
    return path, Ref.from_metadata(descriptor["inputs"][INPUT_NAME])


def authenticate_dataset_rows(
    paths: MorpionBootstrapPaths,
    state: MorpionBootstrapRunState,
    source: Source,
    rows: Path,
    options: Mapping[str, Any],
) -> None:
    """Training authenticates the complete source-owned rows, values and origins.

    Dataset may copy those bytes to its normal output path. It may not substitute
    a new label, state, origin, sample, metadata field or self-authored source proof.
    """
    _, expected = _accepted_input(paths, state, source, options)
    actual = reference(paths, rows)
    require(
        (actual.sha256, actual.bytes) == (expected.sha256, expected.bytes),
        "Dataset rows differ from their authenticated live source.",
    )
