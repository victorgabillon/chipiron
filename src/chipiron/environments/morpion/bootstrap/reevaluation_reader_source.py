"""Select a disposable reader-cache key without loading a model or a tree."""

import json
import math
import sys
import uuid
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator

    from anemone.training_export import TrainingNodeSnapshot

    from .bootstrap_paths import MorpionBootstrapPaths
    from .continuous_contract import Ref
    from .run_state import MorpionBootstrapRunState
    from .sharded_training_reader import ShardedTrainingGenerationView


class ReevaluationReaderSession:
    """Own one authenticated immutable reader for a supervised producer lifetime."""

    def __init__(self) -> None:
        """Start without any pinned source or published progress."""
        self.view: ShardedTrainingGenerationView | None = None
        self.key: tuple[Path, Path | None, bool, bool] | None = None
        self.produced = False

    def close(self) -> None:
        """Release the source pin before retiring this process's private cache."""
        view, self.view = self.view, None
        self.key = None
        if view is not None:
            view.close()

    def acquire(
        self,
        path: Path,
        cache_dir: str | Path | None,
        scientific: bool,
        closed: bool,
    ) -> ShardedTrainingGenerationView:
        """Reauthenticate source bytes and reject changed indexes on every reuse."""
        from .sharded_training_reader import ShardedTrainingGenerationView

        key = (
            path.resolve(),
            None if cache_dir is None else Path(cache_dir).resolve(),
            scientific,
            closed,
        )
        if key != self.key:
            self.close()
        if self.view is None:
            self.view = ShardedTrainingGenerationView(
                path,
                cache_dir=cache_dir,
                allow_scientific_v2=scientific,
                allow_closed_snapshot=closed,
            )
            self.key = key
        else:
            self.view.validate_reuse()
        return self.view


_SESSION: ContextVar[ReevaluationReaderSession | None] = ContextVar(
    "reevaluation_reader_session", default=None
)


def active_reader_session() -> ReevaluationReaderSession | None:
    """Return only this dispatcher's process-local reader lifetime."""
    return _SESSION.get()


@contextmanager
def persistent_reevaluation_reader() -> Iterator[ReevaluationReaderSession]:
    """Release retained resources on normal shutdown, signals and job failures."""
    session = ReevaluationReaderSession()
    token = _SESSION.set(session)
    try:
        yield session
    finally:
        _SESSION.reset(token)
        session.close()


@contextmanager
def reevaluation_reader(
    path: Path,
    *,
    cache_dir: str | Path | None,
    allow_scientific_v2: bool,
    allow_closed_snapshot: bool,
) -> Iterator[ShardedTrainingGenerationView]:
    """Borrow a pinned reader, or use the identical cold path without a session."""
    session = active_reader_session()
    owned = session is None
    if session is None:
        session = ReevaluationReaderSession()
    try:
        yield session.acquire(
            path, cache_dir, allow_scientific_v2, allow_closed_snapshot
        )
    except BaseException:
        session.close()
        raise
    finally:
        if owned:
            session.close()


def reader_source(work_dir: Path) -> str:
    """Follow the fixed sweep, not the independently advancing Growth head.

    This is only a cache hint. Native worker admission still authenticates and
    pins its own source. A concurrent acknowledgement may remove a queue file.
    """
    state = json.loads((work_dir / "run_state.json").read_text())
    metadata = state["metadata"]
    transaction = metadata.get("atomic_reevaluation", {})
    cursor = transaction.get("accepted_cursor")
    generation = None
    if (
        transaction.get("schema_version") == 3
        and cursor is not None
        and cursor["next_node_cursor"] is not None
    ):
        generation = cursor["tree_generation"]
    if generation is None and "reevaluation_queue_v1" in metadata:
        for path in sorted(
            (work_dir / "pipeline/reevaluation_queue_v1").glob("*.json")
        ):
            try:
                generation = json.loads(path.read_text())["tree_generation"]
            except FileNotFoundError:
                continue
            break
    if generation is not None:
        for record in metadata["durable_generation_publication_v1"]["generations"]:
            if record["generation"] == generation:
                return str(record["tree_snapshot_path"])
    return str(state["latest_tree_snapshot_path"])


LIVE_INPUT = "reevaluation_nodes"


def _live_node(value: dict[str, Any]) -> TrainingNodeSnapshot:
    """Decode only immutable inference inputs; no graph/value restoration."""
    from anemone.training_export import TrainingNodeSnapshot

    from .generation_publication_io import require

    require(
        set(value)
        == {"node_id", "depth", "is_terminal", "terminal_value", "state_ref_payload"}
        and isinstance(value["node_id"], str)
        and bool(value["node_id"])
        and isinstance(value["depth"], int)
        and not isinstance(value["depth"], bool)
        and value["depth"] >= 0
        and isinstance(value["is_terminal"], bool),
        "Malformed live Reevaluation node.",
    )
    terminal = value["terminal_value"]
    require(
        (
            isinstance(terminal, (int, float))
            and not isinstance(terminal, bool)
            and math.isfinite(terminal)
        )
        if value["is_terminal"]
        else terminal is None and value["state_ref_payload"] is not None,
        "Live Reevaluation terminal score or state is missing.",
    )
    return TrainingNodeSnapshot(
        node_id=value["node_id"],
        parent_ids=(),
        child_ids=(),
        depth=value["depth"],
        state_ref_payload=value["state_ref_payload"],
        direct_value_scalar=terminal,
        tree_value_scalar=None,
        effective_value_scalar=None,
        effective_value_source="live_reevaluation_input",
        target_value_scalar=None,
        is_terminal=value["is_terminal"],
        is_exact=value["is_terminal"],
        backed_up_value_scalar=terminal,
    )


def prepare_live_nodes(
    paths: MorpionBootstrapPaths,
    nodes: Iterable[TrainingNodeSnapshot],
    *,
    node_count: int,
) -> Ref:
    """Freeze Growth's exact lexical inventory as compact streamed inference rows.

    This is unaccepted input until Growth attaches its Ref to a logical Source.
    No topology, mutable nonterminal value or checkpoint identity is written.
    """
    from chipiron.utils.bounded_output import output_file

    from .derived.provenance import inside
    from .generation_publication_io import require, sync_artifact
    from .live_source import file_reference

    require(
        isinstance(node_count, int)
        and not isinstance(node_count, bool)
        and node_count >= 0,
        "Invalid live inventory size.",
    )
    path = paths.pipeline_dir / "live_reevaluation_inputs" / f"{uuid.uuid4().hex}.jsonl"
    require(
        not path.exists()
        and not any(part.is_symlink() for part in (path, *path.parents)),
        "Unsafe or occupied live inventory output.",
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    inside(paths.work_dir, path.parent.relative_to(paths.work_dir).as_posix())
    previous = None
    count = 0
    with output_file(path) as output:
        output.write(json.dumps({"schema_version": 1, "node_count": node_count}) + "\n")
        for node in nodes:
            value = {
                "node_id": node.node_id,
                "depth": node.depth,
                "is_terminal": node.is_terminal,
                "terminal_value": (
                    node.backed_up_value_scalar
                    if node.backed_up_value_scalar is not None
                    else node.direct_value_scalar
                )
                if node.is_terminal
                else None,
                "state_ref_payload": node.state_ref_payload,
            }
            _live_node(value)
            require(
                previous is None or previous < node.node_id,
                "Live Reevaluation inventory is not unique lexical order.",
            )
            output.write(
                json.dumps(value, separators=(",", ":"), allow_nan=False) + "\n"
            )
            previous = node.node_id
            count += 1
    require(count == node_count, "Incomplete live Reevaluation inventory.")
    sync_artifact(path, paths.work_dir)
    return file_reference(paths, path)


def live_node_window(
    paths: MorpionBootstrapPaths,
    state: MorpionBootstrapRunState,
    generation: int,
    start_cursor: str | None,
    maximum: int,
) -> tuple[tuple[TrainingNodeSnapshot, ...], str | None, bool]:
    """Read the same finite lexical prefix with bounded resident selected payloads."""
    from .continuous_contract import Source
    from .derived.provenance import inside
    from .generation_publication_io import require
    from .live_source import file_reference, input_reference, record_at

    require(
        isinstance(maximum, int) and not isinstance(maximum, bool) and maximum > 0,
        "Invalid live Reevaluation capacity.",
    )
    record = record_at(state, generation)
    ref = input_reference(
        paths, state, Source.from_metadata(record["source"]), LIVE_INPUT
    )
    require(ref is not None, "Live Reevaluation input has not been prepared by Growth.")
    assert ref is not None
    path = inside(paths.work_dir, ref.path)
    require(
        file_reference(paths, path) == ref, "Live Reevaluation input bytes changed."
    )
    selected: list[TrainingNodeSnapshot] = []
    continuation = None
    previous = None
    found_start = start_cursor is None
    count = 0
    with path.open(encoding="utf-8") as source:
        header = json.loads(next(source))
        require(
            isinstance(header, dict)
            and set(header) == {"schema_version", "node_count"}
            and isinstance(header["schema_version"], int)
            and not isinstance(header["schema_version"], bool)
            and header["schema_version"] == 1
            and isinstance(header["node_count"], int)
            and not isinstance(header["node_count"], bool)
            and header["node_count"] >= 0,
            "Malformed live Reevaluation inventory header.",
        )
        for line in source:
            value = json.loads(line)
            require(isinstance(value, dict), "Malformed live Reevaluation input row.")
            node = _live_node(value)
            require(
                previous is None or previous < node.node_id,
                "Live Reevaluation inventory is not unique lexical order.",
            )
            previous = node.node_id
            count += 1
            found_start = found_start or node.node_id == start_cursor
            if start_cursor is None or node.node_id >= start_cursor:
                if len(selected) < maximum:
                    selected.append(node)
                elif continuation is None:
                    continuation = node.node_id
    require(count == header["node_count"], "Incomplete live Reevaluation inventory.")
    require(found_start, "Finite Reevaluation cursor is absent from its inventory.")
    require(
        file_reference(paths, path) == ref,
        "Live Reevaluation input changed while reading.",
    )
    return tuple(selected), continuation, continuation is None


if __name__ == "__main__":
    print(reader_source(Path(sys.argv[1])))
