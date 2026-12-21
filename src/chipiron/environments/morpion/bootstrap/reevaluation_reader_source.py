"""Select a disposable reader-cache key without loading a model or a tree."""

import json
import sys
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterator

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


if __name__ == "__main__":
    print(reader_source(Path(sys.argv[1])))
