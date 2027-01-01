"""Select a disposable reader-cache key without loading a model or a tree."""

import json
import math
import os
import sqlite3
import sys
import tempfile
import uuid
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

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
        self.live_view: _LiveNodeIndex | None = None
        self.live_key: tuple[Path, Ref, Path] | None = None
        self.produced = False

    def close(self) -> None:
        """Release the source pin before retiring this process's private cache."""
        view, self.view = self.view, None
        live_view, self.live_view = self.live_view, None
        self.key = None
        self.live_key = None
        try:
            if view is not None:
                view.close()
        finally:
            if live_view is not None:
                live_view.close()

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

    def acquire_live(
        self, paths: MorpionBootstrapPaths, path: Path, ref: Ref, cache_dir: Path
    ) -> _LiveNodeIndex:
        """Retain only this source's private, non-recoverable offset index."""
        key = (path.resolve(), ref, cache_dir.resolve())
        if key != self.live_key:
            self.close()
        if self.live_view is None:
            self.live_view = _LiveNodeIndex(paths, path, cache_dir)
            self.live_key = key
        return self.live_view


_SESSION: ContextVar[ReevaluationReaderSession | None] = ContextVar(
    "reevaluation_reader_session", default=None
)


def active_reader_session() -> ReevaluationReaderSession | None:
    """Return only this dispatcher's process-local reader lifetime."""
    return _SESSION.get()


@contextmanager
def activate_reader_session(session: ReevaluationReaderSession) -> Iterator[None]:
    """Activate an independently owned reader only for its caller's bounded scope."""
    token = _SESSION.set(session)
    try:
        yield
    finally:
        _SESSION.reset(token)


@contextmanager
def persistent_reevaluation_reader() -> Iterator[ReevaluationReaderSession]:
    """Release retained resources on normal shutdown, signals and job failures."""
    session = ReevaluationReaderSession()
    token = _SESSION.set(session)
    try:
        yield session
    except BaseException as exc:
        # Cleanup failure must not mask the original exception, including signals.
        try:
            session.close()
        except BaseException as cleanup:  # pylint: disable=broad-exception-caught
            exc.add_note(f"Reevaluation reader cleanup failed: {cleanup!r}")
        raise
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


def _scan_live_window(
    path: Path,
    start_cursor: str | None,
    maximum: int,
    connection: sqlite3.Connection | None = None,
) -> tuple[tuple[TrainingNodeSnapshot, ...], str | None, bool]:
    """Validate every row, optionally recording offsets in a private cold build."""
    from .generation_publication_io import require

    selected: list[TrainingNodeSnapshot] = []
    continuation = None
    previous = None
    found_start = start_cursor is None
    count = 0
    with path.open(encoding="utf-8") as source:
        header_line = source.readline()
        if not header_line:
            raise StopIteration
        header = json.loads(header_line)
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
        while True:
            position = source.tell() if connection is not None else None
            line = source.readline()
            if not line:
                break
            value = json.loads(line)
            require(isinstance(value, dict), "Malformed live Reevaluation input row.")
            node = _live_node(value)
            require(
                previous is None or previous < node.node_id,
                "Live Reevaluation inventory is not unique lexical order.",
            )
            previous = node.node_id
            count += 1
            if connection is not None:
                # TextIO cookies preserve universal-newline/UTF-8 semantics and
                # can exceed SQLite's signed 64-bit integer range.
                connection.execute(
                    "INSERT INTO updates VALUES (?, ?)",
                    (node.node_id.encode("utf-8", "surrogatepass"), str(position)),
                )
            found_start = found_start or node.node_id == start_cursor
            if start_cursor is None or node.node_id >= start_cursor:
                if len(selected) < maximum:
                    selected.append(node)
                elif continuation is None:
                    continuation = node.node_id
    require(count == header["node_count"], "Incomplete live Reevaluation inventory.")
    require(found_start, "Finite Reevaluation cursor is absent from its inventory.")
    return tuple(selected), continuation, continuation is None


class _LiveNodeIndex:
    """Session-owned offsets, authenticated by a complete scan of the exact source.

    Never open a previous process's cache as evidence. Cold independent consumers
    keep the scan; only an existing retained reader pays for and reuses an index.
    The source is still fully hashed before and after each window by the caller.
    """

    def __init__(
        self, paths: MorpionBootstrapPaths, path: Path, cache_dir: Path
    ) -> None:
        """Delay all cache work until a retained reader's first requested window."""
        self.paths = paths
        self.path = path
        self.cache_dir = cache_dir
        self.index_path: Path | None = None
        self._created_identity: tuple[int, int] | None = None
        self._connection: sqlite3.Connection | None = None
        self._stamp: tuple[int, int, int, int, int] | None = None
        self._data_version: tuple[Any, ...] | None = None
        self._disabled = False

    def _index_stamp(self) -> tuple[int, int, int, int, int]:
        assert self.index_path is not None
        stat = self.index_path.stat()
        return (
            stat.st_dev,
            stat.st_ino,
            stat.st_size,
            stat.st_mtime_ns,
            stat.st_ctime_ns,
        )

    def validate_reuse(self) -> None:
        """Refuse replaced or modified offsets, just like the retained reader."""
        from .generation_publication_io import require

        if self._disabled:
            return
        assert self._connection is not None
        require(
            self._index_stamp() == self._stamp
            and self._connection.execute("PRAGMA data_version").fetchone()
            == self._data_version,
            "Authenticated live reader index changed during reuse.",
        )

    def _capacity(self, state: MorpionBootstrapRunState) -> int:
        """Limit optional offsets within existing scratch, workspace and reservations."""
        import shutil

        from .pipeline_memory import managed_temporary_directory

        # A compact index never needs an unbounded allocation merely because the
        # library caller has no managed policy. Oversized indexes use the scan.
        maximum = max(64 * 1024, self.path.stat().st_size)
        if managed_temporary_directory() is None:
            return maximum
        # Runtime-only policy imports: callers finish initialization before builds.
        from . import continuous_publication  # pylint: disable=cyclic-import
        from .config import load_bootstrap_config  # pylint: disable=cyclic-import
        from .continuous_resources import (  # pylint: disable=cyclic-import
            COMMIT_HEADROOM,
            logical_bytes,
            outstanding,
        )
        from .learning_policy import policy_from_metadata  # pylint: disable=cyclic-import
        from .pipeline_memory import native_scratch_root

        policy = policy_from_metadata(
            load_bootstrap_config(self.paths.bootstrap_config_path).metadata
        )
        assert policy is not None  # require_reader_disk_headroom already checked it
        output, scratch = (
            outstanding(self.paths, state)
            if continuous_publication.enabled(state)
            else (0, 0)
        )
        return max(
            0,
            min(
                maximum,
                policy.max_scratch_mb * 2**20
                - logical_bytes(native_scratch_root(self.paths.work_dir))
                - scratch,
                policy.max_workspace_mb * 2**20
                - logical_bytes(self.paths.work_dir)
                - output
                - scratch
                - COMMIT_HEADROOM,
                shutil.disk_usage(self.paths.work_dir).free
                - policy.min_free_disk_mb * 2**20
                - output
                - scratch
                - COMMIT_HEADROOM,
            ),
        )

    def _build(
        self,
        state: MorpionBootstrapRunState,
        start_cursor: str | None,
        maximum: int,
    ) -> tuple[tuple[TrainingNodeSnapshot, ...], str | None, bool]:
        from chipiron.utils.path_runtime import assert_test_output_path

        # Runtime-only admission edge; no resource module is loaded at import time.
        from .continuous_resources import (  # pylint: disable=cyclic-import
            AdmissionDeferredError,
            require_reader_disk_headroom,
        )
        from .generation_publication_io import require
        from .sharded_training_reader import _configure_connection

        directory = self.cache_dir.resolve()
        require(
            directory != self.path.parent and self.path.parent not in directory.parents,
            "Live reader cache must be outside the source input directory.",
        )
        assert_test_output_path(directory)
        try:
            require_reader_disk_headroom(state=state)
        except AdmissionDeferredError:
            self._disabled = True
            return _scan_live_window(self.path, start_cursor, maximum)
        byte_limit = self._capacity(state)
        if byte_limit < 4 * 4096:
            self._disabled = True
            return _scan_live_window(self.path, start_cursor, maximum)
        directory.mkdir(parents=True, exist_ok=True)
        descriptor, name = tempfile.mkstemp(
            prefix="live-reevaluation-", suffix=".sqlite3", dir=directory
        )
        self.index_path = Path(name)
        created = os.fstat(descriptor)
        self._created_identity = (created.st_dev, created.st_ino)
        try:
            connection = sqlite3.connect(self.index_path)
            try:
                require(
                    self._index_stamp()[:2] == (created.st_dev, created.st_ino),
                    "Live reader index replaced during construction.",
                )
                _configure_connection(connection)
                connection.execute("PRAGMA journal_mode=OFF")
                connection.execute("PRAGMA synchronous=OFF")
                connection.execute("PRAGMA page_size=4096")
                # Main + TEMP page ceilings fit the one capacity. No journal,
                # TEMP table or sorting operation is needed by these PK queries.
                connection.execute("PRAGMA temp.journal_mode=OFF")
                connection.execute("PRAGMA temp.max_page_count=1")
                connection.execute(f"PRAGMA max_page_count={byte_limit // 4096 - 1}")
                # UTF-8 surrogate-pass order includes escaped lone surrogates;
                # the index retains no payloads or additional semantic authority.
                connection.execute(
                    "CREATE TABLE updates (node_id BLOB PRIMARY KEY, position TEXT NOT NULL)"
                )
                result = _scan_live_window(self.path, start_cursor, maximum, connection)
                connection.commit()
                require(
                    connection.execute("PRAGMA integrity_check").fetchone() == ("ok",),
                    "Live reader index validation failed.",
                )
                self._stamp = self._index_stamp()
                require(
                    self._stamp[:2] == (created.st_dev, created.st_ino),
                    "Live reader index replaced during construction.",
                )
            except BaseException as exc:
                try:
                    connection.close()
                except BaseException as cleanup:  # pylint: disable=broad-exception-caught
                    exc.add_note(f"Live index connection cleanup failed: {cleanup!r}")
                raise
            connection.close()
            require(
                self._index_stamp() == self._stamp,
                "Live reader index changed before reopening.",
            )
            self._connection = sqlite3.connect(
                f"{self.index_path.as_uri()}?mode=ro", uri=True
            )
            _configure_connection(self._connection)
            self._connection.execute("PRAGMA temp.journal_mode=OFF")
            self._connection.execute("PRAGMA temp.max_page_count=1")
            require(
                self._index_stamp() == self._stamp,
                "Live reader index changed while reopening.",
            )
            self._data_version = self._connection.execute(
                "PRAGMA data_version"
            ).fetchone()
            return result
        finally:
            os.close(descriptor)

    def window(
        self,
        state: MorpionBootstrapRunState,
        start_cursor: str | None,
        maximum: int,
    ) -> tuple[tuple[TrainingNodeSnapshot, ...], str | None, bool]:
        """Decode only requested rows after the complete first validation."""
        from .generation_publication_io import require
        from .sharded_training_reader import _select_finite_node_window

        if self._disabled:
            return _scan_live_window(self.path, start_cursor, maximum)
        if self._connection is None:
            try:
                return self._build(state, start_cursor, maximum)
            except sqlite3.OperationalError as exc:
                if getattr(exc, "sqlite_errorcode", None) != sqlite3.SQLITE_FULL:
                    raise
                try:
                    self.close()
                except BaseException as cleanup:  # pylint: disable=broad-exception-caught
                    exc.add_note(f"Live index capacity cleanup failed: {cleanup!r}")
                    raise exc from cleanup
                self._disabled = True
                return _scan_live_window(self.path, start_cursor, maximum)
        self.validate_reuse()
        if start_cursor is not None and not isinstance(
            cast("object", start_cursor), str
        ):
            return _scan_live_window(self.path, start_cursor, maximum)
        keys, continuation, finished = _select_finite_node_window(
            self._connection,
            None
            if start_cursor is None
            else start_cursor.encode("utf-8", "surrogatepass"),
            min(maximum, 2**63 - 2),
            absent_message="Finite Reevaluation cursor is absent from its inventory.",
        )
        selected: list[TrainingNodeSnapshot] = []
        with self.path.open(encoding="utf-8") as source:
            for key in keys:
                row = self._connection.execute(
                    "SELECT position FROM updates WHERE node_id=?", (key,)
                ).fetchone()
                assert row is not None
                source.seek(int(row[0]))
                value = json.loads(source.readline())
                require(
                    isinstance(value, dict), "Malformed live Reevaluation input row."
                )
                node = _live_node(value)
                require(
                    node.node_id.encode("utf-8", "surrogatepass") == key,
                    "Live reader offset differs from its inventory.",
                )
                selected.append(node)
        return (
            tuple(selected),
            None
            if continuation is None
            else continuation.decode("utf-8", "surrogatepass"),
            finished,
        )

    def _discard_owned_index(self) -> None:
        """Preserve an unexpected replacement when refusing an invalid cache."""
        if self.index_path is None:
            return
        try:
            current = self.index_path.lstat()
        except FileNotFoundError:
            return
        if (current.st_dev, current.st_ino) == self._created_identity:
            self.index_path.unlink(missing_ok=True)

    def close(self) -> None:
        """Release and discard this lifetime's disposable offsets, even on failure."""
        connection, self._connection = self._connection, None
        try:
            if connection is not None:
                connection.close()
        except BaseException as exc:
            try:
                self._discard_owned_index()
            except BaseException as cleanup:  # pylint: disable=broad-exception-caught
                exc.add_note(f"Live index file cleanup failed: {cleanup!r}")
            raise
        self._discard_owned_index()


def live_node_window(
    paths: MorpionBootstrapPaths,
    state: MorpionBootstrapRunState,
    generation: int,
    start_cursor: str | None,
    maximum: int,
) -> tuple[tuple[TrainingNodeSnapshot, ...], str | None, bool]:
    """Authenticate the entire source; retain offsets only in an existing session."""
    from .continuous_contract import Source
    from .derived.provenance import inside
    from .generation_publication_io import require
    from .live_source import file_reference, input_reference, record_at
    from .pipeline_memory import reader_cache_directory

    session = active_reader_session()
    try:
        require(
            isinstance(maximum, int) and not isinstance(maximum, bool) and maximum > 0,
            "Invalid live Reevaluation capacity.",
        )
        record = record_at(state, generation)
        ref = input_reference(
            paths, state, Source.from_metadata(record["source"]), LIVE_INPUT
        )
        require(
            ref is not None, "Live Reevaluation input has not been prepared by Growth."
        )
        assert ref is not None
        path = inside(paths.work_dir, ref.path)
        require(
            file_reference(paths, path) == ref, "Live Reevaluation input bytes changed."
        )
        view = None
        if session is None:
            result = _scan_live_window(path, start_cursor, maximum)
        else:
            directory = reader_cache_directory(work_dir=paths.work_dir)
            assert directory is not None
            view = session.acquire_live(paths, path, ref, directory)
            result = view.window(state, start_cursor, maximum)
        require(
            file_reference(paths, path) == ref,
            "Live Reevaluation input changed while reading.",
        )
        if view is not None:
            view.validate_reuse()
    except BaseException as exc:
        if session is not None:
            try:
                session.close()
            except BaseException as cleanup:  # pylint: disable=broad-exception-caught
                exc.add_note(f"Live reader cleanup failed: {cleanup!r}")
        raise
    return result


if __name__ == "__main__":
    print(reader_source(Path(sys.argv[1])))
