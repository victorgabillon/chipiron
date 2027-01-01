"""Retained live offsets preserve the independently authenticated scan contract."""

import json
import os
import sqlite3
from dataclasses import replace
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest

from chipiron.environments.morpion.bootstrap import live_source, live_state
from chipiron.environments.morpion.bootstrap import reevaluation_reader_source as reader
from chipiron.environments.morpion.bootstrap.pipeline_artifacts import (
    reevaluation_cursor_to_dict,
)
from chipiron.environments.morpion.bootstrap.pipeline_memory import (
    reader_cache_directory,
    reader_cache_scope,
)
from chipiron.environments.morpion.bootstrap.reevaluation_transaction import (
    TRANSACTION_KEY,
    proposal_patch,
    source_identity,
    validate_proposal,
)
from tests.environments.test_morpion_live_reevaluation import _proposal
from tests.environments.test_morpion_live_reevaluation import compact as compact

if TYPE_CHECKING:
    from pathlib import Path


def _accepted(f: Any, ref: Any) -> Any:
    """Use the existing synthetic accepted-source fixture, never a cache authority."""
    record = live_source.prepare_source(
        f.paths,
        replace(f.state, generation=0),
        incarnation="fixture",
        producer={
            "revision": "fixture",
            "config_sha256": "b" * 64,
            "evaluator": "a" * 64,
        },
        model=f.model,
        inputs={reader.LIVE_INPUT: ref},
        cycle=1,
        incumbent_epoch=0,
    )
    state = replace(
        f.state,
        metadata={
            **f.state.metadata,
            live_state.KEY: {**f.state.metadata[live_state.KEY], "sources": [record]},
        },
    )
    return SimpleNamespace(**{**vars(f), "state": state, "ref": ref})


def _bytes(f: Any, data: bytes) -> Any:
    """Authenticate deliberately supplied fixture bytes, including malformed tails."""
    path = f.paths.work_dir / f.ref.path
    path.write_bytes(data)
    return _accepted(f, live_source.file_reference(f.paths, path))


def _window(f: Any, start: str | None = None, maximum: int = 2) -> Any:
    return reader.live_node_window(f.paths, f.state, 1, start, maximum)


def _count_rows(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    calls: list[str] = []
    original = reader._live_node

    def counted(value: dict[str, Any]) -> Any:
        calls.append(value["node_id"])
        return original(value)

    monkeypatch.setattr(reader, "_live_node", counted)
    return calls


@pytest.mark.parametrize("newline", [b"\n", b"\r\n", b"\r"])
@pytest.mark.parametrize("raw_utf8", [False, True])
def test_exact_unicode_newlines_cursors_and_bounded_warm_decodes(
    compact: Any, monkeypatch: pytest.MonkeyPatch, newline: bytes, raw_utf8: bool
) -> None:
    """Opaque cookies and BLOB keys retain Python ordering, including surrogates."""
    f = compact
    ids = sorted((
        "a",
        "a\x00",
        "node-10",
        "node-2",
        "é",
        "\ud800",
        "\udfff",
        "\ue000",
        "😀",
    ))
    nodes = tuple(
        replace(f.nodes[0], node_id=key, depth=i, state_ref_payload={"text": "é😀"})
        for i, key in enumerate(ids)
    )
    ref = reader.prepare_live_nodes(f.paths, iter(nodes), node_count=len(nodes))
    f = _accepted(f, ref)
    data = (f.paths.work_dir / ref.path).read_bytes()
    if raw_utf8:
        data = (
            data
            .replace(b"\\u00e9", "é".encode())
            .replace(b"\\ud83d\\ude00", "😀".encode())
            .removesuffix(b"\n")
        )
    f = _bytes(f, data.replace(b"\n", newline))
    requests = [(None, 2), *((key, 1) for key in ids), (None, len(ids) + 2)]
    expected = [_window(f, start, maximum) for start, maximum in requests]
    calls = _count_rows(monkeypatch)
    hashes = []
    reference = live_source.file_reference

    def counted_reference(paths: Any, path: Path) -> Any:
        if path == f.paths.work_dir / f.ref.path:
            hashes.append(path)
        return reference(paths, path)

    monkeypatch.setattr(live_source, "file_reference", counted_reference)
    with reader.persistent_reevaluation_reader() as session:
        for index, ((start, maximum), wanted) in enumerate(
            zip(requests, expected, strict=True)
        ):
            calls.clear()
            assert _window(f, start, maximum) == wanted
            assert len(calls) == (len(ids) if index == 0 else len(wanted[0]))
        assert len(hashes) == 3 * len(requests)  # all source bytes, including the tail
        view = session.live_view
        assert view is not None and view.index_path is not None
        assert view.index_path.parent == reader_cache_directory(
            work_dir=f.paths.work_dir
        )
        connection = sqlite3.connect(view.index_path)
        try:
            positions = connection.execute(
                "SELECT position, typeof(position) FROM updates"
            ).fetchall()
        finally:
            connection.close()
        assert all(kind == "text" for _, kind in positions)
        if newline == b"\r":
            assert any(int(position) > 2**63 for position, _ in positions)
        index_path = view.index_path
        assert not session.produced
    assert not index_path.exists() and session.live_view is None
    assert reader.active_reader_session() is None


@pytest.mark.parametrize(
    "damage", ["depth", "terminal", "payload", "order", "count", "json", "row"]
)
def test_cold_refuses_authenticated_malformed_tail_and_removes_partial_index(
    compact: Any, damage: str
) -> None:
    """A small requested prefix cannot hide any invalid row from the first scan."""
    f = compact
    lines = (f.paths.work_dir / f.ref.path).read_bytes().splitlines()
    last = json.loads(lines[-1])
    if damage == "depth":
        last["depth"] = True
    elif damage == "terminal":
        last["terminal_value"] = "4"
    elif damage == "payload":
        last.update(is_terminal=False, terminal_value=None, state_ref_payload=None)
    elif damage == "order":
        last["node_id"] = "node-0"
    elif damage == "count":
        lines[0] = b'{"schema_version":1,"node_count":5}'
    lines[-1] = json.dumps(last).encode()
    if damage == "json":
        lines[-1] = b"{"
    elif damage == "row":
        lines[-1] = b"[]"
    f = _bytes(f, b"\n".join(lines) + b"\n")
    with pytest.raises(ValueError) as cold:
        _window(f, maximum=1)
    with reader.persistent_reevaluation_reader() as session:
        with pytest.raises(type(cold.value)) as indexed:
            _window(f, maximum=1)
        assert str(indexed.value) == str(cold.value)
        assert session.live_view is None
    directory = reader_cache_directory(work_dir=f.paths.work_dir)
    assert directory is not None and not list(directory.glob("live-reevaluation-*"))


@pytest.mark.parametrize("retained", [False, True])
def test_complete_source_hash_rejects_warm_out_of_window_change(
    compact: Any, retained: bool
) -> None:
    """Restoring size/mtime cannot authenticate changed nonselected bytes."""
    f = compact
    with reader.persistent_reevaluation_reader() as session:
        _window(f, maximum=1)
        if not retained:
            session.close()
        path = f.paths.work_dir / f.ref.path
        stamp = path.stat()
        path.write_bytes(path.read_bytes().replace(b'"depth":3', b'"depth":9'))
        os.utime(path, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
        with pytest.raises(ValueError, match="input bytes changed"):
            _window(f, maximum=1)
        assert session.live_view is None


@pytest.mark.parametrize("damage", ["edit", "replace", "delete"])
def test_index_change_refuses_and_next_call_rebuilds(
    compact: Any, monkeypatch: pytest.MonkeyPatch, damage: str
) -> None:
    """Offsets are lifetime evidence, never authority loaded from an old file."""
    f = compact
    expected = _window(f)
    calls = _count_rows(monkeypatch)
    with reader.persistent_reevaluation_reader() as session:
        assert _window(f) == expected
        view = session.live_view
        assert view is not None and view.index_path is not None
        path = view.index_path
        stamp = path.stat()
        if damage == "edit":
            connection = sqlite3.connect(path)
            try:
                connection.execute(
                    "UPDATE updates SET position='0' WHERE node_id=?", (b"node-3",)
                )
                connection.commit()
            finally:
                connection.close()
            os.utime(path, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
        elif damage == "replace":
            replacement = path.with_suffix(".replacement")
            replacement.write_bytes(path.read_bytes())
            replacement.replace(path)
        else:
            path.unlink()
        with pytest.raises((ValueError, FileNotFoundError)):
            _window(f)
        assert session.live_view is None
        assert path.exists() == (damage == "replace")
        calls.clear()
        assert _window(f) == expected and len(calls) == len(f.nodes)
        assert session.live_view is not None and session.live_view.index_path != path


def test_interrupted_build_has_no_reusable_partial_and_cold_call_writes_no_index(
    compact: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Leave unrelated interrupted files intact and never reuse their contents."""
    f = compact
    directory = reader_cache_directory(work_dir=f.paths.work_dir)
    assert directory is not None
    expected = _window(f)
    assert not directory.exists()
    directory.mkdir(parents=True)
    abandoned = directory / "live-reevaluation-abandoned.sqlite3"
    abandoned.write_bytes(b"interrupted process")
    original = reader._live_node
    calls = 0

    def interrupted(value: dict[str, Any]) -> Any:
        nonlocal calls
        calls += 1
        if calls == 3:
            message = "interrupted index build"
            raise OSError(message)
        return original(value)

    with reader.persistent_reevaluation_reader() as session:
        with monkeypatch.context() as patch:
            patch.setattr(reader, "_live_node", interrupted)
            with pytest.raises(OSError, match="interrupted"):
                _window(f)
        assert session.live_view is None
        assert sorted(directory.iterdir()) == [abandoned]
        assert _window(f) == expected
    assert sorted(directory.iterdir()) == [abandoned]
    assert abandoned.read_bytes() == b"interrupted process"


@pytest.mark.parametrize("damage", ["source", "index"])
def test_post_read_fences_reject_mutation_during_selected_decode(
    compact: Any, monkeypatch: pytest.MonkeyPatch, damage: str
) -> None:
    """Authenticate source and offset identity again after selected row decoding."""
    f = compact
    original = reader._live_node
    with reader.persistent_reevaluation_reader() as session:
        _window(f)
        view = session.live_view
        assert view is not None and view.index_path is not None

        def mutate(value: dict[str, Any]) -> Any:
            result = original(value)
            path = (
                f.paths.work_dir / f.ref.path if damage == "source" else view.index_path
            )
            assert path is not None
            path.touch()
            if damage == "source":
                path.write_bytes(path.read_bytes().replace(b'"depth":3', b'"depth":9'))
            return result

        monkeypatch.setattr(reader, "_live_node", mutate)
        with pytest.raises(ValueError, match="changed"):
            _window(f, maximum=1)
        assert session.live_view is None


def test_source_and_scope_rotation_close_old_index(compact: Any) -> None:
    """Keep at most one source and authorized scratch scope in a retained session."""
    f = compact
    with reader.persistent_reevaluation_reader() as session:
        _window(f)
        old = session.live_view
        assert old is not None and old.index_path is not None
        nodes = (replace(f.nodes[0], depth=8), *f.nodes[1:])
        ref = reader.prepare_live_nodes(f.paths, iter(nodes), node_count=len(nodes))
        f = _accepted(f, ref)
        assert _window(f)[0][0].depth == 8
        assert session.live_view is not old and not old.index_path.exists()
        previous = session.live_view
        assert previous is not None and previous.index_path is not None
        directory = f.paths.work_dir / "explicit-reader-scope"
        with reader_cache_scope(directory):
            assert _window(f)[0][0].depth == 8
        assert not previous.index_path.exists()
        assert session.live_view is not None
        assert session.live_view.index_path is not None
        assert session.live_view.index_path.parent == directory


def test_new_accepted_bytes_at_same_path_require_complete_validation(
    compact: Any,
) -> None:
    """An updated Ref cannot inherit proof of the previous out-of-window tail."""
    f = compact
    with reader.persistent_reevaluation_reader() as session:
        _window(f, maximum=1)
        old = session.live_view
        assert old is not None and old.index_path is not None
        data = (f.paths.work_dir / f.ref.path).read_bytes()
        f = _bytes(f, data.replace(b'"terminal_value":4.0', b'"terminal_value":true'))
        with pytest.raises(ValueError, match="terminal"):
            _window(f, maximum=1)
        assert session.live_view is None and not old.index_path.exists()


@pytest.mark.parametrize("boundary", ["construction", "writer_close", "reader_open"])
def test_replacement_during_build_or_reopen_cannot_become_trusted(
    compact: Any, monkeypatch: pytest.MonkeyPatch, boundary: str
) -> None:
    """The validated write connection cannot authenticate a replacement inode."""
    from pathlib import Path

    f = compact
    connect = sqlite3.connect
    decode = reader._live_node
    replaced = []

    def replace_index(path: Path) -> None:
        replacement = path.with_suffix(".substitute")
        replacement.write_bytes(path.read_bytes())
        replacement.replace(path)
        replaced.append(path)

    class Writer:
        def __init__(self, connection: Any, path: Path) -> None:
            self.connection, self.path = connection, path

        def __getattr__(self, name: str) -> Any:
            return getattr(self.connection, name)

        def close(self) -> None:
            self.connection.close()
            if boundary == "writer_close" and not replaced:
                replace_index(self.path)

    def opened(path: Any, **kwargs: Any) -> Any:
        connection = connect(path, **kwargs)
        if kwargs.get("uri"):
            if boundary == "reader_open" and not replaced:
                view = reader.active_reader_session().live_view
                assert view is not None and view.index_path is not None
                replace_index(view.index_path)
            return connection
        return Writer(connection, Path(path))

    def decoded(value: dict[str, Any]) -> Any:
        result = decode(value)
        if boundary == "construction" and not replaced:
            session = reader.active_reader_session()
            assert session is not None and session.live_view is not None
            assert session.live_view.index_path is not None
            replace_index(session.live_view.index_path)
        return result

    monkeypatch.setattr(sqlite3, "connect", opened)
    monkeypatch.setattr(reader, "_live_node", decoded)
    with reader.persistent_reevaluation_reader() as session:
        with pytest.raises(ValueError, match=r"index (replaced|changed)"):
            _window(f)
        assert replaced and session.live_view is None
    assert replaced[0].exists()  # Refuse the replacement without deleting evidence.


def test_source_failure_survives_cleanup_failure(
    compact: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An unlink failure is evidence, never a replacement for the first refusal."""
    from pathlib import Path

    original = Path.unlink

    def refuse(_value: Any) -> Any:
        message = "original source failure"
        raise ValueError(message)

    def unlink(path: Path, **kwargs: Any) -> Any:
        if path.name.startswith("live-reevaluation-"):
            message = "cache cleanup failure"
            raise OSError(message)
        return original(path, **kwargs)

    monkeypatch.setattr(reader, "_live_node", refuse)
    monkeypatch.setattr(Path, "unlink", unlink)
    with reader.persistent_reevaluation_reader() as session:
        with pytest.raises(ValueError, match="original source failure") as failure:
            _window(compact)
        assert session.live_view is None
    assert "cache cleanup failure" in " ".join(failure.value.__notes__)


@pytest.mark.parametrize("capacity", [0, 4 * 4096])
def test_optional_index_capacity_falls_back_once_and_preserves_output(
    compact: Any, monkeypatch: pytest.MonkeyPatch, capacity: int
) -> None:
    """A genuine SQLite page limit cannot cause repeated doomed builds or omissions."""
    f = compact
    nodes = tuple(
        replace(f.nodes[0], node_id=f"node-{i:04d}-" + "x" * 512, depth=i)
        for i in range(64)
    )
    ref = reader.prepare_live_nodes(f.paths, iter(nodes), node_count=len(nodes))
    f = _accepted(f, ref)
    expected = _window(f)
    budgets = []

    def budget(_view: Any, state: Any) -> int:
        assert state is f.state
        budgets.append(capacity)
        return capacity

    monkeypatch.setattr(reader._LiveNodeIndex, "_capacity", budget)
    calls = _count_rows(monkeypatch)
    with reader.persistent_reevaluation_reader() as session:
        assert _window(f) == expected
        assert session.live_view is not None and session.live_view._disabled
        assert len(budgets) == 1
        calls.clear()
        assert _window(f) == expected and len(calls) == len(nodes)
        assert len(budgets) == 1
        directory = reader_cache_directory(work_dir=f.paths.work_dir)
        assert directory is not None
        assert not list(directory.glob("live-reevaluation-*"))


def test_capacity_fallback_does_not_hide_malformed_tail(
    compact: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The scan still refuses an invalid tail after the optional index fills."""
    f = compact
    nodes = tuple(
        replace(f.nodes[0], node_id=f"node-{i:04d}-" + "x" * 512, depth=i)
        for i in range(64)
    )
    ref = reader.prepare_live_nodes(f.paths, iter(nodes), node_count=len(nodes))
    f = _accepted(f, ref)
    data = (f.paths.work_dir / f.ref.path).read_bytes()
    f = _bytes(f, data.replace(b'"depth":63', b'"depth":true'))
    with pytest.raises(ValueError) as cold:
        _window(f)
    monkeypatch.setattr(reader._LiveNodeIndex, "_capacity", lambda *_: 4 * 4096)
    with reader.persistent_reevaluation_reader() as session:
        with pytest.raises(ValueError) as fallback:
            _window(f)
        assert session.live_view is None
    assert str(fallback.value) == str(cold.value)


@pytest.mark.parametrize("deferred", [True, False])
def test_only_resource_deferral_can_fall_back_before_build(
    compact: Any, monkeypatch: pytest.MonkeyPatch, deferred: bool
) -> None:
    """Resource backpressure can disable the cache; malformed authority cannot."""
    from chipiron.environments.morpion.bootstrap import continuous_resources

    expected = _window(compact)
    attempts = []

    def headroom(**_kwargs: Any) -> None:
        attempts.append(1)
        message = "resource deferral" if deferred else "malformed authority"
        if deferred:
            raise continuous_resources.AdmissionDeferredError(message)
        raise ValueError(message)

    monkeypatch.setattr(continuous_resources, "require_reader_disk_headroom", headroom)
    with reader.persistent_reevaluation_reader() as session:
        if deferred:
            assert _window(compact) == expected
            assert _window(compact) == expected
            assert attempts == [1]
            assert session.live_view is not None and session.live_view._disabled
        else:
            with pytest.raises(ValueError, match="malformed authority"):
                _window(compact)
            assert session.live_view is None


def test_capacity_counts_shared_scratch_and_outstanding_reservations(
    compact: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Existing files plus unmaterialized reservations can consume the whole cap."""
    from chipiron.environments.morpion.bootstrap import (
        config,
        continuous_publication,
        continuous_resources,
        learning_policy,
        pipeline_memory,
    )

    f = compact
    scratch = pipeline_memory.native_scratch_root(f.paths.work_dir)
    scratch.mkdir(parents=True)
    with (scratch / "other-owner").open("wb") as stream:
        stream.truncate(2**20 - 128 * 1024)
    monkeypatch.setattr(pipeline_memory, "managed_temporary_directory", lambda: scratch)
    monkeypatch.setattr(
        config, "load_bootstrap_config", lambda _: SimpleNamespace(metadata={})
    )
    monkeypatch.setattr(
        learning_policy,
        "policy_from_metadata",
        lambda _: SimpleNamespace(
            max_scratch_mb=1, max_workspace_mb=4, min_free_disk_mb=1
        ),
    )
    monkeypatch.setattr(continuous_publication, "enabled", lambda _: True)
    monkeypatch.setattr(continuous_resources, "outstanding", lambda *_: (0, 128 * 1024))
    view = reader._LiveNodeIndex(
        f.paths, f.paths.work_dir / f.ref.path, scratch / "readers"
    )
    assert view._capacity(f.state) == 0


def test_legacy_finite_selector_keeps_runtime_string_conversion() -> None:
    """The shared selector must not replace the legacy reader's str coercion."""
    from chipiron.environments.morpion.bootstrap.sharded_training_reader import (
        ShardedTrainingGenerationView,
    )

    connection = sqlite3.connect(":memory:")
    try:
        connection.execute("CREATE TABLE updates (node_id INTEGER PRIMARY KEY)")
        connection.executemany("INSERT INTO updates VALUES (?)", [(1,), (2,), (3,)])
        view = SimpleNamespace(_connection=connection)
        assert ShardedTrainingGenerationView.select_finite_node_window(
            view, None, 2
        ) == (("1", "2"), "3", False)
    finally:
        connection.close()


@pytest.mark.parametrize("cursor", [0, [], b"node-1"])
def test_malformed_cursor_keeps_original_runtime_refusal(
    compact: Any, cursor: Any
) -> None:
    """The typed cursor contract does not erase defensive runtime compatibility."""
    with pytest.raises(TypeError) as cold:
        _window(compact, cursor)
    with reader.persistent_reevaluation_reader():
        _window(compact)
        with pytest.raises(TypeError) as warm:
            _window(compact, cursor)
    assert str(warm.value) == str(cold.value)


def test_finite_cursor_refusal_is_identical_cold_and_warm(compact: Any) -> None:
    """An absent cursor retains the original refusal and never wraps or restarts."""
    with pytest.raises(ValueError) as cold:
        _window(compact, "missing")
    with reader.persistent_reevaluation_reader():
        _window(compact)
        with pytest.raises(ValueError) as warm:
            _window(compact, "missing")
    assert str(warm.value) == str(cold.value)


@pytest.mark.parametrize("count", [0, 1])
def test_empty_singleton_and_large_valid_capacity(compact: Any, count: int) -> None:
    """Positive capacities are Python integers; SQLite must not narrow that API."""
    f = compact
    ref = reader.prepare_live_nodes(f.paths, iter(f.nodes[:count]), node_count=count)
    f = _accepted(f, ref)
    expected = _window(f, maximum=2**80)
    with reader.persistent_reevaluation_reader():
        assert _window(f, maximum=2**80) == expected
        assert _window(f, maximum=2**80) == expected
    assert len(expected[0]) == count and expected[1:] == (None, True)


def test_producer_continuation_across_models_and_independent_acceptance(
    compact: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only selection is reused; current patch/model/cursor validation still runs."""
    f = compact
    calls = _count_rows(monkeypatch)
    with reader.persistent_reevaluation_reader() as session:
        first, cursor = _proposal(f, f.state)
        view = session.live_view
        state = replace(
            f.state,
            metadata={
                **f.state.metadata,
                TRANSACTION_KEY: {
                    **f.state.metadata[TRANSACTION_KEY],
                    "accepted_cursor": reevaluation_cursor_to_dict(cursor),
                },
            },
        )
        calls.clear()
        second, last = _proposal(f, state)
        assert session.live_view is view and len(calls) == 2
        changed_cursor = replace(
            last,
            evaluator_generation=1,
            evaluator_name="new",
            model_bundle_path="new-model",
        )
        second = proposal_patch(
            replace(
                second,
                evaluator_generation=1,
                evaluator_name="new",
                model_bundle_path="new-model",
            ),
            state.metadata[TRANSACTION_KEY],
            source_identity(state, 1),
            {
                "generation": 1,
                "name": "new",
                "path": "new-model",
                "sha256": "c" * 64,
            },
            changed_cursor,
        )
    calls.clear()
    validate_proposal(f.state, first, work_dir=f.paths.work_dir)
    validate_proposal(state, second, work_dir=f.paths.work_dir)
    assert len(calls) == 2 * len(f.nodes)
    assert changed_cursor.next_node_cursor is None
    assert changed_cursor.completed_full_pass_count == 1
    assert not f.paths.run_state_path.exists()


@pytest.mark.parametrize("backend", ["python", "native_contract"])
def test_real_projection_adapters_share_exact_cold_and_indexed_path(
    compact: Any, backend: str
) -> None:
    """Use production adapters and the existing native JSON fixture, not a bridge."""
    from chipiron.environments.morpion.bootstrap.runtime.observations import (
        NativeObservations,
        PythonObservations,
    )
    from tests.environments.test_morpion_closed_scientific_snapshot import closed
    from tests.environments.test_native_population_sampling import _Search
    from tests.environments.test_python_population_sampling import (
        PopulationRunner,
        population,
    )

    f = compact
    source: NativeObservations | PythonObservations
    if backend == "python":
        nodes = [
            SimpleNamespace(
                **vars(node),
                tree_depth=node.depth,
                is_over=node.tree_evaluation.is_terminal,
            )
            for node in population()
        ]
        source = PythonObservations(PopulationRunner(nodes))
    else:
        from chipiron.environments.morpion.bootstrap.closed_scientific_snapshot import (
            load_closed_scientific_snapshot,
        )

        source = NativeObservations(
            _Search(
                load_closed_scientific_snapshot(
                    closed(f.paths.work_dir / "native-source")
                )
            )
        )
    ordered = tuple(sorted(source.ids))
    ref = reader.prepare_live_nodes(
        f.paths, source.reevaluation(ordered), node_count=len(ordered)
    )
    source.validate()
    f = _accepted(f, ref)
    requests = [(None, 2), (ordered[-2], 2)]
    expected = [_window(f, *request) for request in requests]
    with reader.persistent_reevaluation_reader():
        assert [_window(f, *request) for request in requests] == expected
