"""Growth owns independent offsets; immutable inputs remain fully authenticated."""

import os
import weakref
from dataclasses import replace
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest

from chipiron.environments.morpion.bootstrap import (
    live_growth,
    live_source,
    live_state,
    reevaluation_queue,
)
from chipiron.environments.morpion.bootstrap import reevaluation_reader_source as reader
from chipiron.environments.morpion.bootstrap.continuous_contract import Source
from chipiron.environments.morpion.bootstrap.generation_publication_io import (
    growth_receipt_ownership,
)
from tests.environments.test_morpion_live_reader_index import (
    _accepted,
    _count_rows,
    _window,
)
from tests.environments.test_morpion_live_reevaluation import _proposal
from tests.environments.test_morpion_live_reevaluation import compact as compact
from tests.environments.test_morpion_live_runtime_owner import admit, complete_cut
from tests.environments.test_morpion_live_runtime_owner import context as context

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path


class _Graph:
    """Weak-referenceable identity only; no simulated graph computations."""


@pytest.fixture
def owned(context: Any) -> Iterator[Any]:
    """Reuse actual owner admission/cut fixtures and an explicitly opaque runtime."""
    c = context
    c.graph = _Graph()
    c.runner.scientific_runtime = lambda: c.graph
    try:
        yield c
    finally:
        c.owner._dispose()


def _begin(c: Any, job: str = "reader") -> Any:
    """Enter the existing live owner's exact admitted-job boundary."""
    with growth_receipt_ownership(c.paths):
        admitted = admit(c, job)
        state = live_state.scientific_state(admitted)
        c.owner.begin_live_owned(
            c.paths, c.runner, state, job_id=job, revision=admitted["revision"]
        )
    return state


def _finish(c: Any, state: Any, job: str = "reader") -> None:
    """Finish an unchanged scientific job through its existing accepted authority."""
    with growth_receipt_ownership(c.paths):
        current = live_state.read_owned(c.paths, c.incarnation)
        accepted = live_state.accept_owned(
            c.paths,
            c.incarnation,
            "growth",
            c.workers["growth"],
            job,
            current["revision"],
            state,
        )
        c.owner.accept_live_owned(
            c.paths, c.runner, state, job_id=job, revision=accepted["revision"]
        )


def _assert_warm_pending(
    actual: Any, expected: Any, *, decodes: int, hashes: int, selected: int
) -> None:
    """Protect complete output and authentication before checking avoided work."""
    assert actual == expected, "Growth reader output changed"
    assert hashes == 3, "Growth reader authentication count changed"
    assert decodes <= selected, "Growth warm reader decoded beyond selected window"


def test_pending_promotion_and_validation_share_only_growth_reader(
    owned: Any, compact: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Real queue promotion and validation reuse offsets, never producer evidence."""
    c, f = owned, compact
    f.state = replace(
        f.state,
        metadata={
            **f.state.metadata,
            reevaluation_queue.KEY: reevaluation_queue.DEFAULT_POLICY,
        },
    )
    source = Source.from_metadata(live_source.record_at(f.state, 1)["source"])
    tracker = SimpleNamespace(live_applications={})
    applied: list[Any] = []

    def apply(**kwargs: Any) -> Any:
        assert not kwargs["delete_after_apply"]
        applied.append(kwargs["patch_snapshot"])
        return SimpleNamespace(num_rows=len(kwargs["patch_snapshot"].rows))

    monkeypatch.setattr(
        live_growth, "apply_pending_reevaluation_patch_to_runner", apply
    )
    with reader.persistent_reevaluation_reader() as producer:
        patch, _ = _proposal(f, f.state)
        assert reevaluation_queue.publish(f.paths, f.state, patch)
        producer.produced = True
        producer_view = producer.live_view
        assert producer_view is not None
        calls = _count_rows(monkeypatch)
        hashes: list[Path] = []
        reference = live_source.file_reference

        def counted(paths: Any, path: Path) -> Any:
            if path == f.paths.work_dir / f.ref.path:
                hashes.append(path)
            return reference(paths, path)

        monkeypatch.setattr(live_source, "file_reference", counted)
        before = c.paths.run_state_path.read_bytes()
        state = _begin(c)
        with growth_receipt_ownership(f.paths):
            result = live_growth._pending(
                f.paths,
                f.state,
                c.runner,
                tracker,
                f.model,
                c.incarnation,
                source,
                0.1,
                c.owner,
            )
        assert len(calls) == len(f.nodes) + len(patch.rows)
        assert len(hashes) == 6  # Three full hashes for each of the two validations.
        consumer = c.owner._reevaluation_reader
        assert consumer is not None and consumer is not producer
        assert consumer.live_view is not producer_view and not consumer.produced
        assert reader.active_reader_session() is producer and producer.produced
        pending, application, raw, cursor = result
        assert pending is not None and application is not None
        assert raw == f.paths.pipeline_reevaluation_patch_path.read_bytes()
        assert cursor == patch.metadata["atomic_reevaluation"]["next_cursor"]
        assert applied == [pending.patch]
        assert c.paths.run_state_path.read_bytes() == before
        _finish(c, state)
        calls.clear()
        hashes.clear()
        state = _begin(c, "next")
        with growth_receipt_ownership(f.paths):
            warm = live_growth._pending(
                f.paths,
                f.state,
                c.runner,
                tracker,
                f.model,
                c.incarnation,
                source,
                0.1,
                c.owner,
            )
        _assert_warm_pending(
            warm,
            result,
            decodes=len(calls),
            hashes=len(hashes),
            selected=len(patch.rows),
        )
        assert c.owner._reevaluation_reader is consumer
        assert reader.active_reader_session() is producer
        _finish(c, state, "next")

        # A realistic caller regression can preserve all scientific output while
        # discarding the retained reader at every window. Exercise the same real
        # pending path and require its ordinary work guard to detect that bypass.
        original_window = reader.live_node_window

        def cold_window(*args: Any, **kwargs: Any) -> Any:
            with reader.persistent_reevaluation_reader():
                return original_window(*args, **kwargs)

        calls.clear()
        hashes.clear()
        state = _begin(c, "bypassed")
        with monkeypatch.context() as bypass:
            bypass.setattr(reader, "live_node_window", cold_window)
            with growth_receipt_ownership(f.paths):
                cold = live_growth._pending(
                    f.paths,
                    f.state,
                    c.runner,
                    tracker,
                    f.model,
                    c.incarnation,
                    source,
                    0.1,
                    c.owner,
                )
        with pytest.raises(
            AssertionError, match="Growth warm reader decoded beyond selected window"
        ):
            _assert_warm_pending(
                cold,
                result,
                decodes=len(calls),
                hashes=len(hashes),
                selected=len(patch.rows),
            )
        assert c.owner._reevaluation_reader is consumer
        assert reader.active_reader_session() is producer and producer.produced
        assert c.paths.run_state_path.read_bytes() == before
        _finish(c, state, "bypassed")
    assert reader.active_reader_session() is None
    assert consumer.live_view is not None


@pytest.mark.parametrize("boundary", ["replacement", "disposal", "scope_exit"])
def test_runtime_reset_cannot_reuse_offsets_or_retain_old_graph(
    owned: Any, compact: Any, monkeypatch: pytest.MonkeyPatch, boundary: str
) -> None:
    """The same runner may replace its internal runtime; its old index is not proof."""
    c = owned
    _begin(c)
    calls = _count_rows(monkeypatch)
    with c.owner.reevaluation_reader_owned(c.runner, c.incarnation):
        expected = _window(compact)
    session = c.owner._reevaluation_reader
    index = session.live_view.index_path
    old_graph = weakref.ref(c.graph)
    calls.clear()
    if boundary == "scope_exit":
        with c.owner.reevaluation_reader_owned(c.runner, c.incarnation):
            assert _window(compact) == expected
            c.graph = _Graph()
        assert not index.exists()
    elif boundary == "disposal":
        c.owner._dispose()
        assert not index.exists() and c.owner._reevaluation_reader is None
        return
    else:
        c.graph = _Graph()
    assert old_graph() is None  # The owner stores no strong graph reference.
    calls.clear()
    with c.owner.reevaluation_reader_owned(c.runner, c.incarnation):
        assert _window(compact) == expected
    assert len(calls) == len(compact.nodes)
    assert not index.exists() and c.owner._reevaluation_reader is not session


@pytest.mark.parametrize("replaced", [False, True])
def test_periodic_cut_keeps_same_runtime_reader_but_pause_disposes(
    owned: Any, compact: Any, monkeypatch: pytest.MonkeyPatch, replaced: bool
) -> None:
    """Use actual complete-cut owner acknowledgements without restoring a graph."""
    c = owned
    state = _begin(c)
    with c.owner.reevaluation_reader_owned(c.runner, c.incarnation):
        expected = _window(compact)
    session = c.owner._reevaluation_reader
    index = session.live_view.index_path
    _finish(c, state)
    if replaced:
        c.graph = _Graph()
    with growth_receipt_ownership(c.paths):
        state, revision = complete_cut(c, "periodic")
        c.owner.accept_live_cut_owned(c.paths, c.runner, state, revision=revision)
    assert index.exists() is not replaced
    calls = _count_rows(monkeypatch)
    state = _begin(c, "after-cut")
    with c.owner.reevaluation_reader_owned(c.runner, c.incarnation):
        assert _window(compact) == expected
    assert len(calls) == (len(compact.nodes) if replaced else len(expected[0]))
    assert (c.owner._reevaluation_reader is session) is not replaced
    session = c.owner._reevaluation_reader
    index = session.live_view.index_path
    _finish(c, state, "after-cut")
    with growth_receipt_ownership(c.paths):
        state, revision = complete_cut(c, "pause")
        c.owner.release_live_owned(c.paths, c.runner, state, revision=revision)
    assert not index.exists() and session.live_view is None


@pytest.mark.parametrize("failure", ["body", "incarnation", "unadmitted", "source"])
def test_scope_refusal_clears_reader_and_preserves_outer_session(
    owned: Any, compact: Any, failure: str
) -> None:
    """No failure leaves reusable consumer evidence or changes producer progress."""
    c = owned
    state = _begin(c)
    with c.owner.reevaluation_reader_owned(c.runner, c.incarnation):
        _window(compact)
    session = c.owner._reevaluation_reader
    index = session.live_view.index_path
    if failure == "unadmitted":
        _finish(c, state)
    if failure == "source":
        path = compact.paths.work_dir / compact.ref.path
        stamp = path.stat()
        path.write_bytes(path.read_bytes().replace(b'"depth":3', b'"depth":9'))
        os.utime(path, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
    with reader.persistent_reevaluation_reader() as producer:
        producer.produced = True
        with (
            pytest.raises((ValueError, RuntimeError)),
            c.owner.reevaluation_reader_owned(
                c.runner, "replacement" if failure == "incarnation" else c.incarnation
            ),
        ):
            if failure == "body":
                raise RuntimeError("primary")
            _window(compact)
        assert reader.active_reader_session() is producer and producer.produced
    assert not index.exists() and c.owner._reevaluation_reader is None


def test_cleanup_failure_cannot_replace_primary_failure(
    owned: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An independent consumer cleanup preserves the original application failure."""
    c = owned
    _begin(c)
    primary = RuntimeError("application failed")
    with (
        pytest.raises(RuntimeError) as caught,
        c.owner.reevaluation_reader_owned(c.runner, c.incarnation),
    ):
        session = reader.active_reader_session()
        assert session is not None
        cleanup = OSError("cleanup failed")

        def fail() -> None:
            raise cleanup

        monkeypatch.setattr(session, "close", fail)
        raise primary
    assert caught.value is primary
    assert "cleanup failed" in " ".join(primary.__notes__)
    assert c.owner._reevaluation_reader is None
    assert reader.active_reader_session() is None


def test_owner_failure_disposes_reader_before_graph_and_pins(
    owned: Any, compact: Any
) -> None:
    """An authority failure cannot leave offsets available to an isolated restart."""
    from chipiron.environments.morpion.bootstrap.accepted_growth_runtime import (
        LiveGrowthRuntimeError,
    )

    c = owned
    state = _begin(c)
    with c.owner.reevaluation_reader_owned(c.runner, c.incarnation):
        _window(compact)
    session = c.owner._reevaluation_reader
    index = session.live_view.index_path
    _finish(c, state)
    c.paths.bootstrap_config_path.write_text('{"changed":true}')
    with pytest.raises(LiveGrowthRuntimeError):
        c.owner.select(c.paths)
    assert not index.exists() and c.owner._reevaluation_reader is None
    assert c.events == ["graph", "model", "source"]


def test_growth_source_and_cache_scope_rotate_only_disposable_offsets(
    owned: Any, compact: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The retained owner leaves exact Source/Ref/scratch invalidation to the reader."""
    from chipiron.environments.morpion.bootstrap.pipeline_memory import (
        reader_cache_scope,
    )

    c, f = owned, compact
    _begin(c)
    with c.owner.reevaluation_reader_owned(c.runner, c.incarnation):
        _window(f)
    session = c.owner._reevaluation_reader
    index = session.live_view.index_path
    nodes = (replace(f.nodes[0], depth=8), *f.nodes[1:])
    ref = reader.prepare_live_nodes(f.paths, iter(nodes), node_count=len(nodes))
    f = _accepted(f, ref)
    calls = _count_rows(monkeypatch)
    with c.owner.reevaluation_reader_owned(c.runner, c.incarnation):
        assert _window(f)[0][0].depth == 8
    assert len(calls) == len(nodes) and not index.exists()
    index = session.live_view.index_path
    calls.clear()
    with (
        reader_cache_scope(f.paths.work_dir / "growth-private-scratch"),
        c.owner.reevaluation_reader_owned(c.runner, c.incarnation),
    ):
        assert _window(f)[0][0].depth == 8
    assert len(calls) == len(nodes) and not index.exists()
    assert c.owner._reevaluation_reader is session and not session.produced


@pytest.mark.parametrize("backend", ["python", "native"])
def test_runner_accessors_and_projection_sources_share_retention_contract(
    owned: Any, compact: Any, monkeypatch: pytest.MonkeyPatch, backend: str
) -> None:
    """Production accessors/adapters, with existing fixture data and no compiled run."""
    from chipiron.environments.morpion.bootstrap.runtime.native_runner import (
        NativeMorpionSearchRunner,
    )
    from chipiron.environments.morpion.bootstrap.runtime.native_search import NativePeer
    from chipiron.environments.morpion.bootstrap.runtime.observations import (
        NativeObservations,
        PythonObservations,
    )
    from chipiron.environments.morpion.bootstrap.runtime.runner import (
        AnemoneMorpionSearchRunner,
    )
    from tests.environments.test_morpion_closed_scientific_snapshot import closed
    from tests.environments.test_native_population_sampling import _Search
    from tests.environments.test_python_population_sampling import (
        PopulationRunner,
        population,
    )

    c, f = owned, compact
    if backend == "python":
        adapter = object.__new__(AnemoneMorpionSearchRunner)
        adapter._runtime = _Graph()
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

        adapter = object.__new__(NativeMorpionSearchRunner)
        adapter._runtime = object.__new__(NativePeer)
        source = NativeObservations(
            _Search(
                load_closed_scientific_snapshot(
                    closed(f.paths.work_dir / "native-source")
                )
            )
        )
    c.runner.scientific_runtime = adapter.scientific_runtime
    ordered = tuple(sorted(source.ids))
    ref = reader.prepare_live_nodes(
        f.paths, source.reevaluation(ordered), node_count=len(ordered)
    )
    source.validate()
    f = _accepted(f, ref)
    expected = _window(f)
    _begin(c)
    calls = _count_rows(monkeypatch)
    for wanted in (len(ordered), len(expected[0])):
        calls.clear()
        with c.owner.reevaluation_reader_owned(c.runner, c.incarnation):
            assert _window(f) == expected
        assert len(calls) == wanted
    adapter._runtime = _Graph() if backend == "python" else object.__new__(NativePeer)
    calls.clear()
    with c.owner.reevaluation_reader_owned(c.runner, c.incarnation):
        assert _window(f) == expected
    assert len(calls) == len(ordered)


def test_nonweak_runtime_retains_only_one_boundary(owned: Any, compact: Any) -> None:
    """Unknown runtime identities can reuse within a call, never across replacements."""
    c = owned
    c.graph = object()
    _begin(c)
    with c.owner.reevaluation_reader_owned(c.runner, c.incarnation):
        assert _window(compact) == _window(compact)
        session = reader.active_reader_session()
        index = session.live_view.index_path
    assert not index.exists() and c.owner._reevaluation_reader is None
