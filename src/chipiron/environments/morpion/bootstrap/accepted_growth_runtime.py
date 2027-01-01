"""One supervised worker's accepted graph cache; durable state remains authority.

Like the existing persistent reevaluation reader, this scope owns resources, not
an alternative launcher or recovery protocol. Every job still authenticates its
source and acquires ordinary ownership before borrowing the graph.
"""

import gc
import logging
import sys
import time
from contextlib import ExitStack, contextmanager, nullcontext, suppress
from contextvars import ContextVar
from dataclasses import asdict, dataclass, replace
from typing import TYPE_CHECKING, Any
from weakref import ref

from chipiron.bootstrap.observation import observed, phase

from . import live_source, live_state
from .continuous_contract import Source
from .generation_publication_io import (
    PUBLICATION_KEY,
    GenerationPublicationError,
    capsule_lease,
    committed_evaluator,
    file_digest,
    growth_receipt_ownership,
    object_digest,
    read_object,
    require,
)
from .pipeline_memory import log_available_ram_guard
from .run_state import MorpionBootstrapRunState, load_bootstrap_run_state

if TYPE_CHECKING:
    from collections.abc import Iterator
    from weakref import ReferenceType

    from .bootstrap_paths import MorpionBootstrapPaths
    from .reevaluation_reader_source import ReevaluationReaderSession
    from .runtime.runner import AnemoneMorpionSearchRunner

LOGGER = logging.getLogger(__name__)


class LiveGrowthRuntimeError(RuntimeError):
    """The live graph lost authority; the whole incarnation must stop."""


@dataclass
class _LiveOwnership:
    incarnation: str
    identity: dict[str, Any]
    revision: int
    deadline: float | None = None
    source: Source | None = None
    model_sha256: str | None = None
    job_id: str | None = None
    captured: MorpionBootstrapRunState | None = None


class AcceptedGrowthRuntime:
    """Retain one accepted graph and its donors; borrow only under current authority."""

    def __init__(self) -> None:
        """Start cold; only a successful durable acceptance can populate the cache."""
        self.runner: AnemoneMorpionSearchRunner | None = None
        self.state: MorpionBootstrapRunState | None = None
        self.paths: MorpionBootstrapPaths | None = None
        self.inputs: tuple[str, str | None] | None = None
        self._source = ExitStack()
        self._model = ExitStack()
        self._live: _LiveOwnership | None = None
        self._reevaluation_reader: ReevaluationReaderSession | None = None
        self._reevaluation_runtime: ReferenceType[object] | None = None
        self._reevaluation_incarnation: str | None = None

    def _close_reevaluation_reader(self) -> None:
        """Drop optional offsets without retaining an old graph or changing its pins."""
        reader, self._reevaluation_reader = self._reevaluation_reader, None
        self._reevaluation_runtime = None
        self._reevaluation_incarnation = None
        if reader is not None:
            reader.close()

    @contextmanager
    def reevaluation_reader_owned(
        self, runner: AnemoneMorpionSearchRunner, incarnation: str
    ) -> Iterator[None]:
        """Lend independent offsets only inside an admitted Growth patch boundary.

        Check the actual scientific runtime, not merely its replaceable runner.
        Weak identity never keeps a discarded graph alive. An unsupported weak
        identity can still share this one boundary's reader, then closes it.
        Source/Ref/cache-scope rotation remains the existing reader's decision.
        """
        from .reevaluation_reader_source import (
            ReevaluationReaderSession,
            activate_reader_session,
        )

        try:
            binding = self._live
            require(
                self.runner is runner
                and binding is not None
                and binding.incarnation == incarnation
                and binding.job_id is not None,
                "Growth reader requires this owner's admitted live runtime.",
            )
            runtime = runner.scientific_runtime()
            if (
                self._reevaluation_runtime is None
                or self._reevaluation_runtime() is not runtime
                or self._reevaluation_incarnation != incarnation
            ):
                self._close_reevaluation_reader()
            if self._reevaluation_reader is None:
                self._reevaluation_reader = ReevaluationReaderSession()
                self._reevaluation_incarnation = incarnation
                try:
                    self._reevaluation_runtime = ref(runtime)
                except TypeError:
                    self._reevaluation_runtime = None
            with activate_reader_session(self._reevaluation_reader):
                yield
            if (
                self._reevaluation_runtime is None
                or self._live is not binding
                or self.runner is not runner
                or runner.scientific_runtime() is not runtime
            ):
                self._close_reevaluation_reader()
        except BaseException as exc:
            try:
                self._close_reevaluation_reader()
            except BaseException as cleanup:  # pylint: disable=broad-exception-caught
                exc.add_note(f"Growth reader cleanup failed: {cleanup!r}")
            raise

    @staticmethod
    def _inputs(paths: MorpionBootstrapPaths) -> tuple[str, str | None]:
        """Bind runner configuration so changed inputs require a new runner."""
        return (
            file_digest(paths.bootstrap_config_path),
            file_digest(paths.control_path) if paths.control_path.exists() else None,
        )

    def select(self, paths: MorpionBootstrapPaths) -> AnemoneMorpionSearchRunner | None:
        """Select a runner only; this read grants no reuse or mutation authority."""
        if self._live is not None:
            assert self.paths is not None
            assert self._live.deadline is not None
            # Selection grants no mutation authority. Wait under the original live
            # deadline, never recursively inside an already owned job method.
            with growth_receipt_ownership(
                self.paths, wait=True, wait_until=self._live.deadline
            ):
                try:
                    value, state = self._read_live_owned(paths)
                    if self.state is not None:
                        self._same_live_graph(state)
                    require(
                        value["revision"] >= self._live.revision,
                        "Live authority moved backward.",
                    )
                except Exception as exc:
                    failure = self._live_failure_owned(
                        "Live runtime selection lost source, authority or configuration."
                    )
                    raise failure from exc
        elif self.paths != paths or self.inputs != self._inputs(paths):
            self.close()
        return self.runner

    def begin(
        self,
        paths: MorpionBootstrapPaths,
        runner: AnemoneMorpionSearchRunner,
        state: MorpionBootstrapRunState,
    ) -> bool:
        """Consume accepted reuse under ownership, after normal source validation."""
        from .continuous_publication import validate_growth_authority
        from .ordinary_growth import validate_worker_progress

        if self._live is not None:
            failure = self._live_failure_owned(
                "A live runtime cannot enter durable Growth admission."
            )
            raise failure
        retained = (
            self.runner is runner
            and self.paths == paths
            and self.inputs == self._inputs(paths)
            and self.state is not None
        )
        if retained:
            assert self.state is not None
            try:
                validate_worker_progress(paths, self.state, state)
                validate_growth_authority(paths, self.state, state)
            except GenerationPublicationError as exc:
                # External valid publications require a cold restore. Corrupt
                # sources still fail the caller's independent normal validation.
                LOGGER.info("[runtime] accepted_cache_invalidated reason=%s", exc)
                retained = False
        if not retained:
            self.close()
            runner.discard_uncommitted_runtime()
            self.runner = runner
            self.paths = paths
            self.inputs = self._inputs(paths)
            self._source.enter_context(
                capsule_lease(
                    paths.work_dir,
                    state.metadata[PUBLICATION_KEY]["head_id"],
                    version=3,
                )
            )
        # Until the next acceptance, this graph is private, possibly mutated work.
        self.state = None
        LOGGER.info(
            "[runtime] accepted_cache_reuse=%s generation=%s",
            retained,
            state.generation,
        )
        return retained

    def accept(
        self,
        paths: MorpionBootstrapPaths,
        runner: AnemoneMorpionSearchRunner,
        state: MorpionBootstrapRunState,
        checkpoint_sha256: str,
    ) -> None:
        """Rebase observations only after durable commit and all acceptance checks."""
        if self._live is not None:
            failure = self._live_failure_owned(
                "A logical acceptance cannot rebase a durable checkpoint."
            )
            raise failure
        require(
            self.runner is runner and self.paths == paths,
            "Accepted runtime was not admitted by this worker",
        )
        # Compare the exact durable representation (diagnostics can contain
        # tuples before JSON serialization). Never mark private RAM accepted
        # from a caller's uncommitted in-memory result.
        accepted = load_bootstrap_run_state(paths.run_state_path)
        require(
            object_digest(asdict(accepted)) == object_digest(asdict(state)),
            "Accepted runtime differs from durable authority",
        )
        # At most the original state donor and the latest model donor stay pinned.
        # Acquire the successor before releasing the previous model's source.
        pin = ExitStack()
        try:
            pin.enter_context(
                capsule_lease(
                    paths.work_dir,
                    state.metadata[PUBLICATION_KEY]["head_id"],
                    version=3,
                )
            )
            _, model_path = committed_evaluator(paths.work_dir, state)
            runner.accept_activation_drain(
                state.generation, checkpoint_sha256, model_bundle_path=model_path
            )
        except BaseException:
            pin.close()
            self.close()
            raise
        self._model.close()
        self._model = pin
        self.state = accepted

    def _read_live_owned(
        self, paths: MorpionBootstrapPaths
    ) -> tuple[dict[str, Any], MorpionBootstrapRunState]:
        require(
            self._live is not None
            and self.paths == paths
            and self.inputs == self._inputs(paths),
            "Live runtime configuration or workspace changed.",
        )
        assert self._live is not None
        value = live_state.read_owned(paths, self._live.incarnation)
        state = live_state.scientific_state(value)
        require(
            value["workers"]["growth"]["identity"] == self._live.identity
            and state.metadata[live_state.KEY]["incarnation"] == self._live.incarnation
            and (
                self._live.deadline is None or value["deadline"] == self._live.deadline
            ),
            "Live runtime worker, scientific incarnation or deadline changed.",
        )
        return value, state

    @staticmethod
    def _same_state(
        left: MorpionBootstrapRunState, right: MorpionBootstrapRunState
    ) -> bool:
        return object_digest(asdict(left)) == object_digest(asdict(right))

    def _source_model(self, state: MorpionBootstrapRunState) -> tuple[Source, str]:
        assert self.paths is not None
        record = live_source.record_at(state, state.generation)
        source = Source.from_metadata(record["source"])
        descriptor = live_source.read_source(self.paths, state, source)
        return source, descriptor["model"]["sha256"]

    def _same_live_graph(
        self, state: MorpionBootstrapRunState, *, cut: bool = False
    ) -> None:
        assert self.state is not None and self._live is not None
        comparison = replace(state, metadata=self.state.metadata)
        if cut:
            comparison = replace(
                comparison,
                latest_runtime_checkpoint_path=self.state.latest_runtime_checkpoint_path,
                latest_tree_snapshot_path=self.state.latest_tree_snapshot_path,
                tree_size_at_last_save=self.state.tree_size_at_last_save,
                last_save_unix_s=self.state.last_save_unix_s,
            )
        require(
            self._same_state(comparison, self.state)
            and self._source_model(state)
            == (self._live.source, self._live.model_sha256),
            "Live graph, source or incumbent changed outside its owning job.",
        )

    def _live_failure_owned(self, reason: str) -> LiveGrowthRuntimeError:
        """Fence only this incarnation, then release graph before its donor pins."""
        binding, paths = self._live, self.paths
        error = LiveGrowthRuntimeError(reason)
        try:
            if binding is not None and paths is not None:
                actual = read_object(live_state.root_path(paths))
                # Never overwrite a replacement incarnation or invent a missing root.
                if (
                    actual.get("incarnation") == binding.incarnation
                    and actual.get("phase") != "FAILED"
                ):
                    live_state.fail_owned(paths, binding.incarnation, reason)
        except (OSError, ValueError, KeyError) as exc:
            error.__cause__ = exc
        finally:
            self._dispose()
        return error

    def adopt_live_owned(
        self,
        paths: MorpionBootstrapPaths,
        runner: AnemoneMorpionSearchRunner,
        state: MorpionBootstrapRunState,
        *,
        incarnation: str,
        worker_identity: dict[str, Any],
        revision: int,
        source_pins: ExitStack,
        model_pins: ExitStack,
    ) -> None:
        """Adopt a caller-authenticated complete-cut/genesis runner and its donors.

        The caller holds ordinary ownership and has already checked native graph,
        origins, model bytes and the complete recovery closure. Pin ownership is
        transferred even on refusal. No checkpoint is inferred or loaded here.
        """
        require(
            self.runner is None and self._live is None,
            "Live adoption requires an empty runtime owner.",
        )
        self.runner, self.paths = runner, paths
        self._live = _LiveOwnership(incarnation, dict(worker_identity), revision)
        self._source = source_pins.pop_all()
        self._model = model_pins.pop_all()
        try:
            self.inputs = self._inputs(paths)
            value, actual = self._read_live_owned(paths)
            worker = value["workers"]["growth"]
            require(
                value["phase"] == "RUNNING"
                and value["revision"] == revision
                and worker["job"] is None
                and worker["parked"] is None
                and self._same_state(actual, state),
                "Live adoption differs from idle registered authority.",
            )
            self._live.source, self._live.model_sha256 = self._source_model(actual)
            self._live.deadline = value["deadline"]
            self.state = actual
        except Exception as exc:
            failure = self._live_failure_owned(
                "Live runtime adoption failed its authority/source checks."
            )
            raise failure from exc

    def begin_live_owned(
        self,
        paths: MorpionBootstrapPaths,
        runner: AnemoneMorpionSearchRunner,
        state: MorpionBootstrapRunState,
        *,
        job_id: str,
        revision: int,
    ) -> None:
        """Consume accepted RAM for one actually admitted job, allowing worker progress."""
        try:
            value, actual = self._read_live_owned(paths)
            assert self._live is not None
            worker = value["workers"]["growth"]
            require(
                self.runner is runner
                and self.state is not None
                and self._live.job_id is None
                and value["phase"] in {"RUNNING", "DRAINING"}
                and value["revision"] == revision > self._live.revision
                and time.monotonic() < live_state.acceptance_deadline(value)
                and worker["job"] == job_id
                and worker["parked"] is None
                and self._same_state(actual, state),
                "Live Growth lost its exact admission, job or accepted runner.",
            )
            self._same_live_graph(actual)
            self._live.job_id, self._live.captured = job_id, actual
            self._live.revision = revision
            self.state = None
        except Exception as exc:
            failure = self._live_failure_owned(
                "Live Growth admission failed; isolated cold fallback is forbidden."
            )
            raise failure from exc

    def accept_live_owned(
        self,
        paths: MorpionBootstrapPaths,
        runner: AnemoneMorpionSearchRunner,
        state: MorpionBootstrapRunState,
        *,
        job_id: str,
        revision: int,
        model_pins: ExitStack | None = None,
    ) -> None:
        """Retain RAM only after exact logical acceptance; origin acknowledgement is caller-owned."""
        try:
            value, actual = self._read_live_owned(paths)
            assert self._live is not None
            captured = self._live.captured
            worker = value["workers"]["growth"]
            require(
                self.runner is runner
                and self.state is None
                and self._live.job_id == job_id
                and captured is not None
                and value["phase"] in {"RUNNING", "DRAINING"}
                and value["revision"] == revision > self._live.revision
                and worker["job"] is None
                and worker["parked"] is None
                and self._same_state(actual, state),
                "Live acceptance is absent, uncertain or belongs to another job/revision.",
            )
            assert captured is not None
            require(
                captured.generation <= actual.generation <= captured.generation + 1
                and captured.cycle_index
                <= actual.cycle_index
                <= captured.cycle_index + 1
                and actual.latest_runtime_checkpoint_path
                == captured.latest_runtime_checkpoint_path
                and actual.latest_tree_snapshot_path
                == captured.latest_tree_snapshot_path
                and actual.tree_size_at_last_save == captured.tree_size_at_last_save
                and actual.last_save_unix_s == captured.last_save_unix_s,
                "Logical Growth changed real checkpoint identity or skipped scientific clocks.",
            )
            source, model = self._source_model(actual)
            require(
                model == self._live.model_sha256 or model_pins is not None,
                "New live incumbent has no transferred donor pins.",
            )
            if actual.generation == captured.generation:
                require(
                    (source, model) == (self._live.source, self._live.model_sha256),
                    "No-progress job changed its scientific source.",
                )
            if model_pins is not None:
                previous, self._model = self._model, model_pins.pop_all()
                previous.close()
            if self._reevaluation_reader is not None and (
                self._reevaluation_runtime is None
                or self._reevaluation_runtime() is not runner.scientific_runtime()
            ):
                self._close_reevaluation_reader()
            self._live.source, self._live.model_sha256 = source, model
            self._live.revision = revision
            self._live.job_id = None
            self._live.captured = None
            self.state = actual
        except Exception as exc:
            if model_pins is not None:
                model_pins.close()
            failure = self._live_failure_owned(
                "Live Growth acceptance failed; the incarnation is uncertain."
            )
            raise failure from exc

    @observed("checkpoint.owner_accept")
    def accept_live_cut_owned(
        self,
        paths: MorpionBootstrapPaths,
        runner: AnemoneMorpionSearchRunner,
        state: MorpionBootstrapRunState,
        *,
        revision: int,
    ) -> None:
        """Refresh real checkpoint references only after the actual complete-root commit."""
        try:
            value, actual = self._read_live_owned(paths)
            assert self._live is not None
            worker = value["workers"]["growth"]
            require(
                self.runner is runner
                and self.state is not None
                and self._live.job_id is None
                and value["phase"] in {"RUNNING", "PAUSED"}
                and value["revision"] == revision > self._live.revision
                and worker["job"] is None
                and actual.latest_runtime_checkpoint_path is not None
                and bool(actual.metadata[live_state.KEY].get("closure"))
                and "last_cut_completed" in value
                and self._same_state(actual, state)
                and self._same_state(
                    actual, load_bootstrap_run_state(paths.run_state_path)
                ),
                "Live cut is not the exact complete accepted recovery root.",
            )
            self._same_live_graph(actual, cut=True)
            if self._reevaluation_reader is not None and (
                self._reevaluation_runtime is None
                or self._reevaluation_runtime() is not runner.scientific_runtime()
            ):
                self._close_reevaluation_reader()
            self._live.revision, self.state = revision, actual
        except Exception as exc:
            failure = self._live_failure_owned(
                "Live complete-cut acknowledgement failed."
            )
            raise failure from exc

    @observed("checkpoint.owner_release")
    def release_live_owned(
        self,
        paths: MorpionBootstrapPaths,
        runner: AnemoneMorpionSearchRunner,
        state: MorpionBootstrapRunState,
        *,
        revision: int,
    ) -> None:
        """Release graph/donors only after a PAUSED complete cut; otherwise fence all roles."""
        try:
            value, _ = self._read_live_owned(paths)
            require(
                value["phase"] == "PAUSED",
                "Live release requires a complete paused cut.",
            )
            self.accept_live_cut_owned(paths, runner, state, revision=revision)
        except LiveGrowthRuntimeError:
            raise
        except Exception as exc:
            failure = self._live_failure_owned(
                "Live release has no accepted paused recovery cut."
            )
            raise failure from exc
        self._dispose()

    def close(self) -> None:
        """Close outside publication ownership; preserve any primary unwind error.

        Live callers holding ownership use release_live_owned after a real paused
        cut, or the owned failure path. This outer lifetime callback never takes
        a recursive lock and never abandons RUNNING science as a cold-cache miss.
        """
        if self._live is None:
            self._dispose()
            return
        assert self.paths is not None
        unwinding = sys.exc_info()[0] is not None
        # This finalizer must not replace the exception already unwinding its
        # caller. With no primary error, propagate every close/fencing failure.
        # The one-second wait bounds teardown; it is not a productive job deadline.
        with (
            suppress(BaseException) if unwinding else nullcontext(),
            phase("runtime.close_live"),
        ):
            try:
                with ExitStack() as ownership:
                    with phase("runtime.close_owner_wait"):
                        ownership.enter_context(
                            growth_receipt_ownership(
                                self.paths,
                                wait=True,
                                wait_until=time.monotonic() + 1.0,
                                closing=True,
                            )
                        )
                    actual = read_object(live_state.root_path(self.paths))
                    if (
                        actual.get("incarnation") == self._live.incarnation
                        and actual.get("phase") == "FAILED"
                    ):
                        self._dispose()
                        return
                    failure = self._live_failure_owned(
                        "Live runtime closed before an accepted complete-cut release."
                    )
                    raise failure
            finally:
                self._dispose()

    @observed("runtime.disposal")
    def _dispose(self) -> None:
        runner, self.runner = self.runner, None
        self._live = None
        self.state = None
        self.paths = None
        self.inputs = None
        try:
            try:
                self._close_reevaluation_reader()
            finally:
                if runner is not None:
                    runner.discard_uncommitted_runtime()
                    # Native links are cyclic. Eviction must release their memory
                    # before a subsequent cold admission, not after its allocation.
                    gc.collect()
        finally:
            self._model.close()
            self._source.close()

    def evict_if_needed(self, required_mb: int | None) -> None:
        """Yield the private cache to the existing RAM floor at job boundaries."""
        if self._live is not None:
            assert self.paths is not None
            assert self._live.deadline is not None
            with growth_receipt_ownership(
                self.paths, wait=True, wait_until=self._live.deadline
            ):
                try:
                    _, state = self._read_live_owned(self.paths)
                    if self.state is not None:
                        self._same_live_graph(state)
                    require(
                        log_available_ram_guard(
                            stage="growth",
                            generation=state.generation,
                            action="retain_accepted_runtime",
                            required_mb=required_mb,
                        ),
                        "Live runtime cannot evict without a complete cut.",
                    )
                except Exception as exc:
                    failure = self._live_failure_owned(
                        "Live runtime resource or authority loss requires whole-incarnation recovery."
                    )
                    raise failure from exc
            return
        if self.state is not None and not log_available_ram_guard(
            stage="growth",
            generation=self.state.generation,
            action="retain_accepted_runtime",
            required_mb=required_mb,
        ):
            self.close()


_SESSION: ContextVar[AcceptedGrowthRuntime | None] = ContextVar(
    "accepted_growth_runtime", default=None
)


def active_growth_runtime() -> AcceptedGrowthRuntime | None:
    """Return only this dispatcher's scoped graph lifetime, never a global cache."""
    return _SESSION.get()


@contextmanager
def persistent_growth_runtime() -> Iterator[AcceptedGrowthRuntime]:
    """Release graph and pins on normal exit, failure, pause and shutdown signals."""
    session = AcceptedGrowthRuntime()
    token = _SESSION.set(session)
    try:
        yield session
    finally:
        _SESSION.reset(token)
        session.close()
