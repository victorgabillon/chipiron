"""One supervised worker's accepted graph cache; durable state remains authority.

Like the existing persistent reevaluation reader, this scope owns resources, not
an alternative launcher or recovery protocol. Every job still authenticates its
source and acquires ordinary ownership before borrowing the graph.
"""

import gc
import logging
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from dataclasses import asdict
from typing import TYPE_CHECKING

from .generation_publication_io import (
    PUBLICATION_KEY,
    GenerationPublicationError,
    capsule_lease,
    committed_evaluator,
    file_digest,
    object_digest,
    require,
)
from .pipeline_memory import log_available_ram_guard
from .run_state import load_bootstrap_run_state

if TYPE_CHECKING:
    from collections.abc import Iterator

    from .bootstrap_paths import MorpionBootstrapPaths
    from .run_state import MorpionBootstrapRunState
    from .runtime.runner import AnemoneMorpionSearchRunner

LOGGER = logging.getLogger(__name__)


class AcceptedGrowthRuntime:
    """Retain one graph, its original source and the current model, without locks."""

    def __init__(self) -> None:
        """Start cold; only a successful durable acceptance can populate the cache."""
        self.runner: AnemoneMorpionSearchRunner | None = None
        self.state: MorpionBootstrapRunState | None = None
        self.paths: MorpionBootstrapPaths | None = None
        self.inputs: tuple[str, str | None] | None = None
        self._source = ExitStack()
        self._model = ExitStack()

    @staticmethod
    def _inputs(paths: MorpionBootstrapPaths) -> tuple[str, str | None]:
        """Bind runner configuration so changed inputs require a new runner."""
        return (
            file_digest(paths.bootstrap_config_path),
            file_digest(paths.control_path) if paths.control_path.exists() else None,
        )

    def select(self, paths: MorpionBootstrapPaths) -> AnemoneMorpionSearchRunner | None:
        """Select a runner only; this read grants no reuse or mutation authority."""
        if self.paths != paths or self.inputs != self._inputs(paths):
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

    def close(self) -> None:
        """Invalidate before releasing donors; never recover private or uncertain RAM."""
        runner, self.runner = self.runner, None
        self.state = None
        self.paths = None
        self.inputs = None
        try:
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
