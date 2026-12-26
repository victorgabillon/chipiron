"""Cheap cooperative Growth limits derived from the existing managed allowance."""

import math
import os
import signal
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from chipiron.environments.morpion.bootstrap.generation_publication_io import (
    GenerationPublicationError,
    require,
)

if TYPE_CHECKING:
    from types import FrameType


class GrowthFinalizationDeadlineError(GenerationPublicationError):
    """The original deadline rejected Growth before its authoritative commit."""


@dataclass(slots=True)
class RolloutResources:
    """One original deadline; reserve finalization inside it, never renew on use."""

    hard_deadline: float
    finalization_seconds: float
    clock: Callable[[], float] = time.monotonic
    cancellation: str | None = field(default=None, init=False)

    def __post_init__(self) -> None:
        """Reject absent, nonfinite or nonsensical resource bounds."""
        require(
            all(
                isinstance(value, (int, float))
                and not isinstance(value, bool)
                and math.isfinite(value)
                and value > 0
                for value in (self.hard_deadline, self.finalization_seconds)
            ),
            "Value-only Growth requires finite positive managed resource bounds.",
        )

    def stop_reason(self) -> str | None:
        """Read only cached cancellation and the monotonic clock per decision."""
        if self.cancellation is not None:
            return self.cancellation
        if self.clock() >= self.hard_deadline - self.finalization_seconds:
            return "managed_deadline_finalization_reserve"
        return None

    def require_finalization_time(self) -> None:
        """Never accept new scientific authority after this original hard deadline."""
        if not self.clock() < self.hard_deadline:
            message = "Managed hard deadline expired."
            raise GrowthFinalizationDeadlineError(message)

    @contextmanager
    def cooperative_signals(self) -> Iterator[None]:
        """Retain a native prefix on first cancellation; repeated signals unwind.

        Only the native Growth step is cooperative. Existing outer handlers and
        supervisor kill fallback still protect evaluation/export/publication.
        """
        previous: dict[
            signal.Signals, Callable[[int, FrameType | None], object] | int | None
        ] = {}

        def interrupted(number: int, frame: FrameType | None) -> None:
            if self.cancellation is None:
                self.cancellation = "operator_or_monitor_" + signal.Signals(number).name
                return
            handler = previous[signal.Signals(number)]
            if callable(handler):
                handler(number, frame)
            raise SystemExit(128 + number)

        try:
            for sig in (signal.SIGINT, signal.SIGTERM):
                previous[sig] = signal.signal(sig, interrupted)
            yield
        finally:
            for sig, handler in previous.items():
                signal.signal(sig, handler)


def managed_rollout_resources() -> RolloutResources:
    """Validate monitor ownership once per attempt; callbacks never inspect files."""
    from chipiron.environments.morpion.bootstrap.persistent_worker_state import (
        monitored_identity,
    )

    monitored_identity()
    require(
        bool(os.environ.get("MORPION_RESOURCE_MONITOR_SESSION")),
        "Missing managed rollout session.",
    )
    try:
        deadline = float(os.environ["MORPION_GROWTH_HARD_DEADLINE"])
        reserve = float(os.environ["MORPION_GROWTH_FINALIZATION_SECONDS"])
        job_deadline = os.environ.get("MORPION_GROWTH_JOB_DEADLINE")
        if job_deadline is not None:
            job_limit = float(job_deadline)
            require(
                math.isfinite(job_limit) and job_limit > 0,
                "Invalid Growth job deadline.",
            )
            deadline = min(deadline, job_limit)
    except (KeyError, ValueError) as exc:
        message = "Value-only Growth requires the original managed deadline binding."
        raise ValueError(message) from exc
    return RolloutResources(deadline, reserve)
