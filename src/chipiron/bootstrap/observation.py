"""Optional diagnostic hooks beneath domain services; no authority or work reads.

The domain installs one collector for a bounded invocation. Hooks never import
an application, catch a scientific exception, or change a result. No collector
means no clocks, resource reads or I/O. Threads without a context stay unobserved.
"""

from contextlib import contextmanager, suppress
from contextvars import ContextVar
from functools import wraps
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator
    from pathlib import Path
    from typing import IO


class Collector(Protocol):
    """Domain-owned bounded diagnostic sink, never a scientific consumer."""

    def begin(self, name: str, detail: bool) -> object:
        """Start an observed synchronous phase."""

    def end(self, token: object, failure: BaseException | None) -> None:
        """Finish only the observer, receiving the original failure."""

    def count(self, name: str, value: int | float) -> None:
        """Accumulate an existing scalar without additional work."""

    def file(self, path: Path, stream: IO[bytes], digest: str) -> None:
        """Observe an already consumed hash stream."""

    def event(self, name: str, fields: dict[str, object]) -> None:
        """Retain a bounded existing decision."""


CURRENT: ContextVar[Collector | None] = ContextVar(
    "bootstrap_observation", default=None
)


def _unavailable(collector: Collector) -> None:
    with suppress(Exception):
        collector.count("observer.errors", 1)


def count(name: str, value: int | float = 1) -> None:
    """Count existing work only; diagnostics cannot fail that work."""
    collector = CURRENT.get()
    if collector is not None:
        try:
            collector.count(name, value)
        except Exception:  # pylint: disable=broad-exception-caught
            _unavailable(collector)


def hashed(path: Path, stream: IO[bytes], digest: str) -> None:
    """Observe an already hashed stream, without reading its contents again."""
    collector = CURRENT.get()
    if collector is not None:
        try:
            collector.file(path, stream, digest)
        except Exception:  # pylint: disable=broad-exception-caught
            _unavailable(collector)


def event(name: str, **fields: object) -> None:
    """Expose an existing scalar decision; do not infer missing scientific state."""
    collector = CURRENT.get()
    if collector is not None:
        try:
            collector.event(name, fields)
        except Exception:  # pylint: disable=broad-exception-caught
            _unavailable(collector)


@contextmanager
def phase(name: str, *, detail: bool = True) -> Iterator[None]:
    """Bracket existing synchronous work, preserving the original exception object."""
    collector = CURRENT.get()
    token = None
    if collector is not None:
        try:
            token = collector.begin(name, detail)
        except Exception:  # pylint: disable=broad-exception-caught
            _unavailable(collector)
    failure = None
    try:
        yield
    except BaseException as exc:
        failure = exc
        raise
    finally:
        if collector is not None and token is not None:
            try:
                collector.end(token, failure)
            except Exception:  # pylint: disable=broad-exception-caught
                _unavailable(collector)


def observed[**P, R](
    name: str, *, detail: bool = True
) -> Callable[[Callable[P, R]], Callable[P, R]]:
    """Annotate an existing macro boundary; no implicit collector or file per call."""

    def decorate(function: Callable[P, R]) -> Callable[P, R]:
        @wraps(function)
        def wrapped(*args: P.args, **kwargs: P.kwargs) -> R:
            if CURRENT.get() is None:
                return function(*args, **kwargs)
            with phase(name, detail=detail):
                return function(*args, **kwargs)

        return wrapped

    return decorate
