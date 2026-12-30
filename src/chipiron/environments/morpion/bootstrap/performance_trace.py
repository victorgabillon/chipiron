"""Opt-in bounded phase records extending the existing runtime performance sink.

Set CHIPIRON_BOOTSTRAP_TRACE_DIR to a separate diagnostic root. One file slot per
invocation, at most 256 slots of 16 KiB, shared across processes. These lossy
records are never scientific authority. No fsync, hashing of payloads or device
synchronization is introduced. Existing StageMeasurement supplies root resources.
"""

import json
import math
import os
import time
import traceback
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import wraps
from pathlib import Path
from typing import TYPE_CHECKING

from chipiron.bootstrap.observation import CURRENT, phase

from .performance import optional_finish, optional_measurement, process_identity
from .runtime_performance import MAX_RUNTIME_BYTES, _slot, _write, observe_cumulative

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator
    from typing import IO

FORMAT = "bootstrap_phases_v1"
MAX_ROWS = 64
MAX_KEYS = 128
MAX_FILES = 8192
ENV = "CHIPIRON_BOOTSTRAP_TRACE_DIR"


def _io() -> dict[str, int] | None:
    """O(1) current-process Linux counters; physical reads are kernel attributed."""
    try:
        return {
            key: int(value)
            for key, value in (
                line.split(":", 1)
                for line in Path("/proc/self/io")
                .read_text(encoding="utf-8")
                .splitlines()
            )
            if key in {"rchar", "wchar", "read_bytes", "write_bytes"}
        }
    except OSError, ValueError:
        return None


@dataclass
class _Span:
    name: str
    identifier: int
    parent: int | None
    start: float
    cpu: float
    child_s: float = 0
    detail: bool = True


class PhaseTrace:
    """One synchronous caller owns nesting, bounded samples and exact aggregates.

    Self time excludes observed direct children only. It includes unknown work,
    waits and observer overhead; it is not exclusive CPU or proof of a bottleneck.
    Hash sets are bounded inventories, with explicit saturation rather than a
    false unique-file total. Process IO covers all work in the invocation.
    """

    def __init__(
        self,
        directory: Path,
        worker: str,
        *,
        experiment_id: str | None = None,
        job_id: int | None = None,
    ) -> None:
        """Allocate only bounded diagnostic state at an operation boundary."""
        self.directory = directory
        self.worker = {
            "dataset": "dataset_worker",
            "training": "training_worker",
            "checkpoint": "growth",
        }.get(worker, worker)
        self.identity = process_identity()
        self.invocation = f"{self.identity}:{time.time_ns()}"
        self.session = (
            os.environ.get("CHIPIRON_BOOTSTRAP_TRACE_SESSION")
            or os.environ.get("MORPION_RESOURCE_MONITOR_SESSION")
            or self.identity
        )
        self.experiment = os.environ.get(
            "CHIPIRON_BOOTSTRAP_TRACE_EXPERIMENT", experiment_id or "unspecified"
        )
        self.job_id = job_id
        self.boot_id = (
            self.identity.split(":", 1)[0] if self.identity.count(":") >= 2 else None
        )
        self.budget_offset_s: float | None = None
        try:
            offset = float(
                os.environ.get("CHIPIRON_BOOTSTRAP_TRACE_BUDGET_OFFSET_SECONDS", "nan")
            )
            if math.isfinite(offset) and offset >= 0:
                self.budget_offset_s = offset
        except ValueError:
            pass
        self.source = os.environ.get("CHIPIRON_BOOTSTRAP_TRACE_SOURCE", "unspecified")[
            :1024
        ]
        before = time.monotonic()
        self.unix_anchor = time.time()
        self.anchor = time.monotonic()
        self.clock_uncertainty_s = self.anchor - before
        self.measurement = optional_measurement()
        self.io_before = _io()
        self.rows: list[dict[str, object]] = []
        self.stack: list[_Span] = []
        self.aggregates: dict[str, dict[str, float | int]] = {}
        self.counters: dict[str, float | int] = {}
        self.files: dict[str, int] = {}
        self.inodes: dict[tuple[int, int], int] = {}
        self.contents: dict[str, int] = {}
        self.ordinal = self.dropped = self.errors = 0
        self.inventory_saturated = False
        self.name = f"trace-{_slot(self.invocation)}"
        self.persist("incomplete")

    def begin(self, name: str, detail: bool) -> _Span:
        """Start a synchronous span using process-local clocks."""
        self.ordinal += 1
        span = _Span(
            name[:96],
            self.ordinal,
            self.stack[-1].identifier if self.stack else None,
            time.monotonic(),
            time.process_time(),
            detail=detail,
        )
        self.stack.append(span)
        return span

    def end(self, token: object, failure: BaseException | None) -> None:
        """Accumulate totals and retain an optional bounded row."""
        assert isinstance(token, _Span) and self.stack[-1] is token
        elapsed, cpu = time.monotonic() - token.start, time.process_time() - token.cpu
        self.stack.pop()
        if self.stack:
            self.stack[-1].child_s += elapsed
        self_s = max(0.0, elapsed - token.child_s)
        if token.name not in self.aggregates and len(self.aggregates) >= MAX_KEYS:
            self.dropped += 1
            return
        aggregate = self.aggregates.setdefault(
            token.name,
            {
                "calls": 0,
                "inclusive_s": 0.0,
                "self_s": 0.0,
                "cpu_s": 0.0,
                "failures": 0,
            },
        )
        for key, value in (
            ("calls", 1),
            ("inclusive_s", elapsed),
            ("self_s", self_s),
            ("cpu_s", cpu),
            ("failures", int(failure is not None)),
        ):
            aggregate[key] += value
        if token.detail:
            row: dict[str, object] = {
                "id": token.identifier,
                "parent": token.parent,
                "phase": token.name,
                "start_s": token.start - self.anchor,
                "elapsed_s": elapsed,
                "self_s": self_s,
                "cpu_s": cpu,
                "outcome": "failed" if failure is not None else "completed",
            }
            if failure is not None:
                row["failure_type"] = type(failure).__name__
            self._row(row)

    def _row(self, row: dict[str, object]) -> None:
        if len(self.rows) < MAX_ROWS:
            self.rows.append(row)
        else:
            self.rows.pop(0)
            self.rows.append(row)
            self.dropped += 1

    def event(self, name: str, fields: dict[str, object]) -> None:
        """Retain existing scalar decisions without reading scientific state."""
        safe = {
            str(k)[:64]: v
            if isinstance(v, (int, float, bool, type(None)))
            else str(v)[:256]
            for k, v in list(fields.items())[:12]
        }
        self._row({
            "event": name[:96],
            "start_s": time.monotonic() - self.anchor,
            **safe,
        })

    def count(self, name: str, value: int | float = 1) -> None:
        """Accumulate finite counters with a fixed key bound."""
        if isinstance(value, bool) or not math.isfinite(value):
            return
        if name in self.counters or len(self.counters) < MAX_KEYS:
            self.counters[name[:96]] = self.counters.get(name[:96], 0) + value
        else:
            self.dropped += 1

    def file(self, path: Path, stream: IO[bytes], digest: str) -> None:
        """Count the successful read and inventory its already open descriptor."""
        # hashlib.file_digest consumed this regular file from offset zero. tell()
        # is logical bytes passed by that operation, not a physical disk counter.
        size = stream.tell()
        self.count("hash.logical_bytes", size)
        self.count("hash.calls")
        owner = next(
            (
                span.name
                for span in reversed(self.stack)
                if not span.name.startswith("io.")
            ),
            "unattributed",
        )
        self.count("hash.bytes/" + owner, size)
        value = os.fstat(stream.fileno())
        path_key = str(path.absolute())
        if len(path_key) <= 512:
            self._remember(self.files, path_key, size)
        else:
            self.inventory_saturated = True
        self._remember(self.inodes, (value.st_dev, value.st_ino), size)
        self._remember(self.contents, digest, size)

    def _remember[K](self, inventory: dict[K, int], key: K, size: int) -> None:
        if key not in inventory:
            if len(inventory) < MAX_FILES:
                inventory[key] = size
            else:
                self.inventory_saturated = True

    def persist(self, outcome: str, failure: BaseException | None = None) -> None:
        """Bound the wire before the existing best-effort sink; preserve all failures."""
        try:
            io_after = _io()
            delta = (
                None
                if self.io_before is None or io_after is None
                else {
                    key: io_after[key] - self.io_before[key] for key in self.io_before
                }
            )
            end_before = time.monotonic()
            end_unix = time.time()
            end_mono = time.monotonic()
            record: dict[str, object] = {
                "format": FORMAT,
                "stage": "bootstrap.phases",
                "worker": self.worker,
                "invocation_id": self.invocation,
                "session_id": self.session,
                "source_identity": self.source,
                "experiment_id": self.experiment,
                "job_id": self.job_id,
                "boot_id": self.boot_id,
                "clock_domain": "host_monotonic",
                "anchor_utc": datetime.fromtimestamp(self.unix_anchor, UTC).isoformat(),
                "generation": None,
                "started_unix_s": self.unix_anchor,
                "finished_unix_s": None if outcome == "incomplete" else end_unix,
                "elapsed_s": None
                if outcome == "incomplete"
                else end_mono - self.anchor,
                "phase_clock_valid": abs(
                    (end_unix - self.unix_anchor) - (end_mono - self.anchor)
                )
                <= max(0.05, (end_mono - self.anchor) * 0.001),
                "clock_end": None
                if outcome == "incomplete"
                else {
                    "unix_s": end_unix,
                    "monotonic_s": end_mono,
                    "utc": datetime.fromtimestamp(end_unix, UTC).isoformat(),
                    "uncertainty_s": end_mono - end_before,
                },
                "cumulative_budget_offset_s": self.budget_offset_s,
                "budget_offset_scope": "owner-supplied accounting offset; never active-time interpolation",
                "restart_anchor": {
                    "session_id": self.session,
                    "process_identity": self.identity,
                    "boot_id": self.boot_id,
                    "monotonic_s": self.anchor,
                    "unix_s": self.unix_anchor,
                },
                "process_identity": self.identity,
                "pid": os.getpid(),
                "unix_anchor_s": self.unix_anchor,
                "monotonic_anchor_s": self.anchor,
                "clock_anchor_uncertainty_s": self.clock_uncertainty_s,
                "clock_scope": "process monotonic; Unix alignment observational, drift unbounded",
                "outcome": outcome,
                "total": optional_finish(self.measurement)
                if outcome != "incomplete"
                else {},
                "phases": list(self.rows),
                "aggregates": self.aggregates,
                "counters": self.counters,
                "dropped_rows": self.dropped,
                "observer_errors": self.errors
                + self.counters.get("observer.errors", 0),
                "io_delta": delta,
                "io_scope": "current process; rchar includes cached reads; read_bytes kernel-attributed storage, not whole-device IO",
                "hash_inventory": {
                    "paths": len(self.files),
                    "inodes": len(self.inodes),
                    "contents": len(self.contents),
                    "path_bytes": sum(self.files.values()),
                    "inode_bytes": sum(self.inodes.values()),
                    "content_bytes": sum(self.contents.values()),
                    "saturated": self.inventory_saturated,
                    "scope": "successful instrumented hashes only; bounded, content equality by SHA256",
                },
            }
            observe_cumulative(self.directory, record)
            if failure is not None:
                record["failure"] = {
                    "origin": "observed invocation; original exception propagated",
                    "type": type(failure).__name__,
                    "traceback": "".join(traceback.format_exception(failure, limit=8))[
                        -4096:
                    ],
                }
            rows = record["phases"]
            assert isinstance(rows, list)
            while len(json.dumps(record, allow_nan=False).encode()) > MAX_RUNTIME_BYTES:
                if rows:
                    rows.pop(0)
                    self.dropped += 1
                    record["dropped_rows"] = self.dropped
                elif self.aggregates:
                    self.aggregates.pop(next(reversed(self.aggregates)))
                    record["dropped_aggregate_keys"] = MAX_KEYS - len(self.aggregates)
                else:
                    return
            _write(self.directory, self.name, record, bounded_temporary=True)
        except Exception:  # pylint: disable=broad-exception-caught
            self.errors += 1


@contextmanager
def trace_scope(
    worker: str, *, experiment_id: str | None = None, job_id: int | None = None
) -> Iterator[None]:
    """Opt in at an existing operation boundary, never from a low-level hash call."""
    if CURRENT.get() is not None or not os.environ.get(ENV):
        yield
        return
    collector = None
    token = None
    try:
        collector = PhaseTrace(
            Path(os.environ[ENV]), worker, experiment_id=experiment_id, job_id=job_id
        )
        token = CURRENT.set(collector)
    except Exception:  # pylint: disable=broad-exception-caught
        pass
    failure = None
    try:
        yield
    except BaseException as exc:
        failure = exc
        raise
    finally:
        if token is not None:
            CURRENT.reset(token)
        if collector is not None:
            with suppress(Exception):
                collector.persist(
                    "failed" if failure is not None else "completed", failure
                )


def observed_job[**P, R](worker: str) -> Callable[[Callable[P, R]], Callable[P, R]]:
    """Keep public stage signatures/results and existing ownership scopes intact."""

    def decorate(function: Callable[P, R]) -> Callable[P, R]:
        @wraps(function)
        def wrapped(*args: P.args, **kwargs: P.kwargs) -> R:
            if not os.environ.get(ENV) and CURRENT.get() is None:
                return function(*args, **kwargs)
            with trace_scope(worker), phase(f"{worker}.total"):
                return function(*args, **kwargs)

        return wrapped

    return decorate
