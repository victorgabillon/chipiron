"""Passive bounded boundary records using the existing performance clock schema.

No scientific locks, scheduling, admission or scientific reads. Wait intervals are sampled
between worker decisions, including polling/restart overhead, not CPU blocking.
"""

import hashlib
import json
import logging
import math
import os
import stat
import time
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import TYPE_CHECKING, Any

from chipiron.bootstrap.integrity import require

from .performance import (
    StageMeasurement,
    optional_finish,
    optional_measurement,
    process_identity,
)

if TYPE_CHECKING:
    from collections.abc import Iterator

LOGGER = logging.getLogger(__name__)
RUNTIME_SLOTS = 256
MAX_RUNTIME_BYTES = 16 * 1024


def _write(
    work_dir: Path,
    name: str,
    record: dict[str, Any],
    *,
    bounded_temporary: bool = False,
) -> None:
    """Bound per-record bytes and replace one slot; observational failures stay local."""
    temporary = None
    try:
        directory = work_dir / "pipeline" / "performance" / "runtime"
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"{name}.json"
        candidate = path.with_suffix(
            ".tmp" if bounded_temporary else f".{os.getpid()}.tmp"
        )
        raw = json.dumps(
            {"schema_version": 1, "retention_slots": RUNTIME_SLOTS, **record},
            allow_nan=False,
        )
        if len(raw.encode()) > MAX_RUNTIME_BYTES:
            return
        # Fixed-slot exclusive temps bound even interrupted phase writes. A busy
        # or stale slot drops diagnostics; it never blocks or removes its owner.
        with candidate.open(
            "x" if bounded_temporary else "w", encoding="utf-8"
        ) as stream:
            temporary = candidate
            stream.write(raw)
        temporary.replace(path)
    # This observational boundary must contain every ordinary metrics failure.
    except Exception:  # pylint: disable=broad-exception-caught
        LOGGER.debug("Runtime metrics unavailable", exc_info=True)
    finally:
        if temporary is not None:
            with suppress(OSError):
                temporary.unlink(missing_ok=True)


def _slot(identity: str) -> int:
    return int(hashlib.sha256(identity.encode()).hexdigest()[:8], 16) % RUNTIME_SLOTS


def _read(path: Path) -> dict[str, Any]:
    try:
        with path.open("rb") as stream:
            raw = stream.read(MAX_RUNTIME_BYTES + 1)
        value = json.loads(raw) if len(raw) <= MAX_RUNTIME_BYTES else {}
        return value if isinstance(value, dict) else {}
    except OSError, ValueError:
        return {}


def _boot_id() -> str | None:
    try:
        return (
            Path("/proc/sys/kernel/random/boot_id").read_text(encoding="utf-8").strip()
        )
    except OSError:
        return None


def observe_wait(
    work_dir: Path, worker: str, reason: str | None, generation: int | None
) -> None:
    """Coalesce repeated decisions; keep open waits incomplete, never infer their end."""
    try:
        # The shell's creation ticks distinguish sequential invocations from PID reuse.
        parent = os.getppid()
        ticks = (
            Path(f"/proc/{parent}/stat")
            .read_text(encoding="utf-8")
            .rsplit(") ", 1)[1]
            .split()[19]
        )
        stream_id = f"{worker}:{parent}:{ticks}"
        cursor_name = f"wait-current-{worker}-{_slot(stream_id)}"
        cursor = (
            work_dir / "pipeline" / "performance" / "runtime" / f"{cursor_name}.json"
        )
        previous = _read(cursor)
        now, monotonic, boot = time.time(), time.monotonic(), _boot_id()
        same_stream = (
            previous.get("stream_id") == stream_id
            and boot is not None
            and previous.get("boot_id") == boot
        )
        if same_stream and previous.get("reason"):
            previous.update(
                last_observed_unix_s=now,
                observed_elapsed_s=monotonic - previous["started_monotonic_s"],
            )
            if reason != previous["reason"] or generation != previous.get("generation"):
                previous.update(
                    finished_unix_s=now,
                    elapsed_s=previous["observed_elapsed_s"],
                    evidence_status="completed",
                    outcome="decision_changed",
                )
                _write(
                    work_dir,
                    f"wait-{worker}-{_slot(str(previous['observation_id']))}",
                    previous,
                )
            else:
                _write(work_dir, cursor_name, previous)
                return
        if reason is None:
            _write(
                work_dir,
                cursor_name,
                {
                    "stream_id": stream_id,
                    "worker": worker,
                    "reason": None,
                    "boot_id": boot,
                },
            )
            return
        _write(
            work_dir,
            cursor_name,
            {
                "stage": "wait",
                "worker": worker,
                "generation": generation,
                "reason": reason,
                "started_unix_s": now,
                "started_monotonic_s": monotonic,
                "last_observed_unix_s": now,
                "observed_elapsed_s": 0.0,
                "elapsed_s": None,
                "finished_unix_s": None,
                "evidence_status": "incomplete",
                "stream_id": stream_id,
                "boot_id": boot,
                "observation_id": f"{stream_id}:{time.time_ns()}",
                "timing_scope": "sampled_worker_decisions_including_poll_and_restart_overhead",
                "pid": os.getpid(),
                "process_identity": process_identity(),
            },
        )
    # Reporting must never change the scheduling decision it observes.
    except Exception:  # pylint: disable=broad-exception-caught
        LOGGER.debug("Wait metrics unavailable", exc_info=True)


def observe_ownership(
    work_dir: Path,
    *,
    started_unix_s: float,
    started: float,
    acquired: float | None,
    finished: float,
    outcome: str,
) -> None:
    """Record actual existing monotonic ownership boundaries after release/timeout."""
    try:
        waited = (acquired if acquired is not None else finished) - started
        record = {
            "stage": "ownership",
            "generation": None,
            "pid": os.getpid(),
            "process_identity": process_identity(),
            "reason": "ownership_contention"
            if waited >= 0.05
            else "ownership_acquisition",
            "started_unix_s": started_unix_s,
            "finished_unix_s": time.time(),
            "elapsed_s": finished - started,
            "outcome": outcome,
            "evidence_status": "completed" if acquired is not None else "failed",
            "wait_s": waited,
            "held_s": finished - acquired if acquired is not None else None,
            "timing_scope": "ownership_wait_and_hold; wait_s and held_s are disjoint",
        }
        _write(
            work_dir, f"ownership-{_slot(f'{process_identity()}:{started}')}", record
        )
    # Ownership has already released; reporting must not replace its outcome.
    except Exception:  # pylint: disable=broad-exception-caught
        LOGGER.debug("Ownership metrics unavailable", exc_info=True)


class WorkerObservation:
    """Retain an incomplete invocation and replace it on exit, without changing exit behavior."""

    def __init__(
        self, work_dir: Path, worker: str, *, job_id: int | None = None
    ) -> None:
        """Start one best-effort dispatch interval without acquiring scientific ownership."""
        self.work_dir, self.worker = work_dir, worker
        self.measurement: StageMeasurement | None = None
        self.job_id = job_id
        self.stage = "worker_lifetime" if job_id is None else "worker_job"
        identity = (
            process_identity() if job_id is None else f"{process_identity()}:{job_id}"
        )
        self.name = f"worker-{worker}-{_slot(identity)}"
        try:
            self.measurement = StageMeasurement()
            if job_id is None:
                self._startup()
            _write(
                work_dir,
                self.name,
                {
                    "stage": self.stage,
                    **({"job_id": self.job_id} if self.job_id is not None else {}),
                    "generation": None,
                    "worker": worker,
                    "pid": os.getpid(),
                    "process_identity": process_identity(),
                    "started_unix_s": self.measurement.started_unix_s,
                    "evidence_status": "incomplete",
                    "timing_scope": "launcher_dispatch_to_exit; startup/imports excluded",
                },
            )
        # A metrics failure must not prevent dispatch of the scientific worker.
        except Exception:  # pylint: disable=broad-exception-caught
            LOGGER.debug("Worker metrics unavailable", exc_info=True)

    def _startup(self) -> None:
        """Linux process age to dispatch; Unix placement is explicitly boot-clock anchored."""
        try:
            ticks = float(
                Path("/proc/self/stat")
                .read_text(encoding="utf-8")
                .rsplit(") ", 1)[1]
                .split()[19]
            )
            tick_rate = os.sysconf("SC_CLK_TCK")
            boot_now = time.clock_gettime(time.CLOCK_BOOTTIME)
            end = time.time()
            elapsed = boot_now - ticks / tick_rate
            if elapsed < 0:
                return
            _write(
                self.work_dir,
                self.name.replace("worker-", "startup-", 1),
                {
                    "stage": "startup",
                    "generation": None,
                    "worker": self.worker,
                    "pid": os.getpid(),
                    "process_identity": process_identity(),
                    "started_unix_s": end - elapsed,
                    "finished_unix_s": end,
                    "elapsed_s": elapsed,
                    "cpu_s": time.process_time(),
                    "cpu_scope": "current_process_since_birth",
                    "evidence_status": "completed",
                    "timing_scope": "process_birth_to_dispatch; includes interpreter/imports/configuration",
                    "clock_source": "Linux start ticks / CLOCK_BOOTTIME; Unix placement anchored at dispatch",
                    "clock_resolution_s": 1 / tick_rate,
                },
            )
        # Startup clocks are optional diagnostics, never a launch prerequisite.
        except Exception:  # pylint: disable=broad-exception-caught
            LOGGER.debug("Startup clock unavailable", exc_info=True)

    def finish(self, exit_code: int) -> None:
        """Replace the retained start with the observed outcome; preserve the caller exit."""
        try:
            if self.measurement is not None:
                _write(
                    self.work_dir,
                    self.name,
                    {
                        **self.measurement.finish(),
                        "stage": self.stage,
                        **({"job_id": self.job_id} if self.job_id is not None else {}),
                        "generation": None,
                        "worker": self.worker,
                        "outcome": "completed" if exit_code == 0 else "failed",
                        "evidence_status": "completed" if exit_code == 0 else "failed",
                        "timing_scope": "launcher_dispatch_to_exit; startup/imports excluded",
                    },
                )
        # Preserve the worker's original exit code or scientific exception.
        except Exception:  # pylint: disable=broad-exception-caught
            LOGGER.debug("Worker metrics unavailable", exc_info=True)


def observe_worker_boundary(
    work_dir: Path, worker: str, job_id: int, stage: str, record: dict[str, object]
) -> None:
    """Retain disjoint cleanup/poll costs separately from startup and job dispatch."""
    identity = f"{process_identity()}:{job_id}"
    _write(
        work_dir,
        f"persistent-{worker}-{stage}-{_slot(identity)}",
        {
            **record,
            "stage": stage,
            "worker": worker,
            "job_id": job_id,
            "generation": None,
        },
    )
    # Reuse the emitted measurement, outside the invocation trace: no extra clock
    # sample, GC, polling or scheduling change. Disabled tracing stays unchanged.
    if directory := os.environ.get("CHIPIRON_BOOTSTRAP_TRACE_DIR"):
        observe_cumulative(
            Path(directory),
            {
                "worker": worker,
                "experiment_id": os.environ.get(
                    "CHIPIRON_BOOTSTRAP_TRACE_EXPERIMENT", str(work_dir)
                ),
                "source_identity": os.environ.get(
                    "CHIPIRON_BOOTSTRAP_TRACE_SOURCE", "unspecified"
                )[:1024],
                "boundary": stage,
                "job_id": job_id,
                "measurement": record,
            },
        )


@contextmanager
def measured_worker_boundary(
    work_dir: Path, worker: str, job_id: int, stage: str
) -> Iterator[dict[str, object]]:
    """Finish one existing interval even on failure, without replacing its exception."""
    measurement = optional_measurement()
    record: dict[str, object] = {}
    outcome = "completed"
    try:
        yield record
    except BaseException as exc:
        outcome = (
            "incomplete"
            if isinstance(exc, (SystemExit, KeyboardInterrupt))
            else "failed"
        )
        raise
    finally:
        try:
            record.update(optional_finish(measurement))
            record["evidence_status"] = outcome if record else "unavailable"
            observe_worker_boundary(work_dir, worker, job_id, stage, record)
        except Exception:  # pylint: disable=broad-exception-caught
            # Even a secondary observer failure must leave the primary unwind intact.
            with suppress(Exception):
                LOGGER.warning("Worker boundary observation unavailable", exc_info=True)
                if directory := os.environ.get("CHIPIRON_BOOTSTRAP_TRACE_DIR"):
                    role = worker if worker in SUMMARY_WORKERS else "other"
                    _summary_gap(
                        Path(directory)
                        / "pipeline/performance/runtime"
                        / f"cumulative-{role}.json",
                        "Boundary measurement or emission unavailable",
                    )


# Fixed role names keep this addition bounded independently of invocation count.
SUMMARY_WORKERS = (
    "growth",
    "dataset_worker",
    "training_worker",
    "reevaluation",
    "other",
)
MAX_SUMMARY_BYTES = 64 * 1024
SUMMARY_KEYS = 128
SUMMARY_FORMAT = "bootstrap_cumulative_v1"
SUMMARY_BOUNDARIES = ("worker_cleanup", "worker_poll")


def _summary_read(path: Path) -> dict[str, Any]:
    """Refuse linked, oversized or malformed totals rather than resetting them."""
    require(
        not any(part.is_symlink() for part in (path, *path.parents)),
        "Linked cumulative evidence",
    )
    with path.open("rb") as stream:
        metadata = os.fstat(stream.fileno())
        require(
            stat.S_ISREG(metadata.st_mode) and metadata.st_nlink == 1,
            "Linked or nonregular cumulative evidence",
        )
        raw = stream.read(MAX_SUMMARY_BYTES + 1)
    require(len(raw) <= MAX_SUMMARY_BYTES, "Oversized cumulative evidence")
    value = json.loads(raw)
    require(
        isinstance(value, dict) and value.get("format") == SUMMARY_FORMAT,
        "Invalid cumulative format",
    )
    assert isinstance(value, dict)
    for key in ("counts", "counters"):
        _summary_numbers(value[key])
    aggregates = value["aggregates"]
    require(
        isinstance(aggregates, dict) and len(aggregates) <= SUMMARY_KEYS,
        "Invalid cumulative aggregates",
    )
    for name, metrics in aggregates.items():
        require(
            isinstance(name, str) and len(name) <= 96,
            "Invalid cumulative phase",
        )
        _summary_numbers(metrics)
    for key in ("first_anchor", "last_anchor"):
        require(isinstance(value[key], dict), "Invalid cumulative anchor")
    for key in ("boundaries", "boundary_cursors"):
        entries = value.get(key, {})
        require(
            isinstance(entries, dict) and entries.keys() <= set(SUMMARY_BOUNDARIES),
            "Invalid cumulative boundaries",
        )
        for metrics in entries.values():
            if key == "boundaries":
                _summary_numbers(metrics)
            else:
                require(isinstance(metrics, dict), "Invalid boundary cursor")
                require(
                    isinstance(metrics["process_identity"], str)
                    and isinstance(metrics["job_id"], int)
                    and not isinstance(metrics["job_id"], bool),
                    "Invalid boundary identity",
                )
                _summary_numbers({
                    key: metrics[key] for key in ("started_unix_s", "finished_unix_s")
                })
    return value


def _summary_numbers(values: Any) -> None:
    """Validate the bounded finite numeric vocabulary before updating or display."""
    require(
        isinstance(values, dict) and len(values) <= SUMMARY_KEYS,
        "Invalid cumulative metrics",
    )
    for name, value in values.items():
        valid_number = type(value) in (int, float) and math.isfinite(value)
        require(
            isinstance(name, str) and len(name) <= 96 and valid_number,
            "Invalid cumulative metric",
        )


def _summary_add(target: dict[str, Any], delta: dict[str, Any]) -> int:
    dropped = 0
    _summary_numbers(delta)
    for name, value in delta.items():
        if name in target or len(target) < SUMMARY_KEYS:
            target[name] = target.get(name, 0) + value
        else:
            dropped += 1
    return dropped


def _summary_update(total: dict[str, Any], record: dict[str, Any]) -> None:
    if "boundary" in record:
        _summary_boundary(total, record)
        return
    invocation = record["invocation_id"]
    counts = total["counts"]
    if record["outcome"] == "incomplete":
        if total["pending_invocation"] == invocation:
            return
        counts["unclosed"] += int(total["pending_invocation"] is not None)
        counts["started"] += 1
        anchor = record["restart_anchor"]
        counts["process_segments"] += int(
            anchor["process_identity"] != total["last_anchor"]["process_identity"]
        )
        total.update(pending_invocation=invocation, last_anchor=anchor)
        return
    if total.get("last_completed_invocation") == invocation:
        return
    require(
        total["pending_invocation"] == invocation,
        "Cumulative completion has no matching start",
    )
    counts[record["outcome"]] += 1
    counts["detail_rows_dropped"] += record["dropped_rows"]
    counts["observer_errors"] += record["observer_errors"]
    counts["keys_dropped"] += _summary_add(total["counters"], record["counters"])
    for name, values in record["aggregates"].items():
        if name in total["aggregates"] or len(total["aggregates"]) < SUMMARY_KEYS:
            target = total["aggregates"].setdefault(name, {})
            counts["keys_dropped"] += _summary_add(target, values)
        else:
            counts["keys_dropped"] += 1
    total.update(pending_invocation=None, last_completed_invocation=invocation)


def _summary_boundary(total: dict[str, Any], record: dict[str, Any]) -> None:
    """Sum disjoint emitted intervals once, fenced by trace process and job order."""
    stage, measurement, job_id = (
        record["boundary"],
        record["measurement"],
        record["job_id"],
    )
    require(stage in SUMMARY_BOUNDARIES, "Unknown cumulative boundary")
    require(
        isinstance(job_id, int) and not isinstance(job_id, bool) and job_id > 0,
        "Invalid boundary job",
    )
    identity = measurement["process_identity"]
    require(
        identity == total["last_anchor"]["process_identity"],
        "Boundary does not belong to current observed process",
    )
    cursor = {
        "process_identity": identity,
        "job_id": job_id,
        "started_unix_s": measurement["started_unix_s"],
        "finished_unix_s": measurement["finished_unix_s"],
        "evidence_status": measurement["evidence_status"],
    }
    cursors = total.setdefault("boundary_cursors", {})
    previous = cursors.get(stage, {})
    if previous.get("process_identity") == identity:
        if previous == cursor:
            return
        require(job_id > previous["job_id"], "Reordered or conflicting boundary")
    outcome = measurement["evidence_status"]
    require(
        outcome in ("completed", "incomplete", "failed"), "Unknown boundary outcome"
    )
    delta = {
        "calls": 1,
        outcome: 1,
        "elapsed_s": measurement["elapsed_s"],
        "cpu_s": measurement["cpu_s"],
    }
    if measurement.get("children_cpu_s") is not None:
        delta.update(children_cpu_s=measurement["children_cpu_s"], children_cpu_calls=1)
    _summary_add(total.setdefault("boundaries", {}).setdefault(stage, {}), delta)
    cursors[stage] = cursor


def _summary_gap(path: Path, reason: str) -> None:
    """Retain the first loss when possible, never following a linked destination."""
    try:
        if not any(part.is_symlink() for part in path.parents):
            with path.with_suffix(".gap").open("x") as stream:
                stream.write(reason[:96] + "\n")
    except OSError:
        pass


@contextmanager
def _summary_writer(path: Path) -> Iterator[Path]:
    """Kernel-released, nonblocking observation ownership; stable lock inode."""
    import fcntl

    temporary, lock_path = path.with_suffix(".tmp"), path.with_suffix(".lock")
    require(
        not any(part.is_symlink() for part in (path, temporary, *path.parents)),
        "Linked cumulative destination",
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(lock_path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    with os.fdopen(descriptor, "rb") as lock:
        metadata = os.fstat(lock.fileno())
        require(
            stat.S_ISREG(metadata.st_mode) and metadata.st_nlink == 1,
            "Linked or nonregular cumulative lock",
        )
        # Like capsule_lease, never unlink the stable lock inode. Unlike scientific
        # ownership, contention drops only this observation and never waits.
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            if temporary.exists():
                metadata = temporary.lstat()
                require(
                    stat.S_ISREG(metadata.st_mode) and metadata.st_nlink == 1,
                    "Linked or nonregular cumulative temporary",
                )
                _summary_gap(
                    path, "Interrupted cumulative writer; uncommitted update lost"
                )
                LOGGER.warning(
                    "Recovering interrupted cumulative writer: %s", path.name
                )
                temporary.unlink()
            try:
                yield temporary
            finally:
                with suppress(OSError):
                    temporary.unlink(missing_ok=True)
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def _summary_initial(record: dict[str, Any], worker: str) -> dict[str, Any]:
    require("boundary" not in record, "Boundary lacks observed process registration")
    return {
        "format": SUMMARY_FORMAT,
        "worker": worker,
        "experiment_id": record["experiment_id"],
        "source_identity": record["source_identity"],
        "first_anchor": record["restart_anchor"],
        "last_anchor": record["restart_anchor"],
        "pending_invocation": None,
        "counts": dict.fromkeys(
            (
                "started",
                "completed",
                "failed",
                "unclosed",
                "keys_dropped",
                "detail_rows_dropped",
                "observer_errors",
            ),
            0,
        )
        | {"process_segments": 1},
        "aggregates": {},
        "counters": {},
        "scope": "Observed invocations and emitted cleanup/poll intervals only; gaps, disabled collection and offline time unknown. Inclusive phases overlap; never active time or makespan. First/latest anchors only; segment history not retained.",
    }


def observe_cumulative(work_dir: Path, record: dict[str, Any]) -> None:
    """Accumulate before detail trimming; never wait, reset old evidence or fsync.

    A stable kernel lock excludes active writers without waiting. After process
    death its next owner removes only the abandoned fixed temporary, marking loss.
    Old totals survive failures; a missing end is counted, never timed.
    """
    worker = record["worker"] if record["worker"] in SUMMARY_WORKERS else "other"
    root = work_dir / "pipeline" / "performance" / "runtime"
    path = root / f"cumulative-{worker}.json"
    try:
        with _summary_writer(path) as temporary:
            try:
                total = _summary_read(path)
            except FileNotFoundError:
                total = _summary_initial(record, worker)
            require(
                all(
                    total[key] == record[key]
                    for key in ("experiment_id", "source_identity")
                ),
                "Cumulative source or experiment changed",
            )
            _summary_update(total, record)
            raw = json.dumps(total, allow_nan=False)
            require(
                len(raw.encode()) <= MAX_SUMMARY_BYTES,
                "Cumulative capacity exhausted",
            )
            with temporary.open("x", encoding="utf-8") as stream:
                require(stream.write(raw) == len(raw), "Incomplete cumulative write")
            temporary.replace(path)
    except Exception as exc:  # pylint: disable=broad-exception-caught
        with suppress(Exception):
            LOGGER.warning("Cumulative observations incomplete: %s", type(exc).__name__)
        _summary_gap(path, type(exc).__name__)


def load_cumulative(work_dir: Path) -> tuple[list[dict[str, Any]], list[str]]:
    """Read five known summary files; expose failures and unresolved starts."""
    records, warnings = [], []
    root = work_dir / "pipeline" / "performance" / "runtime"
    for worker in SUMMARY_WORKERS:
        name = f"cumulative-{worker}"
        if (root / f"{name}.gap").exists() or (root / f"{name}.tmp").exists():
            warnings.append(
                f"{name}: lost update or interrupted writer; totals partial"
            )
        try:
            record = _summary_read(root / f"{name}.json")
            records.append(record)
            counts = record["counts"]
            if record["pending_invocation"] or any(
                counts[key] for key in ("unclosed", "keys_dropped", "observer_errors")
            ):
                warnings.append(
                    f"{name}: unfinished or missing observations; totals partial"
                )
            if any(
                row.get("incomplete", 0)
                for row in record.get("boundaries", {}).values()
            ):
                warnings.append(
                    f"{name}: interrupted boundary measured only until interruption"
                )
            if any(
                row.get("failed", 0) for row in record.get("boundaries", {}).values()
            ):
                warnings.append(
                    f"{name}: failed boundary measured until failure; worker failure evidence remains authoritative"
                )
        except FileNotFoundError:
            continue
        except (OSError, ValueError, KeyError, TypeError, OverflowError) as exc:
            warnings.append(
                f"{name}: {type(exc).__name__}; cumulative costs unavailable"
            )
    if not records:
        warnings.append("No cumulative observations; historical totals unavailable")
    return records, warnings
