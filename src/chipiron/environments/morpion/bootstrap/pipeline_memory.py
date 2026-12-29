"""Cheap always-on RSS checkpoints for Morpion artifact-pipeline stages."""

import logging
import os
import resource
import stat
import sys
import tempfile
import time
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from collections.abc import Iterator

LOGGER = logging.getLogger(__name__)
_READER_CACHE: ContextVar[Path | None] = ContextVar(
    "managed_reader_cache", default=None
)


def contained_storage_directory(
    root: Path, directory: Path, *, create: bool = True
) -> Path:
    """Create only nonsymlinked directories on the accounted workspace device.

    As with native publication, parents must remain owned and stable while in use.
    This is operational placement, not a second storage or retention authority.
    """
    root = root.absolute()
    directory = directory.absolute()
    if not directory.is_relative_to(root) or ".." in directory.parts:
        message = "Managed storage must remain inside its workspace"
        raise ValueError(message)
    for path in (directory, *directory.parents):
        if path.is_symlink():
            message = "Managed storage cannot traverse symlinks"
            raise ValueError(message)
    device = root.stat().st_dev
    ancestor = directory
    while ancestor != root:
        if ancestor.exists() and ancestor.stat().st_dev != device:
            message = "Managed storage must use the workspace filesystem"
            raise ValueError(message)
        ancestor = ancestor.parent
    if create:
        directory.mkdir(parents=True, exist_ok=True)
    existing = directory
    while not existing.exists():
        existing = existing.parent
    if existing.stat().st_dev != device or not os.access(existing, os.W_OK | os.X_OK):
        message = (
            "Managed storage directory is not writable on the workspace filesystem"
        )
        raise ValueError(message)
    return directory


def native_scratch_root(work_dir: Path) -> Path:
    """Return the native scratch namespace, including retained interrupted sessions."""
    return work_dir / "resource_monitor" / "scratch"


def validate_managed_cache_overrides(work_dir: Path) -> None:
    """Keep optional native cache overrides inside the same accounted workspace."""
    for setting in (
        "CHIPIRON_EVALUATOR_INPUT_CACHE",
        "CHIPIRON_SHARED_PREPARATION_REUSE",
    ):
        raw = os.environ.get(setting + "_DIR")
        if os.environ.get(setting) == "1" and raw is not None:
            if not raw.strip():
                message = "Managed cache override must name an accounted directory"
                raise ValueError(message)
            contained_storage_directory(work_dir, Path(raw), create=False)
    split = os.environ.get("CHIPIRON_STATE_SPLIT_CACHE_DIR")
    if split is not None:
        if not split.strip():
            message = "Managed state-split cache must name an accounted directory"
            raise ValueError(message)
        contained_storage_directory(work_dir, Path(split), create=False)


def managed_temporary_directory() -> Path | None:
    """Verify child routing established by the monitor before interpreter startup."""
    if "MORPION_RESOURCE_MONITOR_PID" not in os.environ:
        return None
    work = os.environ.get("MORPION_WORK_DIR")
    scratch = os.environ.get("MORPION_SCRATCH_DIR")
    if not work or not scratch:
        message = "Managed scientific storage requires explicit workspace and scratch"
        raise ValueError(message)
    root = Path(work)
    directory = Path(scratch)
    if (
        not root.is_absolute()
        or not directory.is_absolute()
        or not directory.is_relative_to(native_scratch_root(root))
        or not directory.is_dir()
    ):
        message = "Managed temporary directory escaped native scratch"
        raise ValueError(message)
    if (
        os.environ.get("TMPDIR") != scratch
        or os.environ.get("SQLITE_TMPDIR") != scratch
        or Path(tempfile.gettempdir()) != directory
    ):
        message = (
            "Managed TMPDIR/SQLite routing must be set before process initialization"
        )
        raise ValueError(message)
    validate_managed_cache_overrides(root)
    return contained_storage_directory(root, directory, create=False)


def reader_cache_directory(
    cache_dir: str | Path | None = None, *, work_dir: Path | None = None
) -> Path | None:
    """Resolve existing cache_dir; independent library consumers keep their default."""
    if cache_dir is None:
        cache_dir = _READER_CACHE.get()
    scratch = managed_temporary_directory()
    if scratch is not None:
        root = Path(os.environ["MORPION_WORK_DIR"])
        if work_dir is not None and work_dir.resolve() != root.resolve():
            message = "Reader workspace differs from its managed process"
            raise ValueError(message)
        return contained_storage_directory(
            root,
            scratch / "readers" if cache_dir is None else Path(cache_dir),
            create=False,
        )
    if cache_dir is not None:
        return Path(cache_dir)
    if work_dir is not None:
        return contained_storage_directory(
            work_dir, native_scratch_root(work_dir) / "readers", create=False
        )
    return None


@contextmanager
def reader_cache_scope(directory: Path | None) -> Iterator[None]:
    """Propagate the launcher's existing invocation cache to nested validators."""
    token = _READER_CACHE.set(directory)
    try:
        yield
    finally:
        _READER_CACHE.reset(token)


def unlinked_disk_usage(root: Path, process_ids: list[int]) -> dict[str, int]:
    """Count held regular files once per inode, only for already-owned processes.

    SQLite spills and atomically replaced indices can have no directory entry.
    Named files belong exclusively to directory_disk_usage. This sampler is called
    at the native monitor cadence, never during graph/rollout decisions.
    """
    root = root.resolve()
    scratch = native_scratch_root(root)
    files: dict[tuple[int, int], tuple[int, bool]] = {}
    retry_deadline: float | None = None
    retries = 10
    for pid in process_ids:
        while True:
            try:
                process_files: dict[tuple[int, int], tuple[int, bool]] = {}
                for descriptor in Path(f"/proc/{pid}/fd").iterdir():
                    try:
                        info = descriptor.stat()
                        if info.st_nlink or not stat.S_ISREG(info.st_mode):
                            continue
                        target = Path(
                            os.readlink(descriptor).removesuffix(" (deleted)")
                        )
                        if target.is_relative_to(root):
                            process_files[info.st_dev, info.st_ino] = (
                                info.st_blocks * 512,
                                target.is_relative_to(scratch),
                            )
                    except FileNotFoundError, ProcessLookupError:
                        continue
                files.update(process_files)
                break
            except FileNotFoundError, ProcessLookupError:
                break
            except PermissionError as error:
                # exec/exit can temporarily remove procfs access on restricted
                # Linux. Retry the whole process inventory, never accept a partial
                # sample. One shared 50 ms budget bounds all retries in this sample.
                # An unreadable live owner still fails closed at that deadline.
                try:
                    fields = (
                        Path(f"/proc/{pid}/stat")
                        .read_text(encoding="utf-8")
                        .rsplit(") ", 1)[1]
                        .split()
                    )
                except FileNotFoundError, ProcessLookupError:
                    break
                except PermissionError as state_error:
                    state_error.add_note(
                        f"Managed unlinked-file accounting unavailable: pid={pid}, "
                        f"workspace={root}; FD and process-state access denied. "
                        "Process death is unconfirmed; refusing incomplete accounting. "
                        "Verify procfs/ptrace access for the managed owner."
                    )
                    raise
                state = fields[0]
                if state in {"Z", "X"}:
                    break
                now = time.monotonic()
                if retry_deadline is None:
                    retry_deadline = now + 0.05
                if now >= retry_deadline or retries == 0:
                    error.add_note(
                        f"Managed unlinked-file accounting unavailable: pid={pid}, "
                        f"observed_state={state}, "
                        f"observed_start_ticks={fields[19] if len(fields) > 19 else 'unknown'}, "
                        f"sampler_pid={os.getpid()}, sampler_euid={os.geteuid()}, "
                        f"workspace={root}; shared 0.05s/10-retry budget exhausted "
                        f"(retries_used={10 - retries}). "
                        "Process death is unconfirmed; refusing incomplete accounting. "
                        "Verify procfs/ptrace access for the managed owner."
                    )
                    raise
                retries -= 1
                time.sleep(min(0.005, retry_deadline - now))
    return {
        "workspace_bytes": sum(size for size, _ in files.values()),
        "scratch_bytes": sum(size for size, inside in files.values() if inside),
    }


def directory_disk_usage(root: Path) -> dict[str, int]:
    """Sample logical bytes and inode-aware allocation using the research monitor's accounting."""
    files = 0
    logical = 0
    allocation: dict[tuple[int, int], int] = {}
    for path in root.rglob("*"):
        try:
            if path.is_file():
                stat_result = path.stat()
                files += 1
                logical += stat_result.st_size
                allocation[stat_result.st_dev, stat_result.st_ino] = (
                    stat_result.st_blocks * 512
                )
        except FileNotFoundError:
            continue  # Publication can atomically rename a sampled staging file.
    return {
        "files": files,
        "logical_bytes": logical,
        "allocated_bytes": sum(allocation.values()),
    }


@dataclass(frozen=True, slots=True)
class CandidateCheckpointLoadMemoryForecast:
    """Forecast whether candidate checkpoint load has enough RAM headroom."""

    checkpoint_bytes: int | None
    checkpoint_mb: float | None
    headroom_factor: float
    min_headroom_mb: int
    estimated_load_mb: float
    required_post_load_available_mb: int | None
    required_pre_load_available_mb: float | None
    available_mb: float | None
    decision: Literal["run", "skip"]


def _available_ram_mb_from_meminfo_text(text: str) -> float | None:
    """Parse Linux /proc/meminfo text and return MemAvailable in MiB."""
    for line in text.splitlines():
        parts = line.split()
        if len(parts) < 2 or parts[0] != "MemAvailable:":
            continue
        try:
            available_kib = float(parts[1])
        except ValueError:
            return None
        return available_kib / 1024
    return None


def available_ram_mb() -> float | None:
    """Return system-wide available RAM in MiB when cheaply discoverable."""
    if sys.platform.startswith("linux"):
        try:
            available = _available_ram_mb_from_meminfo_text(
                Path("/proc/meminfo").read_text(encoding="utf-8")
            )
        except OSError:
            available = None
        if available is not None:
            return available

    try:
        available_pages = os.sysconf("SC_AVPHYS_PAGES")
        page_size = os.sysconf("SC_PAGE_SIZE")
    except AttributeError, OSError, ValueError:
        return None
    if available_pages <= 0 or page_size <= 0:
        return None
    return available_pages * page_size / (1024 * 1024)


def current_rss_mb() -> float | None:
    """Return current process RSS in MiB when available."""
    if sys.platform.startswith("linux"):
        try:
            statm = Path("/proc/self/statm").read_text(encoding="utf-8").split()
            resident_pages = int(statm[1])
            page_size = os.sysconf("SC_PAGE_SIZE")
            return resident_pages * page_size / (1024 * 1024)
        except OSError, ValueError, IndexError:
            pass

    try:
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    except AttributeError, OSError, ValueError:
        return None
    if rss <= 0:
        return None
    if sys.platform == "darwin":
        return rss / (1024 * 1024)
    return rss / 1024


def format_metric(value: object | None) -> object | None:
    """Render one optional metric compactly for structured logs."""
    if value is None:
        return None
    if isinstance(value, float):
        return round(value, 3)
    return value


def candidate_checkpoint_load_memory_forecast(
    *,
    checkpoint_path: Path,
    available_mb: float | None,
    min_available_ram_mb: int | None,
    headroom_factor: float,
    min_headroom_mb: int,
) -> CandidateCheckpointLoadMemoryForecast:
    """Forecast candidate-checkpoint load RAM from compressed artifact size."""
    try:
        checkpoint_bytes = checkpoint_path.stat().st_size
    except OSError:
        checkpoint_bytes = None
    checkpoint_mb = (
        None if checkpoint_bytes is None else checkpoint_bytes / (1024 * 1024)
    )
    if checkpoint_mb is None:
        estimated_load_mb = float(min_headroom_mb)
    else:
        estimated_load_mb = max(checkpoint_mb * headroom_factor, min_headroom_mb)

    if min_available_ram_mb is None or min_available_ram_mb <= 0:
        required_pre_load_available_mb = None
        decision: Literal["run", "skip"] = "run"
    else:
        required_pre_load_available_mb = min_available_ram_mb + estimated_load_mb
        decision = (
            "run"
            if available_mb is None or available_mb >= required_pre_load_available_mb
            else "skip"
        )

    return CandidateCheckpointLoadMemoryForecast(
        checkpoint_bytes=checkpoint_bytes,
        checkpoint_mb=checkpoint_mb,
        headroom_factor=headroom_factor,
        min_headroom_mb=min_headroom_mb,
        estimated_load_mb=estimated_load_mb,
        required_post_load_available_mb=min_available_ram_mb,
        required_pre_load_available_mb=required_pre_load_available_mb,
        available_mb=available_mb,
        decision=decision,
    )


def log_candidate_checkpoint_load_memory_forecast(
    *,
    stage: str,
    generation: int | None,
    action: str,
    checkpoint_path: Path,
    min_available_ram_mb: int | None,
    headroom_factor: float,
    min_headroom_mb: int,
) -> CandidateCheckpointLoadMemoryForecast:
    """Log and return one candidate checkpoint load memory forecast."""
    forecast = candidate_checkpoint_load_memory_forecast(
        checkpoint_path=checkpoint_path,
        available_mb=available_ram_mb(),
        min_available_ram_mb=min_available_ram_mb,
        headroom_factor=headroom_factor,
        min_headroom_mb=min_headroom_mb,
    )
    LOGGER.info(
        "[checkpoint-forecast] stage=%s generation=%s action=%s "
        "checkpoint_bytes=%s checkpoint_mb=%s headroom_factor=%s "
        "estimated_load_mb=%s min_headroom_mb=%s "
        "required_post_load_available_mb=%s required_pre_load_available_mb=%s "
        "available_mb=%s decision=%s",
        stage,
        format_metric(generation),
        action,
        forecast.checkpoint_bytes,
        format_metric(forecast.checkpoint_mb),
        format_metric(forecast.headroom_factor),
        format_metric(forecast.estimated_load_mb),
        forecast.min_headroom_mb,
        forecast.required_post_load_available_mb,
        format_metric(forecast.required_pre_load_available_mb),
        format_metric(forecast.available_mb),
        forecast.decision,
    )
    return forecast


def _ram_guard_enabled(required_mb: int | None) -> bool:
    """Return whether a minimum-available-RAM guard is configured."""
    return required_mb is not None and required_mb > 0


def has_min_available_ram(required_mb: int | None) -> bool:
    """Return whether the host has enough available RAM for a guarded action."""
    if not _ram_guard_enabled(required_mb):
        return True
    assert required_mb is not None
    available = available_ram_mb()
    return available is None or available >= required_mb


def log_available_ram_guard(
    *,
    stage: str,
    generation: int | None,
    action: str,
    required_mb: int | None,
) -> bool:
    """Log and return the available-RAM guard decision for one heavy action."""
    if not _ram_guard_enabled(required_mb):
        return True
    assert required_mb is not None
    available = available_ram_mb()
    should_run = available is None or available >= required_mb
    LOGGER.info(
        "[ram-guard] stage=%s generation=%s action=%s available_mb=%s required_mb=%s decision=%s",
        stage,
        format_metric(generation),
        action,
        format_metric(available),
        required_mb,
        "run" if should_run else "skip",
    )
    return should_run


def log_pipeline_memory(
    *,
    stage: str,
    event: str,
    generation: int | None = None,
    **metadata: object,
) -> None:
    """Log one lightweight pipeline memory marker."""
    metadata_text = " ".join(
        f"{key}={format_metric(value)}" for key, value in metadata.items()
    )
    if metadata_text:
        LOGGER.info(
            "[pipeline-memory] stage=%s generation=%s event=%s rss_mb=%s %s",
            stage,
            format_metric(generation),
            event,
            format_metric(current_rss_mb()),
            metadata_text,
        )
        return
    LOGGER.info(
        "[pipeline-memory] stage=%s generation=%s event=%s rss_mb=%s",
        stage,
        format_metric(generation),
        event,
        format_metric(current_rss_mb()),
    )


__all__ = [
    "CandidateCheckpointLoadMemoryForecast",
    "available_ram_mb",
    "candidate_checkpoint_load_memory_forecast",
    "current_rss_mb",
    "format_metric",
    "has_min_available_ram",
    "log_available_ram_guard",
    "log_candidate_checkpoint_load_memory_forecast",
    "log_pipeline_memory",
]
