"""Observe a hosted test command without buffering failures or changing its scope.

Sampled RSS sums shared pages and is not physical storage/memory accounting. The
receipt is diagnostic only; unavailable observations remain null, never zero.
"""

import argparse
import json
import os
import resource
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

import psutil


def read_optional(path: str) -> str | None:
    """Keep missing kernel observations explicitly unknown."""
    try:
        return Path(path).read_text().strip()
    except OSError:
        return None


def host_identity() -> dict[str, Any]:
    """Describe actual capacity, rather than infer it from a workflow label."""
    cpuinfo = read_optional("/proc/cpuinfo") or ""
    return {
        "cpu_model": next(
            (
                line.split(":", 1)[1].strip()
                for line in cpuinfo.splitlines()
                if line.startswith("model name")
            ),
            None,
        ),
        "affinity": sorted(os.sched_getaffinity(0)),
        "logical_cpus": os.cpu_count(),
        "memory_bytes": psutil.virtual_memory().total,
        "cpu_max": read_optional("/sys/fs/cgroup/cpu.max"),
        "memory_max": read_optional("/sys/fs/cgroup/memory.max"),
    }


def pressure() -> dict[str, str | None]:
    """Retain inexpensive kernel counters for later paired-run analysis."""
    return {
        name: read_optional(f"/proc/pressure/{name}")
        for name in ("cpu", "io", "memory")
    }


def observe(command: list[str], output: Path, *, interval: float = 2.0) -> int:
    """Wait natively while sampling only this command's descendant processes."""
    started = time.monotonic()
    before = resource.getrusage(resource.RUSAGE_CHILDREN)
    record: dict[str, Any] = {
        "diagnostic_only": True,
        "host": host_identity(),
        "command": command,
        "pressure_before": pressure(),
        "sample_interval_seconds": interval,
        "sample_count": 0,
        "sampled_rss_sum_peak_bytes": None,
        "sampled_process_count_peak": None,
        "sampled_thread_count_peak": None,
        "host_available_memory_min_bytes": None,
        "sampling_errors": [],
    }
    stop = threading.Event()
    with subprocess.Popen(command) as child:

        def sample() -> None:
            try:
                parent = psutil.Process(child.pid)
                processes = [parent, *parent.children(recursive=True)]
                rss, threads, count = 0, 0, 0
                for process in processes:
                    try:
                        rss += process.memory_info().rss
                        threads += process.num_threads()
                        count += 1
                    except psutil.NoSuchProcess:
                        continue
                if count:
                    record["sample_count"] += 1
                    for key, value in (
                        ("sampled_rss_sum_peak_bytes", rss),
                        ("sampled_process_count_peak", count),
                        ("sampled_thread_count_peak", threads),
                    ):
                        previous = record[key]
                        record[key] = (
                            value if previous is None else max(previous, value)
                        )
                available = psutil.virtual_memory().available
                previous = record["host_available_memory_min_bytes"]
                record["host_available_memory_min_bytes"] = (
                    available if previous is None else min(previous, available)
                )
            except psutil.NoSuchProcess:
                return
            except (OSError, psutil.Error) as error:
                if len(record["sampling_errors"]) < 10:
                    record["sampling_errors"].append(f"{type(error).__name__}: {error}")

        def sampling() -> None:
            while not stop.wait(interval):
                sample()

        sample()
        sampler = threading.Thread(target=sampling, daemon=True)
        sampler.start()
        try:
            status = child.wait()
        finally:
            stop.set()
            sampler.join()
    after = resource.getrusage(resource.RUSAGE_CHILDREN)
    record.update({
        "exit_code": status,
        "elapsed_seconds": time.monotonic() - started,
        "waited_children_user_seconds": after.ru_utime - before.ru_utime,
        "waited_children_system_seconds": after.ru_stime - before.ru_stime,
        "pressure_after": pressure(),
        "cgroup_memory_peak": read_optional("/sys/fs/cgroup/memory.peak"),
    })
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(record, indent=2) + "\n")
    return status


def main() -> None:
    """Keep the command's original stdout/stderr and exit status."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command:
        parser.error("a command is required after --")
    raise SystemExit(observe(command, args.output))


if __name__ == "__main__":
    main()
