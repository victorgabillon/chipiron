"""Tiny deterministic non-scientific fixture, phase report and paired overhead.

At most3MiB fixture/diagnostics and30seconds CPU. No graph, model, install or
scientific RNG. Measured numbers characterize this fixture only. No production
speedup/qualification follows. Existing caches are neither warmed nor evicted.
"""

import argparse
import json
import os
import platform
import resource
import statistics
import time
from pathlib import Path

from chipiron.bootstrap.integrity import file_digest
from chipiron.bootstrap.observation import count, event, observed, phase
from chipiron.environments.morpion.bootstrap.performance_trace import ENV, observed_job
from chipiron.environments.morpion.bootstrap.phase_report import (
    load_traces,
    render_html,
    summarize,
)


@observed("fixture.cpu")
def work() -> int:
    """Execute a fixed CPU-only integer reduction; no scientific algorithm or mutable state."""
    return sum(range(1_000_000))


@observed_job("growth")
def invoke(payload: Path) -> int:
    """One fixed macro invocation, measured identically with tracing on/off."""
    for _ in range(4):
        file_digest(payload)
        count("fixture.existing_counter", 1)
    return work()


def failed_publication() -> None:
    """Raise one deterministic demonstration error without creating a root."""
    message = "demonstration-only failed publication; no scientific root exists"
    raise ValueError(message)


@observed_job("growth")
def representative_work(payloads: tuple[Path, ...], profile: str) -> int:
    """Run fixed synthetic macro/closure/fanout controls without scientific state."""
    result = 0
    if profile == "cpu_macro":
        with phase("fixture.preparation"):
            count("fixture.items", 5_000_000)
        with phase("fixture.execution"):
            result = sum(range(5_000_000))
    elif profile == "dependency_reads":
        with phase("fixture.dependencies"):
            for i in range(16):
                file_digest(payloads[i % len(payloads)])
                count("fixture.references")
        with phase("fixture.materialization"):
            result = sum(range(500_000))
    elif profile == "short_phases":
        for _ in range(256):
            with phase("fixture.short", detail=False):
                result += sum(range(1000))
                count("fixture.items", 1000)
    else:
        raise ValueError(profile)
    return result


def representative(root: Path) -> int:
    """Compare seven alternating pairs per fixed profile; cap CPU and storage."""
    first, linked, copied = (root / name for name in ("payload", "hardlink", "copy"))
    first.write_bytes(b"0123456789abcdef" * 4096)
    os.link(first, linked)
    copied.write_bytes(first.read_bytes())
    expected = {
        "cpu_macro": 12_499_997_500_000,
        "dependency_reads": 124_999_750_000,
        "short_phases": 127_872_000,
    }
    previous = os.environ.get(ENV)
    results = {}
    before = resource.getrusage(resource.RUSAGE_SELF)
    try:
        for profile, answer in expected.items():
            trials: dict[str, list[float]] = {"disabled": [], "enabled": []}
            for repeat in range(7):
                for mode in (
                    ("disabled", "enabled")
                    if repeat % 2 == 0
                    else ("enabled", "disabled")
                ):
                    if mode == "enabled":
                        os.environ[ENV] = str(root)
                    else:
                        os.environ.pop(ENV, None)
                    start = time.perf_counter()
                    values = [
                        representative_work((first, linked, copied), profile)
                        for _ in range(3)
                    ]
                    trials[mode].append((time.perf_counter() - start) / 3)
                    assert values == [answer] * 3
            paired = [
                on - off
                for on, off in zip(trials["enabled"], trials["disabled"], strict=True)
            ]
            results[profile] = {
                "trials_per_invocation_s": trials,
                "paired_deltas_s": paired,
                "median_paired_delta_s": statistics.median(paired),
                "paired_delta_range_s": [min(paired), max(paired)],
                "paired_delta_stdev_s": statistics.stdev(paired),
                "median_ratio": statistics.median(trials["enabled"])
                / statistics.median(trials["disabled"]),
                "result": answer,
            }
        after = resource.getrusage(resource.RUSAGE_SELF)
        summary = load_traces(root)
        (root / "actual-summary.json").write_text(json.dumps(summary, indent=2))
        (root / "actual-report.html").write_text(render_html(summary))
        result = {
            "scope": "paired synthetic representative controls; NOT production qualification",
            "source": os.environ.get("CHIPIRON_BOOTSTRAP_TRACE_SOURCE", "unspecified"),
            "python": platform.python_version(),
            "pairs_per_profile": 7,
            "invocations_per_arm": 3,
            "profiles": results,
            "workloads": {
                "cpu_macro": "5M integer sum; two macro spans and one scalar counter",
                "dependency_reads": "16 existing SHA256 reads of 64KiB across three paths/two inodes/one content, then 500k integer sum; 1MiB logical per invocation",
                "short_phases": "256 short serial spans (details disabled), counters and 1000-integer reductions; deliberately unfavorable granularity",
            },
            "resource": {
                "user_cpu_s": after.ru_utime - before.ru_utime,
                "system_cpu_s": after.ru_stime - before.ru_stime,
                "process_lifetime_maxrss_kib": after.ru_maxrss,
            },
            "cache": "uncontrolled page cache; tiny repeated payload; alternating order, no eviction",
            "limits": "21 invocations/mode/profile, one process, includes observer initialization/report-slot writes; no multiprocessing/GPU/scientific graph/history or production contention; no statistical production bound",
            "baseline": "same instrumented functions with collection disabled, not historical unwrapped code",
        }
        (root / "overhead.json").write_text(json.dumps(result, indent=2))
        print(json.dumps(result))
    finally:
        if previous is None:
            os.environ.pop(ENV, None)
        else:
            os.environ[ENV] = previous
    return 0


def main() -> int:
    """Generate bounded actual traces plus an explicitly illustrative four-worker view."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--representative", action="store_true")
    args = parser.parse_args()
    resource.setrlimit(resource.RLIMIT_CPU, (30, 30))
    root = args.output
    root.mkdir(exist_ok=False)
    if args.representative:
        return representative(root)
    payload = root / "fixture.dat"
    payload.write_bytes(b"bounded non-scientific fixture\n" * 32)
    previous = os.environ.get(ENV)
    trials: dict[str, list[float]] = {"disabled": [], "enabled": []}
    try:
        for repeat in range(5):
            for mode in (
                ("disabled", "enabled") if repeat % 2 == 0 else ("enabled", "disabled")
            ):
                if mode == "enabled":
                    os.environ[ENV] = str(root)
                else:
                    os.environ.pop(ENV, None)
                started = time.perf_counter()
                values = [invoke(payload) for _ in range(4)]
                trials[mode].append(time.perf_counter() - started)
                assert values == [499999500000] * 4
        os.environ[ENV] = str(root)
        from chipiron.environments.morpion.bootstrap.performance_trace import (
            trace_scope,
        )

        for worker in ("growth", "dataset", "training", "reevaluation"):
            with trace_scope(worker), phase(f"{worker}.total"):
                event("growth.before", nodes=100)
                with phase(f"{worker}.preparation"):
                    file_digest(payload)
                    file_digest(payload)
                with phase(
                    "checkpoint.prepare"
                    if worker == "growth"
                    else f"{worker}.execution"
                ):
                    work()
                event("growth.after", nodes=120, expansion_s=0.1)
        try:
            with trace_scope("checkpoint"), phase("checkpoint.authority_publication"):
                failed_publication()
        except ValueError:
            pass
        summary = load_traces(root)
        (root / "actual-report.html").write_text(render_html(summary))
        (root / "actual-summary.json").write_text(json.dumps(summary, indent=2))
        # Four-way concurrency is an illustration, not fabricated measured data.
        illustrative = []
        for i, worker in enumerate(("growth", "dataset", "training", "reevaluation")):
            illustrative.append({
                "worker": worker,
                "session_id": "ILLUSTRATIVE",
                "process_identity": f"demo:{i}",
                "boot_id": "illustrative",
                "invocation_id": f"ILLUSTRATIVE-{i}",
                "unix_anchor_s": 100 + i,
                "outcome": "completed",
                "total": {
                    "started_unix_s": 100 + i,
                    "finished_unix_s": 110 + i,
                    "elapsed_s": 10,
                },
                "phases": [
                    {
                        "phase": f"{worker}.ILLUSTRATIVE",
                        "start_s": 0,
                        "elapsed_s": 10,
                        "self_s": 10,
                    }
                ],
                "aggregates": {},
            })
        example = summarize(
            illustrative,
            [
                "ILLUSTRATIVE four-worker overlap; synthetic coordinates, not a measured multiprocess experiment."
            ],
        )
        (root / "four-worker-example.html").write_text(render_html(example))
        disabled, enabled = (
            statistics.median(trials[key]) for key in ("disabled", "enabled")
        )
        result = {
            "scope": "CPU macro microfixture only; not production qualification",
            "python": platform.python_version(),
            "source": os.environ.get("CHIPIRON_BOOTSTRAP_TRACE_SOURCE", "unspecified"),
            "workload": "sum(range(1000000)) + four hashes of a fixed992-byte fixture + four counters per invocation",
            "pairs": 5,
            "invocations_per_pair_arm": 4,
            "trials_s": trials,
            "median_disabled_s": disabled,
            "median_enabled_s": enabled,
            "median_delta_per_invocation_s": (enabled - disabled) / 4,
            "median_ratio": enabled / disabled,
            "cache": "uncontrolled filesystem cache; alternating order; no eviction",
            "noise": "5 paired samples; no statistical production bound; process resource reads and diagnostic writes included",
            "report": str(root / "actual-report.html"),
            "illustration": str(root / "four-worker-example.html"),
        }
        (root / "overhead.json").write_text(json.dumps(result, indent=2))
        print(json.dumps(result))
    finally:
        if previous is None:
            os.environ.pop(ENV, None)
        else:
            os.environ[ENV] = previous
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
