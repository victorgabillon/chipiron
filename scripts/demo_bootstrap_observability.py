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


def main() -> int:
    """Generate bounded actual traces plus an explicitly illustrative four-worker view."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    resource.setrlimit(resource.RLIMIT_CPU, (30, 30))
    root = args.output
    root.mkdir(exist_ok=False)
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
