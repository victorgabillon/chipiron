"""Owner-run four-way native runtime probe; only fresh synthetic work is accepted.

This is a fixed-work cost diagnostic, not installed or scientific qualification.
The cold baseline adds back P2a's removed validation but retains its cheap fences.
"""

import argparse
import gc
import importlib.metadata
import json
import os
import resource
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from contextlib import contextmanager, nullcontext, suppress
from pathlib import Path
from typing import Any

SOURCE = Path(__file__).resolve().parents[1]
MODES = ("cold_process", "cold_graph", "accepted_graph", "accepted_graph_p2a")
STEPS = ("grow1", "grow2", "activate", "grow3")


def write(path: Path, value: Any) -> None:
    """Keep completed observations even if a later arm hits its bound."""
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def source_pins(paths: Any, state: Any) -> list[str]:
    """Observe held immutable leases outside timed work, never remove artifacts."""
    from chipiron.environments.morpion.bootstrap.generation_publication_io import (
        capsule_lease,
        publication_records,
    )

    pinned = []
    for record in publication_records(state.metadata):
        try:
            with capsule_lease(
                paths.work_dir,
                record["id"],
                version=3,
                exclusive=True,
                nonblocking=True,
            ):
                pass
        except BlockingIOError:
            pinned.append(record["id"])
    return pinned


@contextmanager
def measured(patch: Any, *, reuse: bool) -> Any:
    """Count existing operations, with nested time excluded from their own cost."""
    from chipiron.environments.morpion.bootstrap import generation_publication as pub
    from chipiron.environments.morpion.bootstrap import generation_publication_io as io
    from chipiron.environments.morpion.bootstrap import (
        prediction_origin_publication as origins,
    )
    from chipiron.environments.morpion.bootstrap.checkpoint_patch_receipts import (
        GrowthPatchReceiptSession,
    )
    from chipiron.environments.morpion.bootstrap.runtime.runner import (
        AnemoneMorpionSearchRunner as Runner,
    )

    if not reuse:
        validate = pub.DurableGenerationPublication.validate_state

        def duplicate(self: Any, state: Any) -> Any:
            descriptor = validate(self, state)
            if state.metadata[io.PUBLICATION_KEY].get("evaluator_contract") is not None:
                io.committed_evaluator(self.paths.work_dir, state)
            return descriptor

        patch.setattr(pub.DurableGenerationPublication, "validate_state", duplicate)
    results: Any = defaultdict(lambda: {"calls": 0, "wall_s": 0.0, "exclusive_s": 0.0})
    stack: list[list[float]] = []

    def observe(original: Any, name: str) -> Any:
        def timed(*args: Any, **kwargs: Any) -> Any:
            started = time.perf_counter()
            nested = [0.0]
            stack.append(nested)
            try:
                return original(*args, **kwargs)
            finally:
                elapsed = time.perf_counter() - started
                stack.pop()
                if stack:
                    stack[-1][0] += elapsed
                result = results[name]
                result["calls"] += 1
                result["wall_s"] += elapsed
                result["exclusive_s"] += elapsed - nested[0]

        return timed

    for target, name in (
        (io, "validate_capsule"),
        (io, "artifact_digest"),
        (origins, "read_prediction_evidence"),
        (origins, "restore_prediction_origins"),
    ):
        original = getattr(target, name)
        wrapped = observe(original, name)
        # Observe already imported aliases too, without counting one call twice.
        for module in list(sys.modules.values()):
            if module is not None and getattr(module, "__name__", "").startswith(
                "chipiron."
            ):
                for key, value in list(vars(module).items()):
                    if value is original:
                        patch.setattr(module, key, wrapped)
    for target, name in (
        (Runner, "load_or_create"),
        (Runner, "_load_runtime_from_checkpoint"),
        (Runner, "validate_model_refresh_certificates"),
        (Runner, "save_checkpoint"),
        (Runner, "export_closed_scientific_snapshot"),
        (GrowthPatchReceiptSession, "prepare_growth"),
        (GrowthPatchReceiptSession, "prepare_activation"),
        (GrowthPatchReceiptSession, "_commit_owned"),
    ):
        patch.setattr(target, name, observe(getattr(target, name), name))
    yield results


def child(args: argparse.Namespace) -> None:
    """Run native fixture operations only in the parent's new private directory."""
    import pytest
    import torch

    import chipiron
    from chipiron.environments.morpion.bootstrap import model_activation as activation
    from chipiron.environments.morpion.bootstrap.accepted_growth_runtime import (
        AcceptedGrowthRuntime,
        persistent_growth_runtime,
    )
    from chipiron.environments.morpion.bootstrap.bootstrap_args import (
        MorpionBootstrapArgs,
    )
    from chipiron.environments.morpion.bootstrap.bootstrap_paths import (
        MorpionBootstrapPaths,
    )
    from chipiron.environments.morpion.bootstrap.config import (
        MorpionBootstrapRolloutConfig,
        load_bootstrap_config,
    )
    from chipiron.environments.morpion.bootstrap.generation_publication_io import (
        object_digest,
    )
    from chipiron.environments.morpion.bootstrap.launcher import _scientific_args
    from chipiron.environments.morpion.bootstrap.run_state import (
        load_bootstrap_run_state,
    )
    from tests.environments.morpion_activation_helpers import setup_activation
    from tests.environments.morpion_fenced_dataset_helpers import local_leaderboard
    from tests.environments.test_morpion_accepted_runtime import cold, grow_cached
    from tests.environments.test_morpion_model_activation_edges import propose
    from tests.environments.test_morpion_unique_node_budget import payload

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(1729)
    root = args.fixture
    assert Path(chipiron.__file__).resolve().is_relative_to(SOURCE / "src")
    write(
        root / "runtime.json",
        {
            "python": sys.executable,
            "source": chipiron.__file__,
            "dependencies": {
                n: importlib.metadata.version(n)
                for n in ("torch", "algorhino-anemone", "algorhino-coral", "pytest")
            },
        },
    )
    with pytest.MonkeyPatch.context() as patch:
        local_leaderboard(patch, root)
        if args.child == "prepare":
            setup_activation(
                root / "work",
                count=args.nodes,
                branch_limit=2_000_000_000,
                model_only_activation=True,
                blend_alpha=0.1,
                queued_reevaluation=True,
                rollout=MorpionBootstrapRolloutConfig(
                    enabled=True,
                    max_extra_steps=2,
                    allocation_count=1,
                    random_seed=13,
                    allocation_random_seed=17,
                ),
            )
            return
        if not (root / "work").exists():
            shutil.copytree(root.parent / "seed" / "work", root / "work")
        paths = MorpionBootstrapPaths.from_work_dir(root / "work")
        bootstrap = _scientific_args(
            MorpionBootstrapArgs(paths.work_dir),
            load_bootstrap_config(paths.bootstrap_config_path),
        )
        initial = load_bootstrap_run_state(paths.run_state_path)
        stages = STEPS if args.step is None else (args.step,)
        scope = (
            persistent_growth_runtime()
            if args.mode.startswith("accepted_graph")
            else nullcontext(AcceptedGrowthRuntime())
        )
        with scope as cache:
            for step in stages:
                with (
                    pytest.MonkeyPatch.context() as timing_patch,
                    measured(
                        timing_patch, reuse=args.mode.endswith("p2a")
                    ) as observations,
                ):
                    started, cpu = time.perf_counter(), time.process_time()
                    if step == "activate":
                        assert propose(bootstrap).patch_written
                        request = activation.prepare_model_activation_request(
                            paths, training_generation=1
                        )
                        activation.activate_model(paths, request)
                    else:
                        grow_cached(bootstrap, paths, cache)
                    elapsed, cpu_s = (
                        time.perf_counter() - started,
                        time.process_time() - cpu,
                    )
                cleanup_start = time.perf_counter()
                gc.collect()
                cleanup_s = time.perf_counter() - cleanup_start
                import psutil

                state = load_bootstrap_run_state(paths.run_state_path)
                write(
                    root / f"{step}.json",
                    {
                        "wall_s": elapsed,
                        "cpu_s": cpu_s,
                        "operations": observations,
                        "retained_rss_bytes": psutil.Process().memory_info().rss,
                        "generation": state.generation,
                        "nodes": state.tree_size_at_last_save,
                        "cache_retained": cache.state is not None,
                        "retained_source_pins": source_pins(paths, state),
                        "retained_disk_bytes": retained_bytes(root),
                        "boundary_gc_s": cleanup_s,
                    },
                )
            if args.step is None or args.step == STEPS[-1]:
                state = load_bootstrap_run_state(paths.run_state_path)
                reference = cold(paths, state)
                try:
                    if cache.runner is not None:
                        assert payload(reference) == payload(cache.runner)
                    before = object_digest(payload(reference))
                    reference.grow(1)
                    after = object_digest(payload(reference))
                    if cache.runner is not None:
                        cache.runner.grow(1)
                        assert payload(reference) == payload(cache.runner)
                    write(
                        root / "oracle.json",
                        {
                            "accepted_graph": before,
                            "next_selection_graph": after,
                            "initial_generation": initial.generation,
                            "final_generation": state.generation,
                        },
                    )
                finally:
                    reference.discard_uncommitted_runtime()
        assert not source_pins(paths, state), "Worker exit retained a source pin"
        gc.collect()
        write(
            root / "shutdown.json",
            {
                "retained_source_pins": [],
                "retained_rss_bytes": psutil.Process().memory_info().rss,
            },
        )


def retained_bytes(root: Path) -> int:
    """Count physical allocated blocks once; all arms use private, non-hardlinked copies."""
    seen = set()
    total = 0
    for path in root.rglob("*"):
        try:
            stat = path.stat(follow_symlinks=False)
        except FileNotFoundError:
            continue
        key = stat.st_dev, stat.st_ino
        if key not in seen:
            total += stat.st_blocks * 512
            seen.add(key)
    return total


def bounded(
    command: list[str],
    root: Path,
    log: Path,
    deadline: float,
    env: dict[str, str],
    args: argparse.Namespace,
) -> dict[str, Any]:
    """Stop only this child group on the shared wall/RSS/disk/free-space guards."""
    import psutil

    started = time.monotonic()
    cpu_before = resource.getrusage(resource.RUSAGE_CHILDREN)
    peak = 0
    with (
        log.open("w") as output,
        subprocess.Popen(
            command,
            env=env,
            stdout=output,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        ) as process,
    ):
        try:
            while process.poll() is None:
                try:
                    group = [psutil.Process(process.pid)]
                    group += group[0].children(recursive=True)
                except psutil.NoSuchProcess:
                    continue
                rss = 0
                for item in group:
                    with suppress(psutil.NoSuchProcess):
                        rss += item.memory_info().rss
                peak = max(peak, rss)
                if (
                    time.monotonic() >= deadline
                    or rss > args.memory_mib * 2**20
                    or retained_bytes(root) > args.disk_mib * 2**20
                    or shutil.disk_usage(root).free < 20 * 2**30
                ):
                    message = "Probe reached its time, memory, disk or free-space guard"
                    raise RuntimeError(message)
                time.sleep(0.5)
            if process.returncode:
                message = f"Native fixture failed; inspect {log}"
                raise RuntimeError(message)
        finally:
            with suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                with suppress(ProcessLookupError):
                    os.killpg(process.pid, signal.SIGKILL)
                process.wait()
    cpu_after = resource.getrusage(resource.RUSAGE_CHILDREN)
    return {
        "process_cpu_s": (
            cpu_after.ru_utime
            + cpu_after.ru_stime
            - cpu_before.ru_utime
            - cpu_before.ru_stime
        ),
        "process_wall_s": time.monotonic() - started,
        "sampled_peak_rss_bytes": peak,
        "retained_disk_bytes": retained_bytes(root),
    }


def owner(args: argparse.Namespace) -> None:
    """Prepare once, compare four fixed-work arms, keep all outcomes and originals."""

    def identity() -> dict[str, Any]:
        return {
            "commit_tree": subprocess
            .check_output(["git", "rev-parse", "HEAD", "HEAD^{tree}"], cwd=SOURCE)
            .decode()
            .splitlines(),
            "status": subprocess.check_output(
                ["git", "status", "--porcelain"], cwd=SOURCE
            ).decode(),
        }

    assert args.output_root is not None and args.python is not None
    root = Path(tempfile.mkdtemp(prefix="accepted-runtime-", dir=args.output_root))
    print(f"Evidence: {root}", flush=True)
    before = identity()
    assert not before["status"], "Use the sealed clean local candidate"
    write(root / "source.json", before)
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("PYTHON", "MORPION_", "CHIPIRON_", "PYTEST_"))
    }
    env.update(
        PYTHONDONTWRITEBYTECODE="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        PIP_NO_INDEX="1",
        UV_OFFLINE="1",
        TMPDIR=str(root),
        CHIPIRON_OUTPUT_DIR=str(root / "output"),
    )
    deadline = time.monotonic() + args.max_seconds
    results: dict[str, Any] = {}

    def invoke(kind: str, fixture: Path, mode: str, step: str | None = None) -> Any:
        command = [
            str(args.python),
            "-I",
            "-B",
            str(Path(__file__).resolve()),
            "--child",
            kind,
            "--fixture",
            str(fixture),
            "--mode",
            mode,
            "--nodes",
            str(args.nodes),
        ]
        if step is not None:
            command += ["--step", step]
        return bounded(
            command, root, fixture / f"{step or kind}.log", deadline, env, args
        )

    status = "FAIL"
    try:
        seed = root / "seed"
        seed.mkdir()
        results["preparation"] = invoke("prepare", seed, MODES[0])
        for mode in MODES:
            case = root / mode
            case.mkdir()
            print(f"Comparing {mode}", flush=True)
            results[mode] = (
                [invoke("case", case, mode, step) for step in STEPS]
                if mode == "cold_process"
                else [invoke("case", case, mode)]
            )
        oracles = [
            json.loads((root / mode / "oracle.json").read_text()) for mode in MODES
        ]
        assert (
            len({v["accepted_graph"] for v in oracles})
            == len({v["next_selection_graph"] for v in oracles})
            == 1
        )
        runtime = json.loads((seed / "runtime.json").read_text())
        assert all(
            json.loads((root / mode / "runtime.json").read_text()) == runtime
            for mode in MODES
        ), "Runtime identity differs between arms"
        assert identity() == before, "Source changed during comparison"
        status = "PASS"
    finally:
        write(
            root / "RESULT.json",
            {
                "status": status,
                "bounds": {
                    k: vars(args)[k]
                    for k in ("max_seconds", "memory_mib", "disk_mib", "nodes")
                },
                "processes": results,
                "source": before,
                "runtime": json.loads((seed / "runtime.json").read_text())
                if (seed / "runtime.json").is_file()
                else None,
                "limits": "Synthetic linear evaluator with little history. Cold baselines retain P2a's stat fences. Sampled resource guards can overshoot between samples; all retained outputs count. Per-step operations have inclusive/exclusive timing; do not sum nested inclusive costs. Oracle work is outside step timing but inside process totals.",
            },
        )
    print(f"{status} {root / 'RESULT.json'}", flush=True)


def main() -> None:
    """Expose one bounded offline owner command, no install or existing input path."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--python", type=Path)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--nodes", type=int, default=100000)
    parser.add_argument("--max-seconds", type=int, default=2700)
    parser.add_argument("--memory-mib", type=int, default=16384)
    parser.add_argument("--disk-mib", type=int, default=8192)
    parser.add_argument("--child", choices=("prepare", "case"), help=argparse.SUPPRESS)
    parser.add_argument("--fixture", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--mode", choices=MODES, help=argparse.SUPPRESS)
    parser.add_argument("--step", choices=STEPS, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not (
        8 <= args.nodes <= 110000
        and 1 <= args.max_seconds <= 2700
        and 1 <= args.memory_mib <= 16384
        and 1 <= args.disk_mib <= 8192
    ):
        parser.error(
            "Require nodes 8..110000, seconds 1..2700, memory MiB 1..16384, disk MiB 1..8192"
        )
    sys.path[:0] = [str(SOURCE / "src"), str(SOURCE)]
    if args.child:
        assert args.fixture is not None and args.fixture.is_relative_to(
            Path(os.environ["TMPDIR"])
        )
        child(args)
    else:
        if args.output_root is None or args.python is None:
            parser.error(
                "Pass --output-root and --python using existing compatible tooling"
            )
        owner(args)


if __name__ == "__main__":
    main()
