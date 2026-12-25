"""Owner-run native queue/Growth cost probe on newly generated tiny-linear fixtures.

No existing scientific workspace is accepted. This compares the current source
with a cold 256-row producer, a retained 2048-row producer, and Growth alone.
It is not a Transformer search experiment or an old-revision A/B qualification.
"""

import argparse
import hashlib
import importlib.metadata
import json
import os
import shutil
import signal
import statistics
import subprocess
import sys
import tempfile
import time
from contextlib import nullcontext, suppress
from dataclasses import asdict
from pathlib import Path
from typing import Any

SOURCE = Path(__file__).resolve().parents[1]
MODES = ("growth_only", "cold_256", "retained_2048")
PROBE_CONTRACT = "fresh_model_refresh_v2"


def write(path: Path, data: Any) -> None:
    """Publish small evidence atomically for the cooperating fixture processes."""
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2) + "\n")
    temporary.replace(path)


def identity() -> dict[str, Any]:
    """Record the actual edited tree, not just the parent commit."""

    def git(*args: str) -> bytes:
        return subprocess.check_output(["git", *args], cwd=SOURCE)

    return {
        "commit_tree": git("rev-parse", "HEAD", "HEAD^{tree}").decode().splitlines(),
        "diff_sha256": hashlib.sha256(git("diff", "--binary", "HEAD")).hexdigest(),
        "status": git("status", "--porcelain").decode(),
    }


def child_command(kind: str, root: Path, args: argparse.Namespace) -> list[str]:
    """Children remain in the bounded case process group."""
    return [
        sys.executable,
        "-I",
        "-B",
        str(Path(__file__).resolve()),
        "--child",
        kind,
        "--fixture",
        str(root),
        "--mode",
        args.mode,
        "--nodes",
        str(args.nodes),
        "--growth-cycles",
        str(args.growth_cycles),
    ]


def produce(root: Path, args: argparse.Namespace, *, once: bool = False) -> None:
    """Use the real producer and one retained reader/model lifetime when requested."""
    from chipiron.environments.morpion.bootstrap.bootstrap_args import (
        MorpionBootstrapArgs,
    )
    from chipiron.environments.morpion.bootstrap.config import load_bootstrap_config
    from chipiron.environments.morpion.bootstrap.launcher import _scientific_args
    from chipiron.environments.morpion.bootstrap.reevaluation_reader_source import (
        persistent_reevaluation_reader,
    )
    from chipiron.environments.morpion.bootstrap.reevaluation_worker import (
        run_morpion_reevaluation_worker_once,
    )

    work = root / "work"
    bootstrap = _scientific_args(
        MorpionBootstrapArgs(work),
        load_bootstrap_config(work / "bootstrap_config.json"),
    )
    rows = 256 if args.mode == "cold_256" else 2048
    scope = (
        persistent_reevaluation_reader()
        if args.mode == "retained_2048"
        else nullcontext()
    )
    started = time.monotonic()
    with scope:
        while not (root / "stop").exists():
            if args.mode == "cold_256" and not once:
                subprocess.run(child_command("chunk", root, args), check=True)
                result = json.loads((root / "last-chunk.json").read_text())
            else:
                value = run_morpion_reevaluation_worker_once(
                    bootstrap,
                    max_nodes_per_patch=rows,
                    use_streaming_sharded_reader=True,
                    allow_scientific_v2=True,
                    reader_cache_dir=root / "reader-cache",
                )
                result = asdict(value)
                write(root / "last-chunk.json", result)
            if result["patch_written"]:
                write(
                    root / "ready.json",
                    {"first_or_latest_chunk_s": time.monotonic() - started},
                )
            if once or (result.get("completed_full_pass_count") or 0) > 0:
                break
            if not result["patch_written"]:
                time.sleep(0.1)
    write(
        root / ("chunk-done.json" if once else "producer-done.json"),
        {"seconds": time.monotonic() - started},
    )


def prepare_fixture(root: Path, args: argparse.Namespace, patch: Any) -> Any:
    """Activate genuinely new weights before measuring fresh prediction application."""
    import torch

    from chipiron.environments.morpion.bootstrap import reevaluation_queue as queue
    from chipiron.environments.morpion.bootstrap.model_activation import (
        activate_model,
        prepare_model_activation_request,
    )
    from chipiron.environments.morpion.bootstrap.prediction_ema import (
        inference_identity,
    )
    from chipiron.environments.morpion.players.evaluators.neural_evaluator import (
        load_morpion_evaluator_from_model_bundle,
    )
    from tests.environments.morpion_activation_helpers import setup_activation
    from tests.environments.morpion_fenced_dataset_helpers import local_leaderboard

    torch.manual_seed(1729)
    patch.setitem(
        queue.DEFAULT_POLICY, "chunk_rows", 256 if args.mode == "cold_256" else 2048
    )
    local_leaderboard(patch, root)
    bootstrap, paths, _ = setup_activation(
        root / "work",
        count=args.nodes,
        model_only_activation=True,
        blend_alpha=0.1,
        queued_reevaluation=True,
    )
    request = prepare_model_activation_request(paths, training_generation=1)
    identities = {}
    for role in ("previous_model", "candidate"):
        model = paths.work_dir / request[role]["path"]
        evaluator = load_morpion_evaluator_from_model_bundle(model)
        identities[role] = inference_identity(evaluator, model)
    assert identities["candidate"] != identities["previous_model"]
    before = activate_model(paths, request)
    activation = {"request": request, "inference_sha256": identities}
    write(root / "ACTIVATION.json", activation)
    return bootstrap, paths, before, activation


def fresh_application_evidence(
    mode: str, initial_estimates: int, observations: list[dict[str, Any]]
) -> dict[str, Any]:
    """Fail if the cost probe only republished observations already in the tree."""
    applied = sum(v["rows_applied"] for v in observations)
    requested = sum(v["rows_requested"] for v in observations)
    repeated = sum(v["counts"]["repeated_observations"] for v in observations)
    missing = sum(v["counts"]["missing"] for v in observations)
    minimum = min(256 if mode == "cold_256" else 2048, initial_estimates)
    if mode == "growth_only":
        assert not observations
    else:
        assert minimum > 1 and applied >= minimum and repeated == missing == 0, (
            f"Unrepresentative refresh: applied={applied}, minimum={minimum}, "
            f"repeated={repeated}, missing={missing}. Preserve evidence."
        )
    return {
        "rows_requested": requested,
        "rows_applied": applied,
        "repeated_observations": repeated,
        "missing": missing,
        "native_apply_seconds": sum(v["elapsed_s"] for v in observations),
    }


def native_case(root: Path, args: argparse.Namespace) -> None:
    """Six actual cold Growth cycles run alongside the single queue producer."""
    import pytest

    from chipiron.environments.morpion.bootstrap.checkpoint_patch_receipts import (
        receipt_ledger,
    )
    from chipiron.environments.morpion.bootstrap.generation_publication_io import (
        GrowthOwnershipBlockingIOError,
    )
    from chipiron.environments.morpion.bootstrap.run_state import (
        load_bootstrap_run_state,
    )
    from chipiron.environments.morpion.bootstrap.sharded_training_reader import (
        ShardedTrainingGenerationView,
    )
    from tests.environments.test_morpion_payload_retirement import grow

    with pytest.MonkeyPatch.context() as patch:
        _, paths, before, activation = prepare_fixture(root, args, patch)
        assert before.latest_tree_snapshot_path is not None
        initial = hashlib.sha256()
        initial_estimates = 0
        with ShardedTrainingGenerationView(
            paths.work_dir / before.latest_tree_snapshot_path,
            allow_scientific_v2=True,
            allow_closed_snapshot=True,
        ) as view:
            cursor = None
            while True:
                ids, cursor, finished = view.select_finite_node_window(cursor, 256)
                for node in view.load_nodes(ids):
                    initial_estimates += int(not node.is_terminal and not node.is_exact)
                    initial.update(
                        json.dumps(
                            [
                                node.node_id,
                                node.depth,
                                node.state_ref_payload,
                                node.direct_value_scalar,
                                node.child_ids,
                            ],
                            sort_keys=True,
                        ).encode()
                    )
                if finished:
                    break
        durations = []
        generations = []
        contention = 0
        producer = None
        started = time.monotonic()
        with (root / "producer.log").open("w") as log:
            try:
                if args.mode != "growth_only":
                    producer = subprocess.Popen(
                        child_command("producer", root, args),
                        stdout=log,
                        stderr=subprocess.STDOUT,
                    )
                    # Begin the identical number of Growth cycles after the first
                    # chunk is ready. This startup time is reported separately.
                    while not (root / "ready.json").exists():
                        if producer.poll() is not None:
                            message = "Producer exited before publishing; inspect producer.log"
                            raise RuntimeError(message)
                        time.sleep(0.05)
                startup = time.monotonic() - started
                growth_started = time.monotonic()
                for _ in range(args.growth_cycles):
                    cycle = time.monotonic()
                    while True:
                        try:
                            state = grow(paths)
                            break
                        except GrowthOwnershipBlockingIOError:
                            contention += 1
                            time.sleep(0.05)
                    durations.append(time.monotonic() - cycle)
                    assert state.generation > (
                        generations[-1] if generations else before.generation
                    )
                    generations.append(state.generation)
                growth_seconds = time.monotonic() - growth_started
                (root / "stop").touch()
                if producer is not None and producer.wait(timeout=90) != 0:
                    message = "Producer failed; inspect producer.log"
                    raise RuntimeError(message)
            finally:
                if producer is not None and producer.poll() is None:
                    # The outer owner deadline kills the whole case group if a
                    # failed child left descendants. Never touches other runs.
                    producer.terminate()
                    producer.wait(timeout=5)
        state = load_bootstrap_run_state(paths.run_state_path)
        receipts = receipt_ledger(state)
        measurements = [
            json.loads(p.read_text())
            for p in (paths.work_dir / "pipeline/performance").glob(
                "generation_*/reevaluation-*.json"
            )
        ]
        published = [v for v in measurements if v.get("patch_id")]
        total_rows = sum(v["rows_reevaluated"] for v in published)
        assert args.mode == "growth_only" or published
        applies = [
            json.loads(p.read_text())
            for p in (paths.work_dir / "pipeline/performance").glob(
                "generation_*/patch_apply-*.json"
            )
        ]
        application = fresh_application_evidence(args.mode, initial_estimates, applies)
        assert application["rows_applied"] == sum(
            v.rows_applied for v in receipts.values()
        )
        producer_seconds = (
            json.loads((root / "producer-done.json").read_text())["seconds"]
            if args.mode != "growth_only"
            else None
        )
        elapsed = time.monotonic() - started
        write(
            root / "RESULT.json",
            {
                "probe_contract": PROBE_CONTRACT,
                "mode": args.mode,
                "requested_initial_nodes": args.nodes,
                "initial_nodes": before.tree_size_at_last_save,
                "initial_tree_sha256": initial.hexdigest(),
                "initial_estimated_rows": initial_estimates,
                "model_inference_sha256": activation["inference_sha256"],
                "final_nodes": state.tree_size_at_last_save,
                "added_nodes": state.tree_size_at_last_save
                - before.tree_size_at_last_save,
                "added_nodes_per_growth_s": (
                    state.tree_size_at_last_save - before.tree_size_at_last_save
                )
                / growth_seconds,
                "growth_cycles": len(durations),
                "growth_generations": generations,
                "growth_seconds": growth_seconds,
                "growth_cycle_seconds": durations,
                "growth_cycle_median_s": statistics.median(durations),
                "growth_contention_retries": contention,
                "producer_startup_to_first_chunk_s": startup,
                "producer_and_growth_wall_s": elapsed,
                "producer_loop_s": producer_seconds,
                "published_rows_per_producer_s": (
                    total_rows / producer_seconds
                    if producer_seconds is not None
                    else None
                ),
                "published_row_events": total_rows,
                "published_rows_per_wall_s": total_rows / elapsed,
                "committed_rows_applied": sum(
                    v.rows_applied for v in receipts.values()
                ),
                "application": application,
                "apply_measurements": applies,
                "publication_lock_wait_s": sum(
                    v.get("publication_lock_wait_s", 0) for v in published
                ),
                "publication_lock_held_s": sum(
                    v.get("publication_lock_held_s", 0) for v in published
                ),
                "producer_measurements": measurements,
                "environment": {
                    n: importlib.metadata.version(n)
                    for n in ("torch", "algorhino-anemone", "pytest")
                },
            },
        )


def owner(args: argparse.Namespace) -> None:
    """Run bounded offline probes with all failures, diffs and fixture outputs retained."""
    if args.python is None or args.output_root is None:
        message = "Pass --python (existing environment) and --output-root"
        raise ValueError(message)
    free = shutil.disk_usage(args.output_root).free
    if free < 4 * 1024**3:
        message = "Need 4 GiB free for all six retained small fixture runs; no deletion"
        raise RuntimeError(message)
    root = Path(
        tempfile.mkdtemp(prefix="reevaluation-throughput-", dir=args.output_root)
    )
    print(
        f"Evidence: {root}; {args.repeats * 3} disposable native fixtures, {args.timeout}s total ceiling; no installation",
        flush=True,
    )
    before = identity()
    write(root / "source-before.json", before)
    (root / "source.diff").write_bytes(
        subprocess.check_output(["git", "diff", "--binary", "HEAD"], cwd=SOURCE)
    )
    (root / "processes-before.txt").write_bytes(
        subprocess.check_output(["ps", "-eo", "pid,ppid,pcpu,rss,etime,args"])
    )
    write(
        root / "resources-before.json",
        {
            "free_disk_bytes": free,
            "meminfo": Path("/proc/meminfo").read_text(),
            "io_pressure": Path("/proc/pressure/io").read_text(),
        },
    )
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("PYTHON", "MORPION_", "CHIPIRON_", "PYTEST_"))
    }
    env.update(
        UV_OFFLINE="1",
        PIP_NO_INDEX="1",
        PIP_DISABLE_PIP_VERSION_CHECK="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
    )
    deadline = time.monotonic() + args.timeout
    results = []
    code = 1
    try:
        for repeat in range(args.repeats):
            modes = MODES if repeat % 2 == 0 else tuple(reversed(MODES))
            for mode in modes:
                args.mode = mode
                case = root / f"repeat-{repeat + 1}-{mode}"
                case.mkdir()
                command = child_command("case", case, args)
                command[0] = str(args.python.absolute())
                child_env = {
                    **env,
                    "CHIPIRON_QUEUE_PROBE": str(case),
                    "CHIPIRON_OUTPUT_DIR": str(case / "output"),
                    "MORPION_WORKER_OWNERSHIP_WAIT_SECONDS": "60",
                }
                write(case / "command.json", command)
                print(f"Running {case.name}; details saved.", flush=True)
                with (case / "case.log").open("w") as log:
                    process = subprocess.Popen(
                        command,
                        env=child_env,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        start_new_session=True,
                    )
                    status = 1
                    try:
                        status = process.wait(
                            timeout=max(0.1, deadline - time.monotonic())
                        )
                    except subprocess.TimeoutExpired:
                        with suppress(ProcessLookupError):
                            os.killpg(process.pid, signal.SIGTERM)
                        time.sleep(1)
                        with suppress(ProcessLookupError):
                            os.killpg(process.pid, signal.SIGKILL)
                        process.wait()
                        status = 124
                    except KeyboardInterrupt:
                        status = 130
                        raise
                    finally:
                        # Interrupts and failed fixtures cannot leave producers
                        # behind. Success with surviving descendants is invalid.
                        try:
                            os.killpg(process.pid, 0)
                        except ProcessLookupError:
                            pass
                        else:
                            with suppress(ProcessLookupError):
                                os.killpg(process.pid, signal.SIGKILL)
                            process.wait()
                            status = status or 1
                        (case / "exit.txt").write_text(str(status) + "\n")
                if status:
                    message = f"Probe failed ({status}); inspect {case}/case.log"
                    raise RuntimeError(message)
                results.append({
                    "repeat": repeat + 1,
                    **json.loads((case / "RESULT.json").read_text()),
                })
        for result in results:
            baseline = next(
                r
                for r in results
                if r["repeat"] == result["repeat"] and r["mode"] == "growth_only"
            )
            assert result["initial_tree_sha256"] == baseline["initial_tree_sha256"]
            assert (
                result["model_inference_sha256"] == baseline["model_inference_sha256"]
            )
            result["growth_wall_ratio_to_no_producer"] = (
                result["growth_seconds"] / baseline["growth_seconds"]
            )
        write(
            root / "REPORT.json",
            {
                "probe_contract": PROBE_CONTRACT,
                "results": results,
                "interpretation": "Tiny linear fixtures on current source. Cold256 versus retained2048 isolates producer lifetime/chunk costs; not an old-code A/B or a Transformer full-refresh claim. Compare Growth ratios alongside refresh throughput. Different resulting search trees, thermal state and background work limit causal attribution. Published rows and committed rows are distinct; queued work at stop is retained.",
            },
        )
        code = 0
    finally:
        after = identity()
        write(root / "source-after.json", after)
        if after != before:
            code = 2
        (root / "exit.txt").write_text(str(code) + "\n")
    if code:
        message = f"Source changed during probe; inspect {root}"
        raise RuntimeError(message)
    print(
        f"Complete: {root}/REPORT.json. Review before changing a scientific runtime.",
        flush=True,
    )


def main() -> None:
    """Owner entrypoint; hidden children accept only this launcher's fresh fixtures."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--python", type=Path)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--timeout", type=int, default=900)
    parser.add_argument("--nodes", type=int, default=4096)
    parser.add_argument("--growth-cycles", type=int, default=6)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument(
        "--child", choices=["case", "producer", "chunk"], help=argparse.SUPPRESS
    )
    parser.add_argument("--fixture", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--mode", choices=MODES, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not (
        1 <= args.timeout <= 900
        and 8 <= args.nodes <= 8192
        and 1 <= args.growth_cycles <= 12
        and 1 <= args.repeats <= 2
    ):
        parser.error(
            "Require timeout 1..900, nodes 8..8192, cycles 1..12, repeats 1..2"
        )
    if args.child:
        if args.fixture is None or os.environ.get("CHIPIRON_QUEUE_PROBE") != str(
            args.fixture
        ):
            parser.error("Child requires a newly generated owner fixture")
        sys.path[:0] = [str(SOURCE / "src"), str(SOURCE)]
        import torch

        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        if args.child == "case":
            native_case(args.fixture, args)
        else:
            produce(args.fixture, args, once=args.child == "chunk")
    else:
        owner(args)


if __name__ == "__main__":
    main()
