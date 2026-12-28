"""Bounded source-only ordinary-durable/live fixed-work comparison.

Use the real four-role fixture and existing process-tree resource guard. This is
not a scientific run or installed qualification. Never convert a live recovery
root into an ordinary genesis. Previous incomplete evidence stays untouched.
"""

import argparse
import hashlib
import importlib.metadata
import json
import os
import signal
import subprocess
import sys
import time
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Any

SOURCE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(SOURCE / "src"), str(SOURCE)]

from scripts import measure_live_checkpoint_runtime as probe  # noqa: E402

write = probe._PROBE.write
MODES = ("durable", "live")
OLD = ("live-cadence-ylik_pe9", "live-cadence-pulljd9z", "durable-live-20261227")


def identity() -> dict[str, Any]:
    """Include uncommitted policy files without treating them as benchmark code."""
    archived = SOURCE / "benchmark-source.json"
    if archived.is_file():
        expected = json.loads(archived.read_text())
        for relative, digest in expected["files"].items():
            assert (
                hashlib.sha256((SOURCE / relative).read_bytes()).hexdigest() == digest
            ), "Archived baseline production changed"
        return {
            **expected,
            "benchmark_scripts": {
                name: hashlib.sha256(
                    (SOURCE / "scripts" / name).read_bytes()
                ).hexdigest()
                for name in (
                    "measure_durable_live_runtime.py",
                    "measure_accepted_growth_runtime.py",
                )
            },
        }
    return {
        "commit_tree": subprocess.check_output(
            ["git", "rev-parse", "HEAD", "HEAD^{tree}"], cwd=SOURCE, text=True
        ).splitlines(),
        "diff_sha256": hashlib.sha256(
            subprocess.check_output(["git", "diff", "HEAD", "--binary"], cwd=SOURCE)
        ).hexdigest(),
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "status": subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=SOURCE, text=True
        ),
    }


@contextmanager
def expansion_timer(patch: Any) -> Any:
    """Observe the existing native grow call; change neither its work nor RNGs."""
    from chipiron.environments.morpion.bootstrap.runtime.runner import (
        AnemoneMorpionSearchRunner,
    )

    original = AnemoneMorpionSearchRunner.grow
    result = {"calls": 0, "wall_s": 0.0}

    def grow(*args: Any, **kwargs: Any) -> Any:
        started = time.perf_counter()
        try:
            return original(*args, **kwargs)
        finally:
            result["calls"] += 1
            result["wall_s"] += time.perf_counter() - started

    patch.setattr(AnemoneMorpionSearchRunner, "grow", grow)
    yield result


def child(args: argparse.Namespace) -> None:
    """Run fixed scientific events serially with actual persistent worker roles."""
    import psutil
    import pytest
    import torch

    import chipiron
    from chipiron.environments.morpion.bootstrap import (
        continuous_publication,
        live_state,
    )
    from chipiron.environments.morpion.bootstrap.continuous_contract import (
        Ref,
        Reservation,
    )
    from chipiron.environments.morpion.bootstrap.generation_publication_io import (
        growth_receipt_ownership,
        object_digest,
        publication_records,
        read_committed_descriptor,
    )
    from chipiron.environments.morpion.bootstrap.launcher import (
        MorpionBootstrapLauncherArgs,
    )
    from chipiron.environments.morpion.bootstrap.live_growth import (
        initialize_live_growth,
    )
    from chipiron.environments.morpion.bootstrap.promotion import reservation
    from chipiron.environments.morpion.bootstrap.run_state import (
        load_bootstrap_run_state,
    )
    from tests.environments.test_morpion_accepted_runtime import cold as ordinary_cold
    from tests.environments.test_morpion_checkpoint_parity import _selection_signature
    from tests.environments.test_morpion_live_runtime import (
        _run,
        native_cut,
        native_runtime,
        ordinary_interactions,
        ordinary_runtime,
    )
    from tests.environments.test_morpion_unique_node_budget import payload

    if args.mode == "seed":
        from chipiron.environments.morpion.bootstrap.bootstrap_args import (
            MorpionBootstrapArgs,
        )
        from chipiron.environments.morpion.bootstrap.execution_profile import (
            bootstrap_execution,
        )
        from chipiron.environments.morpion.players.evaluators.neural_networks import (
            MorpionRegressorArgs,
            build_morpion_regressor,
            save_morpion_model_bundle,
        )

        scope_args = MorpionBootstrapArgs(
            args.campaign,
            training_device="cpu",
            execution_profile="strict_math",
            torch_intra_op_threads=1,
            torch_inter_op_threads=1,
        )
        with bootstrap_execution(scope_args, process_start=True):
            torch.manual_seed(1729)
            model_args = MorpionRegressorArgs(
                model_kind="linear",
                feature_subset_name="zero_moves",
                feature_names=("moves",),
            )
            model = build_morpion_regressor(model_args)
            with torch.no_grad():
                for parameter in model.parameters():
                    parameter.zero_()
                list(model.parameters())[-1].fill_(-100.0)
            save_morpion_model_bundle(
                model, args.campaign / "common-model-strict", model_args=model_args
            )
        return
    fixture = args.fixture
    assert fixture.is_relative_to(Path(os.environ["TMPDIR"]))
    assert Path(chipiron.__file__).resolve().is_relative_to(SOURCE / "src")
    runtime_identity = {
        "python": sys.executable,
        "source": chipiron.__file__,
        "dependencies": {
            name: {
                "version": importlib.metadata.version(name),
                "installation": str(
                    importlib.metadata.distribution(name).locate_file("")
                ),
                "record_sha256": hashlib.sha256(
                    (
                        importlib.metadata.distribution(name).read_text("RECORD") or ""
                    ).encode()
                ).hexdigest(),
            }
            for name in (
                "torch",
                "algorhino-anemone",
                "algorhino-coral",
                "parsley-coco",
                "atomheart",
                "valanga",
            )
        },
        "torch": torch.__version__,
    }
    write(fixture / "runtime.json", runtime_identity)
    context = native_runtime if args.mode == "live" else ordinary_runtime
    setup_started = time.perf_counter()
    with (
        pytest.MonkeyPatch.context() as patch,
        context(
            fixture / "work",
            patch,
            seconds=7200,
            nodes=50000,
            workspace_mb=2048,
            growth_steps=args.batch_nodes,
            growth_batch_new_nodes=args.batch_nodes,
            seed_model=args.campaign / "common-model-strict",
        ) as runtime,
    ):
        if args.mode == "live":
            bootstrap, paths, growth, children, owner, advance = runtime
        else:
            bootstrap, paths, owner, children, advance = runtime
        setup_wall_s = time.perf_counter() - setup_started
        processes = [psutil.Process(os.getpid())] + [
            psutil.Process(p.pid) for p in children.values()
        ]

        def cpu() -> float:
            return sum(p.cpu_times().user + p.cpu_times().system for p in processes)

        def state() -> Any:
            if args.mode == "live":
                with growth_receipt_ownership(paths):
                    return live_state.scientific_state(
                        live_state.read_owned(paths, growth.incarnation)
                    )
            return load_bootstrap_run_state(paths.run_state_path)

        stages = []
        last_wall, last_cpu = time.perf_counter(), cpu()

        def completed(name: str) -> None:
            nonlocal last_wall, last_cpu
            now, used = time.perf_counter(), cpu()
            stages.append({
                "stage": name,
                "wall_s": now - last_wall,
                "four_role_cpu_s": used - last_cpu,
            })
            last_wall, last_cpu = now, used
            write(fixture / "stages.json", stages)

        proofs = {}
        started, cpu_started = time.perf_counter(), cpu()
        with (
            pytest.MonkeyPatch.context() as timings,
            probe._PROBE.measured(timings, reuse=True) as operations,
            expansion_timer(timings) as expansion,
        ):
            if args.mode == "durable":
                trace = ordinary_interactions(
                    runtime, completed, growth_jobs=args.batches
                )
                proofs = trace["proofs"]
            else:
                for number in range(1, args.batches + 1):
                    assert growth.boundary() and advance()
                    completed(f"growth{number}")
                for name, role in (
                    ("dataset", "dataset_worker"),
                    ("training", "training_worker"),
                    ("comparison", "training_worker"),
                ):
                    assert _run(children[role], timeout_seconds=600)
                    completed(name)
                current_state = state()
                with growth_receipt_ownership(paths):
                    reserved = reservation(paths, current_state)
                    assert reserved is not None and isinstance(
                        reserved.payload, Reservation
                    )
                    assert reserved.payload.comparison is not None
                    proofs = {
                        name: {
                            "reference": ref.to_metadata(),
                            "body": continuous_publication.read_ref(paths, ref),
                        }
                        for name, ref in (
                            ("comparison", reserved.payload.comparison),
                            ("opportunity", reserved.payload.opportunity),
                        )
                    }
                assert _run(children["reevaluation"], timeout_seconds=600)
                completed("reevaluation")
                assert advance()
                completed("ema_drain")
                assert advance()
                completed("activation")
            interaction_wall, interaction_cpu = (
                time.perf_counter() - started,
                cpu() - cpu_started,
            )
            # A live pause includes the complete coordinated drain, serialization,
            # validation, fsync and atomic authority cut. Ordinary cutover already
            # performed its complete durable checkpoint in the final Growth job.
            if args.mode == "live":
                oracle_wall = time.perf_counter()
                expected_native = payload(owner.runner)
                observer_s = time.perf_counter() - oracle_wall
                cut_started, cut_cpu = time.perf_counter(), cpu()
                native_cut(runtime, reason="pause")
                final_wall, final_cpu = (
                    time.perf_counter() - cut_started,
                    cpu() - cut_cpu,
                )
                completed("final_checkpoint")
            else:
                assert owner.runner is not None
                expected_native = payload(owner.runner)
                observer_s = 0.0
                final_wall = final_cpu = 0.0
        saved = load_bootstrap_run_state(paths.run_state_path)
        assert saved == state()
        recovery_started = time.perf_counter()
        sources = models = None
        if args.mode == "live":
            cold, cold_state, sources, models = initialize_live_growth(
                MorpionBootstrapLauncherArgs(
                    bootstrap, pipeline_stage="growth", scientific=True, max_cycles=1
                ),
                paths,
                saved,
            )
            assert cold_state == saved
        else:
            cold = ordinary_cold(paths, saved)
        final_nodes = cold.current_tree_size()
        try:
            assert payload(cold) == expected_native, (
                "Final checkpoint lost scientific graph/RNG state"
            )
            recovery_s = time.perf_counter() - recovery_started
            projection = probe.scientific_projection(
                paths,
                saved,
                cold,
                list(bootstrap.resolved_evaluators_config().evaluators),
            )
            from chipiron.environments.morpion.bootstrap.runtime.rollout_resources import (
                managed_rollout_resources,
            )

            head = read_committed_descriptor(
                paths.work_dir, publication_records(saved.metadata)[-1]
            )
            comparison = proofs["comparison"]["body"]["payload"]
            population = continuous_publication.read_ref(
                paths, Ref.from_metadata(comparison["population"])
            )
            evaluation_recipe = continuous_publication.read_ref(
                paths, Ref.from_metadata(population["payload"]["evaluation_recipe"])
            )
            raw_models = projection["raw_evidence"]["model_labels"]
            compared_models = {}
            for name in ("candidate", "incumbent"):
                model = continuous_publication.read_ref(
                    paths, Ref.from_metadata(comparison[name])
                )
                compared_models[name] = {
                    key: value
                    for key, value in model.items()
                    if key not in {"path", "sha256"}
                }
                compared_models[name]["model"] = raw_models[model["sha256"]]
            assert comparison["decision"] == "promote"
            from chipiron.environments.morpion.bootstrap.worker_result_io import (
                scientific_records,
            )

            assert any(
                r.get("accepted_dataset") == population["payload"]["accepted_dataset"]
                for r in scientific_records(saved)
            )
            assert any(
                d["proposal"]["rows_sha256"] == population["payload"]["rows_sha256"]
                for d in projection["raw_evidence"]["datasets"]
            )
            projection["science"]["comparison"] = {
                **{
                    name: comparison[name]
                    for name in (
                        "candidate_loss",
                        "incumbent_loss",
                        "decision",
                        "tie_break",
                    )
                },
                "models": compared_models,
                "validation_count": population["payload"]["validation_count"],
                "evaluation_recipe": evaluation_recipe,
            }
            projection["raw_evidence"]["comparison"] = {
                "proofs": proofs,
                "population": population,
                "evaluation_recipe": evaluation_recipe,
            }
            cold.set_unique_node_budget(bootstrap.continual_learning.max_tree_nodes)
            cold.configure_rollout_outcomes(
                run_id=head["rollout_outcomes"]["run_id"],
                source_identity=head["scientific_identity"]["producer"]["identity"],
                generation=saved.generation + 1,
            )
            cold.bind_rollout_resources(managed_rollout_resources())
            cold.grow(1)
            projection["science"]["next_native"] = payload(cold)
            projection["science"]["next_selection"] = json.loads(
                json.dumps(_selection_signature(cold), default=asdict)
            )
        finally:
            cold.discard_uncommitted_runtime()
            if models is not None:
                models.close()
            if sources is not None:
                sources.close()
        write(fixture / "projection.json", projection)
        write(fixture / "proofs.json", proofs)
        write(
            fixture / "timing.json",
            {
                "fixed_work_wall_s": interaction_wall + final_wall,
                "setup_wall_s": setup_wall_s,
                "end_to_end_execution_wall_s": setup_wall_s
                + interaction_wall
                + final_wall,
                "fixed_work_four_role_cpu_s": interaction_cpu + final_cpu,
                "interaction_wall_s": interaction_wall,
                "final_checkpoint_wall_s": final_wall,
                "ordinary_finalization": "included in drain_and_activation"
                if args.mode == "durable"
                else None,
                "recovery_wall_s": recovery_s,
                "excluded_observer_s": observer_s,
                "expansion": expansion,
                "growth_process_operations": operations,
                "stages": stages,
                "nodes": final_nodes,
                "native_sha256": object_digest(expected_native),
            },
        )


def differences(a: Any, b: Any, path: str = "", *, limit: int = 20) -> list[str]:
    """Small actionable equality failures instead of dumping full native graphs."""
    if a == b:
        return []
    if isinstance(a, dict) and isinstance(b, dict):
        found = []
        for key in sorted(a.keys() | b.keys()):
            found += differences(a.get(key), b.get(key), f"{path}/{key}", limit=limit)
            if len(found) >= limit:
                break
        return found[:limit]
    if isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        found = []
        for index, (left, right) in enumerate(zip(a, b, strict=True)):
            found += differences(left, right, f"{path}/{index}", limit=limit)
            if len(found) >= limit:
                break
        return found[:limit]
    return [path]


def owner(args: argparse.Namespace) -> None:
    """Run at most two arms under the single persisted campaign wall allowance."""
    root = args.campaign
    ledger_path = root / "CAMPAIGN.json"
    if not ledger_path.exists():
        root.mkdir(parents=True, exist_ok=False)
        write(
            ledger_path,
            {
                "started_epoch": time.time(),
                "max_seconds": args.campaign_seconds,
                "previous": list(OLD),
            },
        )
    ledger = json.loads(ledger_path.read_text())
    remaining = ledger["started_epoch"] + ledger["max_seconds"] - time.time()
    assert remaining > 0, "Campaign cumulative wall allowance exhausted"
    deadline = time.monotonic() + remaining
    previous_bytes = sum(
        probe._PROBE.retained_bytes(root.parent / name) for name in OLD
    )
    args.disk_mib = (8 * 2**30 - previous_bytes) // 2**20
    args.memory_mib, args.reuse_from = 16384, None
    before = identity()
    folder = root / args.name
    folder.mkdir()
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
        XDG_CACHE_HOME=str(root / "cache"),
        CHIPIRON_OUTPUT_DIR=str(root / "output"),
        CHIPIRON_BENCHMARK_OPERATION_TIMINGS="1",
    )
    result = {
        "status": "FAIL",
        "source": before,
        "previous_retained_bytes": previous_bytes,
        "processes": {},
        "scope": "source-only deterministic fixed work; not installed qualification or asynchronous throughput",
    }
    try:
        if not (root / "common-model-strict").exists():
            probe._PROBE.bounded(
                [
                    sys.executable,
                    "-I",
                    "-B",
                    str(Path(__file__).resolve()),
                    "--child",
                    "--mode",
                    "seed",
                    "--campaign",
                    str(root),
                ],
                root,
                root / "seed.log",
                deadline,
                env,
                args,
            )
        for mode in args.modes:
            fixture = folder / mode
            fixture.mkdir()
            command = [
                sys.executable,
                "-I",
                "-B",
                str(Path(__file__).resolve()),
                "--child",
                "--fixture",
                str(fixture),
                "--campaign",
                str(root),
                "--mode",
                mode,
                "--batch-nodes",
                str(args.batch_nodes),
                "--batches",
                str(args.batches),
            ]
            result["processes"][mode] = probe._PROBE.bounded(
                command, root, fixture / "run.log", deadline, env, args
            )
        if len(args.modes) == 1:
            assert identity() == before, "Source changed during observation"
            result.update(
                status="PASS_SINGLE_ARM",
                runtime=json.loads(
                    (folder / args.modes[0] / "runtime.json").read_text()
                ),
            )
            return
        science = [
            json.loads((folder / m / "projection.json").read_text())["science"]
            for m in MODES
        ]
        diff = differences(*science)
        result["scientific_differences"] = diff
        assert not diff, f"Scientific equality failed: {diff}"
        runtimes = [
            json.loads((folder / m / "runtime.json").read_text()) for m in MODES
        ]
        assert runtimes[0] == runtimes[1]
        assert identity() == before, "Source changed during comparison"
        timings = [json.loads((folder / m / "timing.json").read_text()) for m in MODES]
        result.update(
            status="PASS",
            runtime=runtimes[0],
            timings=timings,
            fixed_work_speedup=timings[0]["fixed_work_wall_s"]
            / timings[1]["fixed_work_wall_s"],
            end_to_end_speedup=timings[0]["end_to_end_execution_wall_s"]
            / timings[1]["end_to_end_execution_wall_s"],
        )
    except BaseException as error:
        result["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        result["cumulative_campaign_wall_s"] = time.time() - ledger["started_epoch"]
        result["retained_bytes_including_previous"] = (
            probe._PROBE.retained_bytes(root) + previous_bytes
        )
        write(folder / "RESULT.json", result)
    print(f"PASS {folder / 'RESULT.json'}", flush=True)


def main() -> None:
    """Accept only the authorized benchmark envelope, with no scientific outputs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", type=Path, required=True)
    parser.add_argument("--name", default="comparison")
    parser.add_argument(
        "--campaign-seconds", type=int, choices=(3600, 7200), default=3600
    )
    parser.add_argument("--modes", choices=MODES, nargs="+", default=list(MODES))
    parser.add_argument("--batch-nodes", type=int, default=1000)
    parser.add_argument("--batches", type=int, default=4)
    parser.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--fixture", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--mode", choices=(*MODES, "seed"), help=argparse.SUPPRESS)
    args = parser.parse_args()
    assert 1 <= args.batch_nodes <= 5000 and 2 <= args.batches <= 4
    signal.signal(
        signal.SIGTERM, lambda *_: sys.exit("Benchmark stopped; no automatic retry")
    )
    if args.child:
        child(args)
    else:
        owner(args)


if __name__ == "__main__":
    main()
