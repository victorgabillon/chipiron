"""External paired native and tracked-publication costs; disposable outputs only."""

import argparse
import hashlib
import json
import resource
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

G34_WORK = Path(
    "/home/pompote/oldata/victor/morpion-progressive-7200s-200k-pr165-20261210/run-progressive-01/after/work"
)
G34_RELATIVE = Path(
    "generation_publications_v3/objects/86ebedc5ea7944fba6734e2de5f299e1/checkpoint/generation_000034.sharded"
)
G34_SHA256 = "23d636840f2dabc1681d0aba152f9a66e4715f662df24b636c53e9cce6911386"
G34_CONFIG_SHA256 = "7c1d6c002fa28c8cf46626980796efad9cf1c219c96f317fceaa54eb24795262"


def disk(path: Path) -> int:
    """Count serialized bytes, independent of filesystem compression or caching."""
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def timing(start: tuple[float, float]) -> dict[str, float]:
    """Report wall and this process's CPU time separately."""
    return {
        "wall_s": time.perf_counter() - start[0],
        "cpu_s": time.process_time() - start[1],
    }


def start() -> tuple[float, float]:
    """Capture a phase boundary before the measured operation."""
    return time.perf_counter(), time.process_time()


def run_tracked(root: Path, count: int, alpha: float) -> dict[str, Any]:
    """Measure the existing whole Growth commit, including lineage, not inference."""
    import pytest
    import torch

    from chipiron.environments.morpion.bootstrap.generation_publication_io import (
        publication_records,
    )
    from chipiron.environments.morpion.bootstrap.model_activation import (
        activate_model,
        prepare_model_activation_request,
    )
    from tests.environments.morpion_activation_helpers import setup_activation
    from tests.environments.morpion_fenced_dataset_helpers import local_leaderboard
    from tests.environments.test_morpion_prediction_origin_writes import grow
    from tests.environments.test_morpion_rolling_reevaluation import propose
    from tests.environments.test_morpion_tracked_ema import cold

    torch.manual_seed(1729)
    with pytest.MonkeyPatch.context() as mp:
        local_leaderboard(mp, root)
        args, paths, _ = setup_activation(
            root / "work", count=count, blend_alpha=alpha, model_only_activation=True
        )
        activate_model(
            paths, prepare_model_activation_request(paths, training_generation=1)
        )
        previous, _ = cold(paths)
        # The same bounded source prefix is produced before the measured commit.
        assert propose(args, min(count, 1000)).patch_written
        phase = start()
        state = grow(args, paths)
        commit = timing(phase)
        phase = start()
        after, events = cold(paths)
        restore = timing(phase)
        head = publication_records(state.metadata)[-1]
        capsule = (paths.work_dir / head["descriptor_path"]).parent
        return {
            "kind": "tracked_full_Growth_commit",
            "requested_size": count,
            "nodes_before": len(previous),
            "nodes_after": len(after),
            "commit": commit,
            "restore": restore,
            "event_count": len(events),
            "checkpoint_bytes": disk(paths.work_dir / head["checkpoint_path"]),
            "lineage_bytes": (capsule / "prediction_lineage.json").stat().st_size,
            "evidence_bytes": (capsule / "prediction_evidence.json").stat().st_size,
            "patch_bytes": disk(capsule / "prediction_patches"),
            "workspace_bytes": disk(root),
        }


def rng_states(checkpoint: Path) -> dict[str, Any]:
    """Read both saved RNG streams without loading or modifying the tree."""
    from anemone.checkpoints.io import load_checkpoint_json_payload

    manifest = json.loads((checkpoint / "manifest.json").read_text())
    shards = [s for s in manifest["shards"] if s["kind"] == "metadata"]
    assert len(shards) == 1
    metadata, _stats = load_checkpoint_json_payload(checkpoint / shards[0]["path"])
    assert isinstance(metadata, dict)
    result = {key: metadata[key] for key in ("rng_state", "rollout_rng_state")}
    assert all(value is not None for value in result.values())
    return result


def run_g34(root: Path, alpha: float, copy: Path) -> dict[str, Any]:
    """Native hot-path scale on an exact loose copy; no historical scientific adoption."""
    from chipiron.environments.morpion.bootstrap.config import load_bootstrap_config
    from chipiron.environments.morpion.bootstrap.control import (
        MorpionBootstrapEffectiveRuntimeConfig,
    )
    from chipiron.environments.morpion.bootstrap.generation_publication_io import (
        artifact_digest,
    )
    from chipiron.environments.morpion.bootstrap.pipeline_artifacts import (
        MorpionReevaluationPatch,
        MorpionReevaluationPatchRow,
    )
    from chipiron.environments.morpion.bootstrap.reevaluation_transaction import (
        GROWTH_NUMERIC_POLICY,
    )
    from chipiron.environments.morpion.bootstrap.runtime.runner import (
        AnemoneMorpionSearchRunner,
        AnemoneMorpionSearchRunnerArgs,
        default_search_args,
    )

    assert artifact_digest(copy) == G34_SHA256
    config_path = G34_WORK / "bootstrap_config.json"
    assert hashlib.sha256(config_path.read_bytes()).hexdigest() == G34_CONFIG_SHA256
    config = load_bootstrap_config(config_path)
    original_rng = rng_states(copy)
    # Match the saved selector: a no-rollout default cannot restore its RNG.
    # The native loader restores both streams from the checkpoint, not a new seed.
    runner = AnemoneMorpionSearchRunner(
        AnemoneMorpionSearchRunnerArgs(
            search_args=default_search_args(rollout=config.search.rollout),
            runtime_checkpoint_format=config.runtime.runtime_checkpoint_format,
        )
    )
    phase = start()
    runner.load_or_create(
        copy,
        None,
        MorpionBootstrapEffectiveRuntimeConfig(config.runtime.tree_branch_limit, alpha),
    )
    restore = timing(phase)
    try:
        assert (
            runner.prediction_origins() is None
        )  # Benchmark only; never relabel old producer.
        nodes = list(runner.iter_profile_nodes())
        assert len(nodes) == 93345
        rows = tuple(
            MorpionReevaluationPatchRow(
                str(n.id),
                n.tree_evaluation.direct_value.score + 1,
                is_exact=False,
                is_terminal=False,
                metadata={
                    "source": "active_model_reevaluation",
                    "numeric_policy": GROWTH_NUMERIC_POLICY,
                    "tree_depth": n.tree_depth,
                },
            )
            for n in nodes[:1000]
            if n.tree_evaluation.direct_value is not None
        )
        patch = MorpionReevaluationPatch(
            "cost-only", "now", 1, "cost", "no-inference", rows
        )
        phase = start()
        applied = runner.apply_reevaluation_patch(patch)
        apply = timing(phase)
        phase = start()
        runner.save_checkpoint(root / "checkpoint")
        save = timing(phase)
        # Applying a fixed patch and serializing must not consume either RNG.
        assert rng_states(root / "checkpoint") == original_rng
        return {
            "kind": "G34_native_copy_not_scientific_publication",
            "nodes": len(nodes),
            "source_sha256": G34_SHA256,
            "source_config_sha256": G34_CONFIG_SHA256,
            "source_search": json.loads(config_path.read_text())["search"],
            "both_rng_streams_preserved": True,
            "rows_requested": len(rows),
            "applied": applied,
            "restore": restore,
            "apply": apply,
            "save": save,
            "checkpoint_bytes": disk(root / "checkpoint"),
            "metadata_scale": metadata_scale(nodes, alpha),
        }
    finally:
        runner.discard_uncommitted_runtime()


def metadata_scale(nodes: list[Any], alpha: float) -> dict[str, Any]:
    """Size the actual tracker plan at G34 cardinality, without inventing authenticated history."""
    from valanga.evaluations import Certainty

    from chipiron.environments.morpion.bootstrap.pipeline_artifacts import (
        MorpionReevaluationPatch,
        MorpionReevaluationPatchRow,
    )
    from chipiron.environments.morpion.bootstrap.prediction_lineage import (
        PredictionOrigin,
    )
    from chipiron.environments.morpion.bootstrap.prediction_origin_tracking import (
        GrowthPredictionOrigins,
    )
    from chipiron.environments.morpion.bootstrap.reevaluation_transaction import (
        GROWTH_NUMERIC_POLICY,
    )

    if alpha == 1:
        return {"additional_ema_plan_bytes": 0, "synthetic_predecessors": True}
    selected = {
        str(n.id): n
        for n in nodes
        if n.tree_evaluation.direct_value is not None
        and n.tree_evaluation.direct_value.certainty == Certainty.ESTIMATE
    }
    tracker = GrowthPredictionOrigins(
        ema_alpha=alpha,
        parent_checkpoint="a" * 64,
        model_sha256="b" * 64,
        inference_sha256="b" * 64,
    )
    origin = PredictionOrigin(
        "genesis", "c" * 64, "d" * 64, "e" * 64, tracker.native_recipe(), "f" * 64
    )
    tracker.current = dict.fromkeys(selected, origin)
    tracker.evidence[origin.evidence_sha256] = {"inference_sha256": "c" * 64}
    tracker.expected_values = {
        key: n.tree_evaluation.direct_value for key, n in selected.items()
    }
    packet = MorpionReevaluationPatch(
        "metadata-only",
        "now",
        2,
        "cost",
        "no-inference",
        tuple(
            MorpionReevaluationPatchRow(
                key,
                n.tree_evaluation.direct_value.score + 1,
                is_exact=False,
                is_terminal=False,
                metadata={
                    "source": "active_model_reevaluation",
                    "numeric_policy": GROWTH_NUMERIC_POLICY,
                    "tree_depth": n.tree_depth,
                },
            )
            for key, n in selected.items()
        ),
        metadata={
            "atomic_reevaluation": {"model": {"sha256": "b" * 64, "generation": 2}}
        },
    )
    phase = start()
    tracker.preflight_patch(None, packet, alpha, nodes=selected)
    plan_time = timing(phase)
    return {
        "estimated_slots": len(selected),
        "additional_ema_plan_bytes": len(
            json.dumps(tracker.blend_evidence, separators=(",", ":"))
        ),
        "plan_time": plan_time,
        "synthetic_predecessors": True,
        "note": "Serialization/cardinality diagnostic only; not a qualified G34 EMA capsule",
    }


def main() -> None:
    """Run independent subprocesses so peak RSS is attributable to each arm."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--child", choices=("tracked", "g34"))
    parser.add_argument("--alpha", type=float)
    parser.add_argument("--count", type=int)
    parser.add_argument("--copy", type=Path)
    parser.add_argument("--scope", choices=("all", "g34"), default="all")
    args = parser.parse_args()
    args.output.mkdir()
    if args.child:
        result = (
            run_tracked(args.output, args.count, args.alpha)
            if args.child == "tracked"
            else run_g34(args.output, args.alpha, args.copy)
        )
        result.update(
            alpha=args.alpha,
            peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        )
        (args.output / "measurement.json").write_text(
            json.dumps(result, indent=2) + "\n"
        )
        return
    records = []
    copy = args.output / "g34-loose-copy"
    if (G34_WORK / G34_RELATIVE).is_dir():
        from chipiron.environments.morpion.bootstrap.generation_publication_io import (
            artifact_digest,
        )

        assert artifact_digest(G34_WORK / G34_RELATIVE) == G34_SHA256
        shutil.copytree(G34_WORK / G34_RELATIVE, copy)
        assert artifact_digest(copy) == G34_SHA256
    cases = [
        ("tracked", 32),
        ("tracked", 512),
        ("tracked", 8192),
        ("g34", 93345),
    ]
    for kind, count in cases:
        if args.scope == "g34" and kind != "g34":
            continue
        if kind == "g34" and not copy.exists():
            records.append({
                "kind": "g34",
                "status": "NOT_MEASURED",
                "reason": "Exact retained G34 checkpoint unavailable",
            })
            continue
        for alpha in (1.0, 0.1):
            destination = args.output / f"{kind}-{count}-{alpha}"
            command = [
                sys.executable,
                "-B",
                __file__,
                str(destination),
                "--child",
                kind,
                "--count",
                str(count),
                "--alpha",
                str(alpha),
                "--copy",
                str(copy),
            ]
            with (args.output / f"{destination.name}.log").open("x") as log:
                child = subprocess.run(
                    command, stdout=log, stderr=subprocess.STDOUT, check=False
                )
            if child.returncode:
                message = f"Measurement failed: {destination}; evidence retained"
                raise RuntimeError(message)
            records.append(json.loads((destination / "measurement.json").read_text()))
            (args.output / "measurements.json").write_text(
                json.dumps(records, indent=2) + "\n"
            )
    if copy.exists():
        from chipiron.environments.morpion.bootstrap.generation_publication_io import (
            artifact_digest,
        )

        assert (
            artifact_digest(copy)
            == artifact_digest(G34_WORK / G34_RELATIVE)
            == G34_SHA256
        )


if __name__ == "__main__":
    main()
