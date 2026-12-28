"""Bounded native Morpion learning witness using the existing application stages.

This composes actual Growth, compact Dataset, candidate Training and comparison.
It is a development demonstration, not an accepted production experiment.
"""

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING, Any

from examples.native_shadow.support import reference_source

if TYPE_CHECKING:
    from collections.abc import Callable

    from chipiron.environments.morpion.bootstrap.bootstrap_args import (
        MorpionBootstrapArgs,
    )
    from chipiron.environments.morpion.bootstrap.bootstrap_paths import (
        MorpionBootstrapPaths,
    )
    from chipiron.environments.morpion.bootstrap.evaluator_config import (
        MorpionEvaluatorsConfig,
    )
    from examples.native_shadow.learning_search import LearningSearch


def recipe(output: Path) -> tuple[MorpionBootstrapArgs, MorpionEvaluatorsConfig]:
    """Use explicit, small CPU training and the actual Morpion round RNG policy."""
    from chipiron.environments.morpion.bootstrap.bootstrap_args import (
        MorpionBootstrapArgs,
    )
    from chipiron.environments.morpion.bootstrap.evaluator_config import (
        MorpionEvaluatorsConfig,
        MorpionEvaluatorSpec,
    )
    from chipiron.environments.morpion.bootstrap.learning_policy import (
        MorpionContinualLearningPolicy,
    )
    from chipiron.environments.morpion.learning.value_supervision import (
        SAMPLING_CONTRACT,
    )

    evaluators = MorpionEvaluatorsConfig({
        name: MorpionEvaluatorSpec(name, "linear", None, 2, 16, rate)
        for name, rate in (("linear_slow", 0.001), ("linear_fast", 0.003))
    })
    args = MorpionBootstrapArgs(
        work_dir=output,
        max_rows=64,
        use_backed_up_value=None,
        dataset_target_source="effective",
        dataset_confidence_policy="selected_value_v2",
        value_supervision_policy="D",
        dataset_sampling_policy={
            "contract": SAMPLING_CONTRACT,
            "seed": 1729,
            "nonterminal_sampling": "uniform_over_depths",
            "terminal_sampling": "uniform_over_distinct_terminals",
            "terminal_fraction": 0.2,
        },
        validation_fraction=0.25,
        validation_seed=17,
        training_device="cpu",
        execution_profile="strict_math",
        continual_learning=MorpionContinualLearningPolicy(seed=1729),
        evaluators_config=evaluators,
        skip_evaluator_diagnostics=True,
    )
    return args, evaluators


def dataset(
    search: LearningSearch,
    paths: MorpionBootstrapPaths,
    args: MorpionBootstrapArgs,
    round_number: int,
) -> Path:
    """Read bounded observations through the existing canonical/descendant sampler."""
    from chipiron.environments.morpion.bootstrap.live_inputs import (
        live_dataset_source,
        prepare_dataset_input,
    )

    source, tracker = search.source, search.tracker
    mixed = live_dataset_source(
        search.context(),
        args,
        current_origins=tracker.current,
        origins=tuple(
            sorted(
                set(tracker.current.values()),
                key=lambda origin: (
                    origin.kind,
                    origin.evidence_sha256,
                    origin.evaluator_sha256,
                ),
            )
        ),
        creation_generations=tracker.creation,
    )
    target = paths.rows_jsonl_path_for_generation(round_number)
    prepare_dataset_input(
        paths,
        args,
        source,
        mixed,
        target,
        load_contract=source.contract,
        load_selected=source.selected,
        validate_source=source.validate,
    )
    return target


def train_round(
    search: Any,
    paths: MorpionBootstrapPaths,
    args: MorpionBootstrapArgs,
    evaluators: MorpionEvaluatorsConfig,
    parents: dict[str, str],
    number: int,
    private_paths: MorpionBootstrapPaths | None = None,
    prepare_rows: Callable[..., Path] = dataset,
) -> tuple[dict[str, str], dict]:
    """Train every candidate from its own parent and compare on one held-out set."""
    from chipiron.environments.morpion.bootstrap.control import MorpionBootstrapControl
    from chipiron.environments.morpion.bootstrap.cycle_training import (
        train_and_select_evaluators,
    )
    from chipiron.environments.morpion.bootstrap.generation_publication_io import (
        artifact_digest,
        file_digest,
    )
    from chipiron.environments.morpion.bootstrap.profiling.memory_diagnostics import (
        MemoryDiagnostics,
        MemoryDiagnosticsConfig,
    )
    from chipiron.environments.morpion.bootstrap.run_state import (
        MorpionBootstrapRunState,
    )
    from chipiron.environments.morpion.bootstrap.training_publication import (
        TrainingAttempt,
        _compare_incumbent,
    )
    from chipiron.environments.morpion.learning.tree_to_dataset import (
        load_morpion_supervised_rows,
    )

    private_paths = private_paths or paths
    private_paths.ensure_directories()
    cpu_seconds = {}
    started, cpu_started = time.perf_counter(), time.process_time()
    rows_path = prepare_rows(search, private_paths, args, number)
    dataset_s = time.perf_counter() - started
    cpu_seconds["dataset"] = time.process_time() - cpu_started
    run_state = MorpionBootstrapRunState(
        number,
        number,
        None,
        str(rows_path),
        parents,
        None,
        search.node_count,
        None,
        metadata={
            "candidate_training_parents": {
                name: None
                if name not in parents
                else {
                    "model": {"sha256": artifact_digest(Path(parents[name]))},
                    "weights_sha256": file_digest(Path(parents[name]) / "param.pt"),
                }
                for name in evaluators.evaluators
            }
        },
    )
    started, cpu_started = time.perf_counter(), time.process_time()
    result = train_and_select_evaluators(
        args=args,
        paths=private_paths,
        run_state=run_state,
        rows=load_morpion_supervised_rows(rows_path),
        rows_path=rows_path,
        generation=number,
        timestamp_utc="isolated-native-witness",
        resolved_evaluators_config=evaluators,
        resolved_control=MorpionBootstrapControl(),
        memory=MemoryDiagnostics(MemoryDiagnosticsConfig()),
    )
    training_s = time.perf_counter() - started
    cpu_seconds["training"] = time.process_time() - cpu_started
    started, cpu_started = time.perf_counter(), time.process_time()
    comparison = _compare_incumbent(
        paths,
        private_paths,
        args,
        TrainingAttempt(
            {
                "round_number": number,
                "incumbent": {
                    "path": paths.relative_to_work_dir(search.bundle),
                    "sha256": artifact_digest(search.bundle),
                },
            },
            private_paths.work_dir / f"comparison-{number}",
        ),
        result,
        rows_path,
    )
    comparison_s = time.perf_counter() - started
    cpu_seconds["comparison"] = time.process_time() - cpu_started
    parents = {
        name: str(private_paths.resolve_work_dir_path(path))
        for name, path in result.model_bundle_paths.items()
    }
    continuations = {
        name: json.loads((Path(path) / "morpion_manifest.json").read_text())[
            "metadata"
        ]["continuation"]
        for name, path in parents.items()
    }
    started, cpu_started = time.perf_counter(), time.process_time()
    if comparison["decision"] == "candidate":
        search.activate(Path(parents[comparison["candidate"]]))
    activation_s = time.perf_counter() - started
    cpu_seconds["activation"] = time.process_time() - cpu_started
    started, cpu_started = time.perf_counter(), time.process_time()
    patch = search.proposal()
    refresh = search.apply(patch)
    reevaluation_s = time.perf_counter() - started
    cpu_seconds["reevaluation_and_finalization"] = time.process_time() - cpu_started
    return parents, {
        "round": number,
        "nodes": search.node_count,
        "comparison": comparison,
        "continuations": continuations,
        "reevaluation": refresh,
        "seconds": {
            "dataset": dataset_s,
            "training": training_s,
            "comparison": comparison_s,
            "activation": activation_s,
            "reevaluation_and_finalization": reevaluation_s,
        },
        "cpu_seconds": cpu_seconds,
    }


def continuation(
    search: LearningSearch,
    paths: MorpionBootstrapPaths,
    parents: dict[str, str],
    label: str,
) -> dict:
    """Use identical subsequent work for warm and separately started cold owners."""
    from chipiron.environments.morpion.bootstrap.bootstrap_paths import (
        MorpionBootstrapPaths,
    )
    from chipiron.environments.morpion.bootstrap.generation_publication_io import (
        object_digest,
    )

    args, evaluators = recipe(paths.work_dir)
    started = time.perf_counter()
    decisions = search.grow(4)
    growth_s = time.perf_counter() - started
    private = MorpionBootstrapPaths.from_work_dir(paths.work_dir / label)
    parents, result = train_round(search, paths, args, evaluators, parents, 2, private)
    result["seconds"]["growth"] = growth_s
    result["growth_selected"] = [row["selected"] for row in decisions]
    result["semantic"] = {
        "graph": object_digest(list(search.source.records(search.source.ids))),
        "recommendation": search.peer.transport.call("recommendation"),
        # Metadata mapping insertion order can differ after JSON recovery.
        # Compare complete decoded metadata and the ordered rows, while the
        # checkpoint separately authenticates each actual file's bytes.
        "rows": object_digest([
            json.loads(line)
            for line in private
            .rows_jsonl_path_for_generation(2)
            .read_text()
            .splitlines()
        ]),
        "candidates": {
            name: {
                "weights": values["final_weights_sha256"],
                "adam": values["optimizer_sha256"],
                "before_steps": values["starting_optimizer_step_count"],
                "after_steps": values["final_optimizer_step_count"],
            }
            for name, values in result["continuations"].items()
        },
        "decision": result["comparison"]["decision"],
        "losses": result["comparison"]["candidate_validation_losses"],
        "certified_records": certified(search),
    }
    result["epoch"] = search.source.fence["epoch"]
    return result


def certified(search: Any) -> list[dict]:
    """Use the production certificate decoder, with an explicit game variant."""
    from types import SimpleNamespace

    from chipiron.environments.morpion.bootstrap.record_status import (
        iter_certified_record_candidates,
    )

    source = (
        search.source
        if hasattr(search, "source")
        else SimpleNamespace(
            nodes=(
                search.runner.training_node_snapshot(node)
                for node in sorted(
                    search.runner.iter_scientific_nodes(),
                    key=lambda node: (node.tree_depth, node.id),
                )
            )
        )
    )
    return [
        asdict(candidate)
        for candidate in iter_certified_record_candidates(
            source,
            variant=search.recipe.variant,
        )
    ]


def main() -> None:
    """Run only in an explicit new output directory; never discover live runs."""
    import subprocess
    import sys

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--anemone-source", type=Path, required=True)
    parser.add_argument("--extension", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--variant", choices=("5T", "5D"), default="5T")
    parser.add_argument(
        "--opening",
        choices=("all_children", "selective_natural"),
        default="all_children",
    )
    parser.add_argument("--resume", type=Path)
    options = parser.parse_args()
    reference_source(options.anemone_source)
    from chipiron.environments.morpion.bootstrap.bootstrap_paths import (
        MorpionBootstrapPaths,
    )
    from chipiron.environments.morpion.bootstrap.generation_publication_io import (
        require,
    )
    from chipiron.learning.torch_runtime import (
        configure_torch_process_threads,
        torch_execution_profile,
    )
    from examples.native_shadow.adapter import NativeRecipe, synthetic_bundles
    from examples.native_shadow.learning_recovery import restore, save
    from examples.native_shadow.learning_search import LearningSearch

    configure_torch_process_threads(intra_op=1, inter_op=1)
    paths = MorpionBootstrapPaths.from_work_dir(options.output)
    with torch_execution_profile("strict_math"):
        if options.resume:
            started = time.perf_counter()
            search, artifacts, state = restore(options.resume, options.extension)
            recovery_s = time.perf_counter() - started
            require(
                state["work_dir"] == str(paths.work_dir), "Recovery output root changed"
            )
            parents = {name: artifacts[name] for name in state["candidates"]}
            cold = continuation(search, paths, parents, "cold")
            cold["seconds"]["recovery"] = recovery_s
            (paths.work_dir / "cold.json").write_text(json.dumps(cold, indent=2))
            return
        options.output.mkdir(parents=True, exist_ok=False)
        paths.ensure_directories()
        args, evaluators = recipe(paths.work_dir)
        bundle = synthetic_bundles(paths.model_dir / "initial", "linear")[0]
        native_recipe = NativeRecipe(options.variant, options.opening)
        config = json.loads(
            json.dumps(
                {"recipe": asdict(native_recipe), "args": asdict(args)}, default=str
            )
        )
        search = LearningSearch(options.extension, native_recipe, bundle, config)
        search.grow(8)
        unlearned_cut = save(search, paths.work_dir / "before-learning", {}, {})
        parents, first = train_round(search, paths, args, evaluators, {}, 1)
        require(
            first["comparison"]["decision"] == "candidate"
            and first["reevaluation"]["changed"] > 0,
            "This witness did not exercise learned activation and nonzero EMA",
        )
        started = time.perf_counter()
        certificates = paths.work_dir / "certified-records.json"
        certificates.write_text(json.dumps(certified(search), sort_keys=True))
        cut = save(
            search,
            paths.work_dir / "cut",
            {
                **parents,
                "dataset": str(paths.rows_jsonl_path_for_generation(1)),
                "certified_records": str(certificates),
            },
            {"work_dir": str(paths.work_dir), "candidates": list(parents), "round": 1},
        )
        save_s = time.perf_counter() - started
        warm = continuation(search, paths, parents, "warm")
        (paths.work_dir / "warm.json").write_text(json.dumps(warm, indent=2))
        with (paths.work_dir / "cold.log").open("w") as log:
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "examples.native_shadow.learning_cycle",
                    "--anemone-source",
                    str(options.anemone_source.resolve()),
                    "--extension",
                    str(options.extension.resolve()),
                    "--output",
                    str(paths.work_dir),
                    "--resume",
                    str(cut),
                ],
                check=True,
                timeout=60,
                stdout=log,
                stderr=subprocess.STDOUT,
            )
        cold = json.loads((paths.work_dir / "cold.json").read_text())
        require(warm["epoch"] != cold["epoch"], "Cold public epoch was reused")
        require(
            warm["semantic"] == cold["semantic"],
            "Cold continuation or next learning interaction differs",
        )
        # A separate counterfactual search keeps the old model and values. Its
        # identical pre-learning native RNG state isolates the effect of learning.
        control, _, _ = restore(unlearned_cut, options.extension)
        unchanged = [row["selected"] for row in control.grow(4)]
        influence = {
            "learned": warm["growth_selected"],
            "unchanged": unchanged,
            "changed_selection": warm["growth_selected"] != unchanged,
        }
        # A model change need not alter a particular finite selection horizon.
        # Report this counterfactual, rather than redefining equivalence or
        # forcing a different action when the scientific policy retains it.
        result = {
            "production_qualified": False,
            "rounds": [first, warm],
            "cold": cold,
            "checkpoint_seconds": save_s,
            "cold_equivalent": True,
            "learning_influence": influence,
        }
        (paths.work_dir / "result.json").write_text(json.dumps(result, indent=2) + "\n")
        print(
            json.dumps({
                "output": str(paths.work_dir),
                "nodes": search.node_count,
                "cold_equivalent": True,
            })
        )


if __name__ == "__main__":
    main()
