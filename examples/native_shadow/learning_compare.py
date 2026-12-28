"""Controlled two-round Python/native learning comparison, with cold continuation.

Each worker owns one graph. Diagnostics are outside stage timers and retained in
full. Independent seeded trajectories are deliberately not called equivalent.
"""

import argparse
import hashlib
import json
import resource
import shutil
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

from examples.native_shadow.support import reference_source


def write(path: Path, value: Any) -> None:
    """Retain readable evidence, rejecting nonfinite measurements."""
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def timed(call: Any, *args: Any, **kwargs: Any) -> tuple[Any, dict]:
    """Measure complete synchronous operations, including their finalization."""
    wall, cpu = time.perf_counter(), time.process_time()
    value = call(*args, **kwargs)
    return value, {"wall": time.perf_counter() - wall, "cpu": time.process_time() - cpu}


def evidence(search: Any, parents: dict, result: dict, rows: Path) -> dict:
    """Retain graph, physical Dataset frames and logical origin meaning."""
    from chipiron.environments.morpion.bootstrap.generation_publication_io import (
        artifact_digest,
        file_digest,
    )

    models = {
        artifact_digest(Path(path)): file_digest(Path(path) / "param.pt")
        for path in {*search.model_pins, *parents.values()}
        if (Path(path) / "param.pt").is_file()
    }
    tracker = search.tracker
    origins = {
        key: {
            "kind": origin.kind,
            "weights": models.get(origin.evaluator_sha256, origin.evaluator_sha256),
            "numeric_recipe": origin.numeric_recipe_sha256,
            "creation": tracker.creation[key],
        }
        for key, origin in tracker.current.items()
    }
    return {
        "graph": search.peer.observe()
        if hasattr(search, "peer")
        else search.runner.observe(),
        "origins": origins,
        "dataset": [json.loads(line) for line in rows.read_text().splitlines()],
        "model_weights": models,
        "producer": search.producer,
        "comparison": result["comparison"],
        "candidates": {
            name: {
                key: value[key]
                for key in (
                    "final_weights_sha256",
                    "optimizer_sha256",
                    "starting_optimizer_step_count",
                    "final_optimizer_step_count",
                    "rng_policy",
                )
            }
            for name, value in result["continuations"].items()
        },
        "reevaluation": result["reevaluation"],
    }


def worker(options: argparse.Namespace) -> None:
    """Execute real application stages, or resume their exact settled cut."""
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
    from examples.native_shadow.adapter import NativeRecipe
    from examples.native_shadow.learning_cycle import (
        certified,
        dataset,
        recipe,
        train_round,
    )
    from examples.native_shadow.learning_search import LearningSearch
    from examples.native_shadow.python_learning import PythonLearningSearch

    if options.backend == "python":
        from examples.native_shadow.python_learning_recovery import restore, save

        prepare_rows = PythonLearningSearch.prepare_rows
    else:
        from examples.native_shadow.learning_recovery import restore, save

        prepare_rows = dataset
    configure_torch_process_threads(intra_op=1, inter_op=1)
    paths = MorpionBootstrapPaths.from_work_dir(options.output / options.backend)
    paths.ensure_directories()
    args, evaluators = recipe(paths.work_dir)
    rounds, timings, diagnostics = [], {}, {}
    with torch_execution_profile("strict_math"):
        if options.resume:
            (search, artifacts, _), timings["recovery"] = timed(
                lambda: restore(options.resume, options.extension)
            )
            parents = {name: artifacts[name] for name in evaluators.evaluators}
            numbers = (2,)
        else:
            bundle = paths.model_dir / "initial"
            shutil.copytree(options.output / "initial", bundle)
            native_recipe = NativeRecipe(options.variant, options.opening)
            config = json.loads(
                json.dumps(
                    {"recipe": asdict(native_recipe), "args": asdict(args)}, default=str
                )
            )
            if options.backend == "python":
                search, timings["construction"] = timed(
                    lambda: PythonLearningSearch(
                        options.extension, native_recipe, bundle, config
                    )
                )
            else:
                tape = json.loads((options.output / "python" / "tape.json").read_text())
                search, timings["construction"] = timed(
                    lambda: LearningSearch(
                        options.extension, native_recipe, bundle, config, tape
                    )
                )
            parents, numbers = {}, (1, 2)
        for number in numbers:
            reports, growth_time = timed(search.grow, 8 if number == 1 else 4)
            private = (
                MorpionBootstrapPaths.from_work_dir(paths.work_dir / "cold")
                if options.resume
                else paths
            )
            (parents, result), training_time = timed(
                train_round,
                search,
                paths,
                args,
                evaluators,
                parents,
                number,
                private,
                prepare_rows,
            )
            timings[f"growth_{number}"] = growth_time
            timings[f"learning_{number}"] = training_time
            result["selected"] = [report["selected"] for report in reports]
            diagnostics[str(number)], timings[f"diagnostics_{number}"] = timed(
                evidence,
                search,
                parents,
                result,
                private.rows_jsonl_path_for_generation(number),
            )
            records, timings[f"certificates_{number}"] = timed(certified, search)
            record_path = private.work_dir / f"certificates-{number}.json"
            _, timings[f"certificate_write_{number}"] = timed(
                write, record_path, records
            )
            diagnostics[str(number)]["certificates"] = records
            rounds.append(result)
            if number == 1:
                require(
                    result["comparison"]["decision"] == "candidate"
                    and result["reevaluation"]["changed"] > 0,
                    "No learned activation and nonzero reevaluation",
                )
                _, timings["checkpoint"] = timed(
                    save,
                    search,
                    paths.work_dir / "cut",
                    {
                        **parents,
                        "dataset": str(private.rows_jsonl_path_for_generation(number)),
                        "certificates": str(record_path),
                    },
                    {"round": number},
                )
        if options.backend == "python" and not options.resume:
            write(
                paths.work_dir / "tape.json",
                {name: rng.events for name, rng in search.streams.items()},
            )
        label = "cold" if options.resume else "warm"
        write(paths.work_dir / f"{label}-evidence.json", diagnostics)
        write(
            paths.work_dir / f"{label}-result.json",
            {
                "rounds": rounds,
                "timings": timings,
                "nodes": search.node_count,
                "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                "process_cpu_seconds": time.process_time(),
                "checkpoint_bytes": sum(
                    path.stat().st_size
                    for path in (paths.work_dir / "cut").rglob("*")
                    if path.is_file()
                ),
                "production_qualified": False,
            },
        )


def logical_dataset(evidence_row: dict) -> list:
    """Compare scientific content while explicitly translating origin identities.

    Backend-specific evidence digests authenticate different actual artifacts.
    They cannot be equal; the preserved files remain available for independent
    auditing. Every row still compares its resolved origin kind/model/numerics.
    """
    records = json.loads(json.dumps(evidence_row["dataset"]))
    metadata = records[0]["metadata"]
    recorded_identity = metadata.pop("dataset_extraction_identity")
    actual_identity = hashlib.sha256(
        json.dumps(metadata, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    if recorded_identity != actual_identity:
        message = "Dataset extraction identity is invalid"
        raise ValueError(message)
    provenance = metadata["scientific_source_provenance"]
    origins = provenance["prediction_origins"]
    logical = [
        {
            "kind": origin["kind"],
            "weights": evidence_row["model_weights"].get(
                origin["evaluator_sha256"], origin["evaluator_sha256"]
            ),
            "numeric_recipe": origin["numeric_recipe_sha256"],
        }
        for origin in origins
    ]
    context = provenance["source_context"]
    context["producer"] = "backend-specific authenticated producer"
    context["bootstrap_config_hash"] = "same recipe, separate output roots"
    context["model"]["sha256"] = evidence_row["model_weights"][
        context["model"]["sha256"]
    ]
    counts = provenance.pop("direct_origin_counts")
    provenance["prediction_origins"] = sorted(
        zip(logical, counts, strict=True),
        key=lambda pair: json.dumps(pair[0], sort_keys=True),
    )
    for record in records[1:]:
        row = record["row"]
        row["metadata"].pop("search_observation_v1", None)
        confidence = row["metadata"]["target_confidence"]
        index = confidence.get("direct_prediction_origin")
        if index is not None:
            confidence["direct_prediction_origin"] = logical[index]
        origin = confidence.get("raw_target_origin")
        if origin is not None and "origin_index" in origin:
            origin["origin_index"] = logical[origin["origin_index"]]
    return records


def logical_comparison(row: dict, rows_path: Path) -> dict:
    """Retain losses, partition identity and decision, translating artifact identity."""
    from chipiron.environments.morpion.bootstrap.generation_publication_io import (
        file_digest,
        require,
    )
    from chipiron.environments.morpion.players.evaluators.neural_networks.training.state_split import (
        _split,
    )

    result = json.loads(json.dumps(row["comparison"]))
    population = result["validation_population"]
    split = _split(
        str(rows_path),
        file_digest(rows_path),
        population["fraction"],
        population["seed"],
        None,
    )
    require(
        split.validation_population_sha256 == population["validation_population_sha256"]
        and split.row_count == population["row_count"],
        "Validation population identity differs from actual Dataset",
    )
    # The original hash includes backend-local interned origin indices. Verify it
    # above, then compare exact held-out membership plus all resolved row content.
    population.pop("validation_population_sha256")
    population["validation_indices"] = sorted(split.validation_indices)
    model = result["incumbent"]["model"]
    result["incumbent"]["model"] = {"weights": row["model_weights"][model["sha256"]]}
    return result


def compare(directory: Path) -> dict:
    """Refuse scientific differences; never fall back to independent trajectories."""
    from examples.native_shadow.adapter import same

    results, evidence_rows = {}, {}
    for backend in ("python", "native"):
        results[backend] = json.loads(
            (directory / backend / "warm-result.json").read_text()
        )
        evidence_rows[backend] = json.loads(
            (directory / backend / "warm-evidence.json").read_text()
        )
        cold = json.loads((directory / backend / "cold-evidence.json").read_text())["2"]
        warm = evidence_rows[backend]["2"]
        for key in ("graph", "origins", "candidates", "reevaluation", "certificates"):
            same(warm[key], cold[key])
        same(logical_dataset(warm), logical_dataset(cold))
        same(
            logical_comparison(
                warm, directory / backend / "rows/generation_000002.jsonl"
            ),
            logical_comparison(
                cold, directory / backend / "cold/rows/generation_000002.jsonl"
            ),
        )
        cold_result = json.loads((directory / backend / "cold-result.json").read_text())
        same(
            results[backend]["rounds"][1]["selected"],
            cold_result["rounds"][0]["selected"],
        )
    for number in ("1", "2"):
        python, native = (
            evidence_rows["python"][number],
            evidence_rows["native"][number],
        )
        for key in ("graph", "origins", "candidates", "reevaluation", "certificates"):
            same(python[key], native[key])
        same(logical_dataset(python), logical_dataset(native))
        same(
            logical_comparison(
                python,
                directory / "python" / "rows" / f"generation_{int(number):06d}.jsonl",
            ),
            logical_comparison(
                native,
                directory / "native" / "rows" / f"generation_{int(number):06d}.jsonl",
            ),
        )
        same(
            results["python"]["rounds"][int(number) - 1]["selected"],
            results["native"]["rounds"][int(number) - 1]["selected"],
        )
    return {
        "equivalent": True,
        "randomness": "shared typed Python decision tapes",
        "validation_identity_differs": [
            number
            for number in ("1", "2")
            if evidence_rows["python"][number]["comparison"]["validation_population"][
                "validation_population_sha256"
            ]
            != evidence_rows["native"][number]["comparison"]["validation_population"][
                "validation_population_sha256"
            ]
        ],
        "results": results,
        "production_qualified": False,
    }


def main() -> None:
    """Run isolated workers; retain original logs on any failure."""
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
    parser.add_argument("--backend", choices=("python", "native"))
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--compare-only", action="store_true")
    options = parser.parse_args()
    reference_source(options.anemone_source)
    if options.backend:
        worker(options)
        return
    if not options.compare_only:
        from examples.native_shadow.adapter import synthetic_bundles

        options.output.mkdir(parents=True, exist_ok=False)
        initial = synthetic_bundles(options.output / "initial-models", "linear")[0]
        shutil.copytree(initial, options.output / "initial")
        launches = {}
        for backend in ("python", "native"):
            for cold in (False, True):
                command = [
                    sys.executable,
                    "-m",
                    "examples.native_shadow.learning_compare",
                    "--anemone-source",
                    str(options.anemone_source),
                    "--extension",
                    str(options.extension),
                    "--output",
                    str(options.output),
                    "--variant",
                    options.variant,
                    "--opening",
                    options.opening,
                    "--backend",
                    backend,
                ]
                if cold:
                    command += [
                        "--resume",
                        str(options.output / backend / "cut" / "learning.json"),
                    ]
                with (
                    options.output / f"{backend}-{'cold' if cold else 'warm'}.log"
                ).open("w") as log:
                    started = time.perf_counter()
                    subprocess.run(
                        command,
                        check=True,
                        timeout=60,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                    )
                    launches[f"{backend}-{'cold' if cold else 'warm'}"] = (
                        time.perf_counter() - started
                    )
                    write(options.output / "process_wall_seconds.json", launches)
    result = compare(options.output)
    write(options.output / "comparison.json", result)
    print(json.dumps({"output": str(options.output), "equivalent": True}))


if __name__ == "__main__":
    main()
