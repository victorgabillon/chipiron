"""Owner-selected recipes composed through the native scientific launcher."""

import argparse
import json
from dataclasses import replace
from pathlib import Path
from typing import Any


def configured(recipe: dict[str, Any], work: Path) -> Any:
    """Keep architecture, optimizer budget, sampler, objective and alpha independent."""
    from chipiron.environments.morpion.bootstrap.evaluator_config import (
        MorpionEvaluatorsConfig,
    )
    from chipiron.environments.morpion.bootstrap.evaluator_family import (
        canonical_morpion_evaluator_specs,
        transformer_v1_morpion_evaluator_spec,
    )
    from chipiron.environments.morpion.bootstrap.launcher import launcher_args_from_cli

    assert recipe["architecture"] in ("mlp_10", "transformer_v1")
    spec = (
        canonical_morpion_evaluator_specs()["mlp_10"]
        if recipe["architecture"] == "mlp_10"
        else transformer_v1_morpion_evaluator_spec()
    )
    spec = replace(spec, **recipe["training"])
    parsed = launcher_args_from_cli([
        "--work-dir",
        str(work),
        "--scientific",
        "--scientific-operation",
        "prepare-continuous",
        "--dataset-target-source",
        "effective",
        "--dataset-sampling-policy",
        json.dumps(recipe["sampling"]),
        "--value-supervision-policy",
        recipe["objective"],
        "--max-rows",
        str(recipe["rows"]),
        "--training-max-rows",
        "none",
        "--learning-seed",
        str(recipe["seed"]),
        "--reevaluation-blend-alpha",
        str(recipe["alpha"]),
        *recipe["native_options"],
    ])
    return replace(
        parsed,
        bootstrap_args=replace(
            parsed.bootstrap_args,
            validation_seed=recipe["seed"],
            evaluator_family_preset=None,
            evaluators_config=MorpionEvaluatorsConfig({spec.name: spec}),
        ),
    )


def prepare(recipe: dict[str, Any], work: Path) -> None:
    """Prepare fresh native genesis only; starting workers is a separate owner action."""
    from chipiron.environments.morpion.bootstrap.config import load_bootstrap_config
    from chipiron.environments.morpion.bootstrap.execution_profile import (
        launcher_execution,
    )
    from chipiron.environments.morpion.bootstrap.launcher import (
        run_morpion_bootstrap_experiment,
    )
    from chipiron.environments.morpion.bootstrap.learning_schedule import (
        schedule_from_metadata,
    )

    assert not work.exists(), "Preserve existing runs; choose a fresh directory"
    parsed = configured(recipe, work)
    with launcher_execution(parsed, process_start=True) as active:
        run_morpion_bootstrap_experiment(active)
    saved = load_bootstrap_config(work / "bootstrap_config.json")
    assert saved.evaluators == parsed.bootstrap_args.resolved_evaluators_config()
    assert saved.dataset.max_rows == recipe["rows"]
    assert saved.dataset.dataset_sampling_policy == recipe["sampling"]
    assert saved.dataset.value_supervision_policy == recipe["objective"]
    assert saved.runtime.reevaluation_blend_alpha == recipe["alpha"]
    assert saved.metadata["continual_training_settings"]["training_max_rows"] is None
    assert (
        schedule_from_metadata(saved.metadata).activation == "owned_cold_model_only_v1"
    )


def main() -> None:
    """Read an explicit recipe and enter the existing preparation path."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    args = parser.parse_args()
    prepare(json.loads(args.config.read_text()), args.work_dir.resolve())


if __name__ == "__main__":
    main()
