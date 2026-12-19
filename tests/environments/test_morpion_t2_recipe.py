"""Exercise the owner recipe's actual native argument path before initialization."""

import json
import runpy
import shutil
from argparse import Namespace
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, NoReturn

import pytest

from chipiron.environments.morpion.bootstrap import (
    execution_profile as native_execution,
)
from chipiron.environments.morpion.bootstrap.continuous_contract import Policy
from chipiron.environments.morpion.bootstrap.learning_policy import (
    MorpionContinualLearningPolicy,
)
from chipiron.environments.morpion.bootstrap.learning_schedule import (
    preparation_environment,
)
from chipiron.environments.morpion.bootstrap.prepared_dataset_recipe import (
    dataset_recipe,
)

if TYPE_CHECKING:
    from chipiron.environments.morpion.bootstrap.launcher import (
        MorpionBootstrapLauncherArgs,
    )


@pytest.mark.parametrize("arm", ["A1", "D1", "A2", "D2"])
@pytest.mark.parametrize("budget", ["smoke", "paired", "confirmation", "family"])
def test_recipe_native_arguments_preserve_paired_configuration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, arm: str, budget: str
) -> None:
    """All recipes parse and keep the declared seeds, sampling and search budgets."""
    recipe = runpy.run_path(
        str(Path(__file__).parents[2] / "docs/research/t2/experiment.py")
    )
    installation = {"commit": "controlled-candidate", "tree": "controlled-tree"}
    runtime = tmp_path / "runtime"
    runtime.mkdir()
    (runtime / "INSTALL.json").write_text(json.dumps(installation))
    qualification = tmp_path / "EMA_QUALIFICATION.json"
    qualification.write_text(
        json.dumps({
            **installation,
            "success": True,
            "alpha1_compatibility": True,
            "qualification": "FULL",
        })
    )
    monkeypatch.setattr(
        shutil,
        "disk_usage",
        lambda _path: SimpleNamespace(total=128 * 1024**3, used=0, free=128 * 1024**3),
    )

    class BeforeInitializationError(Exception):
        """Stop before any scientific workspace, model or worker is initialized."""

    captured: list[MorpionBootstrapLauncherArgs] = []

    def capture(
        launcher: MorpionBootstrapLauncherArgs, *, process_start: bool
    ) -> NoReturn:
        assert process_start
        captured.append(launcher)
        raise BeforeInitializationError

    monkeypatch.setattr(native_execution, "launcher_execution", capture)
    args = Namespace(
        root=tmp_path / "trajectory",
        arm=arm,
        seed=1729,
        budget=budget,
        ema_qualification=qualification if arm.endswith("2") else None,
    )
    with pytest.raises(BeforeInitializationError):
        recipe["prepare"](args, runtime)

    assert len(captured) == 1
    launcher = captured[0]
    bootstrap = launcher.bootstrap_args
    assert isinstance(launcher.continual_policy, MorpionContinualLearningPolicy)
    assert bootstrap.dataset_sampling_policy is not None
    assert launcher.continual_policy.seed == bootstrap.validation_seed == args.seed
    assert bootstrap.dataset_sampling_policy["seed"] == args.seed
    assert bootstrap.dataset_sampling_policy["terminal_fraction"] == 0.2
    assert bootstrap.value_supervision_policy == arm[0]
    assert bootstrap.dataset_target_source == "effective"
    assert bootstrap.reevaluation_blend_alpha == (1.0 if arm.endswith("1") else 0.1)
    assert bootstrap.learning_schedule == Policy()
    declared = recipe["BUDGETS"][budget]
    assert bootstrap.max_rows == declared["rows"]
    assert bootstrap.max_growth_steps_per_cycle == declared["steps"]
    assert launcher.continual_policy.max_elapsed_seconds == declared["seconds"]
    assert launcher.continual_policy.max_tree_nodes == declared["nodes"]
    if budget != "family":
        assert set(bootstrap.resolved_evaluators_config().evaluators) == {"mlp_10"}
        monkeypatch.delenv("CHIPIRON_SHARED_PREPARATION", raising=False)
        with preparation_environment(bootstrap.learning_schedule):
            shared = dataset_recipe(
                replace(bootstrap, continual_learning=launcher.continual_policy),
                bootstrap.work_dir / "pipeline/qualification/rows.jsonl",
            )
        assert shared is not None
        assert shared.seed == args.seed
    assert not bootstrap.work_dir.exists()
