"""Fresh batch defaults must never reinterpret an existing Morpion recipe."""

from dataclasses import replace
from typing import TYPE_CHECKING, cast

import pytest

from chipiron.environments.morpion.bootstrap.bootstrap_args import MorpionBootstrapArgs
from chipiron.environments.morpion.bootstrap.bootstrap_loop import (
    run_morpion_bootstrap_loop,
)
from chipiron.environments.morpion.bootstrap.bootstrap_paths import (
    MorpionBootstrapPaths,
)
from chipiron.environments.morpion.bootstrap.config import (
    bootstrap_config_from_args,
    bootstrap_config_from_dict,
    bootstrap_config_to_dict,
    load_bootstrap_config,
    save_bootstrap_config,
)
from chipiron.environments.morpion.bootstrap.evaluator_config import (
    MorpionEvaluatorsConfig,
)
from chipiron.environments.morpion.bootstrap.evaluator_family import (
    CANONICAL_8_LINEAR_MLP_TRANSFORMER_V1_PRESET,
)
from chipiron.environments.morpion.bootstrap.launcher import (
    MorpionBootstrapLauncherArgs,
    _collect_launcher_startup_status,
)
from chipiron.environments.morpion.bootstrap.run_state import (
    initialize_bootstrap_run_state,
    save_bootstrap_run_state,
)

if TYPE_CHECKING:
    from pathlib import Path

    from chipiron.environments.morpion.bootstrap.search_runner_protocol import (
        MorpionSearchRunner,
    )


@pytest.mark.parametrize(
    "entry,family", [("direct", False), ("direct", True), ("launcher", True)]
)
@pytest.mark.parametrize("history", ["fresh", "saved", "legacy"])
def test_generated_batches_preserve_workspace_history(
    tmp_path: Path, entry: str, family: bool, history: str
) -> None:
    """Both entries preserve saved overrides and pre-config-file batch semantics."""
    args = MorpionBootstrapArgs(
        tmp_path,
        evaluator_family_preset=CANONICAL_8_LINEAR_MLP_TRANSFORMER_V1_PRESET
        if family
        else None,
    )
    paths = MorpionBootstrapPaths.from_work_dir(tmp_path)
    config = bootstrap_config_from_args(args)
    expected = {name: 8 for name in config.evaluators.evaluators}
    original = None
    if history == "saved":
        # Deliberately include a nonhistorical override: restoration must read the
        # saved value, not substitute a model-kind-dependent compatibility default.
        specs = {
            name: replace(spec, batch_size=3 if index == 0 else 64)
            for index, (name, spec) in enumerate(config.evaluators.evaluators.items())
        }
        config = replace(config, evaluators=MorpionEvaluatorsConfig(evaluators=specs))
        assert bootstrap_config_from_dict(bootstrap_config_to_dict(config)) == config
        save_bootstrap_config(config, paths.bootstrap_config_path)
        original = paths.bootstrap_config_path.read_bytes()
        expected = {name: spec.batch_size for name, spec in specs.items()}
    elif history == "legacy":
        save_bootstrap_run_state(initialize_bootstrap_run_state(), paths.run_state_path)
        expected = {
            name: 8 if family and spec.model_type not in {"linear", "mlp"} else 64
            for name, spec in config.evaluators.evaluators.items()
        }
    if entry == "direct":
        run_morpion_bootstrap_loop(
            args, cast("MorpionSearchRunner", object()), max_cycles=0
        )
    else:
        _collect_launcher_startup_status(
            MorpionBootstrapLauncherArgs(bootstrap_args=args)
        )
    actual = load_bootstrap_config(paths.bootstrap_config_path)
    assert {
        name: spec.batch_size for name, spec in actual.evaluators.evaluators.items()
    } == expected
    if original is not None:
        assert paths.bootstrap_config_path.read_bytes() == original


@pytest.mark.parametrize("history", ["fresh", "legacy"])
@pytest.mark.parametrize("batch", [8, 32, 64])
def test_explicit_single_batch_survives_resolution(
    tmp_path: Path, history: str, batch: int
) -> None:
    """Explicit eight is distinguishable from omission, including a legacy run."""
    paths = MorpionBootstrapPaths.from_work_dir(tmp_path)
    if history == "legacy":
        save_bootstrap_run_state(initialize_bootstrap_run_state(), paths.run_state_path)
    run_morpion_bootstrap_loop(
        MorpionBootstrapArgs(tmp_path, batch_size=batch),
        cast("MorpionSearchRunner", object()),
        max_cycles=0,
    )
    assert (
        load_bootstrap_config(paths.bootstrap_config_path)
        .evaluators.evaluators["default"]
        .batch_size
        == batch
    )


@pytest.mark.parametrize("fitted", [False, True])
def test_sanity_cli_batch_default_and_override(tmp_path: Path, fitted: bool) -> None:
    """CLI defaults and explicit values reach the actual sanity training recipes."""
    from chipiron.environments.morpion.bootstrap import (
        evaluator_fitted_backup_sanity,
        evaluator_sanity_check,
    )

    parse = (
        evaluator_fitted_backup_sanity._parse_args
        if fitted
        else evaluator_sanity_check._parse_args
    )
    arguments = ["--work-dir", str(tmp_path)]
    assert parse(arguments).batch_size == 8
    assert parse([*arguments, "--batch-size", "37"]).batch_size == 37
