"""Actual launcher and operator recipe presence, without launching scientific work."""

import json
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import pytest

from chipiron.environments.morpion.bootstrap import launcher, lifecycle, operator_cli
from chipiron.environments.morpion.bootstrap.bootstrap_args import MorpionBootstrapArgs
from chipiron.environments.morpion.bootstrap.config import (
    MalformedMorpionBootstrapConfigError,
    MorpionBootstrapRolloutConfig,
    MorpionBootstrapSearchConfig,
)

if TYPE_CHECKING:
    import argparse
    from pathlib import Path


@pytest.mark.parametrize("prepare", [False, True])
@pytest.mark.parametrize("spelling", ["none", "null", "unbounded", "0", "2", "64"])
@pytest.mark.parametrize("equals", [False, True])
def test_real_launcher_horizon_presence(
    tmp_path: Path, prepare: bool, spelling: str, equals: bool
) -> None:
    """Explicit null/default/zero/finite values retain the established operation rules."""
    argv = ["--work-dir", str(tmp_path / "absent")]
    if prepare:
        argv += ["--scientific", "--scientific-operation", "prepare-continuous"]
    option = "--rollout-max-extra-steps"
    argv += [f"{option}={spelling}"] if equals else [option, spelling]
    original = list(argv)
    parsed = launcher.launcher_args_from_cli(argv)
    rollout = parsed.bootstrap_args.search.rollout
    assert parsed.rollout_config_explicit
    assert rollout.max_extra_steps == (int(spelling) if spelling.isdigit() else None)
    # Any rollout input suppresses the fresh-operation group default, as before.
    assert rollout.enabled is False
    assert argv == original
    assert not (tmp_path / "absent").exists()


@pytest.mark.parametrize("prepare", [False, True])
def test_real_launcher_omission_and_other_rollout_options(
    tmp_path: Path, prepare: bool
) -> None:
    """A different rollout setting must not make an omitted horizon explicit."""
    argv = ["--work-dir", str(tmp_path)]
    if prepare:
        argv += ["--scientific", "--scientific-operation", "prepare-continuous"]
    omitted = launcher.launcher_args_from_cli(argv)
    assert not omitted.rollout_config_explicit
    assert omitted.bootstrap_args.search.rollout == MorpionBootstrapRolloutConfig(
        enabled=prepare, max_extra_steps=2 if prepare else None
    )
    for options in (
        ["--rollout-random-seed", "0"],
        ["--rollout-action-selector-kind=random_legal_prefer_openable"],
        ["--rollout-after-opening"],
        ["--rollout-stop-on-existing-node"],
    ):
        supplied = launcher.launcher_args_from_cli([*argv, *options])
        assert supplied.rollout_config_explicit
        assert supplied.bootstrap_args.search.rollout.max_extra_steps is None
        assert supplied.bootstrap_args.search.rollout.enabled == (
            "--rollout-after-opening" in options
        )
        assert supplied.bootstrap_args.search.rollout.stop_on_existing_node == (
            "--rollout-stop-on-existing-node" in options
        )


def test_launcher_parses_once_and_preserves_other_group_defaults(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One group adopts SUPPRESS while set_defaults routing/display values still work."""
    parser = launcher.build_launcher_argument_parser()
    original = parser.parse_args
    calls = []

    def parse(args: Any = None, namespace: Any = None) -> argparse.Namespace:
        calls.append(args)
        return original(args, namespace)

    monkeypatch.setattr(parser, "parse_args", parse)
    monkeypatch.setattr(launcher, "build_launcher_argument_parser", lambda: parser)
    result = launcher.launcher_args_from_cli(["--work-dir", str(tmp_path)])
    assert len(calls) == 1
    assert result.print_startup_summary and result.print_dashboard_hint
    namespace = original(["--work-dir", str(tmp_path)])
    assert not set(vars(namespace)).intersection(launcher.ROLLOUT_CONFIG_FIELDS)


@pytest.mark.parametrize(
    "options",
    [
        ["--rollout-max-extra-steps", "-1"],
        ["--rollout-action-selector-kind", "unknown"],
        ["--rollout-allocation-count", "2"],
        ["--rollout-allocation-random-seed", "7"],
        [
            "--rollout-after-opening",
            "--rollout-max-extra-steps",
            "64",
            "--rollout-allocation-count",
            "2",
            "--rollout-allocation-random-seed",
            "0",
        ],
    ],
)
def test_rollout_invalid_combinations_keep_native_refusals(
    tmp_path: Path, options: list[str]
) -> None:
    """Argparse syntax and domain configuration validation retain ownership."""
    with pytest.raises((SystemExit, MalformedMorpionBootstrapConfigError)):
        launcher.launcher_args_from_cli(["--work-dir", str(tmp_path), *options])


@pytest.mark.parametrize("spelling", ["none", "0", "64"])
def test_recipe_compares_only_supplied_fields(tmp_path: Path, spelling: str) -> None:
    """The actual lifecycle comparator keeps omitted fields from requesting changes."""
    saved = MorpionBootstrapArgs(
        work_dir=tmp_path,
        search=MorpionBootstrapSearchConfig(
            rollout=MorpionBootstrapRolloutConfig(enabled=True, max_extra_steps=64)
        ),
    )
    lifecycle._recipe(tmp_path, ["--rollout-random-seed=0"], saved)
    lifecycle._recipe(tmp_path, ["--rollout-after-opening"], saved)
    options = [f"--rollout-max-extra-steps={spelling}"]
    value = None if spelling == "none" else int(spelling)
    matching = replace(
        saved,
        search=MorpionBootstrapSearchConfig(
            rollout=replace(saved.search.rollout, max_extra_steps=value)
        ),
    )
    lifecycle._recipe(tmp_path, options, matching)
    conflicting = replace(
        saved,
        search=MorpionBootstrapSearchConfig(
            rollout=replace(saved.search.rollout, max_extra_steps=17)
        ),
    )
    with pytest.raises(
        ValueError,
        match="Explicit recipe conflicts with persisted rollout_max_extra_steps",
    ):
        lifecycle._recipe(tmp_path, options, conflicting)


@pytest.mark.parametrize(
    "options",
    [
        ["--unknown-option"],
        ["--reset-models"],
        ["--new-session-seconds", "10"],
        ["--work-dir", "elsewhere"],
        ["--tree-branch-limit", "999"],
    ],
)
def test_start_recipe_refuses_unknown_and_forbidden_inputs(
    tmp_path: Path, options: list[str]
) -> None:
    """Start still owns its allow-list; parsing never creates a workspace."""
    destination = tmp_path / "absent"
    with pytest.raises(ValueError):
        lifecycle._recipe(destination, options, None)
    assert not destination.exists()


@pytest.mark.parametrize("horizon", [None, "none", "0", "64"])
def test_operator_experiment_args_and_dry_run_are_read_only(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], horizon: str | None
) -> None:
    """Use the production response-file parser and the real fresh start preview."""
    script = tmp_path / "supervisor.sh"
    script.write_text("#!/bin/bash\nexit 0\n")
    recipe = tmp_path / "experiment.args"
    recipe.write_text(
        "# quoted native options\n--rollout-after-opening\n"
        + (f'--rollout-max-extra-steps="{horizon}"\n' if horizon is not None else "")
    )
    destination = tmp_path / "new workspace"
    argv = [
        "start",
        "--work-dir",
        str(destination),
        "--cluster-script",
        str(script),
        "--dry-run",
        "--",
        f"@{recipe}",
    ]
    tokens = operator_cli.build_parser().parse_args(argv).recipe[1:]
    resolved = lifecycle._recipe(destination, tokens, None)
    assert resolved.bootstrap_args.search.rollout.max_extra_steps == (
        int(horizon) if horizon in ("0", "64") else None
    )
    before = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    assert operator_cli.main(argv) == 0
    assert json.loads(capsys.readouterr().out)["action"] == "create"
    assert before == {p.name: p.read_bytes() for p in tmp_path.iterdir()}


def test_operator_keeps_nested_recipe_refusal(tmp_path: Path) -> None:
    """No new source layer or recursive-include policy is introduced."""
    recipe = tmp_path / "experiment.args"
    recipe.write_text("@another.args\n")
    with pytest.raises(SystemExit) as error:
        operator_cli.build_parser().parse_args(["start", "--", f"@{recipe}"])
    assert error.value.code == 2
