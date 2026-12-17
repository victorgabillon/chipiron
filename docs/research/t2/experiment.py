"""Owner-operated T2 recipe. All search/training/control stays in native bootstrap."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import replace
from pathlib import Path

BUDGETS = {
    "smoke": dict(seconds=300, nodes=12000, steps=2, rollout=8, rows=512),
    "paired": dict(seconds=14400, nodes=200000, steps=8, rollout=64, rows=2048),
    "confirmation": dict(seconds=14400, nodes=200000, steps=8, rollout=64, rows=2048),
    "family": dict(seconds=14400, nodes=200000, steps=8, rollout=64, rows=2048),
}


def prepare(args: argparse.Namespace, runtime: Path) -> None:
    """Configure one fresh native trajectory with explicit immutable scientific policy."""
    from chipiron.environments.morpion.bootstrap.evaluator_config import (
        MorpionEvaluatorsConfig,
    )
    from chipiron.environments.morpion.bootstrap.evaluator_family import (
        canonical_morpion_evaluator_specs,
    )
    from chipiron.environments.morpion.bootstrap.execution_profile import (
        launcher_execution,
    )
    from chipiron.environments.morpion.bootstrap.launcher import (
        launcher_args_from_cli,
        run_morpion_bootstrap_experiment,
    )

    budget = BUDGETS[args.budget]
    work = args.root / f"seed-{args.seed}" / args.arm / "work"
    assert not work.exists(), "Fresh preparation refuses an existing trajectory"
    parent = work.parent
    parent.mkdir(parents=True, exist_ok=True)
    assert shutil.disk_usage(parent).free >= 48 * 1024**3, (
        "Need 48 GiB free for native reservations; plan 64 GiB before a paired stage"
    )
    installation = json.loads((runtime / "INSTALL.json").read_text())
    if args.arm.endswith("2"):
        assert args.ema_qualification is not None, (
            "EMA arms await final integrated qualification"
        )
        qualified = json.loads(args.ema_qualification.read_text())
        assert (
            qualified["commit"] == installation["commit"]
            and qualified["tree"] == installation["tree"]
        )
        assert (
            qualified["success"]
            and qualified["alpha1_compatibility"]
            and qualified["qualification"] == "FULL"
        )
    sampling = dict(
        contract="canonical_representative_v1",
        seed=args.seed,
        nonterminal_sampling="uniform_over_depths",
        terminal_sampling="uniform_over_distinct_terminals",
        terminal_fraction=0.20,
    )
    plan = {
        "arm": args.arm,
        "seed": args.seed,
        "budget_name": args.budget,
        "budget": budget,
        "commit": installation["commit"],
        "tree": installation["tree"],
        "supervision": args.arm[0],
        "alpha": 1.0 if args.arm.endswith("1") else 0.1,
        "selection_metric": "asymmetric_d" if args.arm[0] == "D" else "mse",
        "dataset_sampling_policy": sampling,
        "initialization": "normal_mlp_parameters; paired_initial_seed_generation_0; separate_zero_absolute_search_bundle",
        "activation": "owned_cold_model_only_v1",
    }
    (parent / "PLAN.json").write_text(json.dumps(plan, indent=2) + "\n")
    cli = [
        "--work-dir",
        str(work),
        "--scientific",
        "--scientific-operation",
        "prepare-continuous",
        "--execution-profile",
        "strict_math",
        "--torch-intra-op-threads",
        "1",
        "--torch-inter-op-threads",
        "1",
        "--training-device",
        "cpu",
        "--dataset-target-source",
        "effective",
        "--value-supervision-policy",
        args.arm[0],
        "--dataset-sampling-policy",
        json.dumps(sampling, sort_keys=True),
        "--learning-seed",
        str(args.seed),
        "--max-growth-steps-per-cycle",
        str(budget["steps"]),
        "--max-rows",
        str(budget["rows"]),
        "--rollout-after-opening",
        "--rollout-max-extra-steps",
        str(budget["rollout"]),
        "--rollout-action-selector-kind",
        "random_legal_prefer_openable",
        "--rollout-random-seed",
        str(args.seed),
        "--max-tree-nodes",
        str(budget["nodes"]),
        "--max-elapsed-seconds",
        str(budget["seconds"]),
        "--worker-max-seconds",
        "3600",
        "--max-group-rss-mb",
        "8192",
        "--min-available-ram-mb",
        "4096",
        "--min-free-disk-mb",
        "20480",
        "--max-workspace-mb",
        "32768",
        "--max-scratch-mb",
        "4096",
        "--training-row-chunk-size",
        "256",
        "--automatic-activation",
        "--reevaluation-blend-alpha",
        str(plan["alpha"]),
    ]
    launcher = launcher_args_from_cli(cli)
    # Validation seed is a native configuration field, not a launcher CLI flag.
    launcher = replace(
        launcher,
        bootstrap_args=replace(launcher.bootstrap_args, validation_seed=args.seed),
    )
    if args.budget != "family":
        spec = canonical_morpion_evaluator_specs()["mlp_10"]
        launcher = replace(
            launcher,
            bootstrap_args=replace(
                launcher.bootstrap_args,
                evaluator_family_preset=None,
                evaluators_config=MorpionEvaluatorsConfig({"mlp_10": spec}),
            ),
        )
    with launcher_execution(launcher, process_start=True) as configured:
        run_morpion_bootstrap_experiment(configured)
    from chipiron.environments.morpion.bootstrap.config import load_bootstrap_config
    from chipiron.environments.morpion.bootstrap.continuous_contract import Policy
    from chipiron.environments.morpion.bootstrap.learning_schedule import (
        schedule_from_metadata,
    )

    config = load_bootstrap_config(work / "bootstrap_config.json")
    schedule = schedule_from_metadata(config.metadata)
    assert (
        isinstance(schedule, Policy)
        and schedule.activation == "owned_cold_model_only_v1"
    )
    assert config.dataset.value_supervision_policy == args.arm[0]
    assert config.dataset.dataset_sampling_policy == sampling
    assert config.validation_seed == args.seed
    assert config.runtime.reevaluation_blend_alpha == plan["alpha"]


def main() -> None:
    """Record one owner-selected native action without streaming logs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action",
        choices=[
            "prepare",
            "run",
            "resume-smoke",
            "observe",
            "observe-smoke",
            "_prepare",
        ],
    )
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--arm", choices=["D1", "A1", "D2", "A2"], default="D1")
    parser.add_argument("--seed", type=int, default=1729)
    parser.add_argument("--budget", choices=BUDGETS, default="smoke")
    parser.add_argument("--ema-qualification", type=Path)
    args = parser.parse_args()
    args.root = args.root.resolve()
    runtime = Path(__file__).resolve().parents[4]
    assert Path(sys.prefix).resolve() == runtime / "env", (
        "Use the installed T2 runtime interpreter"
    )
    installation = json.loads((runtime / "INSTALL.json").read_text())
    source = runtime / "source"
    if args.action == "_prepare":
        prepare(args, runtime)
        return
    # Smoke is development validation; scientific budgets require the complete
    # test/static qualification, which already includes the narrower checks.
    phases = ["focused"] if args.budget == "smoke" else ["full"]
    for phase in phases:
        receipts = [
            json.loads(p.read_text()) for p in runtime.glob(phase + "-*/RECEIPT.json")
        ]
        assert any(
            p["success"]
            and p["commit"] == installation["commit"]
            and p["tree"] == installation["tree"]
            for p in receipts
        ), f"Missing successful {phase} gate"
    parent = args.root / f"seed-{args.seed}" / args.arm
    parent.mkdir(parents=True, exist_ok=True)
    evidence = Path(tempfile.mkdtemp(prefix=args.action + "-", dir=parent))
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("PYTHON", "CHIPIRON_", "MORPION_"))
    }
    env.update(
        PIP_NO_INDEX="1",
        UV_OFFLINE="1",
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONNOUSERSITE="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        CUDA_VISIBLE_DEVICES="",
        HIP_VISIBLE_DEVICES="",
        ROCR_VISIBLE_DEVICES="",
        QT_QPA_PLATFORM="offscreen",
    )
    for variable, folder in [
        ("CHIPIRON_OUTPUT_DIR", "output"),
        ("XDG_CACHE_HOME", "cache"),
        ("XDG_CONFIG_HOME", "config"),
        ("XDG_DATA_HOME", "data"),
    ]:
        directory = parent / folder
        directory.mkdir(exist_ok=True)
        env[variable] = str(directory)
    env["MORPION_LEADERBOARD_PATH"] = str(parent / "leaderboard.jsonl")
    env["ML_FLOW_DB_PATH"] = str(parent / "mlruns.db")
    env["ML_FLOW_URI_PATH"] = "sqlite:///" + str(parent / "mlruns.db")
    env["ML_FLOW_URI_PATH_TEST"] = "sqlite:///" + str(parent / "mlruns-test.db")
    env["MLFLOW_TRACKING_URI"] = env["ML_FLOW_URI_PATH"]
    command = [sys.executable, "-I", "-B"]
    if args.action == "prepare":
        command += [
            str(Path(__file__)),
            "_prepare",
            "--root",
            str(args.root),
            "--arm",
            args.arm,
            "--seed",
            str(args.seed),
            "--budget",
            args.budget,
        ]
        if args.ema_qualification:
            command += ["--ema-qualification", str(args.ema_qualification.resolve())]
    elif args.action in ("observe", "observe-smoke"):
        command += [
            str(source / "docs/research/t2/observe.py"),
            "observe",
            "--work",
            str(parent / "work"),
            "--cohort",
            str(runtime / "frozen-cohort.json"),
            "--output",
            str(evidence / "report.json"),
        ]
        if args.action == "observe-smoke":
            command += ["--smoke"]
    else:
        plan = json.loads((parent / "PLAN.json").read_text())
        assert (
            plan["budget_name"] == args.budget
            and plan["commit"] == installation["commit"]
            and plan["tree"] == installation["tree"]
        )
        command += [
            "-m",
            "chipiron.environments.morpion.bootstrap.operator_cli",
            "start",
            "--mode",
            "resume",
            "--work-dir",
            str(parent / "work"),
            "--cluster-script",
            str(source / "scripts/launch_morpion_gnome_cluster.sh"),
        ]
        if args.action == "resume-smoke":
            assert args.budget == "smoke"
            command += [
                "--add-time",
                "180",
                "--request-id",
                f"t2-smoke-restart-{args.seed}-{args.arm}",
            ]
    receipt = {
        "command": command,
        "commit": installation["commit"],
        "tree": installation["tree"],
        "exit_code": None,
        "started_unix": time.time(),
    }
    (evidence / "RECEIPT.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(evidence, flush=True)
    expected_identity = next(
        c["log_sha256"]
        for c in installation["commands"]
        if c["name"] == "identity-before"
    )

    def identity(name: str) -> None:
        log_path = evidence / name
        with log_path.open("x") as identity_log:
            checked = subprocess.run(
                [
                    sys.executable,
                    "-I",
                    "-B",
                    str(source / "docs/research/t2/external.py"),
                    "identity",
                    "--runtime",
                    str(runtime),
                ],
                env=env,
                cwd=runtime,
                stdout=identity_log,
                stderr=subprocess.STDOUT,
                check=False,
            )
        with log_path.open("rb") as identity_log:
            actual = hashlib.file_digest(identity_log, "sha256").hexdigest()
        assert checked.returncode == 0 and actual == expected_identity, (
            "Installed source/dependencies changed after qualification"
        )

    try:
        identity("identity-before.log")
        receipt["started_unix"] = time.time()
        with (evidence / "command.log").open("x") as log:
            result = subprocess.run(
                command,
                env=env,
                cwd=runtime,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=False,
            )
        receipt.update(native_exit_code=result.returncode, finished_unix=time.time())
        with (evidence / "command.log").open("rb") as log:
            receipt["command_log_sha256"] = hashlib.file_digest(
                log, "sha256"
            ).hexdigest()
        identity("identity-after.log")
        receipt["exit_code"] = result.returncode
    finally:
        (evidence / "RECEIPT.json").write_text(json.dumps(receipt, indent=2) + "\n")
        (evidence / "command.exit").write_text(
            str(receipt["exit_code"] if receipt["exit_code"] is not None else 1) + "\n"
        )
    raise SystemExit(receipt["exit_code"])


if __name__ == "__main__":
    main()
