"""Installed native entrypoints and independent T2/EMA configuration contracts."""

import json
import os
import shlex
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from chipiron.environments.morpion.bootstrap.bootstrap_paths import (
    MorpionBootstrapPaths,
)
from chipiron.environments.morpion.bootstrap.config import (
    bootstrap_config_from_args,
    bootstrap_config_from_dict,
    bootstrap_config_to_dict,
    load_bootstrap_config,
)
from chipiron.environments.morpion.bootstrap.launcher import (
    _bootstrap_args_with_persisted_config,
    _scientific_args,
)
from docs.research.t2_ema.configuration import configured
from tests.environments.test_morpion_progressive_default import invoke
from tests.environments.test_morpion_representative_sampling import evidence
from tests.environments.test_morpion_tracked_ema import mixed_ema as mixed_ema

ROOT = Path(__file__).resolve().parents[2]


def recipe() -> dict:
    """Read the matched recipe actually handed to the owner."""
    return json.loads(
        (ROOT / "docs/research/t2_ema/transformer-d-alpha-1.0.json").read_text()
    )


@pytest.mark.parametrize("architecture", ["mlp_10", "transformer_v1"])
@pytest.mark.parametrize("objective", ["A", "D"])
@pytest.mark.parametrize("alpha", [1.0, 0.1])
@pytest.mark.parametrize("rows", [2048, 8192])
def test_independent_configuration_survives_restart(
    tmp_path: Path, architecture: str, objective: str, alpha: float, rows: int
) -> None:
    """Saved native config restores every knob, including the absence of a second cap."""
    selected = recipe()
    selected.update(
        architecture=architecture, objective=objective, alpha=alpha, rows=rows
    )
    selected["training"] = dict(num_epochs=3, batch_size=8, learning_rate=0.0007)
    selected["sampling"]["nonterminal_sampling"] = "uniform_over_distinct_positions"
    selected["sampling"]["terminal_fraction"] = None
    from chipiron.environments.morpion.bootstrap.learning_schedule import (
        preparation_environment,
    )

    parsed = configured(selected, tmp_path)
    # Mirror native prepare-continuous resolution before asking the serializer
    # to validate a continuous config. Unprepared CLI arguments are not a config.
    args = replace(
        parsed.bootstrap_args,
        continual_learning=parsed.continual_policy,
        pipeline_mode="artifact_pipeline",
        runtime_checkpoint_format="sharded",
        training_export_mode="sharded",
        save_after_seconds=0.0,
    )
    with preparation_environment(args.learning_schedule):
        saved = bootstrap_config_from_dict(
            bootstrap_config_to_dict(bootstrap_config_from_args(args))
        )
    restored = _bootstrap_args_with_persisted_config(args, persisted_config=saved)
    assert restored.dataset_sampling_policy == selected["sampling"]
    assert restored.max_rows == rows and restored.training_max_rows is None
    assert restored.value_supervision_policy == objective
    assert restored.reevaluation_blend_alpha == alpha
    assert restored.resolved_evaluators_config() == args.resolved_evaluators_config()
    spec = restored.resolved_evaluators_config().evaluators[architecture]
    assert (spec.num_epochs, spec.batch_size, spec.learning_rate) == (3, 8, 0.0007)
    # This is the second native cap, not the chunk size. Fail before any write.
    with pytest.raises(ValueError, match="no training prefix"):
        replace(restored, training_max_rows=2048)
    assert not (tmp_path / "run_state.json").exists()


def test_matched_recipes_differ_only_in_alpha() -> None:
    """No hidden architecture, sampler, batch, objective or resource change between arms."""
    first = recipe()
    second = json.loads(
        (ROOT / "docs/research/t2_ema/transformer-d-alpha-0.1.json").read_text()
    )
    assert first.pop("alpha") == 1 and second.pop("alpha") == 0.1
    assert first == second


@pytest.mark.parametrize(
    "architecture,alpha",
    [("mlp_10", 1.0), ("transformer_v1", 1.0), ("transformer_v1", 0.1)],
)
def test_installed_native_d_training_activation_and_recovery(
    tmp_path: Path, architecture: str, alpha: float
) -> None:
    """Real preparation/start/promotion/growth/patch/resume; no forced winner or model mock."""
    import chipiron

    assert Path(chipiron.__file__).is_relative_to(Path(sys.prefix)), (
        "Use the installed candidate"
    )
    selected = recipe()
    selected.update(architecture=architecture, alpha=alpha, rows=32)
    # A finite learning fixture, not the one-epoch scientific recipe: the
    # archived first MLP update remained negative and legitimately lost to seed.
    selected["training"].update(num_epochs=8, batch_size=8)
    selected["native_options"] = [
        "--execution-profile",
        "strict_math",
        "--training-device",
        "cpu",
        "--torch-intra-op-threads",
        "1",
        "--torch-inter-op-threads",
        "1",
        "--max-growth-steps-per-cycle",
        "1",
        "--rollout-after-opening",
        "--rollout-max-extra-steps",
        "200",
        "--max-tree-nodes",
        "20000",
        "--max-elapsed-seconds",
        "900",
        "--worker-max-seconds",
        "300",
        "--no-limit-growth-job-runtime",
        "--min-available-ram-mb",
        "1",
        "--max-workspace-mb",
        "8192",
        "--shutdown-grace-seconds",
        "5",
    ]
    config_file = tmp_path / "recipe.json"
    config_file.write_text(json.dumps(selected))
    work = tmp_path / "work"
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("MORPION_", "CHIPIRON_SHARED_PREPARATION"))
    }
    env["CHIPIRON_CANDIDATE_WORKERS"] = "1"
    code = "import sys; sys.path.insert(0,sys.argv.pop(1)); from docs.research.t2_ema.configuration import main; main()"
    invoke(
        [
            sys.executable,
            "-I",
            "-B",
            "-c",
            code,
            str(ROOT),
            "--config",
            str(config_file),
            "--work-dir",
            str(work),
        ],
        tmp_path / "prepare.log",
        env=env,
    )
    code = "import sys; sys.path.insert(0,sys.argv.pop(1)); from tests.environments.t2_ema_workload import main; main()"
    helper = [sys.executable, "-I", "-B", "-c", code, str(ROOT)]
    script = tmp_path / "finite-supervisor.sh"
    script.write_text(
        "#!/bin/bash\nexec "
        + shlex.join([*helper, "session"])
        + ' "$MORPION_WORK_DIR"\n'
    )
    command = [
        sys.executable,
        "-I",
        "-B",
        "-m",
        "chipiron.environments.morpion.bootstrap.operator_cli",
        "start",
        "--work-dir",
        str(work),
        "--cluster-script",
        str(script),
    ]
    invoke(command, tmp_path / "start.log", env=env, timeout=960)
    observations = json.loads((tmp_path / "entry-observations.json").read_text())
    assert observations["grown"]["nodes"] > observations["switch"]["nodes"]
    assert observations["training"] and observations["cold"]["terminal"]
    if alpha < 1:
        assert observations["second_blend"]["nodes"]
        duplicate = observations["duplicate_observation"]
        assert duplicate["ema_rows_applied"] == 0
        assert duplicate["rows_applied"] == duplicate["certified_rows_reused"]
        assert duplicate["repeated_predictions"] > 0
    for repeat in (1, 2):
        dest = tmp_path / f"cold-{repeat}.json"
        invoke(
            [*helper, "cold", str(work), str(dest)],
            tmp_path / f"cold-{repeat}.log",
            env=env,
        )
        assert json.loads(dest.read_text()) == observations["cold"]
    invoke(command, tmp_path / "resume.log", env=env, timeout=960)
    resumed = json.loads((tmp_path / "resume-observations.json").read_text())
    assert resumed["nodes"] > observations["cold"]["nodes"]
    config = load_bootstrap_config(
        MorpionBootstrapPaths.from_work_dir(work).bootstrap_config_path
    )
    args = _scientific_args(configured(selected, work).bootstrap_args, config)
    assert args.reevaluation_blend_alpha == alpha and args.training_max_rows is None
    assert args.dataset_sampling_policy == selected["sampling"]
    assert args.resolved_evaluators_config().evaluators[architecture].num_epochs == 8
    for repeat in (1, 2):
        dest = tmp_path / f"resumed-cold-{repeat}.json"
        invoke(
            [*helper, "cold", str(work), str(dest)],
            tmp_path / f"resumed-cold-{repeat}.log",
            env=env,
        )
        assert json.loads(dest.read_text()) == resumed
    evidence(
        f"integrated-{architecture}-{alpha}",
        dict(observations=observations, resumed=resumed),
    )


def test_sampled_d_rows_preserve_authenticated_blends(
    mixed_ema: Any, tmp_path: Path
) -> None:
    """The T2 sampler/objective attach to authentic mixed values without relabeling EMA."""
    from chipiron.environments.morpion.bootstrap.bootstrap_args import (
        MorpionBootstrapArgs,
    )
    from chipiron.environments.morpion.bootstrap.closed_scientific_snapshot import (
        load_closed_scientific_snapshot,
    )
    from chipiron.environments.morpion.bootstrap.cycle_dataset import (
        extract_rows_from_training_snapshot,
    )
    from chipiron.environments.morpion.bootstrap.dataset_publication import (
        _validate_mixed_rows,
    )
    from chipiron.environments.morpion.bootstrap.sharded_training_reader import (
        ShardedTrainingGenerationView,
    )
    from chipiron.environments.morpion.bootstrap.streaming_dataset import (
        IndexedDatasetSource,
        disk_dataset_context,
    )
    from chipiron.environments.morpion.learning import (
        save_morpion_supervised_rows_streaming,
    )
    from chipiron.environments.morpion.learning.mixed_source import selected_origin
    from chipiron.environments.morpion.learning.supervision_tensors import (
        row_value_supervision,
    )

    paths, record = mixed_ema
    source = paths.work_dir / record["tree_snapshot_path"]
    args = replace(
        MorpionBootstrapArgs.new_scientific(tmp_path),
        value_supervision_policy="D",
        dataset_sampling_policy=recipe()["sampling"],
        max_rows=8192,
        validation_seed=1729,
    )
    complete = load_closed_scientific_snapshot(source)
    expected = extract_rows_from_training_snapshot(
        args=args,
        snapshot=complete.snapshot,
        generation=record["generation"],
        value_contracts=complete.value_contracts,
        source_provenance=complete.provenance,
        mixed_source=complete.mixed_source,
    )
    output = tmp_path / "rows.jsonl"
    with (
        ShardedTrainingGenerationView(
            source, cache_dir=tmp_path / "index", allow_closed_snapshot=True
        ) as reader,
        disk_dataset_context(IndexedDatasetSource(reader), args) as context,
    ):
        stream = context.stream(record["generation"])
        rows = tuple(stream.rows)
        assert rows == expected.rows and stream.metadata == expected.metadata
        save_morpion_supervised_rows_streaming(
            rows=rows, metadata=stream.metadata, path=output
        )
    _validate_mixed_rows(
        paths,
        output,
        dict(
            schema_version=1,
            generation=record["generation"],
            source={
                k: record[k] for k in ("id", "descriptor_sha256", "scientific_identity")
            },
            options=dict(
                value_supervision_policy="D",
                dataset_sampling_policy=args.dataset_sampling_policy,
                validation_fraction=args.validation_fraction,
                validation_seed=args.validation_seed,
            ),
        ),
    )
    assert complete.mixed_source is not None
    assert any(o.kind == "ema_patch_v1" for o in complete.mixed_source.origins)
    for row in rows:
        confidence = row.metadata["target_confidence"]
        evidence_row = row.metadata["value_supervision_evidence"]
        index = confidence["direct_prediction_origin"]
        assert confidence["raw_target_origin"] == selected_origin(
            slot="effective",
            effective_source=evidence_row["effective_source"],
            certainty=confidence["raw_target_certainty"],
            direct_origin=index,
            blended=index is not None
            and complete.mixed_source.origins[index].kind == "ema_patch_v1",
        )
        assert evidence_row["exact"] == (row.target_value if row.is_exact else None)
        assert row_value_supervision(row) is not None
    evidence(
        "sampled-d-ema-provenance",
        dict(
            rows=len(rows),
            source=stream.metadata["scientific_source_provenance"],
            sampling=stream.metadata["canonical_sampling"],
        ),
    )
