"""Optional Rust backend through the existing ordinary four-worker application."""

import json
import os
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest

from chipiron.environments.morpion.bootstrap.backend_selection import (
    validate_search_backend,
)
from chipiron.environments.morpion.bootstrap.bootstrap_args import MorpionBootstrapArgs
from chipiron.environments.morpion.bootstrap.config import (
    MorpionBootstrapRolloutConfig,
    MorpionBootstrapSearchConfig,
    UnsafeMorpionBootstrapConfigChangeError,
    bootstrap_config_from_args,
    bootstrap_config_from_dict,
    bootstrap_config_to_dict,
    diff_bootstrap_configs,
    validate_bootstrap_config_change,
)
from chipiron.environments.morpion.bootstrap.launcher import launcher_args_from_cli
from tests.environments.test_morpion_live_continuation import _close
from tests.environments.test_morpion_live_runtime import (
    _run,
    native_cut,
    native_interactions,
    native_runtime,
)

if TYPE_CHECKING:
    from collections.abc import Callable


def test_backend_identity_preserves_python_hashes_and_forbids_recovery_switch(
    tmp_path: Path,
) -> None:
    """Omitted Python remains canonical; a stored native backend is immutable."""
    rollout = MorpionBootstrapRolloutConfig()
    assert MorpionBootstrapSearchConfig(rollout).rollout is rollout
    assert MorpionBootstrapSearchConfig(rollout).backend == "python"
    config = bootstrap_config_from_args(MorpionBootstrapArgs(tmp_path))
    payload = bootstrap_config_to_dict(config)
    assert "backend" not in payload["search"]
    assert bootstrap_config_from_dict(payload) == config
    native = replace(config, search=replace(config.search, backend="rust"))
    assert bootstrap_config_from_dict(bootstrap_config_to_dict(native)) == native
    assert diff_bootstrap_configs(config, native) == ("search.backend",)
    for previous, current in ((config, native), (native, config)):
        with pytest.raises(
            UnsafeMorpionBootstrapConfigChangeError, match=r"search\.backend"
        ):
            validate_bootstrap_config_change(previous, current)
    parsed = launcher_args_from_cli([
        "--work-dir",
        str(tmp_path),
        "--search-backend",
        "rust",
    ])
    assert parsed.search_backend_explicit
    assert parsed.bootstrap_args.search.backend == "rust"
    assert parsed.bootstrap_args.runtime_checkpoint_format == "native-v1"


def test_native_preflight_refuses_before_workspace_creation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A missing bridge or unsupported profile cannot create a scientific workspace."""
    monkeypatch.delenv("ANEMONE_NATIVE_EXTENSION", raising=False)
    args = MorpionBootstrapArgs(
        tmp_path / "absent",
        search=MorpionBootstrapSearchConfig(backend="rust"),
        runtime_checkpoint_format="native-v1",
    )
    with pytest.raises(ValueError, match="ANEMONE_NATIVE_EXTENSION"):
        validate_search_backend(args)
    assert not Path(args.work_dir).exists()
    with pytest.raises(ValueError, match="eviction"):
        validate_search_backend(
            replace(args, growth_state_eviction_policy="frontier_cold")
        )
    assert not Path(args.work_dir).exists()


def _rows(runner: Any) -> list[dict]:
    population = runner.observations()
    return list(population.records(population.ids, states=True))


def _learning_phase(root: Path, phase: str) -> None:
    """Use separate actual Growth owners; a live prior monitor must never be bypassed."""
    from dataclasses import asdict

    from chipiron.environments.morpion.bootstrap import training_publication
    from chipiron.environments.morpion.bootstrap.generation_publication_io import (
        artifact_digest,
    )

    profile = {}

    def record_property(name: str, value: object) -> None:
        profile[name] = json.loads(str(value))

    with pytest.MonkeyPatch.context() as monkeypatch:
        if phase == "first":
            with native_runtime(root, monkeypatch, backend="rust") as runtime:
                args, paths, _, children, owner, advance = runtime
                stages = {}

                def observed(name: str) -> None:
                    if name in {"growth", "ema_drain"}:
                        stages[name] = {
                            str(row["id"]): row["direct"] for row in _rows(owner.runner)
                        }

                native_interactions(runtime, completed=observed)
                assert stages["growth"] == stages["ema_drain"]
                assert _run(children["reevaluation"])
                assert advance()
                stages["new_model"] = {
                    str(row["id"]): row["direct"] for row in _rows(owner.runner)
                }
                assert any(
                    stages["growth"][key] != value
                    for key, value in stages["new_model"].items()
                    if key in stages["growth"]
                )
                from chipiron.environments.morpion.bootstrap import (
                    live_state,
                    training_publication,
                )
                from chipiron.environments.morpion.bootstrap.generation_publication_io import (
                    artifact_digest,
                    growth_receipt_ownership,
                )

                with growth_receipt_ownership(paths):
                    accepted = live_state.scientific_state(
                        live_state.read_owned(paths, runtime[2].incarnation)
                    )
                    parents = training_publication.latest_candidate_parents(
                        paths,
                        accepted,
                        list(args.resolved_evaluators_config().evaluators),
                    )
                model_hashes = {
                    name: artifact_digest(paths.work_dir / ref["model"]["path"])
                    for name, ref in parents.items()
                }
                adam_steps = {}
                for name, ref in parents.items():
                    manifest = json.loads(
                        (
                            paths.work_dir
                            / ref["model"]["path"]
                            / "morpion_manifest.json"
                        ).read_text()
                    )
                    adam_steps[name] = manifest["metadata"]["continuation"][
                        "final_optimizer_step_count"
                    ]
                assert len(adam_steps) == 2 and all(
                    value > 0 for value in adam_steps.values()
                )
                runner = owner.runner
                assert runner is not None
                expected = _rows(runner)
                origins = dict(runner.prediction_origins().current)
                epoch = runner.observations().fence["epoch"]
                started = time.perf_counter()
                population = runner.observations()
                capture_s = time.perf_counter() - started
                started = time.perf_counter()
                list(population.reevaluation(tuple(sorted(population.ids))))
                inference_rows_s = time.perf_counter() - started
                started = time.perf_counter()
                runner.validate_model_refresh_certificates()
                certificate_s = time.perf_counter() - started
                peer = runner.scientific_runtime()
                record_property(
                    "native_profile",
                    json.dumps({
                        "nodes": len(population),
                        "binary_sha256": artifact_digest(
                            Path(os.environ["ANEMONE_NATIVE_EXTENSION"])
                        ),
                        "capture_s": capture_s,
                        "state_only_reevaluation_s": inference_rows_s,
                        "certificate_s": certificate_s,
                        "conversion_s": peer.python_conversion_s,
                        "scalar_inference_s": peer.python_inference_s,
                        "python_evaluation_s": peer.python_evaluate_s,
                        "native": peer.transport.call("metrics"),
                        "candidate_adam_steps": adam_steps,
                    }),
                )
                oracle = {
                    "rows": expected,
                    "origins": {key: asdict(value) for key, value in origins.items()},
                    "epoch": epoch,
                    "parents": parents,
                    "models": model_hashes,
                }
                (root.parent / "native-oracle.json").write_text(
                    json.dumps(oracle, sort_keys=True)
                )
                native_cut(runtime, reason="pause")
                assert owner.runner is None
            _close(paths, failed=False)
            (root.parent / "native-profile.json").write_text(
                json.dumps(profile, sort_keys=True)
            )
        else:
            oracle = json.loads((root.parent / "native-oracle.json").read_text())
            expected, origins, epoch, parents, model_hashes = (
                oracle[key] for key in ("rows", "origins", "epoch", "parents", "models")
            )
            with native_runtime(
                root, monkeypatch, resume=True, managed_resume=True
            ) as runtime:
                _, paths, _, _, owner, advance = runtime
                runner = owner.runner
                assert runner is not None
                assert runner.observations().fence["epoch"] != epoch
                assert _rows(runner) == expected
                from chipiron.environments.morpion.bootstrap.run_state import (
                    load_bootstrap_run_state,
                )

                restored = load_bootstrap_run_state(paths.run_state_path)
                assert (
                    training_publication.latest_candidate_parents(
                        paths, restored, list(parents)
                    )
                    == parents
                )
                assert {
                    name: artifact_digest(paths.work_dir / ref["model"]["path"])
                    for name, ref in parents.items()
                } == model_hashes
                assert {
                    key: asdict(value)
                    for key, value in runner.prediction_origins().current.items()
                } == origins
                before = runner.current_tree_size()
                assert advance()
                assert owner.runner.current_tree_size() > before
                from chipiron.environments.morpion.bootstrap.runtime.rollout_resources import (
                    RolloutResources,
                )

                resources = RolloutResources(time.monotonic() + 60, 1)
                resources.cancellation = "fixture-cancellation"
                peer = runner.scientific_runtime()
                before_cancel = peer.transport.call("snapshot")
                runner.bind_rollout_resources(resources)
                runner.grow(10)
                assert runner.last_growth_steps == 0
                assert runner.last_growth_stop_reason == "fixture-cancellation"
                assert peer.transport.call("snapshot") == before_cancel
                runner.finish_accepted_job()
                native_cut(runtime, reason="pause")
            _close(paths, failed=False)


@pytest.mark.skipif(
    not os.environ.get("ANEMONE_NATIVE_EXTENSION"),
    reason="optional native bridge not selected",
)
def test_rust_four_workers_learning_activation_ema_pause_and_cold_growth(
    tmp_path: Path, record_property: Callable[[str, object], None]
) -> None:
    """Learn, pause and continue cold in different ordinary application processes."""
    command = "from pathlib import Path; import sys; from tests.environments.test_morpion_native_backend import _learning_phase; _learning_phase(Path(sys.argv[1]), sys.argv[2])"
    for phase in ("first", "cold"):
        result = subprocess.run(
            [sys.executable, "-B", "-c", command, str(tmp_path / "rust-live"), phase],
            cwd=Path(__file__).resolve().parents[2],
            env=os.environ.copy(),
            capture_output=True,
            text=True,
            timeout=85,
        )
        assert result.returncode == 0, (result.stdout + result.stderr)[-8000:]
    for name, value in json.loads(
        (tmp_path / "native-profile.json").read_text()
    ).items():
        record_property(name, json.dumps(value))


@pytest.mark.skipif(
    not os.environ.get("ANEMONE_NATIVE_EXTENSION"),
    reason="optional native bridge not selected",
)
def test_rust_worker_death_fences_and_cold_restore_preserves_credit(
    tmp_path: Path,
) -> None:
    """Reuse actual death/refusal fixture with native graph bytes in the same cut."""
    command = """
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any
from tests.environments.test_morpion_live_runtime import _failure_and_resume_fixture
_failure_and_resume_fixture(Path(sys.argv[1]),resume=sys.argv[2]=='resume',backend='rust')
"""
    for action in ("fail", "resume"):
        result = subprocess.run(
            [sys.executable, "-B", "-c", command, str(tmp_path / "death"), action],
            cwd=Path(__file__).resolve().parents[2],
            env=os.environ.copy(),
            capture_output=True,
            text=True,
            timeout=70,
        )
        assert result.returncode == 0, result.stdout[-2000:] + result.stderr[-4000:]


@pytest.mark.skipif(
    not os.environ.get("ANEMONE_NATIVE_EXTENSION"),
    reason="optional native bridge not selected",
)
def test_repeated_preflight_reuses_authenticated_bridge() -> None:
    """Keep PyO3 module types alive through repeated preflight and native creation."""
    from chipiron.environments.morpion.bootstrap.backend_selection import (
        native_extension,
    )
    from chipiron.environments.morpion.bootstrap.runtime.native_search import Extension

    first, second = Extension(native_extension()), Extension(native_extension())
    assert first.module is second.module
    second.call(
        "new",
        variant="5T",
        root=None,
        opening="all_children",
        subset="geometry",
        contract="minimal-loader-fixture",
        session="repeated-loader",
    )
    assert second.call("metrics")["nodes"] == 1
    second.close()
    first.close()


def _qualification_candidates(runtime: tuple[Any, ...]) -> dict[str, Any]:
    """Authenticate each candidate's own weights, Adam state and continuation."""
    from chipiron.environments.morpion.bootstrap import (
        live_state,
        training_publication,
    )
    from chipiron.environments.morpion.bootstrap.generation_publication_io import (
        artifact_digest,
        growth_receipt_ownership,
    )

    args, paths, growth, _, _, _ = runtime
    names = list(args.resolved_evaluators_config().evaluators)
    assert len(names) == 9 and "transformer_v1" in names
    with growth_receipt_ownership(paths):
        state = live_state.scientific_state(
            live_state.read_owned(paths, growth.incarnation)
        )
        parents = training_publication.latest_candidate_parents(paths, state, names)
    result = {}
    for name in names:
        ref = parents[name]
        bundle = paths.work_dir / ref["model"]["path"]
        manifest = json.loads((bundle / "morpion_manifest.json").read_bytes())
        continuation = manifest["metadata"]["continuation"]
        assert continuation["candidate_name"] == name
        assert continuation["final_optimizer_step_count"] > 0
        assert continuation["optimizer_sha256"] == artifact_digest(
            bundle / "optimizer.pt"
        )
        assert continuation["rng_after_training"]
        result[name] = {
            "bundle_sha256": artifact_digest(bundle),
            "parent": ref,
            "continuation": continuation,
        }
    assert len({row["parent"]["model"]["path"] for row in result.values()}) == 9
    assert (
        len({row["continuation"]["final_weights_sha256"] for row in result.values()})
        == 9
    )
    return result


def _qualification_dataset(runtime: tuple[Any, ...]) -> dict[str, Any]:
    """Read the actual bounded prepared rows, including descendant evidence."""
    from chipiron.environments.morpion.bootstrap import (
        live_state,
        prepared_dataset_storage,
    )
    from chipiron.environments.morpion.bootstrap.generation_publication_io import (
        growth_receipt_ownership,
    )
    from chipiron.environments.morpion.learning.state_identity import canonical_key
    from chipiron.environments.morpion.learning.tree_to_dataset import (
        load_morpion_supervised_rows,
    )
    from chipiron.environments.morpion.learning.value_supervision import (
        validate_supervision_evidence,
        validate_supervision_metadata,
    )

    args, paths, growth, _, _, _ = runtime
    with growth_receipt_ownership(paths):
        state = live_state.scientific_state(
            live_state.read_owned(paths, growth.incarnation)
        )
        prepared = prepared_dataset_storage.entries(state)
        assert len(prepared) == 1
        entry = next(iter(prepared.values()))
        loaded = load_morpion_supervised_rows(paths.work_dir / entry["rows"]["path"])
    rows, metadata = loaded.rows, loaded.metadata
    assert args.max_rows is not None
    assert rows and len(rows) <= args.max_rows
    assert metadata["dataset_sampling_policy"] == args.dataset_sampling_policy
    assert validate_supervision_metadata(metadata) == "D"
    sampling = metadata["canonical_sampling"]
    assert sampling["realized_total"] == len(rows)
    assert sampling["distinct_eligible"] > len(rows)
    assert all(
        sampling["populations"][name]["selected"] > 0
        for name in ("train", "validation")
    )
    identities = [canonical_key(row.state_ref_payload) for row in rows]
    assert len(set(identities)) == len(identities)
    descendants = 0
    for row in rows:
        evidence = row.metadata["value_supervision_evidence"]
        validate_supervision_evidence(
            evidence,
            node_id=row.node_id,
            target=row.target_value,
            exact=row.is_exact,
        )
        if not row.is_terminal and evidence["reachable_terminal"] is not None:
            descendants += 1
    assert descendants > 0
    return {"sampling": sampling, "descendant_rows": descendants}


def _qualification_records(root: Path) -> dict[str, str]:
    """Legally replay a real independent discovery and retain all record digests."""
    from chipiron.environments.morpion.bootstrap.generation_publication_io import (
        artifact_digest,
    )
    from chipiron.environments.morpion.bootstrap.record_archive import (
        NAMESPACE,
        read_record_witness,
    )

    records = sorted((root / NAMESPACE).glob("*.json"))
    assert records
    last = records[-1]
    run_id = json.loads(last.read_bytes())["record"]["run_id"]
    replayed = read_record_witness(last, run_id=run_id)
    assert replayed.moves_since_start > 1
    return {path.name: artifact_digest(path) for path in records}


def _qualification_phase(root: Path, phase: str) -> None:
    """Reuse actual four-role application stages across an installed cold cut."""
    from dataclasses import asdict

    import torch

    from chipiron.environments.morpion.bootstrap.evaluator_family import (
        canonical_value_v1_morpion_evaluator_family_config,
    )
    from chipiron.environments.morpion.bootstrap.rollout_outcomes import (
        validate_outcomes,
    )
    from chipiron.environments.morpion.bootstrap.runtime.native_runner import (
        NativeMorpionSearchRunner,
    )
    from chipiron.environments.morpion.bootstrap.scientific_publication_initialization import (
        SCIENTIFIC_SEARCH_SEED,
    )
    from chipiron.environments.morpion.players.evaluators.neural_networks import (
        build_morpion_regressor,
        morpion_evaluator_v1_model_args,
        save_morpion_model_bundle,
    )
    from scripts.check_installed_distribution import require_installed_package

    require_installed_package("chipiron", "chipiron")
    assert os.environ.get("ANEMONE_NATIVE_EXTENSION"), "Native bridge is required."
    assert phase in {"first", "cold"}
    oracle_path = root.parent / "native-nine-oracle.json"
    outcomes = []
    original = NativeMorpionSearchRunner.rollout_outcome_batch

    def observed(runner: Any) -> Any:
        payload = original(runner)
        if payload is not None:
            validate_outcomes(payload)
            outcomes.append(payload)
        return payload

    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setattr(
            NativeMorpionSearchRunner, "rollout_outcome_batch", observed
        )
        if phase == "first":
            from chipiron.learning.torch_runtime import (
                configure_torch_process_threads,
                torch_execution_profile,
            )

            configure_torch_process_threads(intra_op=1, inter_op=1)
            with torch_execution_profile("strict_math"):
                model_args = morpion_evaluator_v1_model_args()
                model = build_morpion_regressor(model_args)
                with torch.no_grad():
                    for parameter in model.parameters():
                        parameter.zero_()
                    list(model.parameters())[-1].fill_(-100.0)
                seed = root.with_name(root.name + "-transformer-seed")
                save_morpion_model_bundle(model, seed, model_args=model_args)
            family = canonical_value_v1_morpion_evaluator_family_config(
                preserve_legacy_subsets=True
            )
            fixture = native_runtime(
                root,
                monkeypatch,
                backend="rust",
                evaluators_config=family,
                seed_model=seed,
                seconds=900,
                response_timeout_seconds=600,
            )
        else:
            fixture = native_runtime(
                root,
                monkeypatch,
                resume=True,
                managed_resume=True,
                seconds=900,
                response_timeout_seconds=600,
            )
        with fixture as runtime:
            args, paths, _, children, owner, advance = runtime
            assert args.search.backend == "rust"
            rollout = args.search.rollout
            assert rollout.enabled and rollout.max_extra_steps is None
            assert rollout.allocation_count == 1 and not rollout.stop_on_existing_node
            assert rollout.action_selector_kind == "random_legal_prefer_openable"
            assert (
                len({
                    SCIENTIFIC_SEARCH_SEED,
                    rollout.random_seed,
                    rollout.allocation_random_seed,
                })
                == 3
            )
            assert args.reevaluation_blend_alpha == 0.1
            if phase == "cold":
                oracle = json.loads(oracle_path.read_bytes())
                runner = owner.runner
                assert runner.observations().fence["epoch"] != oracle["epoch"]
                assert _rows(runner) == oracle["rows"]
                assert {
                    key: asdict(value)
                    for key, value in runner.prediction_origins().current.items()
                } == oracle["origins"]
                assert _qualification_candidates(runtime) == oracle["candidates"]
                preserved = _qualification_records(root)
                assert all(
                    preserved[key] == value for key, value in oracle["records"].items()
                )
            stages = {}

            def completed(name: str) -> None:
                if name == "dataset":
                    stages["dataset"] = _qualification_dataset(runtime)
                if name in {"growth", "ema_drain"}:
                    stages[name] = {
                        str(row["id"]): row["direct"] for row in _rows(owner.runner)
                    }

            native_interactions(
                runtime,
                completed,
                round_number=1 if phase == "first" else 2,
                response_timeout_seconds=600,
            )
            candidates = _qualification_candidates(runtime)
            if phase == "first":
                assert stages["growth"] == stages["ema_drain"]
            else:
                for name, current in candidates.items():
                    prior = oracle["candidates"][name]
                    continuation = current["continuation"]
                    assert continuation["optimizer_state_loaded"]
                    assert (
                        continuation["parent_bundle_sha256"] == prior["bundle_sha256"]
                    )
                    assert (
                        continuation["starting_weights_sha256"]
                        == prior["continuation"]["final_weights_sha256"]
                    )
                    assert (
                        continuation["starting_optimizer_step_count"]
                        == prior["continuation"]["final_optimizer_step_count"]
                    )
                    assert (
                        continuation["final_optimizer_step_count"]
                        > continuation["starting_optimizer_step_count"]
                    )
            assert _run(children["reevaluation"], timeout_seconds=600)
            assert advance()
            runner = owner.runner
            rows = _rows(runner)
            if phase == "first":
                assert any(
                    stages["growth"][str(row["id"])] != row["direct"]
                    for row in rows
                    if str(row["id"]) in stages["growth"]
                )
            selections = [
                selection for batch in outcomes for selection in batch["selections"]
            ]
            assert selections
            for selection in selections:
                assert (
                    selection["requested_initial_count"]
                    == selection["executed_initial_count"]
                )
                assert len(selection["paths"]) == 1
                path = selection["paths"][0]
                assert path["allocation_count"] == 1
                assert path["inclusion_probability"] == 1 / path["candidate_count"]
                assert path["is_terminal"] and path["stop_reason"] == "terminal"
                assert path["resource_stop_reason"] is None
            records = _qualification_records(root)
            receipt = {
                "rows": rows,
                "origins": {
                    key: asdict(value)
                    for key, value in runner.prediction_origins().current.items()
                },
                "epoch": runner.observations().fence["epoch"],
                "candidates": candidates,
                "records": records,
                "dataset": stages["dataset"],
                "outcomes": outcomes,
            }
            (root.parent / f"native-nine-{phase}.json").write_text(json.dumps(receipt))
            if phase == "first":
                oracle_path.write_text(json.dumps(receipt))
            native_cut(runtime, reason="pause")
            assert owner.runner is None
        _close(paths, failed=False)


@pytest.mark.skipif(
    not os.environ.get("ANEMONE_NATIVE_EXTENSION"),
    reason="explicit installed optional-backend qualification only",
)
def test_installed_rust_nine_evaluators_two_rounds_and_cold_continuation(
    tmp_path: Path, record_property: Callable[[str, object], None]
) -> None:
    """One opt-in installed witness; the external supervisor owns total limits."""
    command = "from pathlib import Path; import sys; from tests.environments.test_morpion_native_backend import _qualification_phase; _qualification_phase(Path(sys.argv[1]), sys.argv[2])"
    for phase in ("first", "cold"):
        result = subprocess.run(
            [sys.executable, "-B", "-c", command, str(tmp_path / "rust-nine"), phase],
            cwd=Path(__file__).resolve().parents[2],
            env=os.environ.copy(),
            capture_output=True,
            text=True,
            timeout=900,
        )
        assert result.returncode == 0, (result.stdout + result.stderr)[-10000:]
    receipt = json.loads((tmp_path / "native-nine-cold.json").read_bytes())
    record_property(
        "native_nine_qualification",
        json.dumps({
            "candidates": {
                name: row["continuation"]["final_optimizer_step_count"]
                for name, row in receipt["candidates"].items()
            },
            "dataset": receipt["dataset"],
            "independent_records": len(receipt["records"]),
            "full_platform_supervision": False,
        }),
    )


@pytest.mark.skipif(
    not os.environ.get("ANEMONE_NATIVE_EXTENSION"),
    reason="installed optional native backend and real operator supervisor required",
)
def test_installed_rust_real_operator_pause_and_remaining_credit(
    tmp_path: Path,
) -> None:
    """Reuse actual operator acceptance in a fresh installed-boundary process."""
    command = """
from pathlib import Path
import sys
import pytest
from scripts.check_installed_distribution import require_installed_package
from tests.environments.test_morpion_live_native_lifecycle import test_installed_live_four_worker_start_pause_resume_clean_termination
require_installed_package("chipiron", "chipiron")
with pytest.MonkeyPatch.context() as patch:
    test_installed_live_four_worker_start_pause_resume_clean_termination(Path(sys.argv[1]), patch, backend="rust", total_seconds=360, progress_timeout_seconds=180, checkpoint_reserve_seconds=90)
"""
    result = subprocess.run(
        [sys.executable, "-B", "-c", command, str(tmp_path / "operator")],
        cwd=Path(__file__).resolve().parents[2],
        env=os.environ.copy(),
        capture_output=True,
        text=True,
        timeout=600,
    )
    (tmp_path / "operator.stdout.log").write_text(result.stdout)
    (tmp_path / "operator.stderr.log").write_text(result.stderr)
    assert result.returncode == 0, (result.stdout + result.stderr)[-10000:]
