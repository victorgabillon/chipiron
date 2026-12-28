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
