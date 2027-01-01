"""Prepare and resource-monitor the existing scientific four-worker supervisor.

All work scheduling stays in the existing workers and Growth learning boundary.
This operator owns only a bounded supervisor process and its resource accounting.
"""

import fcntl
import json
import math
import os
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
from argparse import BooleanOptionalAction
from contextlib import ExitStack, suppress
from dataclasses import asdict, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import torch

from chipiron.bootstrap.observation import phase

from .config import (
    bootstrap_config_from_args,
    load_bootstrap_config,
    save_bootstrap_config,
)
from .derived.provenance import atomic_json
from .evaluator_family import (
    CANONICAL_8_LINEAR_MLP_TRANSFORMER_V1_PRESET,
    CANONICAL_LINEAR_MLP_ENTITY_TRANSFORMER_SMALL_MORPION_EVALUATOR_FAMILY_PRESET,
)
from .generation_publication_io import (
    file_digest,
    publication_records,
    read_object,
    require,
)
from .learning_policy import MorpionContinualLearningPolicy, policy_from_metadata
from .performance_trace import observed_job
from .persistent_worker_state import (
    MAX_STATUS_BYTES,
    SupervisorShutdown,
    WorkerJobStatus,
    read_job_status,
    validate_shutdown_intent,
)
from .pipeline_memory import (
    available_ram_mb,
    contained_storage_directory,
    directory_disk_usage,
    native_scratch_root,
    unlinked_disk_usage,
    validate_managed_cache_overrides,
)
from .run_state import load_bootstrap_run_state
from .worker_result_io import scientific_records

if TYPE_CHECKING:
    from argparse import ArgumentParser
    from collections.abc import Callable

    from .bootstrap_args import MorpionBootstrapArgs
    from .bootstrap_paths import MorpionBootstrapPaths
    from .managed_sessions import AdditionalTimeRequest
    from .run_state import MorpionBootstrapRunState


def add_continual_arguments(
    parser: ArgumentParser,
    *,
    optional_positive_int: Callable[[str], int | None],
) -> None:
    """Expose the explicit experiment policy through the existing launcher."""
    schedules = parser.add_mutually_exclusive_group()
    schedules.add_argument(
        "--growth-lookahead-cycles",
        type=int,
        default=None,
        help="Fresh opt-in bounded Growth window; full refresh remains owned.",
    )
    schedules.add_argument(
        "--ready-growth-max-cycles",
        type=int,
        default=None,
        help="Fresh ready-result policy; maximum ordinary cycles before waiting, with owned full refresh.",
    )
    schedules.add_argument(
        "--continuous-pipeline-policy",
        type=Path,
        default=None,
        help="Fresh-only bounded_continuous_v1 policy JSON; exact contents are persisted.",
    )
    defaults = MorpionContinualLearningPolicy()
    for name, default in asdict(defaults).items():
        if name == "automatic_activation":
            parser.add_argument(
                "--automatic-activation",
                action=BooleanOptionalAction,
                default=default,
                help="Automatic promotion (default for fresh continual preparation); disable explicitly for manual activation.",
            )
            continue
        if name == "limit_growth_job_runtime":
            parser.add_argument(
                "--limit-growth-job-runtime",
                action=BooleanOptionalAction,
                default=default,
                help="Limit verified persistent Growth job age; global/resource limits always apply.",
            )
            continue
        if name == "worker_max_seconds":
            parser.add_argument(
                "--worker-max-seconds",
                type=optional_positive_int,
                default=default,
                help="Optional per-worker timeout in seconds; default none. Total run and resource limits always apply.",
            )
            continue
        if name == "transformer_cpu_threads":
            parser.add_argument(
                "--transformer-cpu-threads",
                type=int,
                choices=(1, 2),
                default=None,
                help="Opt-in transformer_v1 intra-op threads; explicit CPU, serial Training only.",
            )
            continue
        if name == "min_available_ram_mb":
            continue  # Reuse the existing launcher option.
        option = "--learning-seed" if name == "seed" else "--" + name.replace("_", "-")
        if isinstance(default, bool):
            parser.add_argument(option, dest=name, action="store_true", default=default)
        else:
            parser.add_argument(option, dest=name, type=type(default), default=default)
    parser.add_argument(
        "--cluster-script",
        type=Path,
        help="Validated launch_morpion_gnome_cluster.sh used by run-continuous.",
    )


def prepare_continual_experiment(
    args: MorpionBootstrapArgs,
    policy: MorpionContinualLearningPolicy,
    *,
    managed_sessions: bool = False,
    model_only_activation: bool | None = None,
) -> MorpionBootstrapRunState:
    """Default fresh automatic experiments to the existing progressive coordinator."""
    from .continuous_contract import Policy
    from .learning_schedule import preparation_environment

    if (
        args.learning_schedule is None
        and model_only_activation is None
        and policy.automatic_activation
    ):
        args = replace(args, learning_schedule=Policy())
    with preparation_environment(args.learning_schedule):
        return _prepare_continual_experiment(
            args,
            policy,
            managed_sessions=managed_sessions,
            model_only_activation=model_only_activation,
        )


def _prepare_continual_experiment(
    args: MorpionBootstrapArgs,
    policy: MorpionContinualLearningPolicy,
    *,
    managed_sessions: bool = False,
    model_only_activation: bool | None = None,
) -> MorpionBootstrapRunState:
    """Write fresh genesis; omitted activation follows the scientific initializer."""
    from .execution_profile import require_args_profile

    require_args_profile(
        replace(args, continual_learning=policy), stage="prepare-continuous"
    )
    from chipiron.environments.morpion.players.evaluators.neural_networks import (
        MorpionRegressorArgs,
        build_morpion_regressor,
        save_morpion_model_bundle,
    )

    from .continuous_contract import Policy
    from .scientific_publication_initialization import (
        initialize_scientific_experiment,
        resolve_model_only_activation,
    )

    if args.evaluators_config is None and args.evaluator_family_preset is None:
        args = replace(
            args,
            evaluator_family_preset=(
                CANONICAL_8_LINEAR_MLP_TRANSFORMER_V1_PRESET
                if isinstance(args.learning_schedule, Policy)
                else CANONICAL_LINEAR_MLP_ENTITY_TRANSFORMER_SMALL_MORPION_EVALUATOR_FAMILY_PRESET
            ),
        )
    if policy.transformer_cpu_threads is not None:
        from .candidate_resources import require_serial_cpu

        require_serial_cpu(args.training_device)
        require(
            "transformer_v1" in args.resolved_evaluators_config().evaluators,
            "Transformer CPU threads require a transformer_v1 candidate.",
        )
    root = Path(args.work_dir).resolve()
    require(
        sys.version_info[:2] == (3, 14),
        "Continual preparation requires the validated Python 3.14 environment.",
    )
    require(
        not root.is_symlink()
        and (
            not root.exists()
            or all(
                p.relative_to(root)
                in {Path("launcher_process_state.json"), Path("launcher.pid")}
                for p in root.rglob("*")
                if p.is_file() or p.is_symlink()
            )
        ),
        "Preparation requires a new workspace, never a historical run.",
    )
    inputs = root.with_name(root.name + "-inputs")
    args = replace(
        args,
        continual_learning=policy,
        pipeline_mode="artifact_pipeline",
        runtime_checkpoint_format="native-v1"
        if args.search.backend == "rust"
        else "sharded",
        training_export_mode="sharded",
        tree_branch_limit=2_000_000_000,
        save_after_seconds=0.0,
        dataset_confidence_policy="selected_value_v2",
        # Ordinary restore attaches the committed evaluator without changing the
        # checkpoint. The recorded activation policy decides whether to refresh it.
        evaluator_update_policy="future_only",
        min_available_ram_mb=policy.min_available_ram_mb,
        candidate_checkpoint_load_headroom_factor=0.0,
        candidate_checkpoint_load_min_headroom_mb=0,
        skip_evaluator_diagnostics=True,
    )
    require(
        args.training_evaluator_names is None,
        "Preparation requires the full declared candidate lineup.",
    )
    from .learning_schedule import validate_supported

    validate_supported(args)
    model_only_activation = resolve_model_only_activation(args, model_only_activation)
    inputs.mkdir(parents=True, exist_ok=False)
    config = bootstrap_config_from_args(args)

    managed_sessions = managed_sessions or isinstance(args.learning_schedule, Policy)
    if managed_sessions:
        from .managed_sessions import KEY, capability

        require(
            1 <= policy.max_elapsed_seconds <= 43200,
            "Managed initial allowance must be in 1..43200 seconds.",
        )
        config = replace(config, metadata={**config.metadata, KEY: capability(root)})
    save_bootstrap_config(config, inputs / "bootstrap_config.json")
    model_args = MorpionRegressorArgs(
        model_kind="linear", feature_subset_name="zero_moves", feature_names=("moves",)
    )
    with torch.random.fork_rng(devices=[]):
        model = build_morpion_regressor(model_args)
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.zero_()
        save_morpion_model_bundle(
            model,
            inputs / "zero",
            model_args=model_args,
            metadata={
                "purpose": "initial_zero_search_evaluator",
                "certainty": "ESTIMATE",
                "candidate_lineage": False,
            },
        )
    return initialize_scientific_experiment(
        args,
        config,
        seed_model=inputs / "zero",
        initial_nodes=1,
        model_only_activation=model_only_activation,
    )


def resource_limit_reason(
    policy: MorpionContinualLearningPolicy,
    sample: dict[str, Any],
    elapsed: float,
    *,
    elapsed_ceiling_seconds: float | None = None,
    disable_worker_watchdog: bool = False,
) -> str | None:
    """Evaluate the declared research monitor limits without changing any budget."""
    require(
        isinstance(elapsed, (int, float))
        and not isinstance(elapsed, bool)
        and math.isfinite(elapsed)
        and elapsed >= 0
        and all(
            isinstance(v, (int, float))
            and not isinstance(v, bool)
            and math.isfinite(v)
            and v >= 0
            for v in sample.values()
        ),
        "Invalid or nonfinite resource measurement.",
    )
    require(
        elapsed_ceiling_seconds is None
        or (
            isinstance(elapsed_ceiling_seconds, (int, float))
            and not isinstance(elapsed_ceiling_seconds, bool)
            and math.isfinite(elapsed_ceiling_seconds)
            and elapsed_ceiling_seconds > 0
        ),
        "Invalid resolved elapsed ceiling.",
    )
    checks = (
        (
            elapsed
            >= (
                policy.max_elapsed_seconds
                if elapsed_ceiling_seconds is None
                else elapsed_ceiling_seconds
            ),
            "maximum_elapsed_time",
        ),
        (
            sample["available_ram_mb"] < policy.min_available_ram_mb,
            "minimum_available_ram",
        ),
        (sample["free_disk_mb"] < policy.min_free_disk_mb, "minimum_free_disk"),
        (sample["group_rss_mb"] > policy.max_group_rss_mb, "maximum_process_group_rss"),
        (sample["workspace_mb"] > policy.max_workspace_mb, "maximum_workspace_disk"),
        (sample["scratch_mb"] > policy.max_scratch_mb, "maximum_scratch_disk"),
        (
            not disable_worker_watchdog
            and policy.worker_max_seconds is not None
            and (
                sample["longest_worker_seconds"]
                if policy.limit_growth_job_runtime
                else sample.get(
                    "longest_limited_worker_seconds", sample["longest_worker_seconds"]
                )
            )
            > policy.worker_max_seconds,
            "maximum_worker_runtime",
        ),
    )
    return next((reason for reached, reason in checks if reached), None)


def validate_worker_timeout_recovery(
    paths: MorpionBootstrapPaths,
    summary: dict[str, Any] | None,
    expected_close: str,
) -> dict[str, Any]:
    """Authorize only a native-verified, quiescent, positively closed timeout.

    The caller must obtain summary through managed.inspect, which checks receipt
    hashes, accounting, ownership and absence of surviving processes. Recheck
    under monitor/Growth ownership immediately before native session admission.
    """
    require(
        summary is not None
        and summary["status"] == "blocked/uncertain"
        and summary["active"] is None
        and bool(summary["sessions"])
        and summary["sessions"][-1]["sha256"] == expected_close,
        "Recovery requires the exact closed timeout predecessor; preview again.",
    )
    assert summary is not None
    endpoint = summary["last_endpoint"]
    require(
        endpoint is not None and endpoint["reason"] == "maximum_worker_runtime",
        "Only a worker-watchdog endpoint supports this recovery.",
    )
    assert endpoint is not None
    receipt = read_object(
        paths.work_dir / "resource_monitor" / f"session_{endpoint['session']}.json"
    )
    decision = receipt["decision"]
    require(
        receipt["reason"] == decision["reason"] == "maximum_worker_runtime"
        and decision == endpoint["decision"]
        and receipt["shutdown_confirmed"] is True
        and receipt["admission_closed"] is True
        and receipt["forced_group_cleanup"] is False
        and receipt["shutdown_grace_expired"] is False
        and decision["worker_failures"] == []
        and decision["control_failure"] is None
        and type(receipt["supervisor_exit_code"]) is int  # pylint: disable=unidiomatic-typecheck
        and receipt["supervisor_exit_code"] in (0, 143),
        "Recovery requires clean timeout shutdown, not a crash or forced cleanup.",
    )
    require(
        summary["authorized_seconds"] - summary["consumed_seconds"] >= 1
        and receipt["budget_elapsed_seconds"] == summary["consumed_seconds"],
        "Recovery cannot extend or reset the cumulative budget.",
    )
    return {
        "contract": "worker_watchdog_recovery_v1",
        "previous_close": summary["sessions"][-1],
        "state_sha256": file_digest(paths.run_state_path),
        "configuration_sha256": file_digest(paths.bootstrap_config_path),
        "controller_sha256": file_digest(Path(__file__)),
        "effective_monitor_worker_max_seconds": None,
        "scope": "monitor only; frozen scientific policy and claim deadlines unchanged",
        "authorized_seconds": summary["authorized_seconds"],
        "consumed_seconds": summary["consumed_seconds"],
        "additional_seconds": 0,
    }


def plan_worker_timeout_recovery(
    paths: MorpionBootstrapPaths, expected_close: str
) -> dict[str, Any]:
    """Reuse ordinary resume's source, recipe, head, parent and receipt checks."""
    # Defer the ordinary launcher dependency until recovery is requested.
    from .lifecycle import plan_start  # pylint: disable=cyclic-import

    plan = plan_start(paths.work_dir, "resume", [], None)
    require(
        plan["action"] == "no-work"
        and plan["no_work_reason"]
        == "Managed launch has uncertain completion; explicit recovery required.",
        "Expected a recoverable watchdog stop; no new run or time grant is allowed.",
    )
    return {
        **plan,
        "action": "recover-worker-timeout",
        "worker_timeout_recovery": validate_worker_timeout_recovery(
            paths, plan["managed_session"], expected_close
        ),
    }


def run_monitored_continual_experiment(
    paths: MorpionBootstrapPaths,
    script: Path,
    *,
    additional_time: AdditionalTimeRequest | None = None,
    recover_worker_timeout: str | None = None,
) -> MorpionBootstrapRunState:
    """Run the existing headless supervisor with the existing resource sampler contract."""
    from .execution_profile import require_workspace_profile

    require(
        recover_worker_timeout is None or additional_time is None,
        "Timeout recovery cannot also grant additional time.",
    )
    recovery_plan = (
        None
        if recover_worker_timeout is None
        else plan_worker_timeout_recovery(paths, recover_worker_timeout)
    )
    recovery = (
        None if recovery_plan is None else recovery_plan["worker_timeout_recovery"]
    )
    require_workspace_profile(paths, require_device=True)
    import anemone
    import psutil

    import chipiron

    from .derived.cli import package_fingerprint

    require(
        Path(chipiron.__file__).resolve().is_relative_to(Path(sys.prefix).resolve()),
        "run-continuous requires the verified installed Chipiron wheel.",
    )

    config = load_bootstrap_config(paths.bootstrap_config_path)
    policy = policy_from_metadata(config.metadata)
    require(policy is not None, "This workspace has no continual-learning policy.")
    assert policy is not None
    state = load_bootstrap_run_state(paths.run_state_path)
    from .learning_policy import validate_continual_context
    from .learning_schedule import WINDOW_KEY, schedule_from_metadata

    schedule = schedule_from_metadata(config.metadata)
    if (
        schedule is not None
        or WINDOW_KEY in state.metadata
        or state.metadata.get("continual_learning") != {"schema_version": 1}
    ):
        validate_continual_context(paths, state, policy, schedule)
    if state.metadata.get("experiment_termination") is not None:
        require(
            additional_time is None,
            "Additional time cannot override scientific termination.",
        )
        return state
    marker = state.metadata.get("live_checkpoint_v1", {})
    if marker.get("sources"):
        from . import live_source
        from .continuous_contract import Ref, Source
        from .live_recovery import (
            CUT,
            ORIGINS,
            _check_declared_closure,
            _scientific_identity,
        )

        selected = live_source.record_at(state, state.generation)
        descriptor = live_source.read_source(
            paths, state, Source.from_metadata(selected["source"])
        )
        producer = descriptor["producer"]
        _check_declared_closure(paths, state)
        assert state.latest_runtime_checkpoint_path is not None
        sidecar_path = paths.work_dir / state.latest_runtime_checkpoint_path
        sidecar_path = sidecar_path.parent / ORIGINS
        ref = Ref.from_metadata(
            next(
                item
                for item in marker["closure"]
                if item["path"] == paths.relative_to_work_dir(sidecar_path)
            )
        )
        require(
            file_digest(sidecar_path) == ref.sha256,
            "Live recovery sidecar differs from selected root.",
        )
        cut = read_object(sidecar_path)
        require(
            cut["contract"] == CUT
            and cut["scientific_sha256"] == _scientific_identity(state)
            and cut["origins"]["next_generation"] == state.generation + 1
            and cut["origins"]["model_sha256"] == descriptor["model"]["sha256"],
            "Live recovery authority differs from its accepted source.",
        )
    else:
        producer = publication_records(state.metadata)[-1]["scientific_identity"][
            "producer"
        ]["identity"]
    from .live_continuation_origin import effective_producer

    producer = effective_producer(paths, state, producer)
    from platform import python_version

    require(
        sys.version_info[:2] == (3, 14)
        and producer.get("python_version") == python_version()
        and producer.get("torch_version") == str(torch.__version__),
        "Python or Torch runtime differs from the prepared experiment.",
    )
    require(
        producer["revision"] == package_fingerprint(Path(chipiron.__file__).parent)
        and producer["anemone_source_sha256"]
        == package_fingerprint(Path(anemone.__file__).parent),
        "Installed producer source identity differs; resume refused.",
    )
    from importlib import import_module

    for name in ("coral", "atomheart", "valanga", "parsley"):
        module = import_module(name)
        source_file = module.__file__
        require(source_file is not None, f"Missing {name} source file.")
        assert source_file is not None
        require(
            producer.get(name + "_source_sha256")
            == package_fingerprint(Path(source_file).parent),
            f"Installed {name} source identity differs; resume refused.",
        )
    script = script.resolve()
    require(script.is_file(), "The validated headless supervisor script is required.")
    from . import managed_sessions as managed

    managed_data = managed.validate(paths, config, state)
    require(
        additional_time is None or managed_data is not None,
        "Additional time requires managed fresh enrollment.",
    )
    managed_summary = (
        managed.inspect(paths, config, state) if managed_data is not None else None
    )
    require(
        recovery is not None
        or managed_summary is None
        or managed_summary["status"] != "blocked/uncertain",
        "Managed completion is uncertain or blocked; no monitor metadata was changed.",
    )
    if additional_time is not None:
        planned, _ = managed.plan_additional_time(
            paths,
            managed_summary,
            additional_time.seconds,
            additional_time.request_id,
        )
        require(
            planned == additional_time,
            "Additional-time predecessor changed; preview again.",
        )
    monitor = paths.work_dir / "resource_monitor"
    monitor.mkdir(exist_ok=True)
    lock = (monitor / "owner.lock").open("a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        identity = {"path": str(script), "sha256": file_digest(script)}
        recorded_script = monitor / "supervisor.json"
        if recorded_script.exists():
            require(
                read_object(recorded_script) == identity,
                "Supervisor source changed; resume refused.",
            )
        from .generation_publication_io import growth_receipt_ownership

        if managed_data is not None:
            managed.recover_close_owned(paths, config)
            with growth_receipt_ownership(paths, create=False):
                state = load_bootstrap_run_state(paths.run_state_path)
                if recovery is None:
                    state, work = managed.admit_additional_time_owned(
                        paths, config, state, additional_time
                    )
                else:
                    require(
                        validate_worker_timeout_recovery(
                            paths,
                            managed.inspect(paths, config, state),
                            str(recover_worker_timeout),
                        )
                        == recovery,
                        "Recovery predecessor changed before admission.",
                    )
                    work = True
            if not work:
                return state
            ceiling = state.metadata[managed.KEY]["authorized_seconds"]
        else:
            require(
                additional_time is None,
                "Additional time requires managed fresh enrollment.",
            )
            ceiling = None
        if not recorded_script.exists():
            atomic_json(recorded_script, identity)
        with ExitStack() as resources:
            return _run_monitored(
                paths,
                script,
                policy,
                monitor,
                psutil,
                resources,
                managed_ceiling=ceiling,
                recovery=recovery,
            )
    finally:
        lock.close()


@observed_job("supervisor")
def _run_monitored(
    paths: MorpionBootstrapPaths,
    script: Path,
    policy: MorpionContinualLearningPolicy,
    monitor: Path,
    psutil: Any,
    resources: ExitStack,
    *,
    managed_ceiling: float | None = None,
    recovery: dict[str, Any] | None = None,
) -> MorpionBootstrapRunState:
    """Preserve native failure and independently seal its terminal accounting."""
    try:
        return _run_monitored_session(
            paths,
            script,
            policy,
            monitor,
            psutil,
            resources,
            managed_ceiling=managed_ceiling,
            recovery=recovery,
        )
    except BaseException as primary:
        if managed_ceiling is not None:
            from .managed_sessions import finalize_failed_session_owned

            try:
                finalize_failed_session_owned(paths)
            # Persistence interruption must not replace the original failure.
            except BaseException as accounting_error:  # pylint: disable=broad-exception-caught
                primary.add_note(
                    "FAILED accounting was not sealed: "
                    f"{type(accounting_error).__name__}: {accounting_error}"
                )
        raise


def _run_monitored_session(
    paths: MorpionBootstrapPaths,
    script: Path,
    policy: MorpionContinualLearningPolicy,
    monitor: Path,
    psutil: Any,
    resources: ExitStack,
    *,
    managed_ceiling: float | None = None,
    recovery: dict[str, Any] | None = None,
) -> MorpionBootstrapRunState:
    usage_path = monitor / "usage.json"
    previous = (
        read_object(usage_path) if usage_path.exists() else {"elapsed_seconds": 0.0}
    )
    require(
        isinstance(previous["elapsed_seconds"], (int, float))
        and not isinstance(previous["elapsed_seconds"], bool),
        "Invalid resource budget clock.",
    )
    consumed = float(previous["elapsed_seconds"])
    require(math.isfinite(consumed) and consumed >= 0, "Invalid resource budget usage.")
    identifier = str(time.time_ns())
    session_path = monitor / f"session_{identifier}.json"
    # This operational exception is bound into the new native receipt. Historical
    # configuration, publications, close records and scientific workers stay intact.
    if recovery is not None:
        atomic_json(monitor / f"recovery_{identifier}.json", recovery)
    worker_max_seconds = None if recovery is not None else policy.worker_max_seconds
    validate_managed_cache_overrides(paths.work_dir)
    scratch_root = contained_storage_directory(
        paths.work_dir, native_scratch_root(paths.work_dir)
    )
    scratch = Path(tempfile.mkdtemp(prefix="session-", dir=scratch_root))
    interrupted: list[str] = []
    process: subprocess.Popen[bytes] | None = None
    persistent_mode = "0"
    started = time.monotonic()
    reason = "supervisor_exit"
    admission_closed = False
    closure_deadline: float | None = None
    peaks = {"group_rss_mb": 0.0, "workspace_mb": 0.0, "scratch_mb": 0.0}
    minimum = {"available_ram_mb": float("inf"), "free_disk_mb": float("inf")}
    owned_groups: set[int] = set()
    environment_owned_groups: set[int] = set()
    owned_process_starts: dict[int, str] = {}
    control: socket.socket | None = None
    control_buffer = bytearray()
    shutdown: SupervisorShutdown | None = None
    control_failure: str | None = None
    readings: list[tuple[int, WorkerJobStatus]] = []
    worker_failures: list[tuple[int, str]] = []
    decision: dict[str, Any] | None = None
    pause_request: dict[str, Any] | None = None
    supervisor_limit = max(
        1,
        min(
            int(
                (
                    policy.max_elapsed_seconds
                    if managed_ceiling is None
                    else managed_ceiling
                )
                - consumed
            ),
            43200 - policy.shutdown_grace_seconds - 5,
        ),
    )
    managed_link = None
    launched = started
    ordinary_overrun = False
    ordinary_age = 0.0
    ordinary_pid: int | None = None
    current: dict[str, Any] = {}
    live_runtime = load_bootstrap_config(paths.bootstrap_config_path).runtime
    live_enabled = live_runtime.live_checkpoint_seconds is not None
    absolute_deadline = (
        started
        + (policy.max_elapsed_seconds if managed_ceiling is None else managed_ceiling)
        - consumed
    )
    live_deadline = min(started + supervisor_limit, absolute_deadline)
    final_pause_at: float | None = None
    pause_setting = os.environ.get("MORPION_FINAL_PAUSE_CHARGED_SECONDS")
    bounded_closure = pause_setting is not None
    if bounded_closure:
        require(
            live_enabled and managed_ceiling is not None,
            "Scheduled native pause requires a managed live session.",
        )
    if live_enabled:
        from .live_continuation_origin import checkpoint_reserve

        reserve = checkpoint_reserve(
            paths,
            load_bootstrap_run_state(paths.run_state_path),
            live_runtime.live_checkpoint_reserve_seconds,
        )
        if pause_setting is not None:
            pause_seconds = float(pause_setting)
            require(
                math.isfinite(pause_seconds) and pause_seconds > 0,
                "Invalid cumulative native pause clock.",
            )
            final_pause_at = started + pause_seconds - consumed
            live_deadline = final_pause_at + reserve
            require(
                live_deadline + policy.shutdown_grace_seconds + 30 <= absolute_deadline,
                "Scheduled pause cannot fit checkpoint and native closure reserves.",
            )
            supervisor_limit = max(1, math.floor(live_deadline - started))
        require(
            live_deadline - started > reserve,
            "Remaining native credit cannot fit the explicit live checkpoint reserve.",
        )
    environment: dict[str, str] = {}
    # Preflight refusal must not leave replacement signal handlers installed.
    old_handlers = {
        s: signal.signal(
            s, lambda number, frame: interrupted.append(signal.Signals(number).name)
        )
        for s in (signal.SIGTERM, signal.SIGINT)
    }

    def shutdown_wait(seconds: float, *, final_margin: float = 25) -> float:
        """Clamp native waits; filesystem/kernel stalls remain observable failures."""
        if not bounded_closure:
            return seconds
        return max(
            0.0, min(seconds, absolute_deadline - final_margin - time.monotonic())
        )

    def live_stop_ready(kind: Literal["pause", "termination"]) -> bool:
        """Request a cut nonblocking; the monitor independently bounds final closure."""
        from . import live_state
        from .generation_publication_io import (
            GrowthOwnershipBlockingIOError,
            growth_receipt_ownership,
        )

        path = live_state.root_path(paths)
        if not path.exists():
            return False
        try:
            with growth_receipt_ownership(paths):
                raw = read_object(path)
                registered = raw["workers"]["growth"]["identity"]
                if registered["monitor_pid"] != os.getpid() or registered[
                    "monitor_start_ticks"
                ] != environment.get("MORPION_RESOURCE_MONITOR_START_TICKS"):
                    return False
                root = live_state.read_owned(paths, raw["incarnation"])
                if root["phase"] == "PAUSED":
                    return True
                barrier = root.get("barrier")
                if barrier is None or barrier["reason"] in {"periodic", kind}:
                    live_state.request_barrier_owned(
                        paths,
                        root["incarnation"],
                        reason=kind,
                        deadline=min(
                            root["deadline"], time.monotonic() + root["reserve_seconds"]
                        ),
                    )
                return False
        except GrowthOwnershipBlockingIOError:
            # The next ordinary monitor sample continues resource supervision.
            # An in-progress cut owns publication; never block its monitor.
            return False

    def runtime_limited(reading: WorkerJobStatus) -> bool:
        """Apply an opted-in cap, respecting the verified persistent Growth exemption."""
        return worker_max_seconds is not None and (
            policy.limit_growth_job_runtime
            or reading.record is None
            or reading.record["worker"] != "growth"
        )

    def read_shutdown() -> None:
        nonlocal shutdown, control_failure
        if control is None or process is None or control_failure is not None:
            return
        try:
            while True:
                try:
                    message = control.recv(MAX_STATUS_BYTES + 1)
                except BlockingIOError:
                    return
                if not message:
                    require(
                        not control_buffer, "Incomplete supervisor shutdown message"
                    )
                    return
                require(shutdown is None, "Repeated supervisor shutdown intent")
                control_buffer.extend(message)
                require(
                    len(control_buffer) <= MAX_STATUS_BYTES, "Oversized shutdown intent"
                )
                if b"\n" not in control_buffer:
                    continue
                line, remainder = control_buffer.split(b"\n", 1)
                require(not remainder, "Multiple supervisor shutdown messages")
                record = json.loads(line)
                shutdown = validate_shutdown_intent(
                    record,
                    monitor_session=identifier,
                    parent_pid=process.pid,
                    limit_seconds=supervisor_limit,
                    grace_seconds=policy.shutdown_grace_seconds,
                    not_before=launched + supervisor_limit - 1,
                    now=time.monotonic(),
                )
                control_buffer.clear()
        except OSError, ValueError, KeyError, TypeError, IndexError, RecursionError:
            shutdown = None
            control_failure = "invalid_supervisor_shutdown"

    def limit_reason(current: dict[str, Any], now: float) -> str | None:
        """Keep native elapsed/resource priority and distinguish real job failures."""
        nonlocal worker_failures
        worker_failures = [
            (pid, failure)
            for pid, reading in readings
            if (failure := reading.shutdown_failure(shutdown, now)) is not None
        ]
        current["longest_worker_seconds"] = max(
            ordinary_age,
            max(
                (reading.active_age(shutdown, now) for _pid, reading in readings),
                default=0.0,
            ),
        )
        current["longest_limited_worker_seconds"] = max(
            ordinary_age if worker_max_seconds is not None else 0.0,
            max(
                (
                    reading.active_age(shutdown, now)
                    for _pid, reading in readings
                    if runtime_limited(reading)
                ),
                default=0.0,
            ),
        )
        resource_reason = resource_limit_reason(
            policy,
            current,
            consumed + now - started,
            elapsed_ceiling_seconds=managed_ceiling,
            disable_worker_watchdog=recovery is not None,
        )
        if resource_reason not in {None, "maximum_worker_runtime"}:
            return resource_reason
        genuine_overrun = ordinary_overrun or any(
            runtime_limited(reading)
            and reading.record is not None
            and (
                reading.record["phase"]
                in {"starting", "boundary", "running", "cleanup"}
                or (
                    shutdown is not None
                    and reading.shutdown_failure(shutdown, now) is None
                )
            )
            and worker_max_seconds is not None
            and reading.active_age(shutdown, now) > worker_max_seconds
            for _pid, reading in readings
        )
        failure = control_failure or next(
            (value for _pid, value in worker_failures), None
        )
        if failure is not None and not genuine_overrun:
            return failure
        if resource_reason:
            return resource_reason
        if shutdown is not None:
            return (
                "supervisor_shutdown_grace_expired"
                if now > shutdown.deadline
                else "supervisor_deadline"
            )
        return None

    def record_decision(current: dict[str, Any], now: float) -> None:
        nonlocal decision, control_failure, admission_closed, closure_deadline
        if control_buffer:
            control_failure = "invalid_supervisor_shutdown"
        trigger = next(
            (pid for pid, failure in worker_failures if failure == reason),
            None,
        )
        if reason == "maximum_worker_runtime":
            trigger = max(
                [(ordinary_pid, ordinary_age)]
                + [
                    (pid, reading.active_age(shutdown, now))
                    for pid, reading in readings
                    if runtime_limited(reading)
                ],
                key=lambda item: item[1],
            )[0]
        decision = {
            "reason": reason,
            **({"pause_request": pause_request} if reason == "operator_pause" else {}),
            **({"managed_session": managed_link} if managed_link is not None else {}),
            "monotonic_s": now,
            "budget_elapsed_seconds": consumed + now - started,
            "sample": current,
            "triggering_worker_pid": trigger,
            "workers": [
                {
                    "pid": pid,
                    "status": reading.record,
                    "fallback_process_or_job_age_s": reading.age,
                    "accounted_job_age_s": reading.active_age(shutdown, now),
                    "runtime_limited": runtime_limited(reading),
                }
                for pid, reading in readings
            ],
            "supervisor_shutdown": None if shutdown is None else shutdown.record,
            "control_failure": control_failure,
            "worker_failures": worker_failures,
            "ordinary_worker": {"pid": ordinary_pid, "age_s": ordinary_age},
            "native_deadlines": {
                "absolute_monotonic_s": absolute_deadline,
                "checkpoint_monotonic_s": live_deadline,
                "final_pause_monotonic_s": final_pause_at,
                "initial_consumed_seconds": consumed,
            },
            "supervisor_pid": None if process is None else process.pid,
            "supervisor_exit_code": None if process is None else process.returncode,
        }
        from .continuous_lifecycle import close_admission

        # Persist the original reason and decisive clock even if Growth owns its
        # lease. ACK must not wait for a worker that needs supervisor shutdown.
        atomic_json(monitor / f"decision_{identifier}.json", decision)
        closure_deadline = (
            shutdown.deadline
            if shutdown is not None
            else now + policy.shutdown_grace_seconds
        )
        if bounded_closure:
            closure_deadline = min(closure_deadline, absolute_deadline - 25)
        # Live role admission is already closed by the barrier or by native
        # group shutdown. Never mutate the older durable frame after a cut.
        admission_closed = True if live_enabled else close_admission(paths)
        if control is not None and (
            shutdown is not None or control_failure is not None
        ):
            # Persist the decisive native clock/status BEFORE the supervisor can
            # signal workers. No cleanup-inclusive elapsed supplies this reason.
            with suppress(OSError):
                control.sendall(b"ok\n" if shutdown is not None else b"no\n")

    def sample() -> dict[str, Any]:
        nonlocal readings, worker_failures, ordinary_overrun, ordinary_age, ordinary_pid
        readings = []
        ordinary_pid = None
        ordinary_longest = 0.0
        processes: list[Any] = []
        if process is not None:
            with suppress(psutil.NoSuchProcess):
                processes = [
                    psutil.Process(process.pid),
                    *psutil.Process(process.pid).children(recursive=True),
                ]
        rss = 0
        longest = 0.0
        for child in processes:
            try:
                rss += child.memory_info().rss
                owned_groups.add(os.getpgid(child.pid))
                command = child.cmdline()
                if (
                    command
                    and "python" in Path(command[0]).name
                    and "--pipeline-stage" in command
                ):
                    # Linux start ticks and BOOTTIME share a clock; Unix clock
                    # adjustments must not create or conceal a worker overrun.
                    fields = (
                        Path(f"/proc/{child.pid}/stat")
                        .read_text(encoding="utf-8")
                        .rsplit(") ", 1)[1]
                        .split()
                    )
                    elapsed = time.clock_gettime(time.CLOCK_BOOTTIME) - int(
                        fields[19]
                    ) / os.sysconf("SC_CLK_TCK")
                    if "--persistent-worker" in command:
                        reading = read_job_status(paths.work_dir, child.pid, elapsed)
                        stage_index = command.index("--pipeline-stage") + 1
                        if reading.record is not None and command[
                            stage_index : stage_index + 1
                        ] != [reading.record["worker"]]:
                            # A Growth label cannot exempt another launched stage.
                            reading = WorkerJobStatus(elapsed)
                        readings.append((child.pid, reading))
                        elapsed = reading.age
                    else:
                        if elapsed > ordinary_longest:
                            ordinary_pid = child.pid
                        ordinary_longest = max(ordinary_longest, elapsed)
                    longest = max(longest, elapsed)
            except psutil.NoSuchProcess, ProcessLookupError, FileNotFoundError:
                continue
        ram = available_ram_mb()
        require(ram is not None, "Available RAM monitoring is unavailable.")
        assert ram is not None
        held = unlinked_disk_usage(paths.work_dir, [child.pid for child in processes])
        current: dict[str, float] = {
            "group_rss_mb": rss / 2**20,
            "available_ram_mb": ram,
            "free_disk_mb": shutil.disk_usage(paths.work_dir).free / 2**20,
            "workspace_mb": (
                directory_disk_usage(paths.work_dir)["allocated_bytes"]
                + held["workspace_bytes"]
            )
            / 2**20,
            "scratch_mb": (
                directory_disk_usage(scratch_root)["allocated_bytes"]
                + held["scratch_bytes"]
            )
            / 2**20,
            "longest_worker_seconds": longest,
        }
        # Read intent after status/disk reads: the supervisor may have published
        # its pre-signal record while sampling. A stopped record alone is inert.
        read_shutdown()
        now = time.monotonic()
        worker_failures = [
            (pid, failure)
            for pid, reading in readings
            if (failure := reading.shutdown_failure(shutdown, now)) is not None
        ]
        if readings:
            current["longest_worker_seconds"] = max(
                ordinary_longest,
                *(reading.active_age(shutdown, now) for _pid, reading in readings),
            )
        ordinary_overrun = (
            worker_max_seconds is not None and ordinary_longest > worker_max_seconds
        )
        ordinary_age = ordinary_longest
        for key in peaks:
            peaks[key] = max(peaks[key], current[key])
        for key in minimum:
            minimum[key] = min(minimum[key], current[key])
        return current

    def remember_owned_groups() -> None:
        """Retain Linux ancestry independently of a possibly failing sampler."""
        if process is None:
            return
        pending = [process.pid] if process.poll() is None else []
        seen: set[int] = set()
        while pending:
            pid = pending.pop()
            if pid in seen:
                continue
            seen.add(pid)
            try:
                owned_groups.add(os.getpgid(pid))
                pending.extend(
                    int(value)
                    for value in Path(f"/proc/{pid}/task/{pid}/children")
                    .read_text(encoding="utf-8")
                    .split()
                )
            except FileNotFoundError, ProcessLookupError:
                continue
        # A killed shell can reparent setsid workers before our first sample.
        # Recover only this invocation's inherited kernel environment, never PID
        # claims from status files. This grants cleanup ownership, not acceptance.
        needles = {
            b"\0" + os.fsencode(f"{key}={environment[key]}") + b"\0"
            for key in (
                "MORPION_RESOURCE_MONITOR_PID",
                "MORPION_RESOURCE_MONITOR_START_TICKS",
                "MORPION_RESOURCE_MONITOR_SESSION",
                "MORPION_WORK_DIR",
            )
        }
        overlap = max(map(len, needles)) - 1
        for entry in Path("/proc").iterdir():
            if not entry.name.isdecimal():
                continue
            try:
                if entry.stat().st_uid != os.getuid():
                    continue
                before = (
                    (entry / "stat")
                    .read_text(encoding="utf-8")
                    .rsplit(") ", 1)[1]
                    .split()
                )
                found: set[bytes] = set()
                tail = b"\0"
                # exec bounds the complete argument/environment area. Stream it
                # with fixed memory; unrelated large variables cannot grow a buffer.
                remaining = max(MAX_STATUS_BYTES, os.sysconf("SC_ARG_MAX"))
                with (entry / "environ").open("rb") as stream:
                    while remaining > 0 and found != needles:
                        block = stream.read(min(MAX_STATUS_BYTES, remaining))
                        if not block:
                            break
                        remaining -= len(block)
                        data = tail + block
                        found.update(needle for needle in needles if needle in data)
                        tail = data[-overlap:]
                if found != needles:
                    continue
                after = (
                    (entry / "stat")
                    .read_text(encoding="utf-8")
                    .rsplit(") ", 1)[1]
                    .split()
                )
                if before[19] == after[19] and before[2] == after[2]:
                    owned_groups.add(int(after[2]))
                    environment_owned_groups.add(int(after[2]))
                    owned_process_starts[int(entry.name)] = after[19]
            except FileNotFoundError, ProcessLookupError, PermissionError:
                continue

    def live_owned_processes() -> list[int]:
        """Confirm KILL completion before retiring any attempt inputs."""
        live = []
        for child in psutil.process_iter(["pid", "status"]):
            try:
                group = os.getpgid(child.pid)
                if child.pid in owned_process_starts:
                    fields = (
                        Path(f"/proc/{child.pid}/stat")
                        .read_text(encoding="utf-8")
                        .rsplit(") ", 1)[1]
                        .split()
                    )
                    # A dispatched child can exec/setsid after discovery. Only
                    # its exact kernel PID/start identity grants the new group.
                    if fields[19] == owned_process_starts[child.pid]:
                        group = int(fields[2])
                        owned_groups.add(group)
                        environment_owned_groups.add(group)
                if group in owned_groups and child.status() not in {
                    psutil.STATUS_ZOMBIE,
                    psutil.STATUS_DEAD,
                }:
                    live.append(child.pid)
            except psutil.NoSuchProcess, ProcessLookupError, FileNotFoundError:
                continue
        return live

    try:
        if managed_ceiling is not None:
            from .managed_sessions import begin_owned

            deadline_options: dict[str, dict[str, float]] = {}
            if bounded_closure:
                assert final_pause_at is not None
                deadline_options["operational_deadlines"] = {
                    "absolute_monotonic_s": absolute_deadline,
                    "checkpoint_monotonic_s": live_deadline,
                    "final_pause_monotonic_s": final_pause_at,
                    "final_pause_charged_seconds": consumed + final_pause_at - started,
                }
            managed_link = begin_owned(
                paths,
                load_bootstrap_config(paths.bootstrap_config_path),
                identifier,
                started,
                supervisor_limit,
                **deadline_options,
            )
        current = sample()
        decisive_now = time.monotonic()
        elapsed = consumed + decisive_now - started
        reason = limit_reason(current, decisive_now) or ""
        if not reason:
            control, supervisor_control = socket.socketpair()
            resources.callback(control.close)
            resources.callback(supervisor_control.close)
            control.setblocking(False)
            environment = dict(
                os.environ,
                PYTHON_BIN=sys.executable,
                MORPION_SCIENTIFIC="1",
                MORPION_USE_INSTALLED_PACKAGES="1",
                MORPION_CLUSTER_HEADLESS="1",
                MORPION_CLUSTER_WORKERS="all",
                MORPION_RESOURCE_MONITOR_PID=str(os.getpid()),
                MORPION_RESOURCE_MONITOR_START_TICKS=Path("/proc/self/stat")
                .read_text(encoding="utf-8")
                .rsplit(") ", 1)[1]
                .split()[19],
                MORPION_RESOURCE_MONITOR_SESSION=identifier,
                MORPION_SUPERVISOR_SHUTDOWN_FD=str(supervisor_control.fileno()),
                MORPION_CLUSTER_MAX_SECONDS=str(supervisor_limit),
                MORPION_CLUSTER_WORK_DEADLINE=str(live_deadline),
                MORPION_CLUSTER_STOP_GRACE_SECONDS=str(policy.shutdown_grace_seconds),
                MORPION_WORK_DIR=str(paths.work_dir),
                MORPION_SCRATCH_DIR=str(scratch),
                MORPION_SEED_MODELS_FROM_WORK_DIR="",
                MORPION_CLUSTER_OPEN_STATUS="0",
                MORPION_CLUSTER_SHOW_RECAP="0",
                MORPION_GROWTH_SHOW_RECAP="0",
                MORPION_GROWTH_WORKER_MAX_CYCLES="1",
                MORPION_MIN_AVAILABLE_RAM_MB=str(policy.min_available_ram_mb),
                TMPDIR=str(scratch),
                SQLITE_TMPDIR=str(scratch),
            )
            persistent_mode = environment.setdefault(
                "MORPION_PERSISTENT_WORKERS", "growth"
            )
            # One original endpoint bounds ACK, TERM, KILL and confirmation in
            # both native owners. Startup and prior sessions consume it too.
            environment.pop("MORPION_CLUSTER_ABSOLUTE_DEADLINE", None)
            if bounded_closure:
                environment["MORPION_CLUSTER_ABSOLUTE_DEADLINE"] = str(
                    absolute_deadline
                )
            if live_enabled:
                # The explicit recipe requires four real persistent participants;
                # ordinary and historical runs retain their existing environment.
                environment.update(
                    MORPION_PERSISTENT_WORKERS="1",
                    MORPION_PERSISTENT_REEVALUATION="1",
                    MORPION_LIVE_DEADLINE=str(live_deadline),
                    MORPION_LIVE_STARTED=str(started),
                )
                persistent_mode = "1"
            if (
                load_bootstrap_config(
                    paths.bootstrap_config_path
                ).search.rollout.evidence_mode
                == "value_only"
            ):
                # Reuse the original aggregate allowance. Shutdown grace is
                # reserved INSIDE it for finalization, never appended to search.
                ceiling = (
                    policy.max_elapsed_seconds
                    if managed_ceiling is None
                    else managed_ceiling
                )
                environment.pop("MORPION_GROWTH_JOB_DEADLINE", None)
                environment.update(
                    MORPION_GROWTH_HARD_DEADLINE=str(
                        min(started + ceiling - consumed, started + supervisor_limit)
                    ),
                    MORPION_GROWTH_FINALIZATION_SECONDS=str(
                        policy.shutdown_grace_seconds
                    ),
                    MORPION_GROWTH_JOB_MAX_SECONDS=""
                    if worker_max_seconds is None
                    else str(worker_max_seconds),
                )
            with (monitor / f"session_{identifier}.log").open("w") as output:
                launched = time.monotonic()
                process = resources.enter_context(
                    # ExitStack owns this process until monitored shutdown completes.
                    subprocess.Popen(  # pylint: disable=consider-using-with
                        [
                            "/usr/bin/time",
                            "-q",
                            "-f",
                            '{"wall_s":%e,"user_s":%U,"system_s":%S,"peak_rss_kib":%M}',
                            "-o",
                            str(monitor / f"session_{identifier}.native.json"),
                            "bash",
                            str(script),
                        ],
                        env=environment,
                        stdout=output,
                        stderr=subprocess.STDOUT,
                        start_new_session=True,
                        pass_fds=(supervisor_control.fileno(),),
                    )
                )
                if process.poll() is None:
                    with suppress(ProcessLookupError):
                        owned_groups.add(os.getpgid(process.pid))
                supervisor_control.close()
                while process.poll() is None:
                    current = sample()
                    state = load_bootstrap_run_state(paths.run_state_path)
                    termination = state.metadata.get("experiment_termination")
                    if termination is not None and managed_link is not None:
                        from .managed_sessions import validate_scientific_termination

                        validate_scientific_termination(
                            paths,
                            load_bootstrap_config(paths.bootstrap_config_path),
                            state,
                        )
                    # Sampling/status reads can cross the deadline. Decide from
                    # their completion time, before shutdown can alter the label.
                    decisive_now = time.monotonic()
                    elapsed = consumed + decisive_now - started
                    resource_reason = limit_reason(current, decisive_now)
                    if managed_link is not None:
                        from .managed_sessions import pending_pause

                        pause_request = pending_pause(paths, managed_link)
                        if (
                            pause_request is None
                            and final_pause_at is not None
                            and decisive_now >= final_pause_at
                        ):
                            from .managed_sessions import request_pause

                            pause_request = request_pause(paths)["request"]
                    reason = (
                        "operator_" + interrupted[-1]
                        if interrupted
                        else termination["reason"]
                        if termination is not None
                        else resource_reason
                        or ("operator_pause" if pause_request is not None else None)
                    ) or ""
                    if (
                        live_enabled
                        and reason
                        and (
                            reason == "operator_pause"
                            or termination is not None
                            or reason in {"maximum_elapsed_time", "supervisor_deadline"}
                        )
                    ):
                        if bounded_closure and decisive_now >= live_deadline:
                            # Never call into checkpoint ownership after its budget.
                            reason = "live_checkpoint_deadline_exhausted"
                        elif not live_stop_ready(
                            "pause" if reason == "operator_pause" else "termination"
                        ):
                            reason = (
                                "live_checkpoint_deadline_exhausted"
                                if decisive_now >= live_deadline
                                else ""
                            )
                    elif (
                        bounded_closure and decisive_now >= live_deadline and not reason
                    ):
                        reason = "live_checkpoint_deadline_exhausted"
                    atomic_json(
                        usage_path,
                        {
                            "elapsed_seconds": elapsed,
                            **(
                                {"managed_session": managed_link}
                                if managed_link is not None
                                else {}
                            ),
                            "session": identifier,
                            "reason": reason or "running",
                        },
                    )
                    if reason:
                        record_decision(current, decisive_now)
                        break
                    time.sleep(1)
                if not reason:
                    read_shutdown()
                    decisive_now = time.monotonic()
                    elapsed = consumed + decisive_now - started
                    resource_reason = limit_reason(current, decisive_now)
                    reason = (
                        "operator_" + interrupted[-1]
                        if interrupted
                        else resource_reason
                    ) or "supervisor_exit"
        if decision is None:
            record_decision(current, decisive_now)
    except BaseException:
        if decision is None:
            reason = "operator_" + interrupted[-1] if interrupted else "monitor_error"
            record_decision(current, time.monotonic())
        raise
    finally:
        try:
            shutdown_confirmed = True
            shutdown_grace_expired = False
            forced_group_cleanup = False
            cleanup_confirmed_at: float | None = None
            kill_confirmation_deadline: float | None = None
            if process is not None:
                try:
                    remember_owned_groups()
                    if process.poll() is None:
                        # Signal the actual headless shell; GNU time remains its parent
                        # and records complete child CPU usage after the shell reaps workers.
                        try:
                            root = psutil.Process(process.pid)
                            leaders = root.children()
                            for child in root.children(recursive=True):
                                with suppress(ProcessLookupError):
                                    owned_groups.add(os.getpgid(child.pid))
                        except psutil.NoSuchProcess:
                            leaders = []
                        for leader in leaders:
                            with suppress(ProcessLookupError):
                                os.kill(leader.pid, signal.SIGTERM)
                        # Queue TERM first: otherwise a helper racing the final sample
                        # could turn native cancellation into a failed ACK/exit1.
                        if control is not None:
                            control.close()
                        try:
                            with phase("supervisor.reap"):
                                process.wait(
                                    timeout=shutdown_wait(
                                        policy.shutdown_grace_seconds
                                        + (5 if bounded_closure else 10)
                                        if shutdown is None
                                        else max(
                                            0.0, shutdown.deadline - time.monotonic()
                                        )
                                    )
                                )
                        except subprocess.TimeoutExpired:
                            shutdown_grace_expired = True
                            forced_group_cleanup = True
                            kill_confirmation_deadline = (
                                time.monotonic() + shutdown_wait(5, final_margin=20)
                            )
                            for group in owned_groups:
                                with suppress(ProcessLookupError):
                                    os.killpg(group, signal.SIGKILL)
                            with phase("supervisor.reap"):
                                process.wait(timeout=shutdown_wait(5, final_margin=20))
                    # Dispatch can race the pre-TERM scan and Bash's PID registration.
                    # Once the supervisor is reaped, recover any final detached group.
                    remember_owned_groups()
                    # The existing supervisor confirms all groups. Independently retain
                    # scratch if any sampled owned group still has a living member.
                    live = live_owned_processes()
                    if live:
                        forced_group_cleanup = True
                        if kill_confirmation_deadline is None:
                            kill_confirmation_deadline = (
                                time.monotonic() + shutdown_wait(5, final_margin=20)
                            )
                        while live and time.monotonic() < kill_confirmation_deadline:
                            for group in owned_groups:
                                with suppress(ProcessLookupError):
                                    os.killpg(group, signal.SIGKILL)
                            time.sleep(0.01)
                            live = live_owned_processes()
                    shutdown_confirmed = not live
                    cleanup_confirmed_at = time.monotonic()
                    if (
                        shutdown is not None
                        and cleanup_confirmed_at > shutdown.deadline
                    ):
                        shutdown_grace_expired = True
                    shutdown_grace_expired = (
                        shutdown_grace_expired or process.returncode == 124
                    )
                    if reason == "supervisor_deadline":
                        if shutdown_grace_expired or process.returncode == 124:
                            reason = "supervisor_shutdown_grace_expired"
                        elif forced_group_cleanup or process.returncode not in {0, 143}:
                            reason = "supervisor_failed_during_shutdown"
                except BaseException:
                    shutdown_confirmed = False
                    if process.poll() is None:
                        with suppress(ProcessLookupError):
                            os.killpg(process.pid, signal.SIGTERM)
                    if control is not None:
                        control.close()
                    try:
                        remember_owned_groups()
                    finally:
                        for group in owned_groups:
                            with suppress(ProcessLookupError):
                                os.killpg(group, signal.SIGKILL)
                        with phase("supervisor.reap"):
                            process.wait(timeout=shutdown_wait(5, final_margin=20))
                    raise
            if (
                shutdown_confirmed
                and not admission_closed
                and closure_deadline is not None
            ):
                from .continuous_lifecycle import close_admission

                admission_closed = close_admission(paths, deadline=closure_deadline)
            elapsed = consumed + time.monotonic() - started
            atomic_json(
                usage_path,
                {
                    "elapsed_seconds": elapsed,
                    "session": identifier,
                    "reason": reason,
                    **(
                        {"managed_session": managed_link}
                        if managed_link is not None
                        else {}
                    ),
                },
            )
            atomic_json(
                session_path,
                {
                    "policy": policy.to_metadata(),
                    **(
                        {"worker_timeout_recovery": recovery}
                        if recovery is not None
                        else {}
                    ),
                    **(
                        {
                            "managed_session": managed_link,
                            "managed_owned_groups": sorted(owned_groups),
                        }
                        if managed_link is not None
                        else {}
                    ),
                    "reason": reason,
                    "elapsed_seconds": elapsed - consumed,
                    "budget_elapsed_seconds": elapsed,
                    "peaks": peaks,
                    "minimum": minimum,
                    "scratch": str(scratch),
                    "scratch_root": str(scratch_root),
                    "scratch_retained_for_deadline": bounded_closure,
                    "supervisor_exit_code": None
                    if process is None
                    else process.returncode,
                    "shutdown_confirmed": shutdown_confirmed,
                    "admission_closed": admission_closed,
                    "decision": decision,
                    "shutdown_grace_expired": shutdown_grace_expired,
                    "cleanup_confirmed_monotonic_s": cleanup_confirmed_at,
                    "forced_group_cleanup": forced_group_cleanup,
                    "environment_owned_groups": sorted(environment_owned_groups),
                    "environment_owned_processes": owned_process_starts,
                },
            )
            if shutdown_confirmed and not bounded_closure:
                shutil.rmtree(scratch)
            # Live scratch remains accounted inside the workspace. Recursive
            # deletion has no duration bound and must not consume closing credit.
            require(
                shutdown_confirmed,
                "Worker group shutdown is unconfirmed; scratch retained.",
            )
        finally:
            if control is not None:
                control.close()
            for number, handler in old_handlers.items():
                signal.signal(number, handler)
    require(
        admission_closed,
        "Continuous admission closure unconfirmed; managed completion remains uncertain.",
    )
    require(
        not shutdown_grace_expired
        and not forced_group_cleanup
        and not worker_failures
        and control_failure is None
        and reason
        not in {
            "persistent_worker_failed",
            "unexpected_persistent_worker_stop",
            "invalid_persistent_worker_status",
            "stale_persistent_worker_stop",
            "invalid_supervisor_shutdown",
            "supervisor_failed_during_shutdown",
            "supervisor_shutdown_grace_expired",
            "live_checkpoint_deadline_exhausted",
        },
        "Persistent worker group failed; all owned groups stopped before restart.",
    )
    require(
        process is None
        or process.returncode in {0, 143}
        or (reason == "operator_SIGINT" and process.returncode == 130),
        "Persistent worker group failed; all owned groups stopped before restart.",
    )
    if persistent_mode in {"1", "growth"} and reason in {
        "supervisor_exit",
        "supervisor_failed_during_shutdown",
        "supervisor_shutdown_grace_expired",
    }:
        require(
            process is not None and process.returncode == 0,
            "Persistent worker group failed; all owned groups stopped before restart.",
        )
    if managed_link is not None:
        from .managed_sessions import finalize_managed_session_owned

        finalize_managed_session_owned(
            paths, load_bootstrap_config(paths.bootstrap_config_path), identifier
        )
    result = load_bootstrap_run_state(paths.run_state_path)
    print(
        json.dumps({
            "workspace": str(paths.work_dir),
            "reason": reason,
            "unique_nodes": result.tree_size_at_last_save,
            "completed_learning_rounds": sum(
                "accepted_training" in r for r in scientific_records(result)
            ),
            "resource_usage": str(usage_path),
        })
    )
    return result
