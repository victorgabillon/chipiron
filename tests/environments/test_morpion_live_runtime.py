"""Small real four-role live interaction and native cold recovery.

The pytest parent is the actual monitored Growth process; three subprocesses own
Dataset, Training and Reevaluation through production LiveWorker/WorkerJobState.
A pessimistic real neural incumbent is sealed at genesis. Candidate training,
comparison, native EMA application, activation and the complete cut are genuine.
"""

import json
import os
import select
import signal
import subprocess
import sys
import time
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest
import torch

import chipiron
from chipiron.environments.morpion.bootstrap import (
    continuous_publication,
    live_state,
    managed_sessions,
    training_publication,
)
from chipiron.environments.morpion.bootstrap.accepted_growth_runtime import (
    AcceptedGrowthRuntime,
    persistent_growth_runtime,
)
from chipiron.environments.morpion.bootstrap.bootstrap_args import MorpionBootstrapArgs
from chipiron.environments.morpion.bootstrap.bootstrap_paths import (
    MorpionBootstrapPaths,
)
from chipiron.environments.morpion.bootstrap.config import (
    MorpionBootstrapRolloutConfig,
    MorpionBootstrapSearchConfig,
    bootstrap_config_from_args,
    load_bootstrap_config,
)
from chipiron.environments.morpion.bootstrap.continuous_contract import (
    Comparison,
    ControlRecord,
    Policy,
    Reservation,
    record_ref,
)
from chipiron.environments.morpion.bootstrap.evaluator_config import (
    MorpionEvaluatorsConfig,
    MorpionEvaluatorSpec,
)
from chipiron.environments.morpion.bootstrap.execution_profile import (
    bootstrap_execution,
)
from chipiron.environments.morpion.bootstrap.generation_publication_io import (
    artifact_digest,
    growth_receipt_ownership,
)
from chipiron.environments.morpion.bootstrap.launcher import (
    MorpionBootstrapLauncherArgs,
    _run_launcher_cli,
    _scientific_args,
)
from chipiron.environments.morpion.bootstrap.learning_policy import (
    MorpionContinualLearningPolicy,
)
from chipiron.environments.morpion.bootstrap.live_growth import initialize_live_growth
from chipiron.environments.morpion.bootstrap.live_worker import LiveWorker
from chipiron.environments.morpion.bootstrap.persistent_worker_state import (
    WorkerJobState,
    monitored_identity,
)
from chipiron.environments.morpion.bootstrap.reevaluation_transaction import (
    TRANSACTION_KEY,
)
from chipiron.environments.morpion.bootstrap.run_state import load_bootstrap_run_state
from chipiron.environments.morpion.bootstrap.scientific_publication_initialization import (
    initialize_scientific_experiment,
)
from chipiron.environments.morpion.players.evaluators.neural_networks import (
    MorpionRegressorArgs,
    build_morpion_regressor,
    save_morpion_model_bundle,
)
from tests.environments.morpion_fenced_dataset_helpers import local_leaderboard
from tests.environments.test_morpion_committed_evaluator_restore import fingerprint
from tests.environments.test_morpion_learning_schedule import bind_monitored_storage
from tests.environments.test_morpion_representative_sampling import (
    policy as sampling_policy,
)
from tests.environments.test_morpion_unique_node_budget import payload

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator


# IPC selects which real serial service runs next; it replaces no scientific
# function, process identity, clock, resource reservation or authority check.
_INPUT_PREPARERS: dict[int, Any] = {}


def _close_native_roles(
    children: dict[str, subprocess.Popen[str]],
    resources: list[Any],
    terminated_roles: set[str] | None,
    primary: BaseException | None,
    *,
    timeout_seconds: float = 10.0,
) -> None:
    """Stop every owned role, retain the first failure, and close every owner."""
    failures: list[Exception] = []
    for role, child in children.items():
        _INPUT_PREPARERS.pop(child.pid, None)
        try:
            if child.poll() is None:
                assert child.stdin is not None
                child.stdin.write("stop\n")
                child.stdin.flush()
        except Exception as error:  # Cleanup must still visit every remaining role.
            error.add_note(f"Native fixture stop: {role}, pid={child.pid}")
            failures.append(error)
    for role, child in children.items():
        try:
            child.communicate(timeout=timeout_seconds)
            if terminated_roles is not None and role in terminated_roles:
                assert child.returncode < 0
            else:
                assert child.returncode == 0
        except Exception as error:
            error.add_note(f"Native fixture reap: {role}, pid={child.pid}")
            failures.append(error)
            # Each fixture role owns its new session. A stuck role must not keep
            # running into later tests, including any descendants holding pipes.
            try:
                os.killpg(child.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            except OSError as cleanup_error:
                failures.append(cleanup_error)
            try:
                child.communicate(timeout=timeout_seconds)
            except Exception as cleanup_error:
                failures.append(cleanup_error)
        finally:
            for stream in (child.stdin, child.stdout, child.stderr):
                if stream is not None:
                    try:
                        stream.close()
                    except OSError as error:
                        failures.append(error)
    for resource in resources:
        if resource is not None:
            try:
                resource.close()
            except Exception as error:
                failures.append(error)
    if failures:
        if primary is not None:
            for error in failures:
                primary.add_note(
                    f"Additional native fixture cleanup failure: "
                    f"{type(error).__name__}: {str(error)[:1000]} "
                    f"{getattr(error, '__notes__', [])}"
                )
        else:
            message = "Native fixture cleanup failed"
            raise ExceptionGroup(message, failures)


_CHILD = """
import json,sys,time,os,faulthandler,signal
faulthandler.register(signal.SIGUSR1)
print('LIVE_STAGE: imports',file=sys.stderr,flush=True)
from contextlib import ExitStack
from pathlib import Path
import chipiron
import torch
torch.manual_seed(1729)
from chipiron.environments.morpion.bootstrap.bootstrap_args import MorpionBootstrapArgs
from chipiron.environments.morpion.bootstrap.bootstrap_paths import MorpionBootstrapPaths
from chipiron.environments.morpion.bootstrap.config import load_bootstrap_config
from chipiron.environments.morpion.bootstrap.execution_profile import bootstrap_execution
from chipiron.environments.morpion.bootstrap.launcher import MorpionBootstrapLauncherArgs,_run_launcher_cli,_scientific_args
from chipiron.environments.morpion.bootstrap.live_worker import LiveWorker
from chipiron.environments.morpion.bootstrap.persistent_worker_state import WorkerJobState,monitored_identity
print('LIVE_STAGE: configuration',file=sys.stderr,flush=True)
paths=MorpionBootstrapPaths.from_work_dir(Path(sys.argv[1]))
role=sys.argv[2]
live=len(sys.argv)<4 or sys.argv[3]=='live'
args=_scientific_args(MorpionBootstrapArgs(paths.work_dir),load_bootstrap_config(paths.bootstrap_config_path))
launcher=MorpionBootstrapLauncherArgs(args,pipeline_stage=role,scientific=True,reevaluation_max_nodes_per_patch=int(sys.argv[4]) if len(sys.argv)>4 else 2)
with bootstrap_execution(args,process_start=True):
    status=WorkerJobState(paths.work_dir,role)
    instrumentation=ExitStack()
    operations=None
    if os.environ.get('CHIPIRON_BENCHMARK_OPERATION_TIMINGS')=='1':
        import pytest,importlib.util
        source=Path(chipiron.__file__).resolve().parents[2]
        spec=importlib.util.spec_from_file_location('operation_probe',source/'scripts/measure_accepted_growth_runtime.py')
        module=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        patch=instrumentation.enter_context(pytest.MonkeyPatch.context())
        operations=instrumentation.enter_context(module.measured(patch,reuse=True))
    try:
        print('LIVE_STAGE: enrollment',file=sys.stderr,flush=True)
        worker=LiveWorker(launcher,paths,None) if live else None
        identity=worker.identity if live else monitored_identity()
        print('LIVE_FIXTURE:'+json.dumps({'identity':identity,'module':chipiron.__file__}),flush=True)
        for number,line in enumerate(sys.stdin,1):
            operation=line.strip()
            if operation=='stop':break
            if operation=='park':
                assert worker is not None
                result=not worker.boundary()
            else:
                assert operation in ('run','run_paused_inference')
                with ExitStack() as dispatch_hooks:
                    if operation=='run_paused_inference':
                        assert live and role=='reevaluation'
                        from unittest.mock import patch
                        from chipiron.environments.morpion.bootstrap.reevaluation_worker import MorpionActiveModelNodeReevaluationEvaluator
                        evaluate=MorpionActiveModelNodeReevaluationEvaluator.evaluate_node_window
                        def paused_inference(evaluator,nodes):
                            print('LIVE_FIXTURE:'+json.dumps({'paused':'admitted_inference','nodes':[node.node_id for node in nodes]}),flush=True)
                            assert sys.stdin.readline().strip()=='continue'
                            return evaluate(evaluator,nodes)
                        dispatch_hooks.enter_context(patch.object(MorpionActiveModelNodeReevaluationEvaluator,'evaluate_node_window',paused_inference))
                    if worker is not None:assert worker.boundary()
                    status.update('running',job_id=number,job_started_monotonic_s=time.monotonic())
                    result=worker.dispatch(launcher) if worker is not None else _run_launcher_cli(launcher,_job_id=number)==0
                    status.update('idle')
            if operations is not None:
                module.write(paths.work_dir.parent/(role+'-operations.json'),dict(operations))
            print('LIVE_FIXTURE:'+json.dumps({'result':result}),flush=True)
    finally:
        instrumentation.close()
        status.close()
"""


def _reply(
    child: subprocess.Popen[str], *, timeout_seconds: float = 15.0
) -> dict[str, Any]:
    """Keep every child interaction bounded, including a failed worker startup."""
    assert child.stdout is not None
    assert 0 < timeout_seconds <= 7200
    end = time.monotonic() + timeout_seconds
    buffered = b""
    while time.monotonic() < end:
        readable, _, _ = select.select(
            [child.stdout], [], [], max(0, end - time.monotonic())
        )
        if readable:
            chunk = os.read(child.stdout.fileno(), 65536)
            assert chunk, f"Native role exited with {child.poll()}"
            buffered += chunk
            lines = buffered.split(b"\n")
            buffered = lines.pop()
            for line in lines:
                if line.startswith(b"LIVE_FIXTURE:"):
                    return json.loads(line.removeprefix(b"LIVE_FIXTURE:"))
    message = (
        "Bounded native role did not complete its actual service: "
        f"pid={child.pid}, returncode={child.poll()}, timeout={timeout_seconds}s"
    )
    raise AssertionError(message)


def _run(
    child: subprocess.Popen[str],
    operation: str = "run",
    *,
    timeout_seconds: float = 15.0,
) -> bool:
    assert child.stdin is not None
    child.stdin.write(operation + "\n")
    child.stdin.flush()
    result = _reply(child, timeout_seconds=timeout_seconds)["result"]
    prepare = _INPUT_PREPARERS.get(child.pid)
    if not result and operation == "run" and prepare is not None and prepare():
        child.stdin.write(operation + "\n")
        child.stdin.flush()
        result = _reply(child, timeout_seconds=timeout_seconds)["result"]
    return result


def _prepare(
    root: Path,
    *,
    backend: str = "python",
    seconds: int = 600,
    nodes: int = 5000,
    workspace_mb: int = 1024,
    scratch_mb: int = 256,
    growth_steps: int = 1,
    growth_batch_new_nodes: int | None = None,
    live_checkpoint_enabled: bool = True,
    seed_model: Path | None = None,
    evaluators_config: MorpionEvaluatorsConfig | None = None,
    max_rows: int = 32,
    checkpoint_reserve_seconds: int = 30,
) -> tuple[MorpionBootstrapArgs, MorpionBootstrapPaths]:
    """Seal a genuine deliberately pessimistic incumbent before any live work."""
    limits = MorpionContinualLearningPolicy(
        automatic_activation=True,
        max_elapsed_seconds=seconds,
        max_tree_nodes=nodes,
        min_available_ram_mb=1,
        min_free_disk_mb=1,
        max_workspace_mb=workspace_mb,
        max_scratch_mb=scratch_mb,
    )
    args = MorpionBootstrapArgs(
        root,
        continual_learning=limits,
        learning_schedule=Policy(),
        live_checkpoint_seconds=min(3600, max(300, seconds))
        if live_checkpoint_enabled
        else None,
        live_checkpoint_reserve_seconds=checkpoint_reserve_seconds,
        execution_profile="strict_math",
        torch_intra_op_threads=1,
        torch_inter_op_threads=1,
        training_device="cpu",
        pipeline_mode="artifact_pipeline",
        runtime_checkpoint_format="native-v1" if backend == "rust" else "sharded",
        training_export_mode="sharded",
        queued_reevaluation=True,
        reevaluation_blend_alpha=0.1,
        tree_branch_limit=nodes,
        max_growth_steps_per_cycle=growth_steps,
        growth_batch_new_nodes=growth_batch_new_nodes,
        save_after_seconds=0.0,
        dataset_confidence_policy="selected_value_v2",
        dataset_target_source="effective",
        use_backed_up_value=None,
        value_supervision_policy="D",
        dataset_sampling_policy=sampling_policy(),
        max_rows=max_rows,
        training_max_rows=None,
        validation_fraction=0.25,
        validation_seed=17,
        skip_evaluator_diagnostics=True,
        evaluator_update_policy="future_only",
        min_available_ram_mb=1,
        candidate_checkpoint_load_headroom_factor=0.0,
        candidate_checkpoint_load_min_headroom_mb=0,
        search=MorpionBootstrapSearchConfig(
            backend=backend,
            rollout=MorpionBootstrapRolloutConfig(
                enabled=True,
                allocation_count=1,
                allocation_random_seed=29,
                random_seed=19,
                evidence_mode="value_only",
            ),
        ),
        evaluators_config=evaluators_config
        or MorpionEvaluatorsConfig(
            evaluators={
                name: MorpionEvaluatorSpec(name, "linear", None, 1, 4, rate)
                for name, rate in (("linear_a", 0.001), ("linear_b", 0.003))
            }
        ),
    )
    config = bootstrap_config_from_args(args)
    config = replace(
        config,
        metadata={
            **config.metadata,
            managed_sessions.KEY: managed_sessions.capability(root),
        },
    )
    if seed_model is None:
        model_args = MorpionRegressorArgs(
            model_kind="linear",
            feature_subset_name="zero_moves",
            feature_names=("moves",),
        )
        model = build_morpion_regressor(model_args)
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.zero_()
            list(model.parameters())[-1].fill_(-100.0)
        seed = root.with_name(root.name + "-seed")
        save_morpion_model_bundle(model, seed, model_args=model_args)
    else:
        seed = seed_model
    initialize_scientific_experiment(
        args, config, seed_model=seed, initial_nodes=1, model_only_activation=True
    )
    return args, MorpionBootstrapPaths.from_work_dir(root)


@contextmanager
def native_runtime(
    root: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    backend: str = "python",
    seconds: int = 600,
    nodes: int = 5000,
    workspace_mb: int = 1024,
    growth_steps: int = 1,
    growth_batch_new_nodes: int | None = None,
    resume: bool = False,
    managed_resume: bool = False,
    terminated_roles: set[str] | None = None,
    seed_model: Path | None = None,
    evaluators_config: MorpionEvaluatorsConfig | None = None,
    max_rows: int = 32,
    checkpoint_reserve_seconds: int = 30,
    response_timeout_seconds: float = 15.0,
    reevaluation_rows: int = 2,
    live_checkpoint_enabled: bool = True,
    _ordinary_cache: AcceptedGrowthRuntime | None = None,
) -> Iterator[tuple[Any, ...]]:
    """Enroll four real roles; callers choose only the serial interaction schedule."""
    tmp_path = root.parent
    local_leaderboard(monkeypatch, tmp_path)
    children: dict[str, subprocess.Popen[str]] = {}
    logs = []
    assert _ordinary_cache is None or not live_checkpoint_enabled
    assert live_checkpoint_enabled or not resume
    owner = _ordinary_cache if _ordinary_cache is not None else AcceptedGrowthRuntime()
    status = None
    for key in ("MORPION_RESOURCE_MONITOR_PID", "MORPION_RESOURCE_MONITOR_START_TICKS"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("CHIPIRON_SHARED_PREPARATION", "1")
    monkeypatch.delenv("CHIPIRON_SHARED_PREPARATION_REUSE", raising=False)
    monkeypatch.setenv("CHIPIRON_CANDIDATE_WORKERS", "1")
    base = MorpionBootstrapArgs(
        root,
        training_device="cpu",
        execution_profile="strict_math",
        torch_intra_op_threads=1,
        torch_inter_op_threads=1,
    )
    with bootstrap_execution(base, process_start=True):
        torch.manual_seed(1729)
        if resume:
            paths = MorpionBootstrapPaths.from_work_dir(root)
            args = _scientific_args(
                base, load_bootstrap_config(paths.bootstrap_config_path)
            )
            if managed_resume:
                saved = load_bootstrap_run_state(paths.run_state_path)
                summary = managed_sessions.inspect(
                    paths, load_bootstrap_config(paths.bootstrap_config_path), saved
                )
                assert summary is not None and summary["status"] in {"ready", "paused"}
                original_deadline = (
                    time.monotonic()
                    + summary["authorized_seconds"]
                    - summary["consumed_seconds"]
                )
            else:
                previous = json.loads(live_state.root_path(paths).read_bytes())
                original_deadline = previous["deadline"]
        else:
            args, paths = _prepare(
                root,
                backend=backend,
                seconds=seconds,
                nodes=nodes,
                workspace_mb=workspace_mb,
                scratch_mb=min(256, workspace_mb // 4),
                growth_steps=growth_steps,
                growth_batch_new_nodes=growth_batch_new_nodes,
                live_checkpoint_enabled=live_checkpoint_enabled,
                seed_model=seed_model,
                evaluators_config=evaluators_config,
                max_rows=max_rows,
                checkpoint_reserve_seconds=checkpoint_reserve_seconds,
            )
            original_deadline = time.monotonic() + seconds
        ticks = Path("/proc/self/stat").read_text().rsplit(") ", 1)[1].split()[19]
        monkeypatch.setenv("MORPION_RESOURCE_MONITOR_PID", str(os.getpid()))
        monkeypatch.setenv("MORPION_RESOURCE_MONITOR_START_TICKS", ticks)
        session = str(time.time_ns())
        monkeypatch.setenv("MORPION_RESOURCE_MONITOR_SESSION", session)
        bind_monitored_storage(root, monkeypatch)
        started = time.monotonic()
        monkeypatch.setenv("MORPION_LIVE_STARTED", str(started))
        monkeypatch.setenv("MORPION_LIVE_DEADLINE", str(original_deadline))
        monkeypatch.setenv("MORPION_GROWTH_HARD_DEADLINE", str(original_deadline))
        monkeypatch.setenv("MORPION_GROWTH_FINALIZATION_SECONDS", "30")
        if not resume or managed_resume:
            managed_sessions.begin_owned(
                paths,
                load_bootstrap_config(paths.bootstrap_config_path),
                session,
                started,
                seconds,
            )
        launcher = MorpionBootstrapLauncherArgs(
            args, pipeline_stage="growth", scientific=True, max_cycles=1
        )
        try:
            status = WorkerJobState(root, "growth")
            growth = (
                LiveWorker(launcher, paths, owner) if live_checkpoint_enabled else None
            )
            identities = {
                "growth": growth.identity
                if growth is not None
                else monitored_identity()
            }
            for role in sorted(live_state.ROLES - {"growth"}):
                log = (tmp_path / f"{role}.log").open("w")
                logs.append(log)
                children[role] = subprocess.Popen(
                    [
                        sys.executable,
                        "-B",
                        "-c",
                        _CHILD,
                        str(root),
                        role,
                        "live" if live_checkpoint_enabled else "ordinary",
                        str(reevaluation_rows),
                    ],
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=log,
                    text=True,
                    start_new_session=True,
                    env={
                        **os.environ,
                        "PYTHONPATH": str(Path(chipiron.__file__).resolve().parents[1]),
                    },
                )
            for role, child in children.items():
                ready = _reply(child, timeout_seconds=response_timeout_seconds)
                identities[role] = ready["identity"]
                assert (
                    Path(ready["module"]).resolve() == Path(chipiron.__file__).resolve()
                )
            assert len({identity["pid"] for identity in identities.values()}) == 4

            if growth is not None:
                for role, child in children.items():

                    def prepare(role: str = role) -> bool:
                        with growth_receipt_ownership(paths):
                            root = live_state.read_owned(paths, growth.incarnation)
                            needed = (
                                root["workers"][role].get("input_request") is not None
                            )
                        if needed:
                            assert growth.boundary()
                        return needed

                    _INPUT_PREPARERS[child.pid] = prepare
            ordinary_jobs = 0

            def advance() -> bool:
                nonlocal ordinary_jobs
                assert status is not None
                if growth is not None:
                    status.update("running", job_started_monotonic_s=time.monotonic())
                    result = growth.dispatch(launcher)
                else:
                    ordinary_jobs += 1
                    before = load_bootstrap_run_state(paths.run_state_path)
                    status.update(
                        "running",
                        job_id=ordinary_jobs,
                        job_started_monotonic_s=time.monotonic(),
                    )
                    assert _run_launcher_cli(launcher, _job_id=ordinary_jobs) == 0
                    result = (
                        load_bootstrap_run_state(paths.run_state_path).generation
                        > before.generation
                    )
                status.update("idle")
                return result

            if growth is not None:
                assert growth.boundary()
                assert growth.incarnation is not None
            yield args, paths, growth, children, owner, advance
        finally:
            primary = sys.exception()
            if primary is not None:
                for child in children.values():
                    if child.poll() is None:
                        try:
                            child.send_signal(signal.SIGUSR1)
                        except OSError as error:
                            primary.add_note(f"Native fixture stack request: {error}")
            _close_native_roles(
                children, [owner, status, *logs], terminated_roles, primary
            )
            if primary is not None:
                for log in logs:
                    try:
                        with Path(log.name).open("rb") as diagnostic:
                            diagnostic.seek(
                                max(0, os.fstat(diagnostic.fileno()).st_size - 4096)
                            )
                            primary.add_note(
                                f"Native fixture stderr {log.name}:\n"
                                + diagnostic.read().decode(errors="replace")
                            )
                    except OSError as error:
                        primary.add_note(f"Native fixture stderr unavailable: {error}")


@contextmanager
def ordinary_runtime(
    root: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    seconds: int = 600,
    nodes: int = 5000,
    workspace_mb: int = 1024,
    growth_steps: int = 1,
    growth_batch_new_nodes: int | None = None,
    seed_model: Path | None = None,
) -> Iterator[tuple[Any, ...]]:
    """Use ordinary durable jobs with the same four real roles and native recipe."""
    with (
        persistent_growth_runtime() as cache,
        native_runtime(
            root,
            monkeypatch,
            seconds=seconds,
            nodes=nodes,
            workspace_mb=workspace_mb,
            growth_steps=growth_steps,
            growth_batch_new_nodes=growth_batch_new_nodes,
            seed_model=seed_model,
            live_checkpoint_enabled=False,
            _ordinary_cache=cache,
        ) as runtime,
    ):
        args, paths, _, children, _, advance = runtime
        yield args, paths, cache, children, advance


def ordinary_interactions(
    runtime: tuple[Any, ...],
    completed: Callable[[str], None] = lambda _: None,
    *,
    growth_jobs: int = 2,
    response_timeout_seconds: float = 600.0,
) -> dict[str, Any]:
    """Complete real durable learning and one combined drain/activation Growth job.

    Capture comparison proofs while their reservation still owns them. The final
    cutover checkpoint is already durable: no extra synthetic publication exists.
    Caller owns the aggregate campaign deadline; IPC waits grant no science time.
    """
    from chipiron.environments.morpion.bootstrap.promotion import reservation

    assert 2 <= growth_jobs <= 4
    _, paths, _, children, advance = runtime
    events = []

    def done(name: str, result: bool) -> None:
        assert result, f"Ordinary fixed-work interaction did not complete: {name}"
        events.append(name)
        completed(name)

    def role(name: str) -> bool:
        return _run(children[name], timeout_seconds=response_timeout_seconds)

    for number in range(1, growth_jobs + 1):
        done(f"growth{number}", advance())
    done("dataset", role("dataset_worker"))
    done("training", role("training_worker"))
    done("comparison", role("training_worker"))
    with growth_receipt_ownership(paths):
        state = load_bootstrap_run_state(paths.run_state_path)
        reserved = reservation(paths, state)
        assert reserved is not None and isinstance(reserved.payload, Reservation)
        assert reserved.payload.phase == "VERIFIED"
        assert reserved.payload.comparison is not None
        comparison = continuous_publication.read_record(
            paths, reserved.payload.comparison, reserved.context
        )
        assert isinstance(comparison, ControlRecord)
        assert isinstance(comparison.payload, Comparison)
        assert comparison.payload.decision == "promote"
        proofs = {
            name: {
                "reference": ref.to_metadata(),
                "body": continuous_publication.read_ref(paths, ref),
            }
            for name, ref in (
                ("reservation", record_ref(reserved)),
                ("comparison", reserved.payload.comparison),
                ("opportunity", reserved.payload.opportunity),
            )
        }
        before_epoch = continuous_publication.load_frame(
            paths, state
        ).state.incumbent_epoch
    done("reevaluation", role("reevaluation"))
    before = load_bootstrap_run_state(paths.run_state_path)
    done("drain_and_activation", advance())
    after = load_bootstrap_run_state(paths.run_state_path)
    assert after.generation == before.generation + 2
    assert after.cycle_index == before.cycle_index
    frame = continuous_publication.load_frame(paths, after)
    assert frame.state.incumbent_epoch == before_epoch + 1
    assert frame.state.last_accepted_round == 1
    assert frame.state.reserved_promotion is None
    assert after.metadata[TRANSACTION_KEY]["accepted_cursor"] is not None
    return {"events": events, "proofs": proofs}


def native_cut(runtime: tuple[Any, ...], *, reason: str = "periodic") -> None:
    """Park the real roles and let their actual Growth owner commit the full cut."""
    _, paths, growth, children, _, _ = runtime
    with growth_receipt_ownership(paths):
        live_state.request_barrier_owned(paths, growth.incarnation, reason=reason)
    for child in children.values():
        assert _run(child, "park")
    assert not growth.boundary()
    if reason == "periodic":
        assert growth.boundary()


def native_interactions(
    runtime: tuple[Any, ...],
    completed: Callable[[str], None] = lambda _: None,
    *,
    round_number: int = 1,
    response_timeout_seconds: float = 15.0,
    initial_growth: bool = True,
) -> list[str]:
    """Execute the same native learning/EMA/activation trace in tests and probes."""
    _, paths, growth, children, _, advance = runtime
    counts = []

    def done(name: str, result: bool) -> None:
        assert result, f"Native fixed-work interaction did not complete: {name}"
        counts.append(name)
        completed(name)

    if initial_growth:
        done("growth", advance())
    done(
        "dataset",
        _run(children["dataset_worker"], timeout_seconds=response_timeout_seconds),
    )
    done(
        "training",
        _run(children["training_worker"], timeout_seconds=response_timeout_seconds),
    )
    done(
        "reevaluation",
        _run(children["reevaluation"], timeout_seconds=response_timeout_seconds),
    )
    done(
        "comparison",
        _run(children["training_worker"], timeout_seconds=response_timeout_seconds),
    )
    with growth_receipt_ownership(paths):
        state = live_state.scientific_state(
            live_state.read_owned(paths, growth.incarnation)
        )
        from chipiron.environments.morpion.bootstrap.promotion import reservation

        reserved = reservation(paths, state)
        assert reserved is not None and isinstance(reserved.payload, Reservation)
        assert reserved.payload.comparison is not None
        comparison = continuous_publication.read_record(
            paths, reserved.payload.comparison, reserved.context
        )
        assert isinstance(comparison, ControlRecord)
        assert isinstance(comparison.payload, Comparison)
        assert comparison.payload.decision in {"promote", "retain"}
        if round_number == 1:
            assert comparison.payload.decision == "promote"
    done("ema_drain", advance())
    done("activation", advance())
    with growth_receipt_ownership(paths):
        state = live_state.scientific_state(
            live_state.read_owned(paths, growth.incarnation)
        )
        frame = continuous_publication.load_frame(paths, state)
        assert frame.state.incumbent_epoch >= 1
        if round_number == 1:
            assert frame.state.incumbent_epoch == 1
        assert frame.state.last_accepted_round == round_number
        assert state.metadata[TRANSACTION_KEY]["accepted_cursor"] is not None
    return counts


def test_real_four_role_growth_training_patch_activation_cut_restore(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No fake loss/activation: a real trained cohort must beat its sealed incumbent."""
    from chipiron.environments.morpion.bootstrap import live_growth

    preparations = {"dataset": 0, "reevaluation": 0}
    for key, name in (
        ("dataset", "prepare_native_dataset_input"),
        ("reevaluation", "prepare_live_nodes"),
    ):
        original = getattr(live_growth, name)

        def counted(
            *args: Any, key: str = key, original: Any = original, **kwargs: Any
        ) -> Any:
            preparations[key] += 1
            return original(*args, **kwargs)

        monkeypatch.setattr(live_growth, name, counted)
    with native_runtime(tmp_path / "live", monkeypatch) as runtime:
        args, paths, growth, _, owner, _ = runtime
        assert preparations == {"dataset": 0, "reevaluation": 0}
        original_recovery = paths.run_state_path.read_bytes()
        native_interactions(runtime)
        assert preparations == {"dataset": 1, "reevaluation": 1}
        assert paths.run_state_path.read_bytes() == original_recovery
        with growth_receipt_ownership(paths):
            state = live_state.scientific_state(
                live_state.read_owned(paths, growth.incarnation)
            )
            parents = training_publication.latest_candidate_parents(
                paths, state, list(args.resolved_evaluators_config().evaluators)
            )
            bundles = {
                name: artifact_digest(paths.work_dir / ref["model"]["path"])
                for name, ref in parents.items()
            }
        runner = owner.runner
        assert runner is not None
        expected_graph, expected_native = fingerprint(runner), payload(runner)
        tracker = runner.prediction_origins()
        assert tracker is not None and tracker.live_applications
        native_cut(runtime, reason="pause")
        assert owner.runner is None
        saved = load_bootstrap_run_state(paths.run_state_path)
        launcher = MorpionBootstrapLauncherArgs(
            args, pipeline_stage="growth", scientific=True, max_cycles=1
        )
        cold, cold_state, cold_sources, cold_models = initialize_live_growth(
            launcher, paths, saved
        )
        try:
            assert cold_state == saved
            assert fingerprint(cold) == expected_graph
            assert payload(cold) == expected_native
            assert (
                training_publication.latest_candidate_parents(
                    paths, saved, list(parents)
                )
                == parents
            )
            assert {
                name: artifact_digest(paths.work_dir / ref["model"]["path"])
                for name, ref in parents.items()
            } == bundles
        finally:
            cold.discard_uncommitted_runtime()
            cold_models.close()
            cold_sources.close()


def test_checkpoint_cadence_preserves_complete_scientific_oracle(
    tmp_path: Path,
) -> None:
    """Tiny correctness witness for the prepared comparison, without timing arms."""
    import importlib.util

    from chipiron.environments.morpion.bootstrap.generation_publication_io import (
        object_digest,
    )

    spec = importlib.util.spec_from_file_location(
        "live_checkpoint_probe",
        Path(__file__).resolve().parents[2]
        / "scripts/measure_live_checkpoint_runtime.py",
    )
    assert spec is not None and spec.loader is not None
    probe = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(probe)

    results = []
    for mode in ("cut_each_interaction", "one_final_cut"):
        with (
            pytest.MonkeyPatch.context() as patch,
            native_runtime(tmp_path / mode, patch) as runtime,
        ):
            history: dict[str, Any] = {"events": {}, "patches": {}, "anchors": {}}
            probe.observe_science(runtime, history, cut=True)

            def completed(
                name: str,
                *,
                current: tuple[Any, ...] = runtime,
                evidence: dict[str, Any] = history,
                selected_mode: str = mode,
            ) -> None:
                probe.observe_science(current, evidence)
                if selected_mode == "cut_each_interaction" and name != "activation":
                    native_cut(current)
                    probe.observe_science(current, evidence, cut=True)

            native_interactions(runtime, completed)
            result = probe.scientific_oracle(runtime, history)
            (tmp_path / f"{mode}.json").write_text(json.dumps(result, sort_keys=True))
            results.append(result)
            native_cut(runtime, reason="pause")
    assert results[0].keys() == results[1].keys()
    for key in results[0]:
        assert object_digest(results[0][key]) == object_digest(results[1][key]), key


def _failure_and_resume_fixture(
    root: Path, *, resume: bool, backend: str = "python"
) -> None:
    """Domain recovery under the original deadline, not managed launch approval.

    Each invocation is a new process with three real children. The managed ledger
    is deliberately not repaired: an uncertain operator session still needs its
    existing explicit recovery decision. This checks native whole-state recovery.
    """
    terminated: set[str] = set()
    paths = MorpionBootstrapPaths.from_work_dir(root)
    if resume:
        prior = json.loads(live_state.root_path(paths).read_bytes())
        durable = load_bootstrap_run_state(paths.run_state_path)
        credit = durable.metadata[managed_sessions.KEY]
    with (
        pytest.MonkeyPatch.context() as patch,
        native_runtime(
            root, patch, backend=backend, resume=resume, terminated_roles=terminated
        ) as runtime,
    ):
        _, paths, growth, children, owner, advance = runtime
        if resume:
            with growth_receipt_ownership(paths):
                restored = live_state.read_owned(paths, growth.incarnation)
                state = live_state.scientific_state(restored)
                assert restored["deadline"] == prior["deadline"]
                assert restored["incarnation"] != prior["incarnation"]
                assert state.generation == durable.generation
                assert state.metadata[managed_sessions.KEY] == credit
            # Cold graph recovery cannot silently repair an uncertain native
            # session. The real managed writer fence must still refuse work.
            with pytest.raises(ValueError, match="active native session"):
                managed_sessions.require_managed_execution(paths, state)
            growth.fail(
                "Native fixture confirms uncertain managed credit refuses resume"
            )
            assert load_bootstrap_run_state(paths.run_state_path) == durable
            assert owner.runner.current_tree_size() == durable.tree_size_at_last_save
            assert list(
                (
                    live_state.root_path(paths).parent / "retained-recovery/authorities"
                ).glob("*.json")
            )
        else:
            assert advance()
            native_cut(runtime)
            durable_bytes = paths.run_state_path.read_bytes()
            assert advance()
            from chipiron.environments.morpion.bootstrap.record_archive import NAMESPACE

            records = {p: p.read_bytes() for p in (root / NAMESPACE).glob("*.json")}
            assert records
            child = children["dataset_worker"]
            terminated.add("dataset_worker")
            child.kill()
            child.wait(timeout=5)
            with pytest.raises((OSError, ValueError)):
                growth.boundary()
            failed = json.loads(live_state.root_path(paths).read_bytes())
            assert failed["phase"] == "FAILED"
            for role, worker in failed["workers"].items():
                with growth_receipt_ownership(paths), pytest.raises(ValueError):
                    live_state.admit_owned(
                        paths, growth.incarnation, role, worker["identity"], "forbidden"
                    )
            assert paths.run_state_path.read_bytes() == durable_bytes
            assert all(p.read_bytes() == content for p, content in records.items())


def test_actual_worker_death_fences_and_new_incarnation_restores(
    tmp_path: Path,
) -> None:
    """Native recovery loses post-cut progress, retains records and reuses no credit."""
    command = """
import sys
from pathlib import Path
from tests.environments.test_morpion_live_runtime import _failure_and_resume_fixture
_failure_and_resume_fixture(Path(sys.argv[1]),resume=sys.argv[2]=='resume')
"""
    for action in ("fail", "resume"):
        result = subprocess.run(
            [sys.executable, "-B", "-c", command, str(tmp_path / "live"), action],
            cwd=Path(__file__).resolve().parents[2],
            env={
                **os.environ,
                "PYTHONPATH": str(Path(chipiron.__file__).resolve().parents[1]),
            },
            capture_output=True,
            text=True,
            timeout=50,
        )
        assert result.returncode == 0, result.stdout[-2000:] + result.stderr[-4000:]


def test_deferred_dataset_preserves_source_before_learning_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Coalesced sources cost nothing; a retained older teacher stays exact."""
    from chipiron.environments.morpion.bootstrap import live_source

    with native_runtime(tmp_path / "gate", monkeypatch) as runtime:
        _, paths, growth, children, _, advance = runtime
        for number in range(9):
            assert growth.boundary() and advance()
            with growth_receipt_ownership(paths):
                state = live_state.scientific_state(
                    live_state.read_owned(paths, growth.incarnation)
                )
                pending = continuous_publication.load_frame(
                    paths, state
                ).state.pending_source
                assert pending is not None
                if number < 8:
                    assert (
                        live_source.input_reference(
                            paths, state, pending, "dataset_rows"
                        )
                        is None
                    )
        assert pending.generation < state.generation
        assert (
            live_source.input_reference(paths, state, pending, "dataset_rows")
            is not None
        )
        before_generation = state.generation
        assert _run(children["dataset_worker"])
        with growth_receipt_ownership(paths):
            after = live_state.scientific_state(
                live_state.read_owned(paths, growth.incarnation)
            )
            assert after.generation == before_generation
            assert live_source.record_at(after, pending.generation)["accepted_dataset"]
        native_cut(runtime, reason="pause")


def test_four_learning_rounds_retire_inputs_and_restore_checkpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Consumed preparations cannot exhaust slots or invalidate any accepted cut."""
    from chipiron.environments.morpion.bootstrap import prepared_dataset_storage

    pinned_state = None
    pinned: Path | None = None
    unpinned: Path | None = None
    with native_runtime(tmp_path / "live", monkeypatch) as runtime:
        args, paths, growth, children, owner, advance = runtime
        for round_number in range(1, 5):
            assert advance()
            assert _run(children["dataset_worker"])
            with growth_receipt_ownership(paths):
                state = live_state.scientific_state(
                    live_state.read_owned(paths, growth.incarnation)
                )
                entries = prepared_dataset_storage.entries(state)
                assert len(entries) == 1
                key = next(iter(entries))
                current = (
                    prepared_dataset_storage.directory(paths, key)
                    / ".rows.jsonl.shared-preparation-v1/entry/flat.pt"
                )
                if round_number == 1:
                    unpinned = current
                if round_number == 3:
                    assert unpinned is not None and not unpinned.exists()
                    assert pinned is not None and pinned.exists()
                    from chipiron.environments.morpion.bootstrap.worker_result_io import (
                        check_declared_closure,
                    )

                    assert pinned_state is not None
                    check_declared_closure(paths, pinned_state)
            # The current Ready remains rooted until Training and comparison finish.
            assert not _run(children["dataset_worker"])
            assert current.exists()
            assert _run(children["training_worker"])
            assert _run(children["reevaluation"])
            assert _run(children["training_worker"])
            assert advance()
            assert advance()
            with growth_receipt_ownership(paths):
                state = live_state.scientific_state(
                    live_state.read_owned(paths, growth.incarnation)
                )
                frame = continuous_publication.load_frame(paths, state)
                assert frame.state.last_accepted_round == round_number
                assert frame.state.incumbent_epoch >= 1
            if round_number == 2:
                native_cut(runtime)
                pinned = current
                pinned_state = load_bootstrap_run_state(paths.run_state_path)
                assert pinned.exists()
        # Rehashed retirement metadata cannot authorize skipping unrelated bytes.
        from chipiron.environments.morpion.bootstrap.continuous_contract import (
            Ref,
            Retirement,
        )
        from chipiron.environments.morpion.bootstrap.generation_publication_io import (
            GenerationPublicationError,
        )
        from chipiron.environments.morpion.bootstrap.live_recovery import (
            _retired_input_files,
        )

        retired = next(
            record
            for record in state.metadata[live_state.KEY]["sources"]
            if "continuous_retirement" in record
        )
        frame = continuous_publication.load_frame(paths, state)
        proof = continuous_publication.read_record(
            paths, Ref.from_metadata(retired["continuous_retirement"]), frame.context
        )
        assert isinstance(proof, ControlRecord) and isinstance(
            proof.payload, Retirement
        )
        forged = continuous_publication.put_record(
            paths,
            replace(
                proof, payload=replace(proof.payload, files=("bootstrap_config.json",))
            ),
        )
        bad_state = replace(
            state,
            metadata={
                **state.metadata,
                live_state.KEY: {
                    **state.metadata[live_state.KEY],
                    "sources": [
                        {**record, "continuous_retirement": forged.to_metadata()}
                        if record is retired
                        else record
                        for record in state.metadata[live_state.KEY]["sources"]
                    ],
                },
            },
        )
        with pytest.raises(GenerationPublicationError, match="outside its disposable"):
            _retired_input_files(paths, bad_state)
        assert owner.runner is not None
        expected_graph = fingerprint(owner.runner)
        expected_native = payload(owner.runner)
        parents = training_publication.latest_candidate_parents(
            paths, state, list(args.resolved_evaluators_config().evaluators)
        )
        native_cut(runtime, reason="pause")
        saved = load_bootstrap_run_state(paths.run_state_path)
        assert saved.metadata[TRANSACTION_KEY] == state.metadata[TRANSACTION_KEY]
        launcher = MorpionBootstrapLauncherArgs(
            args, pipeline_stage="growth", scientific=True, max_cycles=1
        )
        cold, cold_state, sources, models = initialize_live_growth(
            launcher, paths, saved
        )
        try:
            assert cold_state == saved
            assert fingerprint(cold) == expected_graph
            assert payload(cold) == expected_native
            assert (
                training_publication.latest_candidate_parents(
                    paths, saved, list(parents)
                )
                == parents
            )
        finally:
            cold.discard_uncommitted_runtime()
            models.close()
            sources.close()
