"""Compose native bounded shutdown, complete cuts and managed accounting.

Only time and participant dispatch are controlled: the monitor, cut preparation,
validation, authority publication and managed lifecycle are production callers.
This source regression is not an installed or full-size checkpoint-fit witness.
"""

import json
import os
import signal
import subprocess
import sys
import tempfile
import time
import traceback
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import psutil
import pytest
import torch

from chipiron.bootstrap.observation import CURRENT
from chipiron.environments.morpion.bootstrap import continual_operator as operator
from chipiron.environments.morpion.bootstrap import (
    continuous_publication,
    live_prediction_origins,
    live_recovery,
    live_state,
    managed_sessions,
    reevaluation_queue,
    training_publication,
)
from chipiron.environments.morpion.bootstrap.accepted_growth_runtime import (
    AcceptedGrowthRuntime,
)
from chipiron.environments.morpion.bootstrap.bootstrap_args import MorpionBootstrapArgs
from chipiron.environments.morpion.bootstrap.bootstrap_paths import (
    MorpionBootstrapPaths,
)
from chipiron.environments.morpion.bootstrap.config import load_bootstrap_config
from chipiron.environments.morpion.bootstrap.derived.provenance import atomic_json
from chipiron.environments.morpion.bootstrap.execution_profile import (
    bootstrap_execution,
)
from chipiron.environments.morpion.bootstrap.generation_publication_io import (
    artifact_digest,
    growth_receipt_ownership,
    growth_tree_ownership,
    object_digest,
    read_object,
)
from chipiron.environments.morpion.bootstrap.launcher import (
    MorpionBootstrapLauncherArgs,
    _scientific_args,
)
from chipiron.environments.morpion.bootstrap.live_growth import (
    initialize_live_growth,
    run_live_growth,
)
from chipiron.environments.morpion.bootstrap.live_worker import LiveWorker
from chipiron.environments.morpion.bootstrap.performance_trace import (
    PhaseTrace,
    observed_job,
)
from chipiron.environments.morpion.bootstrap.persistent_worker_state import (
    WorkerJobState,
    monitored_identity,
    read_process_identity,
)
from chipiron.environments.morpion.bootstrap.reevaluation_transaction import (
    TRANSACTION_KEY,
)
from chipiron.environments.morpion.bootstrap.run_state import load_bootstrap_run_state
from tests.environments import test_morpion_live_runtime as native_fixture
from tests.environments.morpion_fenced_dataset_helpers import local_leaderboard
from tests.environments.test_morpion_live_runtime import _prepare
from tests.environments.test_morpion_managed_sessions import controlled_close
from tests.environments.test_morpion_unique_node_budget import payload

_PARTICIPANTS = """import json,os,signal,subprocess,sys,time
from pathlib import Path
children=[]
stopping=False
def stop(*_):
 global stopping
 stopping=True
signal.signal(signal.SIGTERM,stop)
try:
 for _ in range(3):
  children.append(subprocess.Popen([sys.executable,'-I','-B','-c','import time;time.sleep(60)']))
 def identity(pid):
  fields=Path(f'/proc/{pid}/stat').read_text().rsplit(') ',1)[1].split()
  return {'pid':pid,'start_ticks':fields[19],'session':int(fields[3]),
   'monitor_pid':int(os.environ['MORPION_RESOURCE_MONITOR_PID']),
   'monitor_start_ticks':os.environ['MORPION_RESOURCE_MONITOR_START_TICKS'],
   'boot':Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
   'pid_namespace':os.readlink('/proc/self/ns/pid')}
 roles=json.loads(os.environ['TEST_CLOSURE_ROLES'])
 workers=dict(zip(roles,map(identity,[os.getpid(),*[p.pid for p in children]]),strict=True))
 ready=Path(os.environ['MORPION_WORK_DIR'],'participants.json')
 temporary=ready.with_suffix('.tmp')
 temporary.write_text(json.dumps(workers))
 temporary.replace(ready)
 while not stopping:time.sleep(.01)
finally:
 for child in children:
  if child.poll() is None:child.terminate()
 for child in children:child.wait(timeout=2)
"""


def _rendezvous(
    path: Path, stage: str, *, timeout_seconds: float = 15
) -> dict[str, Any]:
    """Wait for one explicit fixture message, never infer it from a later state."""
    end = time.monotonic() + timeout_seconds
    while time.monotonic() < end:
        if path.exists():
            value = read_object(path)
            if value["stage"] == "failed":
                message = f"Owner failed before {stage}: {json.dumps(value)}"
                raise AssertionError(message)
            if value["stage"] == stage:
                return value
        time.sleep(0.01)
    message = f"Missing bounded fixture rendezvous {stage}: {path}"
    raise AssertionError(message)


def test_learning_setup_failure_preserves_primary_diagnostic(tmp_path: Path) -> None:
    """Fail the existing rendezvous on the owner's explicit primary failure."""
    path = tmp_path / "cut-events.json"
    atomic_json(path, {"stage": "failed", "dataset_worker": "AdmissionDeferredError"})
    with pytest.raises(
        AssertionError, match=r"Owner failed before baseline.*AdmissionDeferredError"
    ):
        _rendezvous(path, "baseline")


def _learned_payload(
    paths: MorpionBootstrapPaths, state: Any, *, expected_rounds: int = 2
) -> dict[str, Any]:
    """Bind every accepted candidate, including losers and continued Adam state."""
    rounds = []
    previous = None
    steps = {}
    names = ["linear_a", "linear_b"]
    for record in training_publication._candidate_records(state):
        if training_publication.ACCEPTED not in record:
            continue
        accepted = record[training_publication.ACCEPTED]
        proposal = training_publication._proposal(paths, accepted)
        assert sorted(proposal["models"]) == names
        models = {}
        for name, reference in proposal["models"].items():
            parent = proposal["admission"]["parents"][name]
            assert (
                (parent is None)
                if previous is None
                else (parent["accepted_training"] == previous)
            )
            bundle = paths.work_dir / reference["path"]
            assert artifact_digest(bundle) == reference["sha256"]
            continuation = read_object(bundle / "morpion_manifest.json")["metadata"][
                "continuation"
            ]
            adam = torch.load(bundle / "optimizer.pt", weights_only=True)
            current = max(int(value["step"]) for value in adam["state"].values())
            assert continuation["starting_optimizer_step_count"] == steps.get(name, 0)
            assert continuation["final_optimizer_step_count"] == current
            assert current > steps.get(name, 0)
            steps[name] = current
            models[name] = {"reference": reference, "continuation": continuation}
        rounds.append({
            "accepted": accepted,
            "models": models,
            "status": proposal["status"],
        })
        previous = accepted
    frame = continuous_publication.load_frame(paths, state)
    assert len(rounds) == frame.state.last_accepted_round == expected_rounds
    assert frame.state.incumbent_epoch >= 1
    assert state.metadata[TRANSACTION_KEY]["accepted_cursor"] is not None
    return {
        "rounds": rounds,
        "candidate_heads": training_publication.latest_candidate_parents(
            paths, state, names
        ),
        "continuous_state": frame.state.to_metadata(),
        "reevaluation": state.metadata[TRANSACTION_KEY],
        "active_evaluator": state.active_evaluator_name,
    }


def _pending_ema_payload(paths: MorpionBootstrapPaths, state: Any) -> dict[str, Any]:
    """Authenticate one real, unconsumed packet without advancing its EMA cursor."""
    plan = reevaluation_queue.plan(paths, state)
    assert len(plan.chunks) == 1
    [chunk] = plan.chunks
    accepted = state.metadata[TRANSACTION_KEY]["accepted_cursor"]
    speculative = plan.transaction["accepted_cursor"]
    assert speculative["last_patch_id"] == chunk.patch.patch_id
    assert accepted != speculative
    assert accepted is None or accepted["last_patch_id"] != chunk.patch.patch_id
    assert len(chunk.patch.rows) == 2
    return {
        "id": chunk.patch.patch_id,
        "path": str(chunk.path.relative_to(paths.work_dir)),
        "sha256": chunk.sha256,
        "bytes": chunk.size,
        "rows": len(chunk.patch.rows),
        "envelope": chunk.patch.metadata[TRANSACTION_KEY],
        "accepted_cursor": accepted,
        "speculative_cursor": speculative,
        "reason": plan.reason,
    }


def _active_training_child() -> None:
    """Hold one real continued Adam update; reuse the native worker unchanged."""
    paths = MorpionBootstrapPaths.from_work_dir(Path(sys.argv[1]))
    root = paths.work_dir
    original = torch.optim.Adam.step

    def step(optimizer: Any, *args: Any, **kwargs: Any) -> Any:
        armed = (root / "training-gate.json").exists() and not (
            root / "training-held.json"
        ).exists()
        if armed:
            before_steps = max(int(v["step"]) for v in optimizer.state.values())
            parameters = [
                p for group in optimizer.param_groups for p in group["params"]
            ]
            before_weights = [p.detach().clone() for p in parameters]
        result = original(optimizer, *args, **kwargs)
        if armed:
            after_steps = max(int(v["step"]) for v in optimizer.state.values())
            assert before_steps > 0 and after_steps == before_steps + 1
            assert any(
                not torch.equal(before, after)
                for before, after in zip(before_weights, parameters, strict=True)
            )
            with growth_receipt_ownership(paths, wait=True):
                value = read_object(live_state.root_path(paths))
                value = live_state.read_owned(paths, value["incarnation"])
                worker = value["workers"]["training_worker"]
                assert worker["identity"] == monitored_identity()
                assert worker["job"] is not None and worker["parked"] is None
                state = live_state.scientific_state(value)
                frame = continuous_publication.load_frame(paths, state)
                assert frame.state.cohort is not None
                job = continuous_publication.read_record(
                    paths, frame.state.cohort, frame.context
                )
                continuous_publication.authenticate_job(paths, state, job)
                assert job.payload.stage == "TRAIN" and job.payload.round_number == 3
                ready = continuous_publication.read_record(
                    paths, job.payload.ready, frame.context
                )
                attempt = training_publication._directory(
                    paths, worker["job"], private=True
                )
                admission = read_object(attempt / "admission.json")
                assert (
                    admission["continuous_admission"]
                    == frame.state.cohort.to_metadata()
                )
                claim = paths.pipeline_training_claim_path_for_generation(
                    job.payload.source.generation
                )
                held = {
                    "stage": "optimizer-step",
                    "worker": worker,
                    "cohort": frame.state.cohort.to_metadata(),
                    "job": job.to_metadata(),
                    "ready": ready.to_metadata(),
                    "claim": str(claim.relative_to(root)),
                    "claim_sha256": object_digest(read_object(claim)),
                    "attempt": str(attempt.relative_to(root)),
                    "admission_sha256": object_digest(admission),
                    "before_steps": before_steps,
                    "after_steps": after_steps,
                }
            atomic_json(root / "training-held.json", held)
            _rendezvous(root / "training-release.json", "continue")
        return result

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(torch.optim.Adam, "step", step)
        exec(native_fixture._CHILD, {"__name__": "__main__"})


@observed_job("closure_fixture_growth")
def _overlap_owner() -> None:
    """Be the actual registered Growth process and hold its real cut ownership."""
    root = Path(os.environ["MORPION_WORK_DIR"])
    paths = MorpionBootstrapPaths.from_work_dir(root)
    control, events = root / "cut-control.json", root / "cut-events.json"
    mode = os.environ["TEST_CLOSURE_MODE"]
    children = []
    cuts = []
    counts = {"verified": 0, "published": 0}
    preparation_steps = int(os.environ["TEST_CLOSURE_PREPARATION_STEPS"])
    learning_rounds = int(os.environ["TEST_CLOSURE_LEARNING_ROUNDS"])
    active_training = os.environ.get("TEST_CLOSURE_ACTIVE_TRAINING") == "1"
    prepared_owner = (
        AcceptedGrowthRuntime() if preparation_steps or learning_rounds else None
    )
    role_children = {}
    learned_payload = None
    baseline_published = False

    def stopped(*_: Any) -> None:
        if mode == "periodic_forced":
            # Reap participants, but keep the owner in SAVING until native KILL.
            # No orphan zombie or duplicate shutdown implementation is hidden.
            for child in children:
                child.terminate()
            for child in children:
                child.wait(timeout=2)
            atomic_json(root / "forced-ready.json", {"stage": "reaped"})
            return
        raise SystemExit(143)

    signal.signal(signal.SIGTERM, stopped)
    with pytest.MonkeyPatch.context() as patch, ExitStack() as lifetime:
        patch.setattr(
            live_state,
            "time",
            SimpleNamespace(monotonic=lambda: read_object(control)["clock"]),
        )
        base = MorpionBootstrapArgs(
            root,
            training_device="cpu",
            execution_profile="strict_math",
            torch_intra_op_threads=1,
            torch_inter_op_threads=1,
        )
        lifetime.enter_context(bootstrap_execution(base, process_start=True))
        args = _scientific_args(
            base, load_bootstrap_config(paths.bootstrap_config_path)
        )
        launcher = MorpionBootstrapLauncherArgs(
            args, pipeline_stage="growth", scientific=True, max_cycles=1
        )
        try:
            own = monitored_identity()
            workers = {"growth": own}
            for role in sorted(live_state.ROLES - {"growth"}):
                if learning_rounds:
                    log = lifetime.enter_context((root / f"{role}.log").open("w"))
                    child = subprocess.Popen(
                        [
                            sys.executable,
                            "-B",
                            "-c",
                            (
                                "from tests.environments.test_morpion_live_final_accounting "
                                "import _active_training_child;_active_training_child()"
                                if active_training and role == "training_worker"
                                else native_fixture._CHILD
                            ),
                            str(root),
                            role,
                            "live",
                            "2",
                        ],
                        stdin=subprocess.PIPE,
                        stdout=subprocess.PIPE,
                        stderr=log,
                        text=True,
                    )
                    role_children[role] = child
                else:
                    child = subprocess.Popen(
                        [
                            sys.executable,
                            "-I",
                            "-B",
                            "-c",
                            "import time;time.sleep(60)",
                        ],
                    )
                children.append(child)
                identity = read_process_identity(child.pid)
                assert identity is not None
                workers[role] = {
                    **own,
                    "pid": child.pid,
                    "session": identity[1],
                    "start_ticks": identity[2],
                }
            for role, child in role_children.items():
                ready = native_fixture._reply(child)
                assert ready["identity"] == workers[role]
            with growth_tree_ownership(paths), growth_receipt_ownership(paths):
                runner, state, sources, models = initialize_live_growth(
                    launcher, paths, load_bootstrap_run_state(paths.run_state_path)
                )
                lifetime.callback(sources.close)
                lifetime.callback(models.close)
                if prepared_owner is None:
                    lifetime.callback(runner.discard_uncommitted_runtime)
                else:
                    lifetime.callback(prepared_owner.close)
                tracker = runner.prediction_origins()
                assert tracker is not None
                value = live_state.create_owned(
                    paths,
                    state,
                    workers,
                    deadline=float(os.environ["MORPION_LIVE_DEADLINE"]),
                    last_cut_started=read_object(control)["clock"],
                    max_loss_seconds=3600,
                    reserve_seconds=1200,
                )
                incarnation = value["incarnation"]
                if prepared_owner is not None:
                    prepared_owner.adopt_live_owned(
                        paths,
                        runner,
                        live_state.scientific_state(value),
                        incarnation=incarnation,
                        worker_identity=own,
                        revision=value["revision"],
                        source_pins=sources,
                        model_pins=models,
                    )

            if learning_rounds:
                torch.manual_seed(1729)
                assert prepared_owner is not None
                growth = LiveWorker(launcher, paths, prepared_owner)
                assert growth.boundary() and growth.incarnation == incarnation
                status = WorkerJobState(root, "growth")
                lifetime.callback(status.close)
                for role, child in role_children.items():

                    def prepare_input(role: str = role) -> bool:
                        with growth_receipt_ownership(paths):
                            value = live_state.read_owned(paths, incarnation)
                            needed = value["workers"][role]["input_request"] is not None
                        if needed:
                            assert growth.boundary()
                        return needed

                    native_fixture._INPUT_PREPARERS[child.pid] = prepare_input
                    lifetime.callback(native_fixture._INPUT_PREPARERS.pop, child.pid)

                def advance() -> bool:
                    status.update("running", job_started_monotonic_s=time.monotonic())
                    progressed = growth.dispatch(launcher)
                    status.update("idle")
                    return progressed

                runtime = (args, paths, growth, role_children, prepared_owner, advance)
                for number in range(1, learning_rounds + 1):
                    native_fixture.native_interactions(runtime, round_number=number)
                if os.environ.get("TEST_CLOSURE_PENDING_EMA") == "1":
                    # Admit the next source through ordinary Growth, then let the
                    # actual Reevaluation worker publish its two-row proposal.
                    # No Growth dispatch consumes this packet before shutdown.
                    assert advance()
                    assert native_fixture._run(role_children["reevaluation"])
                assert prepared_owner.runner is runner
                assert tracker.live_applications
                with growth_receipt_ownership(paths):
                    state = live_state.scientific_state(
                        live_state.read_owned(paths, incarnation)
                    )
                    learned_payload = _learned_payload(paths, state)
                    if os.environ.get("TEST_CLOSURE_PENDING_EMA") == "1":
                        atomic_json(
                            root / "pending-ema.json",
                            _pending_ema_payload(paths, state),
                        )
                atomic_json(root / "learned.json", learned_payload)
            elif prepared_owner is not None:
                assert run_live_growth(
                    launcher, paths, incarnation, own, prepared_owner
                )
                # The batch target stops between complete expansions, not inside one.
                assert runner.current_tree_size() == 319
            native_payload = object_digest(payload(runner))
            nodes = runner.current_tree_size()

            def report(stage: str) -> None:
                value = read_object(live_state.root_path(paths))
                if stage == "final_done":
                    # Preserve finished cut phases before native shutdown can interrupt
                    # observer teardown; this snapshot never certifies process closure.
                    collector = CURRENT.get()
                    if isinstance(collector, PhaseTrace):
                        collector.persist("incomplete")
                atomic_json(
                    events,
                    {
                        "stage": stage,
                        "workers": workers,
                        "cuts": cuts,
                        "barrier": value["barrier"],
                        "phase": value["phase"],
                        "incarnation": incarnation,
                        "native_payload": native_payload,
                        "learning_rounds": learning_rounds,
                        "nodes": nodes,
                        "module": operator.__file__,
                        "owner_pid": os.getpid(),
                        "cut_counts": dict(counts),
                    },
                )

            original_save = live_state.save_bootstrap_run_state

            def save(*args: Any, **kwargs: Any) -> None:
                original_save(*args, **kwargs)
                counts["published"] += 1

            patch.setattr(live_state, "save_bootstrap_run_state", save)
            original_pause = managed_sessions.pending_pause

            def pause(*args: Any, **kwargs: Any) -> Any:
                result = original_pause(*args, **kwargs)
                if mode == "periodic_late_pause" and len(cuts) == 2:
                    assert result is None
                    report("pre_depark")
                    _rendezvous(control, "late-pause")
                return result

            patch.setattr(managed_sessions, "pending_pause", pause)

            def prepare(frozen: Any) -> Any:
                prepared = live_recovery.prepare_runtime_cut(
                    paths, frozen, runner, tracker
                )
                cuts.append(prepared.latest_runtime_checkpoint_path)
                return prepared

            def commit(*, held: bool = False) -> None:
                def verify(prepared: Any) -> None:
                    if held:
                        report("saving")
                        _rendezvous(control, "release")
                    live_recovery.validate_runtime_cut(paths, prepared, runner, tracker)
                    counts["verified"] += 1

                for child in role_children.values():
                    assert native_fixture._run(child, "park")
                with growth_tree_ownership(paths), growth_receipt_ownership(paths):
                    value = live_state.read_owned(paths, incarnation)
                    for role, identity in workers.items():
                        if value["workers"][role]["parked"] is None:
                            live_state.park_owned(
                                paths,
                                incarnation,
                                role,
                                identity,
                                value["barrier"]["id"],
                            )
                    saved = live_state.commit_cut_owned(
                        paths, incarnation, workers["growth"], prepare, verify
                    )
                    checkpoint = root / saved.latest_runtime_checkpoint_path
                    live_prediction_origins.accept_checkpoint_binding(
                        tracker,
                        checkpoint,
                        read_object(checkpoint.parent / live_recovery.ORIGINS)[
                            "origins"
                        ],
                    )
                    assert object_digest(payload(runner)) == native_payload
                    if learned_payload is not None:
                        assert (
                            _learned_payload(
                                paths,
                                saved,
                                expected_rounds=len(learned_payload["rounds"]),
                            )
                            == learned_payload
                        )
                    if (root / "pending-ema.json").exists():
                        pending = read_object(root / "pending-ema.json")
                        assert _pending_ema_payload(paths, saved) == pending
                        assert all(
                            item["application"]["patch_id"] != pending["id"]
                            for item in tracker.live_applications.values()
                        )
                    if prepared_owner is not None:
                        current = live_state.read_owned(paths, incarnation)
                        if current["phase"] == "PAUSED":
                            prepared_owner.release_live_owned(
                                paths, runner, saved, revision=current["revision"]
                            )
                        else:
                            prepared_owner.accept_live_cut_owned(
                                paths, runner, saved, revision=current["revision"]
                            )

            with growth_receipt_ownership(paths):
                live_state.request_barrier_owned(paths, incarnation, reason="periodic")
            commit()
            report("baseline")
            baseline_published = True
            _rendezvous(control, "periodic")
            if active_training:
                assert native_fixture._run(role_children["dataset_worker"])
                atomic_json(root / "training-gate.json", {"stage": "armed"})
                training_child = role_children["training_worker"]
                assert training_child.stdin is not None
                training_child.stdin.write("run\n")
                training_child.stdin.flush()
                _rendezvous(root / "training-held.json", "optimizer-step")
            with growth_receipt_ownership(paths):
                value = live_state.request_barrier_owned(
                    paths, incarnation, reason="periodic"
                )
                for role, identity in workers.items():
                    if role in role_children:
                        continue
                    if mode == "periodic_draining" and role == "growth":
                        continue
                    live_state.park_owned(
                        paths, incarnation, role, identity, value["barrier"]["id"]
                    )
            if active_training or mode in {"periodic_draining", "periodic_frozen"}:
                report("convertible")
                _rendezvous(control, "final")
                if active_training:
                    assert native_fixture._reply(training_child)["result"]
                    held = read_object(root / "training-held.json")
                    with growth_receipt_ownership(paths):
                        current = live_state.read_owned(paths, incarnation)
                        assert current["workers"]["training_worker"]["job"] is None
                        state = live_state.scientific_state(current)
                        learned_payload = _learned_payload(
                            paths, state, expected_rounds=3
                        )
                        assert learned_payload["continuous_state"]["cohort"] is None
                        assert (
                            sum(
                                row["accepted"]["attempt_id"] == held["worker"]["job"]
                                for row in learned_payload["rounds"]
                            )
                            == 1
                        )
                        assert not (root / held["claim"]).exists()
                    atomic_json(root / "learned.json", learned_payload)
                commit()
            else:
                commit(held=True)
                if mode == "periodic_saving":
                    value = live_state.read_owned(paths, incarnation)
                    assert value["phase"] == "PAUSED"
                    assert all(
                        w["parked"] is not None for w in value["workers"].values()
                    )
                else:
                    report("periodic_done")
                    _rendezvous(control, "final")
                    commit()
            report("final_done")
            # Only the actual monitor terminates this registered owner.
            _rendezvous(control, "never-dispatch-again")
        except BaseException as error:
            if not baseline_published:
                try:
                    diagnostic = {
                        "stage": "failed",
                        "owner": "".join(traceback.format_exception(error, limit=8))[
                            -4096:
                        ],
                    }
                    for role in role_children:
                        with (root / f"{role}.log").open("rb") as stream:
                            stream.seek(
                                max(0, os.fstat(stream.fileno()).st_size - 4096)
                            )
                            diagnostic[role] = stream.read().decode(errors="replace")
                    atomic_json(events, diagnostic)
                except Exception as diagnostic_error:
                    error.add_note(f"Setup diagnostic unavailable: {diagnostic_error}")
            raise
        finally:
            for child in children:
                if child.poll() is None:
                    child.terminate()
            for child in children:
                child.wait(timeout=2)


@observed_job("closure_fixture_cold")
def _cold_restore(root: Path) -> None:
    """Independently restore actual native science, then require original credit."""
    result = read_object(root / "result.json")
    paths = MorpionBootstrapPaths.from_work_dir(root)
    config = load_bootstrap_config(paths.bootstrap_config_path)
    original = paths.run_state_path.read_bytes()
    seen = []
    with pytest.MonkeyPatch.context() as patch, ExitStack() as lifetime:
        patch.setenv("CHIPIRON_SHARED_PREPARATION", "1")
        patch.setenv("CHIPIRON_CANDIDATE_WORKERS", "1")
        patch.delenv("CHIPIRON_SHARED_PREPARATION_REUSE", raising=False)
        patch.setattr(
            managed_sessions, "time", SimpleNamespace(monotonic=lambda: result["clock"])
        )
        base = MorpionBootstrapArgs(
            root,
            training_device="cpu",
            execution_profile="strict_math",
            torch_intra_op_threads=1,
            torch_inter_op_threads=1,
        )
        lifetime.enter_context(bootstrap_execution(base, process_start=True))
        launcher = MorpionBootstrapLauncherArgs(
            _scientific_args(base, config),
            pipeline_stage="growth",
            scientific=True,
            max_cycles=1,
        )

        def scientific(state: Any) -> None:
            runner, restored, sources, models = initialize_live_growth(
                launcher, paths, state
            )
            lifetime.callback(sources.close)
            lifetime.callback(models.close)
            lifetime.callback(runner.discard_uncommitted_runtime)
            assert restored == state
            assert object_digest(payload(runner)) == result["native_payload"]
            if result["learning_rounds"]:
                learned = read_object(root / "learned.json")
                assert learned == _learned_payload(
                    paths, restored, expected_rounds=len(learned["rounds"])
                )
            if (root / "pending-ema.json").exists():
                pending = read_object(root / "pending-ema.json")
                assert _pending_ema_payload(paths, restored) == pending
                tracker = runner.prediction_origins()
                assert tracker is not None
                assert all(
                    item["application"]["patch_id"] != pending["id"]
                    for item in tracker.live_applications.values()
                )
                atomic_json(root / "pending-cold.json", pending)
            seen.append(state.latest_runtime_checkpoint_path)

        with growth_tree_ownership(paths), growth_receipt_ownership(paths):
            if result["mode"] in {"periodic_cutoff", "periodic_forced"}:
                with pytest.raises(
                    ValueError, match="proven original remaining credit"
                ):
                    managed_sessions.load_recovery_owned(
                        paths, config, validate_scientific=scientific
                    )
                remaining = None
            else:
                state, remaining = managed_sessions.load_recovery_owned(
                    paths, config, validate_scientific=scientific
                )
                assert (
                    remaining
                    == 36000 - state.metadata[managed_sessions.KEY]["consumed_seconds"]
                )
        assert len(seen) == 1 and paths.run_state_path.read_bytes() == original
        atomic_json(
            root / "cold.json",
            {
                "pid": os.getpid(),
                "module": operator.__file__,
                "remaining": remaining,
                "selected": seen[0],
            },
        )


@observed_job("closure_fixture_monitor")
def _composed_monitor(
    root: Path, mode: str, preparation_steps: int = 0, learning_rounds: int = 0
) -> None:
    """Run in a separate owner process so final inspection proves quiescence."""
    with pytest.MonkeyPatch.context() as monkeypatch, ExitStack() as lifetime:
        local_leaderboard(monkeypatch, root.parent)
        monkeypatch.setenv("CHIPIRON_SHARED_PREPARATION", "1")
        monkeypatch.delenv("CHIPIRON_SHARED_PREPARATION_REUSE", raising=False)
        monkeypatch.setenv("CHIPIRON_CANDIDATE_WORKERS", "1")
        lifetime.enter_context(
            bootstrap_execution(
                MorpionBootstrapArgs(
                    root,
                    training_device="cpu",
                    execution_profile="strict_math",
                    torch_intra_op_threads=1,
                    torch_inter_op_threads=1,
                ),
                process_start=True,
            )
        )
        args, paths = _prepare(
            root,
            seconds=36000,
            checkpoint_reserve_seconds=1200,
            growth_steps=preparation_steps or 1,
            growth_batch_new_nodes=256 if preparation_steps else None,
            # Keep the existing logical 1024/256 MiB admission envelope. Shared
            # preparation reserves headroom/chunks, not that many actual bytes;
            # the qualification wrapper separately bounds retained physical files.
        )
        # Reuse the small accounting fixture solely for prior, already-closed credit.
        # The session under test must produce its own native monitor receipts.
        controlled_close(paths, early=True)
        prior = load_bootstrap_run_state(paths.run_state_path).metadata[
            managed_sessions.KEY
        ]
        consumed = prior["consumed_seconds"]
        assert consumed == 1.25
        clock = [time.monotonic()]
        origin = clock[0]
        monitor = root / "resource_monitor"
        monkeypatch.setenv("MORPION_FINAL_PAUSE_CHARGED_SECONDS", "34740")
        monkeypatch.setenv(
            "TEST_CLOSURE_ROLES",
            json.dumps(["growth", *sorted(live_state.ROLES - {"growth"})]),
        )
        script = root / "supervisor.sh"
        overlap = mode.startswith("periodic_")
        active_training = os.environ.get("TEST_CLOSURE_ACTIVE_TRAINING") == "1"
        failed = mode in {"verify_interrupted", "periodic_cutoff", "periodic_forced"}
        monkeypatch.setenv("TEST_CLOSURE_MODE", mode)
        monkeypatch.setenv("TEST_CLOSURE_PREPARATION_STEPS", str(preparation_steps))
        monkeypatch.setenv("TEST_CLOSURE_LEARNING_ROUNDS", str(learning_rounds))
        script.write_text(
            '#!/bin/bash\nexec "$PYTHON_BIN" -I -B -c '
            "'" + _PARTICIPANTS.replace("'", "'\"'\"'") + "'\n"
        )
        if overlap:
            script.write_text(
                '#!/bin/bash\nexec "$PYTHON_BIN" -B -c '
                "'from tests.environments.test_morpion_live_final_accounting "
                "import _overlap_owner;_overlap_owner()'\n"
            )
        handles = []
        waits = []
        cuts = []
        workers = {}
        incarnation = ""
        runner = None
        tracker = None
        last_positive = b""
        final_attempted = False
        interrupted = False
        periodic_released = False
        overlap_barrier = {}
        native_payload = None
        cut_counts = None
        nodes = 1

        def command(stage: str) -> None:
            atomic_json(root / "cut-control.json", {"stage": stage, "clock": clock[0]})

        def verify(prepared: Any) -> None:
            if final_attempted and mode == "verify_interrupted":
                raise SystemExit(143)
            assert runner is not None and tracker is not None
            live_recovery.validate_runtime_cut(paths, prepared, runner, tracker)

        def cut() -> None:
            assert runner is not None and tracker is not None

            def prepare(frozen: Any) -> Any:
                prepared = live_recovery.prepare_runtime_cut(
                    paths, frozen, runner, tracker
                )
                cuts.append(prepared.latest_runtime_checkpoint_path)
                return prepared

            with growth_tree_ownership(paths), growth_receipt_ownership(paths):
                value = live_state.read_owned(paths, incarnation)
                for role, identity in workers.items():
                    live_state.park_owned(
                        paths, incarnation, role, identity, value["barrier"]["id"]
                    )
                saved = live_state.commit_cut_owned(
                    paths, incarnation, workers["growth"], prepare, verify
                )
                assert saved.latest_runtime_checkpoint_path is not None
                checkpoint = root / saved.latest_runtime_checkpoint_path
                live_prediction_origins.accept_checkpoint_binding(
                    tracker,
                    checkpoint,
                    read_object(checkpoint.parent / live_recovery.ORIGINS)["origins"],
                )

        original_popen = subprocess.Popen

        def launch(*arguments: Any, **kwargs: Any) -> Any:
            nonlocal runner, tracker, workers, incarnation, last_positive
            nonlocal cuts, overlap_barrier, native_payload, cut_counts
            nonlocal nodes
            environment = kwargs["env"]
            assert float(environment["MORPION_LIVE_DEADLINE"]) == (
                origin + 35940 - consumed
            )
            assert float(environment["MORPION_CLUSTER_ABSOLUTE_DEADLINE"]) == (
                origin + 36000 - consumed
            )
            if overlap:
                clock[0] = origin + 33000 - consumed
                command("initialize")
            handle = original_popen(*arguments, **kwargs)
            handles.append(handle)
            if overlap:
                baseline = _rendezvous(
                    root / "cut-events.json",
                    "baseline",
                    timeout_seconds=60 if learning_rounds else 15,
                )
                workers = baseline["workers"]
                incarnation = baseline["incarnation"]
                cuts = baseline["cuts"]
                cut_counts = baseline["cut_counts"]
                native_payload = baseline["native_payload"]
                nodes = baseline["nodes"]
                assert baseline["module"] == operator.__file__
                assert workers["growth"]["pid"] == baseline["owner_pid"] != os.getpid()
                last_positive = paths.run_state_path.read_bytes()
                clock[0] = origin + 34739 - consumed
                command("periodic")
                message = _rendezvous(
                    root / "cut-events.json",
                    "convertible"
                    if active_training
                    or mode in {"periodic_draining", "periodic_frozen"}
                    else "saving",
                )
                overlap_barrier = message["barrier"]
                assert message["phase"] == (
                    "DRAINING"
                    if active_training
                    else {
                        "periodic_draining": "DRAINING",
                        "periodic_frozen": "FROZEN",
                        "periodic_saving": "SAVING",
                        "periodic_cutoff": "SAVING",
                        "periodic_forced": "SAVING",
                        "periodic_late_pause": "SAVING",
                    }[mode]
                )
                cuts = message["cuts"]
                if mode == "periodic_late_pause":
                    command("release")
                    _rendezvous(root / "cut-events.json", "pre_depark")
            else:
                initialize(handle, kwargs["env"])
            original_wait = handle.wait

            def wait(timeout: float | None = None) -> int:
                if timeout is not None:
                    waits.append(timeout)
                    assert clock[0] + timeout <= origin + 36000 - consumed
                    if (
                        mode == "periodic_forced"
                        and timeout > 5
                        and handle.poll() is None
                    ):
                        _rendezvous(root / "forced-ready.json", "reaped")
                        clock[0] += timeout
                        raise subprocess.TimeoutExpired(handle.args, timeout)
                result = original_wait(
                    timeout=2 if timeout is None else min(2, timeout)
                )
                clock[0] += 0.1
                return result

            monkeypatch.setattr(handle, "wait", wait)
            return handle

        def initialize(handle: Any, environment: dict[str, str]) -> None:
            nonlocal runner, tracker, workers, incarnation, last_positive
            ready = root / "participants.json"
            deadline = time.monotonic() + 5
            while not ready.exists():
                assert time.monotonic() < deadline and handle.poll() is None
                time.sleep(0.01)
            workers = read_object(ready)
            # Place the last periodic cut inside its original maximum-loss window
            # before jumping to the final pause. An overdue cut must still refuse.
            clock[0] = origin + 33000 - consumed
            for name, value in environment.items():
                if name.startswith("MORPION_") or name in {"TMPDIR", "SQLITE_TMPDIR"}:
                    monkeypatch.setenv(name, value)
            # The fixture executes Growth in this process; mirror the existing
            # bind_monitored_storage helper after adopting the monitor's routing.
            monkeypatch.setattr(tempfile, "tempdir", environment["TMPDIR"])
            launcher = MorpionBootstrapLauncherArgs(
                args, pipeline_stage="growth", scientific=True, max_cycles=1
            )
            with growth_tree_ownership(paths), growth_receipt_ownership(paths):
                runner, state, sources, models = initialize_live_growth(
                    launcher, paths, load_bootstrap_run_state(paths.run_state_path)
                )
                lifetime.callback(sources.close)
                lifetime.callback(models.close)
                lifetime.callback(runner.discard_uncommitted_runtime)
                tracker = runner.prediction_origins()
                assert tracker is not None
                value = live_state.create_owned(
                    paths,
                    state,
                    workers,
                    deadline=origin + 35940 - consumed,
                    last_cut_started=clock[0],
                    max_loss_seconds=3600,
                    reserve_seconds=1200,
                )
                incarnation = value["incarnation"]
                live_state.request_barrier_owned(paths, incarnation, reason="periodic")
            cut()
            last_positive = paths.run_state_path.read_bytes()
            assert len(cuts) == 1
            clock[0] = origin + 34739 - consumed

        def advance(_: float) -> None:
            nonlocal final_attempted, interrupted
            nonlocal periodic_released, cuts, cut_counts
            value = read_object(live_state.root_path(paths))
            if overlap:
                if clock[0] < origin + 34740 - consumed:
                    clock[0] = origin + 34740 - consumed
                    command("pause-due")
                elif not final_attempted:
                    if value["phase"] == "SAVING":
                        assert value["barrier"] == overlap_barrier
                        assert (paths.run_state_path.read_bytes() == last_positive) == (
                            mode != "periodic_late_pause"
                        )
                        usage = read_object(monitor / "usage.json")
                        assert (
                            managed_sessions.pending_pause(
                                paths, usage["managed_session"]
                            )
                            is not None
                        )
                        if (root / "pending-ema.json").exists():
                            pending = read_object(root / "pending-ema.json")
                            assert (
                                _pending_ema_payload(
                                    paths, live_state.scientific_state(value)
                                )
                                == pending
                            )
                            atomic_json(root / "pending-at-pause.json", pending)
                        if mode in {"periodic_cutoff", "periodic_forced"}:
                            final_attempted = interrupted = True
                            clock[0] = origin + 35940 - consumed
                            command("cutoff")
                        else:
                            command(
                                "late-pause"
                                if mode == "periodic_late_pause"
                                else "release"
                            )
                            message = _rendezvous(
                                root / "cut-events.json",
                                "final_done"
                                if mode == "periodic_saving"
                                else "periodic_done",
                            )
                            if mode == "periodic_saving":
                                assert message["phase"] == "PAUSED"
                                assert message["barrier"] == {
                                    **overlap_barrier,
                                    "reason": "pause",
                                }
                                cuts, cut_counts = (
                                    message["cuts"],
                                    message["cut_counts"],
                                )
                                final_attempted = True
                                clock[0] = origin + 34741 - consumed
                                command("closed")
                                return
                            assert (
                                message["phase"] == "RUNNING"
                                and message["barrier"] is None
                            )
                            assert paths.run_state_path.read_bytes() != last_positive
                            cuts = message["cuts"]
                            periodic_released = True
                    else:
                        assert value["barrier"]["reason"] == "pause"
                        if not periodic_released:
                            for key in ("id", "requested", "deadline"):
                                assert value["barrier"][key] == overlap_barrier[key]
                        else:
                            assert value["barrier"]["id"] != overlap_barrier["id"]
                        if active_training:
                            assert value["phase"] == "DRAINING"
                            held = read_object(root / "training-held.json")
                            worker = value["workers"]["training_worker"]
                            assert worker == held["worker"]
                            assert worker["identity"] == workers["training_worker"]
                            state = live_state.scientific_state(value)
                            frame = continuous_publication.load_frame(paths, state)
                            assert frame.state.cohort.to_metadata() == held["cohort"]
                            assert frame.state.last_accepted_round == 2
                            assert paths.run_state_path.read_bytes() == last_positive
                            assert (
                                object_digest(read_object(root / held["claim"]))
                                == held["claim_sha256"]
                            )
                            assert (
                                object_digest(
                                    read_object(
                                        root / held["attempt"] / "admission.json"
                                    )
                                )
                                == held["admission_sha256"]
                            )
                            pending = read_object(root / "pending-ema.json")
                            assert _pending_ema_payload(paths, state) == pending
                            atomic_json(root / "pending-at-pause.json", pending)
                            atomic_json(root / "training-at-pause.json", held)
                            if mode == "periodic_cutoff":
                                final_attempted = interrupted = True
                                clock[0] = origin + 35940 - consumed
                                command("cutoff")
                                return
                            atomic_json(
                                root / "training-release.json", {"stage": "continue"}
                            )
                        command("final")
                        message = _rendezvous(root / "cut-events.json", "final_done")
                        cuts, cut_counts = message["cuts"], message["cut_counts"]
                        final_attempted = True
                        clock[0] = origin + 34741 - consumed
                        command("closed")
                else:
                    time.sleep(0.01)
                    clock[0] += 0.01
                return
            if value["barrier"] is None:
                clock[0] = origin + 34740 - consumed
            elif not final_attempted:
                assert value["barrier"]["reason"] == "pause"
                assert value["barrier"]["deadline"] == origin + 35940 - consumed
                final_attempted = True
                if failed:
                    with pytest.raises(SystemExit) as failure:
                        cut()
                    assert failure.value.code == 143
                    interrupted = True
                    assert paths.run_state_path.read_bytes() == last_positive
                else:
                    cut()
                clock[0] = origin + (35940 if interrupted else 34741) - consumed
            else:
                time.sleep(0.01)
                clock[0] += 0.01

        fake_time = SimpleNamespace(
            monotonic=lambda: clock[0],
            sleep=advance,
            time_ns=time.time_ns,
            clock_gettime=time.clock_gettime,
            CLOCK_BOOTTIME=time.CLOCK_BOOTTIME,
        )
        monkeypatch.setattr(operator, "time", fake_time)
        monkeypatch.setattr(live_state, "time", fake_time)
        monkeypatch.setattr(managed_sessions, "time", fake_time)
        monkeypatch.setattr(operator.subprocess, "Popen", launch)
        try:
            with ExitStack() as resources:
                assert args.continual_learning is not None
                if failed:
                    with pytest.raises(
                        ValueError, match="Persistent worker group failed"
                    ) as failure:
                        operator._run_monitored(
                            paths,
                            script,
                            args.continual_learning,
                            monitor,
                            psutil,
                            resources,
                            managed_ceiling=36000,
                        )
                    assert not getattr(failure.value, "__notes__", ()), str(
                        failure.value.__notes__
                    )
                else:
                    operator._run_monitored(
                        paths,
                        script,
                        args.continual_learning,
                        monitor,
                        psutil,
                        resources,
                        managed_ceiling=36000,
                    )
        finally:
            for handle in handles:
                if handle.poll() is None:
                    os.killpg(handle.pid, signal.SIGKILL)
                    handle.wait(timeout=2)
        assert (
            final_attempted
            and len(cuts)
            == (
                1
                if active_training and interrupted
                else 3
                if mode == "periodic_late_pause"
                else 2
            )
            and waits
        )
        assert len(cuts) == len(set(cuts))
        state = load_bootstrap_run_state(paths.run_state_path)
        assert state.tree_size_at_last_save == nodes
        assert state.latest_runtime_checkpoint_path == cuts[0 if interrupted else -1]
        if interrupted:
            assert paths.run_state_path.read_bytes() == last_positive
        assert read_object(live_state.root_path(paths))["phase"] == (
            "SAVING"
            if mode == "periodic_forced"
            else "FAILED"
            if interrupted
            else "PAUSED"
        )
        assert all(
            not psutil.pid_exists(identity["pid"]) for identity in workers.values()
        )
        (root / "result.json").write_text(
            json.dumps({
                "clock": clock[0],
                "origin": origin,
                "consumed": consumed,
                "prior_sessions": prior["sessions"],
                "cuts": cuts,
                "workers": workers,
                "mode": mode,
                "native_payload": native_payload,
                "nodes": nodes,
                "preparation_steps": preparation_steps,
                "learning_rounds": learning_rounds,
                "active_training": active_training,
                "cut_counts": cut_counts,
                "monitor_pid": os.getpid(),
                "module": operator.__file__,
            })
        )


def test_pending_ema_survives_final_pause_and_independent_cold_restore(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Final closure preserves exactly one unconsumed, genuinely inferred packet."""
    monkeypatch.setenv("TEST_CLOSURE_PENDING_EMA", "1")
    test_final_cut_native_receipt_and_managed_close(
        tmp_path, monkeypatch, "periodic_saving", 0, 2
    )
    root = tmp_path / "work"
    pending = read_object(root / "pending-ema.json")
    assert read_object(root / "pending-at-pause.json") == pending
    assert read_object(root / "pending-cold.json") == pending
    state = load_bootstrap_run_state(
        MorpionBootstrapPaths.from_work_dir(root).run_state_path
    )
    assert (
        _pending_ema_payload(MorpionBootstrapPaths.from_work_dir(root), state)
        == pending
    )


@pytest.mark.parametrize(
    "finish", [True, False], ids=["finish-before-deadline", "held-to-cutoff"]
)
def test_final_pause_with_admitted_training(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, finish: bool
) -> None:
    """Drain a genuinely computing cohort or fence it at the original cutoff."""
    monkeypatch.setenv("TEST_CLOSURE_PENDING_EMA", "1")
    monkeypatch.setenv("TEST_CLOSURE_ACTIVE_TRAINING", "1")
    test_final_cut_native_receipt_and_managed_close(
        tmp_path,
        monkeypatch,
        "periodic_draining" if finish else "periodic_cutoff",
        0,
        2,
    )
    root = tmp_path / "work"
    held = read_object(root / "training-held.json")
    assert read_object(root / "training-at-pause.json") == held
    assert read_object(root / "pending-at-pause.json") == read_object(
        root / "pending-cold.json"
    )
    learned = read_object(root / "learned.json")
    accepted = [row["accepted"]["attempt_id"] for row in learned["rounds"]]
    assert len(accepted) == len(set(accepted)) == (3 if finish else 2)
    assert accepted.count(held["worker"]["job"]) == int(finish)
    assert learned["continuous_state"]["incumbent_epoch"] == 2
    if not finish:
        assert not (root / "training-release.json").exists()
        assert (
            object_digest(read_object(root / held["attempt"] / "admission.json"))
            == held["admission_sha256"]
        )
        assert not training_publication._directory(
            MorpionBootstrapPaths.from_work_dir(root), held["worker"]["job"]
        ).exists()
        result = read_object(root / "result.json")
        assert result["cut_counts"] == {"verified": 1, "published": 1}
        assert len(result["cuts"]) == 1


@pytest.mark.parametrize(
    ("mode", "preparation_steps", "learning_rounds"),
    [
        *[
            pytest.param(mode, 0, 0, id=mode)
            for mode in (
                "normal",
                "verify_interrupted",
                "periodic_draining",
                "periodic_frozen",
                "periodic_saving",
                "periodic_cutoff",
                "periodic_forced",
                "periodic_late_pause",
            )
        ],
        pytest.param("periodic_saving", 4, 0, id="prepared-periodic-saving"),
        pytest.param("periodic_cutoff", 4, 0, id="prepared-periodic-cutoff"),
        pytest.param("periodic_saving", 0, 2, id="learned-periodic-saving"),
        pytest.param("periodic_cutoff", 0, 2, id="learned-periodic-cutoff"),
    ],
)
def test_final_cut_native_receipt_and_managed_close(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
    preparation_steps: int,
    learning_rounds: int,
) -> None:
    """A durable cut and reaped workers alone never authorize an uncertain close."""
    root = tmp_path / "work"
    completed = subprocess.run(
        [
            sys.executable,
            "-B",
            "-c",
            (
                "import sys;from pathlib import Path;"
                "from tests.environments.test_morpion_live_final_accounting "
                "import _composed_monitor;"
                "_composed_monitor(Path(sys.argv[1]),sys.argv[2],int(sys.argv[3]),int(sys.argv[4]))"
            ),
            str(root),
            mode,
            str(preparation_steps),
            str(learning_rounds),
        ],
        capture_output=True,
        text=True,
        timeout=90 if learning_rounds else 60,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    result = read_object(root / "result.json")
    assert result["preparation_steps"] == preparation_steps
    assert result["learning_rounds"] == learning_rounds
    if learning_rounds:
        assert result["nodes"] > 1
        accepted_during_drain = (
            result["active_training"] and mode == "periodic_draining"
        )
        assert len(
            read_object(root / "learned.json")["rounds"]
        ) == learning_rounds + int(accepted_during_drain)
    elif preparation_steps:
        assert result["nodes"] == 319
    else:
        assert result["nodes"] == 1
    # Inspection shares the deliberately accelerated clock, after the real owner exited.
    monkeypatch.setattr(
        managed_sessions, "time", SimpleNamespace(monotonic=lambda: result["clock"])
    )
    paths = MorpionBootstrapPaths.from_work_dir(root)
    config = load_bootstrap_config(paths.bootstrap_config_path)
    state = load_bootstrap_run_state(paths.run_state_path)
    summary = managed_sessions.inspect(paths, config, state)
    assert summary is not None
    usage = read_object(root / "resource_monitor/usage.json")
    identifier = usage["session"]
    receipt = read_object(root / f"resource_monitor/session_{identifier}.json")
    decision = read_object(root / f"resource_monitor/decision_{identifier}.json")
    assert receipt["decision"] == decision
    assert usage["elapsed_seconds"] == receipt["budget_elapsed_seconds"]
    assert result["consumed"] + receipt["elapsed_seconds"] == pytest.approx(
        usage["elapsed_seconds"]
    )
    assert receipt["shutdown_confirmed"] and receipt["admission_closed"]
    assert receipt["forced_group_cleanup"] == (mode == "periodic_forced")
    assert receipt["shutdown_grace_expired"] == (mode == "periodic_forced")
    assert decision["worker_failures"] == [] and decision["control_failure"] is None
    assert receipt["scratch_retained_for_deadline"]
    assert usage["elapsed_seconds"] < 36000
    assert decision["native_deadlines"] == {
        "absolute_monotonic_s": result["origin"] + 36000 - result["consumed"],
        "checkpoint_monotonic_s": result["origin"] + 35940 - result["consumed"],
        "final_pause_monotonic_s": result["origin"] + 34740 - result["consumed"],
        "initial_consumed_seconds": result["consumed"],
    }
    original = paths.run_state_path.read_bytes()
    if mode not in {"verify_interrupted", "periodic_cutoff", "periodic_forced"}:
        assert receipt["reason"] == "operator_pause"
        assert decision["budget_elapsed_seconds"] == 34741
        assert summary["status"] == "paused" and summary["active"] is None
        assert summary["consumed_seconds"] == usage["elapsed_seconds"]
        assert summary["sessions"][:-1] == result["prior_sessions"]
        assert len(summary["sessions"]) == 2
        if mode.startswith("periodic_"):
            count = 3 if mode == "periodic_late_pause" else 2
            assert result["cut_counts"] == {"verified": count, "published": count}
            assert len(result["cuts"]) == count
        managed_sessions.recover_close_owned(paths, config)
    else:
        assert receipt["reason"] == "live_checkpoint_deadline_exhausted"
        assert decision["budget_elapsed_seconds"] == 35940
        assert (
            summary["status"] == "blocked/uncertain" and summary["active"] is not None
        )
        assert summary["accounting_status"] == "FAILED"
        assert summary["consumed_seconds"] == usage["elapsed_seconds"]
        assert summary["committed_consumed_seconds"] == result["consumed"]
        assert summary["failed_endpoint"]["outcome"] == "FAILED"
        assert summary["failed_endpoint"]["selected_root_sha256"] == (
            managed_sessions._reader().digest(paths.run_state_path)
        )
        assert summary["sessions"] == result["prior_sessions"]
        assert summary["pending_native_decision"] == decision
        with pytest.raises(ValueError, match="no positively validated close"):
            managed_sessions.recover_close_owned(paths, config)
        with pytest.raises(ValueError, match="uncertain shutdown or consumed credit"):
            managed_sessions.failed_live_endpoint(paths, config, state)
        with pytest.raises(ValueError, match="active/uncertain or history full"):
            managed_sessions.begin_owned(
                paths, config, "refused-resume", result["clock"], 60
            )
    assert paths.run_state_path.read_bytes() == original
    if mode.startswith("periodic_"):
        restored = subprocess.run(
            [
                sys.executable,
                "-B",
                "-c",
                (
                    "import sys;from pathlib import Path;"
                    "from tests.environments.test_morpion_live_final_accounting "
                    "import _cold_restore;_cold_restore(Path(sys.argv[1]))"
                ),
                str(root),
            ],
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert restored.returncode == 0, restored.stdout + restored.stderr
        cold = read_object(root / "cold.json")
        assert cold["module"] == result["module"] == operator.__file__
        assert cold["pid"] != result["monitor_pid"]
        assert cold["pid"] not in {
            identity["pid"] for identity in result["workers"].values()
        }
        assert cold["selected"] == state.latest_runtime_checkpoint_path
        assert (cold["remaining"] is None) == (
            mode in {"periodic_cutoff", "periodic_forced"}
        )
        assert paths.run_state_path.read_bytes() == original
