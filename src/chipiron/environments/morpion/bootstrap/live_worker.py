"""Live-mode boundaries in the existing supervised persistent worker loop.

No launcher or supervisor lives here. The native monitor owns time/stop decisions;
workers use its existing sessions and the one explicit live scientific authority.
"""

import hashlib
import os
import time
from typing import TYPE_CHECKING

from . import live_prediction_origins, live_state
from .derived.provenance import atomic_json
from .generation_publication_io import (
    growth_receipt_ownership,
    growth_tree_ownership,
    read_object,
    require,
    sync_artifact,
    sync_directory,
)
from .persistent_worker_state import monitored_identity, read_process_identity
from .run_state import load_bootstrap_run_state

if TYPE_CHECKING:
    from .accepted_growth_runtime import AcceptedGrowthRuntime
    from .bootstrap_paths import MorpionBootstrapPaths
    from .launcher import MorpionBootstrapLauncherArgs


class LiveWorker:
    """One actual participant; all waiting remains in the existing worker loop."""

    def __init__(
        self,
        launcher: MorpionBootstrapLauncherArgs,
        paths: MorpionBootstrapPaths,
        owner: AcceptedGrowthRuntime | None,
    ) -> None:
        """Register this native role under its original monitor and deadline."""
        self.launcher, self.paths, self.owner = launcher, paths, owner
        self.role = launcher.pipeline_stage
        require(self.role in live_state.ROLES, "Unknown live participant role.")
        self.identity = monitored_identity()
        self.incarnation: str | None = None
        self.paused = False
        self.deadline = float(os.environ["MORPION_LIVE_DEADLINE"])
        self.started = float(os.environ["MORPION_LIVE_STARTED"])
        require(
            self.started <= time.monotonic() < self.deadline,
            "Original live allowance expired.",
        )
        session = os.environ["MORPION_RESOURCE_MONITOR_SESSION"]
        require(session.isdecimal(), "Invalid native monitor session.")
        self.registry = paths.pipeline_dir / live_state.KEY / "participants" / session
        require(
            not any(
                path.is_symlink() for path in (self.registry, *self.registry.parents)
            ),
            "Symlinked participant registry.",
        )
        self.registry.mkdir(parents=True, exist_ok=True)
        with growth_receipt_ownership(paths, wait=True, wait_until=self.deadline):
            target = self.registry / f"{self.role}.json"
            if target.exists():
                require(
                    read_object(target) == self.identity,
                    "Live role already registered to another process.",
                )
            else:
                atomic_json(target, self.identity)

    def _preserve_previous_root_owned(self, previous: bytes) -> None:
        """Retain exact old authority after all its participants have been fenced."""
        path = live_state.root_path(self.paths)
        value = read_object(path)
        for worker in value["workers"].values():
            identity = worker["identity"]
            actual = read_process_identity(identity["pid"])
            require(
                actual is None or actual[2] != identity["start_ticks"],
                "A previous live participant is still present; recovery requires whole-session fencing.",
            )
        require(
            path.read_bytes() == previous,
            "Previous live authority changed during recovery.",
        )
        digest = hashlib.sha256(previous).hexdigest()
        target = path.parent / "retained-recovery" / "authorities" / f"{digest}.json"
        require(
            not any(part.is_symlink() for part in (target, *target.parents)),
            "Symlinked retained authority path.",
        )
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            require(target.read_bytes() == previous, "Uncertain retained authority.")
        else:
            os.link(path, target, follow_symlinks=False)
            sync_artifact(target, self.paths.work_dir)
        require(
            path.read_bytes() == previous,
            "Previous live authority changed before replacement.",
        )
        path.unlink()
        sync_directory(path.parent)

    def _initialize(self) -> bool:
        """Growth restores once; other roles remain idle until that same root exists."""
        from .live_growth import initialize_live_growth

        path = live_state.root_path(self.paths)
        with growth_receipt_ownership(self.paths, wait=True, wait_until=self.deadline):
            if path.exists():
                value = read_object(path)
                growth = value["workers"]["growth"]["identity"]
                if (
                    growth["monitor_pid"] == self.identity["monitor_pid"]
                    and growth["monitor_start_ticks"]
                    == self.identity["monitor_start_ticks"]
                ):
                    require(
                        value["workers"][self.role]["identity"] == self.identity,
                        "Live registration differs from root.",
                    )
                    self.incarnation = value["incarnation"]
                    live_state.read_owned(self.paths, self.incarnation)
                    return True
            if self.role != "growth":
                return False
            registered = {
                role: self.registry / f"{role}.json" for role in live_state.ROLES
            }
            if not all(item.is_file() for item in registered.values()):
                return False
            workers = {role: read_object(item) for role, item in registered.items()}
            require(
                all(
                    identity["monitor_pid"] == self.identity["monitor_pid"]
                    and identity["monitor_start_ticks"]
                    == self.identity["monitor_start_ticks"]
                    for identity in workers.values()
                ),
                "Participants selected different native monitors.",
            )
            live_state.require_live_participants(workers)
            previous = path.read_bytes() if path.exists() else None
            if previous is not None:
                for worker in read_object(path)["workers"].values():
                    old = worker["identity"]
                    actual = read_process_identity(old["pid"])
                    require(
                        actual is None or actual[2] != old["start_ticks"],
                        "All previous participants must be fenced before cold recovery.",
                    )
            durable = self.paths.run_state_path.read_bytes()
            state = load_bootstrap_run_state(self.paths.run_state_path)
        assert self.owner is not None
        # No worker can admit work before this root exists. Native restoration
        # stays outside publication ownership, under the existing tree lease.
        with growth_tree_ownership(self.paths):
            runner, state, sources, models = initialize_live_growth(
                self.launcher, self.paths, state
            )
            try:
                tracker = runner.prediction_origins()
                require(
                    tracker is not None,
                    "Live initialization has no authenticated origins.",
                )
                assert tracker is not None
                with growth_receipt_ownership(
                    self.paths, wait=True, wait_until=self.deadline
                ):
                    require(
                        self.paths.run_state_path.read_bytes() == durable,
                        "Recovery root changed during initialization.",
                    )
                    if previous is not None:
                        self._preserve_previous_root_owned(previous)
                    else:
                        require(not path.exists(), "Another live authority appeared.")
                    args = self.launcher.bootstrap_args
                    assert args.live_checkpoint_seconds is not None
                    value = live_state.create_owned(
                        self.paths,
                        state,
                        workers,
                        deadline=self.deadline,
                        last_cut_started=self.started,
                        max_loss_seconds=args.live_checkpoint_seconds,
                        reserve_seconds=args.live_checkpoint_reserve_seconds,
                    )
                    self.incarnation = value["incarnation"]
                    self.owner.adopt_live_owned(
                        self.paths,
                        runner,
                        live_state.scientific_state(value),
                        incarnation=self.incarnation,
                        worker_identity=self.identity,
                        revision=value["revision"],
                        source_pins=sources,
                        model_pins=models,
                    )
            except BaseException:
                runner.discard_uncommitted_runtime()
                sources.close()
                models.close()
                raise
        return True

    def boundary(self, *, jobs_exhausted: bool = False) -> bool:
        """Return true only when this role may dispatch its next original bounded job."""
        if self.paused:
            return False
        if self.incarnation is None and not self._initialize():
            return False
        assert self.incarnation is not None
        frozen = False
        with growth_receipt_ownership(
            self.paths, wait=True, wait_until=max(self.deadline, time.monotonic() + 1)
        ):
            root = live_state.read_owned(self.paths, self.incarnation)
            state = live_state.scientific_state(root)
            worker = root["workers"][self.role]
            require(
                worker["job"] is None,
                "A live worker returned with an unfinished admitted job.",
            )
            if root["phase"] == "RUNNING":
                if (
                    jobs_exhausted
                    or state.metadata.get("experiment_termination") is not None
                    or time.monotonic() >= root["deadline"] - root["reserve_seconds"]
                ):
                    root = live_state.request_barrier_owned(
                        self.paths, self.incarnation, reason="termination"
                    )
                elif live_state.checkpoint_due(root):
                    root = live_state.request_barrier_owned(
                        self.paths, self.incarnation, reason="periodic"
                    )
            if root["phase"] == "DRAINING" and worker["parked"] is None:
                root = live_state.park_owned(
                    self.paths,
                    self.incarnation,
                    self.role,
                    self.identity,
                    root["barrier"]["id"],
                )
            frozen = root["phase"] == "FROZEN" and self.role == "growth"
            if root["phase"] == "PAUSED":
                self.paused = True
                return False
            if root["phase"] == "RUNNING":
                return True
        if frozen:
            self._cut()
        return False

    def _cut(self) -> None:
        """Materialize the parked complete cut through the existing Growth owner."""
        from .live_recovery import ORIGINS, prepare_runtime_cut, validate_runtime_cut

        assert self.owner is not None and self.owner.runner is not None
        assert self.incarnation is not None
        runner = self.owner.runner
        tracker = runner.prediction_origins()
        require(tracker is not None, "Parked Growth has no authenticated origins.")
        assert tracker is not None
        with (
            growth_tree_ownership(self.paths),
            growth_receipt_ownership(self.paths, wait=True, wait_until=self.deadline),
        ):
            state = live_state.commit_cut_owned(
                self.paths,
                self.incarnation,
                self.identity,
                prepare=lambda frozen: prepare_runtime_cut(
                    self.paths, frozen, runner, tracker
                ),
                verify=lambda prepared: validate_runtime_cut(
                    self.paths, prepared, runner, tracker
                ),
            )
            assert state.latest_runtime_checkpoint_path is not None
            checkpoint = self.paths.work_dir / state.latest_runtime_checkpoint_path
            binding = read_object(checkpoint.parent / ORIGINS)["origins"]
            live_prediction_origins.accept_checkpoint_binding(
                tracker, checkpoint, binding
            )
            root = live_state.read_owned(self.paths, self.incarnation)
            if root["phase"] == "PAUSED":
                self.owner.release_live_owned(
                    self.paths, runner, state, revision=root["revision"]
                )
                self.paused = True
            else:
                self.owner.accept_live_cut_owned(
                    self.paths, runner, state, revision=root["revision"]
                )

    def dispatch(self, launcher: MorpionBootstrapLauncherArgs) -> bool:
        """Call the existing role service; it owns actual domain admission/acceptance."""
        from .continuous_dataset import run_live_dataset
        from .continuous_training import run_live_training
        from .live_growth import run_live_growth
        from .promotion import run_live_service
        from .reevaluation_worker import run_live_reevaluation

        assert self.incarnation is not None
        args = launcher.bootstrap_args
        if self.role == "growth":
            assert self.owner is not None
            progressed = run_live_growth(
                launcher, self.paths, self.incarnation, self.identity, self.owner
            )
        elif self.role == "dataset_worker":
            progressed = run_live_dataset(
                args, self.paths, self.incarnation, self.identity
            )
        elif self.role == "training_worker":
            compared = run_live_service(
                args, self.paths, self.incarnation, self.identity
            )
            progressed = (
                run_live_training(args, self.paths, self.incarnation, self.identity)
                or compared
            )
        else:
            progressed = run_live_reevaluation(
                args,
                self.paths,
                self.incarnation,
                self.identity,
                max_nodes_per_patch=launcher.reevaluation_max_nodes_per_patch,
            )
        with growth_receipt_ownership(
            self.paths, wait=True, wait_until=max(self.deadline, time.monotonic() + 1)
        ):
            root = live_state.read_owned(self.paths, self.incarnation)
            require(
                root["workers"][self.role]["job"] is None,
                "Live service left an unfinished admitted job.",
            )
        return progressed

    def fail(self, reason: str) -> None:
        """Fence matching live authority before the native supervisor stops all roles."""
        if self.incarnation is None:
            return
        with growth_receipt_ownership(
            self.paths, wait=True, wait_until=time.monotonic() + 1
        ):
            path = live_state.root_path(self.paths)
            if path.exists():
                current = read_object(path)
                if current["incarnation"] == self.incarnation and current[
                    "phase"
                ] not in {"FAILED", "PAUSED"}:
                    live_state.fail_owned(self.paths, self.incarnation, reason)
