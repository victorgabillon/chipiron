"""A refused owed comparison keeps the existing interruptible handoff wait."""

import fcntl
import json
import time
from contextlib import contextmanager
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import pytest

from chipiron.environments.morpion.bootstrap import (
    continuous_publication as publication,
)
from chipiron.environments.morpion.bootstrap import (
    continuous_transitions as transitions,
)
from chipiron.environments.morpion.bootstrap import (
    launcher,
    live_state,
    live_worker,
    promotion,
)
from chipiron.environments.morpion.bootstrap import persistent_worker as worker
from chipiron.environments.morpion.bootstrap import persistent_worker_state as status
from chipiron.environments.morpion.bootstrap.bootstrap_paths import (
    MorpionBootstrapPaths,
)
from chipiron.environments.morpion.bootstrap.config import (
    bootstrap_config_from_args,
    save_bootstrap_config,
)
from chipiron.environments.morpion.bootstrap.continuous_contract import (
    ControlRecord,
    Debt,
    Ref,
    Reservation,
    record_ref,
)
from chipiron.environments.morpion.bootstrap.run_state import (
    initialize_bootstrap_run_state,
    save_bootstrap_run_state,
)
from tests.environments.test_morpion_persistent_workers import _identity, _live_launcher

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

    from chipiron.environments.morpion.bootstrap.launcher import (
        MorpionBootstrapLauncherArgs,
    )


@pytest.mark.parametrize(
    "scenario",
    ["released", "cancelled", "closed", "not_owed", "reevaluation_wait", "reevaluated"],
)
def test_owed_comparison_entry_contention_uses_interruptible_handoff(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, scenario: str
) -> None:
    """Use real flock, live admission and worker loop; only numerical work is inert."""
    interrupt = scenario not in {"released", "reevaluated"}
    fast_wait = scenario in {"released", "cancelled", "reevaluated"}
    monkeypatch.setenv("CHIPIRON_SHARED_PREPARATION", "1")
    args = _live_launcher(tmp_path, worker_max_jobs=None, worker_poll_seconds=5)
    save_bootstrap_config(
        bootstrap_config_from_args(args.bootstrap_args),
        tmp_path / "bootstrap_config.json",
    )
    paths = MorpionBootstrapPaths.from_work_dir(tmp_path)
    identity = _identity()
    monkeypatch.setattr(
        worker, "monitored_identity", lambda: {**identity, "session": identity["pid"]}
    )
    monkeypatch.setattr(status, "monitored_identity", lambda: identity)
    # Kernel participant/ancestry refusal has separate native regressions. These
    # four fixture roles exercise the control plane in this one bounded process.
    monkeypatch.setattr(live_state, "require_live_participants", lambda _: None)
    monkeypatch.setattr(launcher, "_scientific_args", lambda supplied, _: supplied)
    initial = replace(
        initialize_bootstrap_run_state(),
        generation=1,
        metadata={live_state.KEY: {"mode": "live"}},
    )
    save_bootstrap_run_state(initial, paths.run_state_path)
    now = time.monotonic()
    root = live_state.create_owned(
        paths,
        initial,
        dict.fromkeys(live_state.ROLES, identity),
        deadline=now + 120,
        last_cut_started=now,
        max_loss_seconds=60,
        reserve_seconds=10,
    )
    original = paths.run_state_path.read_bytes()
    frame = transitions.initialize("a" * 64, "b" * 64)
    proof = Ref("illustrative.json", "c" * 64, 1)
    reserved = ControlRecord(
        frame.context,
        Reservation(proof, proof, proof, None, None, None, None, "RESERVED"),
    )
    frame = replace(
        frame,
        state=replace(
            frame.state,
            reserved_promotion=record_ref(reserved),
            promotion_debt=Debt("owed", 0),
            admission_open=scenario != "closed",
            incumbent_epoch=int(scenario in {"reevaluation_wait", "reevaluated"}),
        ),
    )
    if scenario == "not_owed":
        frame = replace(
            frame,
            state=replace(frame.state, reserved_promotion=None, promotion_debt=None),
        )
    monkeypatch.setattr(
        promotion,
        "current_model_reevaluated",
        lambda *_: scenario != "reevaluation_wait",
    )
    # Feed the already-authenticated coordination projection, not a second
    # scheduler. Real filesystem proof authentication is unchanged and separately
    # covered; the final installed lifecycle exercises genuine comparison work.
    monkeypatch.setattr(publication, "load_frame", lambda *_: frame)
    monkeypatch.setattr(
        publication, "slot_records", lambda *_: {record_ref(reserved): reserved}
    )
    monkeypatch.setattr(promotion, "reservation", lambda *_: reserved)
    compared: list[str] = []

    def compare(*_args: Any, **kwargs: Any) -> int:
        current = live_state.read_owned(paths, root["incarnation"])
        assert current["workers"]["training_worker"]["job"] == kwargs["live_job_id"]
        assert kwargs["ownership_deadline"] <= root["deadline"]
        compared.append(kwargs["live_job_id"])
        return 1

    monkeypatch.setattr(promotion, "service", compare)
    monkeypatch.setattr(live_worker, "run_live_training", lambda *_: False)
    lease = (paths.pipeline_dir / ".growth_patch_consumer.lock").open("a+")
    boundaries = 0

    class Participant(live_worker.LiveWorker):
        def __init__(self, *_: Any) -> None:
            self.launcher, self.paths, self.owner = args, paths, None
            self.role, self.identity = "training_worker", identity
            self.incarnation = root["incarnation"]
            self.paused = self.waiting_for_handoff = False
            self.deadline, self.started = root["deadline"], now

        def boundary(self, **kwargs: Any) -> bool:
            nonlocal boundaries
            result = super().boundary(**kwargs)
            boundaries += 1
            if boundaries == 1:
                # The boundary authenticated the owed reservation; another owner
                # takes the lock before comparison's nonblocking entry attempt.
                fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return result

    @contextmanager
    def execution(
        configured: MorpionBootstrapLauncherArgs,
    ) -> Iterator[MorpionBootstrapLauncherArgs]:
        yield configured

    monkeypatch.setattr(live_worker, "LiveWorker", Participant)
    monkeypatch.setattr(worker, "launcher_execution", execution)
    monkeypatch.setattr(worker, "_cleanup", lambda: fcntl.flock(lease, fcntl.LOCK_UN))
    waits: list[float] = []
    sleep = time.sleep

    def paced(seconds: float) -> None:
        if compared:
            raise SystemExit(0)
        assert boundaries == 1
        assert 0 <= seconds <= 0.1 if fast_wait else seconds == 1.0
        current = live_state.read_owned(paths, root["incarnation"])
        assert current["workers"]["training_worker"]["job"] is None
        assert current["deadline"] == root["deadline"]
        waits.append(seconds)
        if interrupt:
            raise SystemExit(143)
        sleep(seconds)

    monkeypatch.setattr(worker.time, "sleep", paced)
    try:
        with pytest.raises(SystemExit) as caught:
            worker.run_persistent_worker(args)
        assert caught.value.code == (143 if interrupt else 0)
    finally:
        lease.close()
    assert waits and sum(waits) <= (0.11 if fast_wait else 1.0)
    assert len(compared) == (0 if interrupt else 1)
    assert paths.run_state_path.read_bytes() == original
    final = json.loads(live_state.root_path(paths).read_text())
    assert final["phase"] == "FAILED"
    assert (
        final["failure"] == "supervised participant interrupted before a complete cut"
    )
    assert final["deadline"] == root["deadline"]
    assert final["workers"]["training_worker"]["job"] is None
    process = json.loads(
        (paths.pipeline_dir / "worker_processes/training_worker.json").read_text()
    )
    assert process["phase"] == "stopped" and process["exit_code"] == caught.value.code
