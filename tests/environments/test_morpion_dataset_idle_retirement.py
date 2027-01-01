"""The actual persistent loop distinguishes rooted waits from required retirement.

Reuse the four-state accepted-source fixture, real preparation and live ownership.
Only process-session registration and the cleanup body are observed in-process;
cleanup ordering/refusals have their separate real-body regressions. Advancing the
fixture's committed cycle expires Ready through the ordinary DropReady transition,
without running Growth or replacing the retirement candidate selection.
"""

import json
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import pytest

from chipiron.environments.morpion.bootstrap import (
    continuous_dataset,
    continuous_publication,
    continuous_transitions,
    live_state,
    live_worker,
    persistent_worker,
    prepared_dataset_storage,
    reevaluation_queue,
)
from chipiron.environments.morpion.bootstrap.continuous_contract import (
    Policy,
    ReadyRecord,
)
from chipiron.environments.morpion.bootstrap.execution_profile import (
    bootstrap_execution,
    policy_metadata,
)
from chipiron.environments.morpion.bootstrap.generation_publication_io import (
    growth_receipt_ownership,
)
from chipiron.environments.morpion.bootstrap.launcher import (
    MorpionBootstrapLauncherArgs,
)
from chipiron.environments.morpion.bootstrap.phase_report import load_traces
from chipiron.environments.morpion.bootstrap.reevaluation_transaction import (
    initial_transaction,
)
from chipiron.learning.torch_runtime import torch_execution_profile_metadata
from tests.environments import test_morpion_live_consumer_authority as authority_fixture
from tests.environments.test_morpion_live_consumer_authority import _commit
from tests.environments.test_morpion_live_consumer_authority import consumer as consumer
from tests.environments.test_morpion_live_consumer_authority import (
    monitored as monitored,
)
from tests.environments.test_morpion_live_input_authentication import (
    live_fixture as live_fixture,
)
from tests.environments.test_morpion_persistent_workers import _live_launcher

if TYPE_CHECKING:
    from collections.abc import Iterator
    from types import SimpleNamespace

    from chipiron.environments.morpion.bootstrap.config import MorpionBootstrapConfig
    from chipiron.environments.morpion.bootstrap.run_state import (
        MorpionBootstrapRunState,
    )


@pytest.fixture(autouse=True)
def live_recipe(
    live_fixture: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> Iterator[None]:
    """Bind the existing consumer's source/configuration before its managed launch."""
    live_fixture.args = replace(
        _live_launcher(live_fixture.paths.work_dir).bootstrap_args,
        max_rows=4,
        dataset_sampling_policy=live_fixture.args.dataset_sampling_policy,
    )
    enroll = authority_fixture.enroll

    def enroll_profile(
        config: MorpionBootstrapConfig, state: MorpionBootstrapRunState
    ) -> MorpionBootstrapRunState:
        # The synchronous source fixture normally has no explicit process policy.
        # Stamp its fresh genesis while the actual strict process owner is active.
        return enroll(
            config,
            replace(
                state,
                metadata=state.metadata
                | policy_metadata(live_fixture.args)
                | torch_execution_profile_metadata()
                | {reevaluation_queue.KEY: config.metadata[reevaluation_queue.KEY]},
            ),
        )

    monkeypatch.setattr(authority_fixture, "enroll", enroll_profile)
    monkeypatch.setattr(
        authority_fixture,
        "initial_transaction",
        lambda: initial_transaction(growth_scoring=True, rolling=True),
    )
    with bootstrap_execution(live_fixture.args):
        yield


def _assert_retirement_progress(snapshot: dict[str, Any]) -> None:
    """Reject a loop that waits after the last root disappears."""
    assert snapshot["entries"] == {}, "released preparation must retire"
    assert snapshot["retired"] and not snapshot["flat_exists"]
    assert snapshot["job"] is None


def _assert_dispatch_bound(total: dict[str, Any], cleanup_calls: int) -> None:
    """Reject a dispatch beyond the refused checkpoint boundary."""
    assert total["counters"]["dispatch.calls"] == 4, "unexpected extra dispatch"
    assert cleanup_calls == 4
    assert total["boundaries"]["worker_cleanup"]["completed"] == 4


@pytest.mark.parametrize("control", ["ordinary", "always_wait", "always_dispatch"])
def test_real_loop_pinned_ready_and_released_retirement(
    consumer: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
    control: str,
) -> None:
    """Two identical False polls retain Ready; releasing it requires real retirement.

    Always-wait suppresses the required retirement. Always-dispatch crosses the
    real terminal barrier with identical scientific bytes, but fails the same work
    bound. Neither control is a production optimization or an idle-GC policy.
    """
    f = consumer
    monkeypatch.setenv("CHIPIRON_BOOTSTRAP_TRACE_DIR", str(f.paths.work_dir))
    with growth_receipt_ownership(f.paths):
        initial = live_state.read_owned(f.paths, f.incarnation)
    monkeypatch.setenv("MORPION_LIVE_STARTED", str(initial["last_cut_started"]))
    monkeypatch.setenv("MORPION_LIVE_DEADLINE", str(initial["deadline"]))
    # This synchronous fixture owns real monitor ancestry, but is not a dedicated
    # session leader in every CI worker. Do not waive any live-root identity check.
    monkeypatch.setattr(
        persistent_worker,
        "monitored_identity",
        lambda: {**f.identity, "session": f.identity["pid"]},
    )
    launcher = MorpionBootstrapLauncherArgs(
        f.args,
        scientific=True,
        pipeline_stage="dataset_worker",
        persistent_worker=True,
        worker_max_jobs=4,
        worker_poll_seconds=0.001,
    )
    boundary = live_worker.LiveWorker.boundary
    boundary_calls = 0
    cleanup_calls = 0
    pinned_roots: list[bytes] = []
    observed: dict[str, Any] = {}
    accepted_rows: bytes | None = None

    def observe_boundary(
        participant: live_worker.LiveWorker, *, jobs_exhausted: bool = False
    ) -> bool:
        nonlocal boundary_calls, accepted_rows
        boundary_calls += 1
        if boundary_calls in {2, 3, 4, 6}:
            with growth_receipt_ownership(f.paths):
                root = live_state.read_owned(f.paths, f.incarnation)
                state = live_state.scientific_state(root)
                entries = prepared_dataset_storage.entries(state)
                if boundary_calls in {2, 3, 4}:
                    assert len(entries) == 1
                    key, entry = next(iter(entries.items()))
                    assert entry["phase"] == "COMPLETE"
                    assert continuous_publication.prepared_roots(f.paths, state) == {
                        key
                    }
                    assert (
                        continuous_publication.dispatch_generation(
                            f.paths, state, training=False
                        )
                        is None
                    )
                    pinned_roots.append(live_state.root_path(f.paths).read_bytes())
                    observed["directory"] = prepared_dataset_storage.directory(
                        f.paths, key
                    )
                    observed["rows"] = f.paths.work_dir / entry["rows"]["path"]
                    if accepted_rows is None:
                        accepted_rows = observed["rows"].read_bytes()
                if boundary_calls == 4:
                    frame = continuous_publication.load_frame(f.paths, state)
                    assert frame.state.ready is not None
                    ready = continuous_publication.read_record(
                        f.paths, frame.state.ready, frame.context
                    )
                    assert isinstance(ready, ReadyRecord)
                    aged = state
                    for _ in range(Policy().max_source_age_cycles + 1):
                        aged = _commit(
                            f,
                            replace(aged, cycle_index=aged.cycle_index + 1),
                            role="growth",
                        )
                    dropped = continuous_publication.apply_owned(
                        f.paths,
                        aged,
                        continuous_dataset.boundary(f.paths, aged),
                        continuous_transitions.DropReady(ready),
                    )
                    assert not isinstance(dropped, continuous_transitions.NoWork)
                    released = _commit(f, dropped, role="growth")
                    assert not continuous_publication.prepared_roots(f.paths, released)
                    assert prepared_dataset_storage.entries(released) == entries
                if boundary_calls == 6:
                    directory = observed["directory"]
                    observed.update(
                        entries=entries,
                        retired=(directory / "retired.json").is_file(),
                        flat_exists=(
                            directory
                            / ".rows.jsonl.shared-preparation-v1/entry/flat.pt"
                        ).exists(),
                        job=root["workers"]["dataset_worker"]["job"],
                        phase=root["phase"],
                        parked=root["workers"]["dataset_worker"]["parked"],
                    )
            if boundary_calls == 6:
                raise SystemExit(0)
        allowed = boundary(participant, jobs_exhausted=jobs_exhausted)
        if control == "always_wait" and boundary_calls >= 4:
            return False
        return True if control == "always_dispatch" else allowed

    def observe_cleanup() -> None:
        nonlocal cleanup_calls
        cleanup_calls += 1
        status = json.loads(
            (f.paths.pipeline_dir / "worker_processes/dataset_worker.json").read_text()
        )
        assert status["phase"] == "cleanup"
        with growth_receipt_ownership(f.paths):
            root = live_state.read_owned(f.paths, f.incarnation)
            assert root["workers"]["dataset_worker"]["job"] is None

    monkeypatch.setattr(live_worker.LiveWorker, "boundary", observe_boundary)
    monkeypatch.setattr(persistent_worker, "_cleanup", observe_cleanup)
    with pytest.raises(SystemExit) as stopped:
        persistent_worker.run_persistent_worker(launcher)
    assert stopped.value.code == 0
    assert pinned_roots[0] == pinned_roots[1] == pinned_roots[2]
    assert observed["rows"].read_bytes() == accepted_rows
    assert f.paths.run_state_path.read_bytes() == f.recovery
    [total] = load_traces(f.paths.work_dir)["cumulative"]
    assert total["counters"]["dataset.admitted"] == 1
    assert total["counters"]["dataset.finished"] == 1
    if control == "always_wait":
        with pytest.raises(AssertionError, match="released preparation must retire"):
            _assert_retirement_progress(observed)
        assert "dataset.retirement.admitted" not in total["counters"]
    else:
        _assert_retirement_progress(observed)
        assert total["counters"]["dataset.retirement.admitted"] == 1
        assert total["counters"]["dataset.retirement.keys_completed"] == 1
        assert total["counters"]["dataset.retirement.finished"] == 1
        assert total["counters"]["dataset.returned_false.no_generation"] == 3
        assert observed["phase"] == "DRAINING" and observed["parked"] is not None
        if control == "always_dispatch":
            with pytest.raises(AssertionError, match="unexpected extra dispatch"):
                _assert_dispatch_bound(total, cleanup_calls)
            assert cleanup_calls == 5
            assert total["counters"]["dataset.returned_false.phase_not_running"] == 1
        else:
            _assert_dispatch_bound(total, cleanup_calls)
