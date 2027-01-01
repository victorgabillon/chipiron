"""A native graph and immutable worker state recover only from one complete cut.

This first bounded fixture exercises the authority primitive, real native codec
and optimizer state. Managed worker dispatch and tracked EMA are separate gates;
this primitive alone does not enable a scientific execution mode.
"""

from dataclasses import replace
from typing import TYPE_CHECKING, Any

import pytest
import torch

from chipiron.environments.morpion.bootstrap import live_state as live
from chipiron.environments.morpion.bootstrap.bootstrap_paths import (
    MorpionBootstrapPaths,
)
from chipiron.environments.morpion.bootstrap.continuous_publication import reference
from chipiron.environments.morpion.bootstrap.derived.provenance import sync_checkpoint
from chipiron.environments.morpion.bootstrap.generation_publication_io import (
    growth_receipt_ownership,
    growth_tree_ownership,
    read_object,
    require,
)
from chipiron.environments.morpion.bootstrap.live_recovery import (
    validate_recovery_closure,
)
from chipiron.environments.morpion.bootstrap.run_state import (
    initialize_bootstrap_run_state,
    load_bootstrap_run_state,
    save_bootstrap_run_state,
)
from tests.environments.test_morpion_live_state import _context
from tests.environments.test_morpion_unique_node_budget import payload, runner

if TYPE_CHECKING:
    from pathlib import Path


@pytest.mark.parametrize("boundary", ["prepare", "verify", "sync", "interrupted"])
def test_cut_failure_never_retries_or_claims_late_durability(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    boundary: str,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Retain the old root before replacement and the uncertain new root after it."""
    paths, workers, value, clock = _context(tmp_path, monkeypatch)
    incarnation = value["incarnation"]
    barrier = live.request_barrier_owned(paths, incarnation, reason="periodic")
    for role in live.ROLES:
        live.park_owned(
            paths, incarnation, role, workers[role], barrier["barrier"]["id"]
        )
    old_root = paths.run_state_path.read_bytes()
    writes = []

    def prepare(state: Any) -> Any:
        if boundary == "interrupted":
            message = "interrupted checkpoint construction"
            raise OSError(message)
        if boundary == "prepare":
            clock[0] = barrier["barrier"]["deadline"]
        return replace(state, latest_runtime_checkpoint_path="complete-fixture-cut")

    def verify(_state: Any) -> None:
        if boundary == "verify":
            clock[0] = barrier["barrier"]["deadline"]

    def save(state: Any, path: Any, *, durable: bool) -> None:
        save_bootstrap_run_state(state, path, durable=durable)
        writes.append(state)
        if boundary == "sync":
            clock[0] = barrier["barrier"]["deadline"]

    fail = live.fail_owned

    def fail_after_logging(*args: Any) -> None:
        assert caplog.records[-1].exc_info is not None
        assert "before cleanup" in caplog.records[-1].message
        fail(*args)

    monkeypatch.setattr(live, "fail_owned", fail_after_logging)
    monkeypatch.setattr(live, "save_bootstrap_run_state", save)
    with pytest.raises((ValueError, OSError)):
        live.commit_cut_owned(paths, incarnation, workers["growth"], prepare, verify)
    assert read_object(live.root_path(paths))["phase"] == "FAILED"
    if boundary == "sync":
        assert len(writes) == 1
        assert load_bootstrap_run_state(paths.run_state_path) == writes[0]
    else:
        assert not writes and paths.run_state_path.read_bytes() == old_root
    with pytest.raises(ValueError, match="failed"):
        live.commit_cut_owned(paths, incarnation, workers["growth"], prepare, verify)
    assert len(writes) == int(boundary == "sync")


def test_periodic_cut_anchor_includes_previous_drain_and_save(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two completed cuts cannot extend the window by their own construction costs."""
    paths, workers, value, clock = _context(tmp_path, monkeypatch)
    incarnation = value["incarnation"]
    for requested, complete_by, completed in (
        (360.0, 400.0, 380.0),
        (620.0, 660.0, 640.0),
    ):
        clock[0] = requested
        barrier = live.request_barrier_owned(paths, incarnation, reason="periodic")
        assert barrier["barrier"]["deadline"] == complete_by
        for role in live.ROLES:
            live.park_owned(
                paths, incarnation, role, workers[role], barrier["barrier"]["id"]
            )

        def prepare(
            state: Any, *, finish: float = completed, start: float = requested
        ) -> Any:
            clock[0] = finish
            return replace(state, latest_runtime_checkpoint_path=f"cut-{start}")

        live.commit_cut_owned(
            paths, incarnation, workers["growth"], prepare, lambda _: None
        )
        saved = live.read_owned(paths, incarnation)
        assert saved["last_cut_started"] == requested
        assert saved["last_cut_completed"] == completed
        assert live.acceptance_deadline(saved) == requested + 300.0


@pytest.mark.parametrize(
    "scenario", ["current", "old", "wrong", "deadline", "interrupted"]
)
def test_periodic_cut_pause_authentication_before_depark(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, scenario: str
) -> None:
    """Use real immutable pause reads at the cut primitive's last parked boundary."""
    from dataclasses import asdict

    from chipiron.environments.morpion.bootstrap import managed_sessions as managed

    paths, workers, value, clock = _context(tmp_path, monkeypatch)
    launch = managed._put(
        paths,
        "launch-123",
        {
            "pause_supported": True,
            "enrollment_id": "fixture",
            "authorized_seconds": 1000,
        },
    )
    link = {"launch": launch, "enrollment_id": "fixture", "authorized_seconds": 1000}
    state = live.scientific_state(value)
    state = replace(
        state, metadata={**state.metadata, managed.KEY: {**link, "active": launch}}
    )
    value["state"] = asdict(state)
    live._write(paths, value)
    save_bootstrap_run_state(state, paths.run_state_path)
    managed._put(
        paths,
        "pause-122" if scenario == "old" else "pause-123",
        {
            "operation": "pause",
            "managed_session": {**link, "enrollment_id": "wrong"}
            if scenario == "wrong"
            else link,
        },
    )
    incarnation = value["incarnation"]
    barrier = live.request_barrier_owned(paths, incarnation, reason="periodic")[
        "barrier"
    ]
    for role in live.ROLES:
        live.park_owned(paths, incarnation, role, workers[role], barrier["id"])
    counts = []

    def prepare(frozen: Any) -> Any:
        counts.append("prepare")
        return replace(frozen, latest_runtime_checkpoint_path="complete-fixture-cut")

    def verify(_prepared: Any) -> None:
        counts.append("verify")

    def publish(*args: Any, **kwargs: Any) -> None:
        save_bootstrap_run_state(*args, **kwargs)
        counts.append("publish")

    original = managed.pending_pause

    def pause(*args: Any) -> Any:
        result = original(*args)
        if scenario == "deadline":
            clock[0] = barrier["deadline"]
        if scenario == "interrupted":
            message = "pause read interrupted after authentication"
            raise OSError(message)
        return result

    monkeypatch.setattr(managed, "pending_pause", pause)
    monkeypatch.setattr(live, "save_bootstrap_run_state", publish)
    if scenario in {"wrong", "deadline", "interrupted"}:
        with pytest.raises((ValueError, OSError)):
            live.commit_cut_owned(
                paths, incarnation, workers["growth"], prepare, verify
            )
        assert read_object(live.root_path(paths))["phase"] == "FAILED"
    else:
        live.commit_cut_owned(paths, incarnation, workers["growth"], prepare, verify)
        actual = live.read_owned(paths, incarnation)
        assert actual["phase"] == ("RUNNING" if scenario == "old" else "PAUSED")
        if scenario == "current":
            assert actual["barrier"] == {**barrier, "reason": "pause"}
            assert all(
                worker["parked"] == barrier["id"]
                for worker in actual["workers"].values()
            )
    assert counts == ["prepare", "verify", "publish"]


def test_native_graph_and_worker_state_recover_one_cut(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Later accepted progress cannot leak into a cold graph or candidate Adam."""
    monkeypatch.setattr(live, "require_live_participants", lambda _: None)
    monkeypatch.setattr(live.time, "monotonic", lambda: 100.0)
    paths = MorpionBootstrapPaths.from_work_dir(tmp_path / "work")
    paths.ensure_directories()
    initial = replace(
        initialize_bootstrap_run_state(),
        metadata={live.KEY: {"mode": "live"}, "accepted_queue": ["patch-before-cut"]},
    )
    save_bootstrap_run_state(initial, paths.run_state_path, durable=True)
    original_root = paths.run_state_path.read_bytes()
    identities = {role: {"test_role": role} for role in live.ROLES}
    graph = runner(2, None, "sharded")
    cold = runner(2, None, "sharded")
    oracle = runner(2, None, "sharded")
    # Distinct candidate-specific optimizer histories, not just model-only files.
    candidates = [torch.nn.Parameter(torch.tensor([float(i)])) for i in range(9)]
    optimizers = [torch.optim.Adam([p], lr=0.01) for p in candidates]
    for index, (parameter, optimizer) in enumerate(
        zip(candidates, optimizers, strict=True)
    ):
        for _ in range(index + 1):
            parameter.grad = torch.ones_like(parameter)
            optimizer.step()
    try:
        with growth_tree_ownership(paths), growth_receipt_ownership(paths):
            state = live.create_owned(
                paths,
                initial,
                identities,
                deadline=1100.0,
                last_cut_started=90.0,
                max_loss_seconds=600.0,
                reserve_seconds=60.0,
            )
            incarnation = state["incarnation"]

            def advance(job: str) -> None:
                admitted = live.admit_owned(
                    paths, incarnation, "growth", identities["growth"], job
                )
                prior = live.scientific_state(admitted)
                graph.grow(1)
                live.accept_owned(
                    paths,
                    incarnation,
                    "growth",
                    identities["growth"],
                    job,
                    admitted["revision"],
                    replace(
                        prior,
                        generation=prior.generation + 1,
                        cycle_index=prior.cycle_index + 1,
                    ),
                )

            advance("first")
            advance("second")
            assert paths.run_state_path.read_bytes() == original_root
            expected_graph = payload(graph)
            expected_steps = [
                i.state_dict()["state"][0]["step"].item() for i in optimizers
            ]
            barrier = live.request_barrier_owned(paths, incarnation, reason="periodic")
            for role in live.ROLES:
                live.park_owned(
                    paths, incarnation, role, identities[role], barrier["barrier"]["id"]
                )
            checkpoint = paths.work_dir / "cut" / "native"
            worker_file = paths.work_dir / "cut" / "candidates.pt"

            def prepare(frozen: Any) -> Any:
                graph.save_checkpoint(checkpoint)
                torch.save(
                    {
                        "weights": [p.detach().clone() for p in candidates],
                        "adam": [o.state_dict() for o in optimizers],
                    },
                    worker_file,
                )
                sync_checkpoint(checkpoint.parent)
                return replace(
                    frozen,
                    latest_runtime_checkpoint_path=paths.relative_to_work_dir(
                        checkpoint
                    ),
                    metadata={
                        **frozen.metadata,
                        live.KEY: {
                            **frozen.metadata[live.KEY],
                            "closure": [
                                reference(paths, path).to_metadata()
                                for path in sorted(checkpoint.parent.rglob("*"))
                                if path.is_file()
                            ],
                        },
                    },
                )

            def scientific(prepared: Any) -> None:
                require(
                    prepared.metadata["accepted_queue"] == ["patch-before-cut"],
                    "Queue differs",
                )
                saved_candidates = torch.load(worker_file, weights_only=True)
                require(
                    len(saved_candidates["weights"])
                    == len(saved_candidates["adam"])
                    == 9,
                    "Candidate state omitted",
                )
                require(
                    [o["state"][0]["step"].item() for o in saved_candidates["adam"]]
                    == expected_steps,
                    "Candidate-specific Adam history differs",
                )
                require(
                    all(
                        torch.equal(p, q)
                        for p, q in zip(
                            candidates, saved_candidates["weights"], strict=True
                        )
                    ),
                    "Accepted weights differ",
                )

            def verify(prepared: Any) -> None:
                validate_recovery_closure(
                    paths, prepared, validate_scientific=scientific
                )

            saved = live.commit_cut_owned(
                paths, incarnation, identities["growth"], prepare, verify
            )
            assert saved.generation == 2
            assert live.read_owned(paths, incarnation)["deadline"] == 1100.0
            oracle.load_or_create(checkpoint, None)
            oracle.grow(1)
            advance("after-cut")
            assert payload(graph) == payload(oracle)
            for parameter, optimizer in zip(candidates, optimizers, strict=True):
                parameter.grad = torch.full_like(parameter, 2.0)
                optimizer.step()
            live.fail_owned(paths, incarnation, "training participant died")
            with pytest.raises(ValueError, match="failed"):
                live.read_owned(paths, incarnation)
            with pytest.raises(ValueError):
                live.admit_owned(
                    paths, incarnation, "growth", identities["growth"], "forbidden"
                )
            restored_state = load_bootstrap_run_state(paths.run_state_path)
            assert restored_state == saved
            assert restored_state.metadata["accepted_queue"] == ["patch-before-cut"]
            cold.load_or_create(checkpoint, None)
            assert payload(cold) == expected_graph
            restored = torch.load(worker_file, weights_only=True)
            assert [
                o["state"][0]["step"].item() for o in restored["adam"]
            ] == expected_steps
            assert all(
                not torch.equal(p, q)
                for p, q in zip(candidates, restored["weights"], strict=True)
            )
            cold.grow(1)
            assert payload(cold) == payload(oracle)
            assert read_object(live.root_path(paths))["phase"] == "FAILED"
    finally:
        for instance in (graph, cold, oracle):
            instance.discard_uncommitted_runtime()


def test_uncertain_root_replacement_is_never_retried(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An error after replacement fences live work even when recovery can see the cut."""
    monkeypatch.setattr(live, "require_live_participants", lambda _: None)
    monkeypatch.setattr(live.time, "monotonic", lambda: 100.0)
    paths = MorpionBootstrapPaths.from_work_dir(tmp_path / "work")
    paths.ensure_directories()
    initial = replace(
        initialize_bootstrap_run_state(), metadata={live.KEY: {"mode": "live"}}
    )
    save_bootstrap_run_state(initial, paths.run_state_path, durable=True)
    identities = {role: {"test_role": role} for role in live.ROLES}
    with growth_tree_ownership(paths), growth_receipt_ownership(paths):
        value = live.create_owned(
            paths,
            initial,
            identities,
            deadline=1000.0,
            last_cut_started=90.0,
            max_loss_seconds=600.0,
            reserve_seconds=60.0,
        )
        incarnation = value["incarnation"]
        barrier = live.request_barrier_owned(paths, incarnation, reason="pause")
        for role in live.ROLES:
            live.park_owned(
                paths, incarnation, role, identities[role], barrier["barrier"]["id"]
            )
        replacements: list[Any] = []

        def uncertain(state: Any, path: Any, *, durable: bool) -> None:
            save_bootstrap_run_state(state, path, durable=durable)
            replacements.append(state)
            message = "uncertain directory sync"
            raise OSError(message)

        monkeypatch.setattr(live, "save_bootstrap_run_state", uncertain)
        prepared = replace(
            live.scientific_state(value),
            latest_runtime_checkpoint_path="complete-fixture-cut",
        )
        with pytest.raises(OSError, match="uncertain directory sync"):
            live.commit_cut_owned(
                paths,
                incarnation,
                identities["growth"],
                lambda _: prepared,
                lambda _: None,
            )
        assert load_bootstrap_run_state(paths.run_state_path) == prepared
        with pytest.raises(ValueError, match="failed"):
            live.commit_cut_owned(
                paths,
                incarnation,
                identities["growth"],
                lambda _: prepared,
                lambda _: None,
            )
        assert len(replacements) == 1
        assert read_object(live.root_path(paths))["phase"] == "FAILED"


@pytest.mark.parametrize("completed", [3054.0, 3055.0])
def test_short_continuation_reserves_final_cut_inside_original_credit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    completed: float,
) -> None:
    """Initialization and the final drain/save consume the same 3055-second grant."""
    paths, workers, _, clock = _context(tmp_path, monkeypatch)
    live.root_path(paths).unlink()
    clock[0] = 900.0  # Cold initialization is already charged, not reimbursed.
    state = load_bootstrap_run_state(paths.run_state_path)
    value = live.create_owned(
        paths,
        state,
        workers,
        deadline=3055.0,
        last_cut_started=0.0,
        max_loss_seconds=3600.0,
        reserve_seconds=1200.0,
    )
    incarnation = value["incarnation"]
    assert not live.checkpoint_due(value, now=1854.0)
    assert live.checkpoint_due(value, now=1855.0)
    clock[0] = 1855.0
    barrier = live.request_barrier_owned(paths, incarnation, reason="termination")
    assert barrier["barrier"]["deadline"] == 3055.0
    clock[0] += 400.0  # Already admitted work drains inside the reserve.
    for role in live.ROLES:
        live.park_owned(
            paths, incarnation, role, workers[role], barrier["barrier"]["id"]
        )
    original = paths.run_state_path.read_bytes()

    def prepare(current: Any) -> Any:
        clock[0] = completed
        return replace(current, latest_runtime_checkpoint_path="complete-final-cut")

    if completed >= 3055.0:
        with pytest.raises(ValueError, match="deadline"):
            live.commit_cut_owned(
                paths, incarnation, workers["growth"], prepare, lambda _: None
            )
        assert paths.run_state_path.read_bytes() == original
        assert read_object(live.root_path(paths))["phase"] == "FAILED"
    else:
        live.commit_cut_owned(
            paths, incarnation, workers["growth"], prepare, lambda _: None
        )
        final = live.read_owned(paths, incarnation)
        assert final["phase"] == "PAUSED"
        assert final["deadline"] == 3055.0
        assert final["max_loss_seconds"] == 3600.0
