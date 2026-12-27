"""One live graph owner never repairs uncertain science through an isolated restore."""

import fcntl
from contextlib import ExitStack
from dataclasses import replace
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest

from chipiron.environments.morpion.bootstrap import accepted_growth_runtime as runtime
from chipiron.environments.morpion.bootstrap import live_source
from chipiron.environments.morpion.bootstrap import live_state as live
from chipiron.environments.morpion.bootstrap.bootstrap_paths import (
    MorpionBootstrapPaths,
)
from chipiron.environments.morpion.bootstrap.derived.provenance import atomic_json
from chipiron.environments.morpion.bootstrap.generation_publication_io import (
    file_digest,
    growth_receipt_ownership,
    read_object,
)
from chipiron.environments.morpion.bootstrap.run_state import (
    initialize_bootstrap_run_state,
    save_bootstrap_run_state,
)
from chipiron.environments.morpion.bootstrap.worker_result_io import (
    file_reference,
    put_proof,
)

if TYPE_CHECKING:
    from pathlib import Path


@pytest.fixture
def context(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    """Use actual logical roots/descriptors and explicit preauthenticated fake graph pins."""
    monkeypatch.setattr(live, "require_live_participants", lambda _: None)
    clock = [100.0]
    monkeypatch.setattr(live.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(runtime.gc, "collect", lambda: 0)
    paths = MorpionBootstrapPaths.from_work_dir(tmp_path)
    paths.ensure_directories()
    paths.bootstrap_config_path.write_text("{}")
    digest = file_digest(paths.bootstrap_config_path)
    producer = {
        "config_sha256": digest,
        "evaluator": "a" * 64,
        "revision": "owner-test",
    }
    model = {"sha256": "a" * 64, "name": "seed"}
    inputs = {"fixture": put_proof(paths, {"immutable": "input"})}
    initial = replace(
        initialize_bootstrap_run_state(),
        generation=0,
        metadata={"bootstrap_config_hash": digest, live.KEY: {"mode": "live"}},
    )
    record = live_source.prepare_source(
        paths,
        initial,
        incarnation="preauthenticated-genesis",
        producer=producer,
        model=model,
        inputs=inputs,
        cycle=0,
        incumbent_epoch=0,
    )
    initial = replace(
        initial,
        generation=1,
        cycle_index=0,
        metadata={**initial.metadata, live.KEY: {"mode": "live", "sources": [record]}},
    )
    save_bootstrap_run_state(initial, paths.run_state_path)
    workers = {role: {"test_role": role} for role in live.ROLES}
    value = live.create_owned(
        paths,
        initial,
        workers,
        deadline=1000.0,
        last_cut_started=100.0,
        max_loss_seconds=300.0,
        reserve_seconds=40.0,
    )
    events: list[str] = []
    runner = SimpleNamespace(
        discard_uncommitted_runtime=lambda: events.append("graph"),
        accept_activation_drain=lambda *_a, **_kw: pytest.fail(
            "Logical acceptance rebased a checkpoint"
        ),
    )
    sources, models = ExitStack(), ExitStack()
    sources.callback(events.append, "source")
    models.callback(events.append, "model")
    owner = runtime.AcceptedGrowthRuntime()
    with growth_receipt_ownership(paths):
        owner.adopt_live_owned(
            paths,
            runner,
            live.scientific_state(value),
            incarnation=value["incarnation"],
            worker_identity=workers["growth"],
            revision=value["revision"],
            source_pins=sources,
            model_pins=models,
        )
    return SimpleNamespace(
        paths=paths,
        owner=owner,
        runner=runner,
        workers=workers,
        events=events,
        incarnation=value["incarnation"],
        clock=clock,
        producer=producer,
        model=model,
        inputs=inputs,
    )


def admit(c: Any, job: str) -> Any:
    """Admit one Growth job through the actual logical authority."""
    return live.admit_owned(c.paths, c.incarnation, "growth", c.workers["growth"], job)


def advance(c: Any, job: str) -> Any:
    """Simulate a separately validated logical acceptance, not native science."""
    admitted = admit(c, job)
    before = live.scientific_state(admitted)
    c.owner.begin_live_owned(
        c.paths, c.runner, before, job_id=job, revision=admitted["revision"]
    )
    record = live_source.prepare_source(
        c.paths,
        before,
        incarnation=c.incarnation,
        producer=c.producer,
        model=c.model,
        inputs=c.inputs,
        cycle=before.cycle_index + 1,
        incumbent_epoch=0,
    )
    proposed = replace(
        before,
        generation=before.generation + 1,
        cycle_index=before.cycle_index + 1,
        metadata={
            **before.metadata,
            live.KEY: {
                **before.metadata[live.KEY],
                "sources": [*before.metadata[live.KEY]["sources"], record],
            },
        },
    )
    accepted = live.accept_owned(
        c.paths,
        c.incarnation,
        "growth",
        c.workers["growth"],
        job,
        admitted["revision"],
        proposed,
    )
    c.owner.accept_live_owned(
        c.paths,
        c.runner,
        live.scientific_state(accepted),
        job_id=job,
        revision=accepted["revision"],
    )
    return accepted


def complete_cut(c: Any, reason: str) -> Any:
    """Test only owner acknowledgement of the exact root; native acceptance is separate."""
    barrier = live.request_barrier_owned(c.paths, c.incarnation, reason=reason)
    for role in live.ROLES:
        live.park_owned(
            c.paths, c.incarnation, role, c.workers[role], barrier["barrier"]["id"]
        )
    target = c.paths.work_dir / f"owner-{reason}-cut.json"
    target.write_text('{"fixture":"preauthenticated-native-cut"}')

    def prepare(state: Any) -> Any:
        return replace(
            state,
            latest_runtime_checkpoint_path=target.name,
            metadata={
                **state.metadata,
                live.KEY: {
                    **state.metadata[live.KEY],
                    "closure": [file_reference(c.paths, target).to_metadata()],
                },
            },
        )

    state = live.commit_cut_owned(
        c.paths, c.incarnation, c.workers["growth"], prepare, lambda _: None
    )
    return state, live.read_owned(c.paths, c.incarnation)["revision"]


def test_live_reuse_allows_consumer_progress_and_real_cut_release(context: Any) -> None:
    """Retain one graph across logical progress and release only after a paused cut."""
    c = context
    with growth_receipt_ownership(c.paths):
        dataset = live.admit_owned(
            c.paths,
            c.incarnation,
            "dataset_worker",
            c.workers["dataset_worker"],
            "dataset",
        )
        state = live.scientific_state(dataset)
        state = replace(
            state, metadata={**state.metadata, "independent_worker": "accepted"}
        )
        live.accept_owned(
            c.paths,
            c.incarnation,
            "dataset_worker",
            c.workers["dataset_worker"],
            "dataset",
            dataset["revision"],
            state,
        )
    assert c.owner.select(c.paths) is c.runner
    with growth_receipt_ownership(c.paths):
        advance(c, "growth-1")
        state, revision = complete_cut(c, "periodic")
        c.owner.accept_live_cut_owned(c.paths, c.runner, state, revision=revision)
    assert c.owner.select(c.paths) is c.runner
    with growth_receipt_ownership(c.paths):
        advance(c, "growth-2")
        state, revision = complete_cut(c, "pause")
        c.clock[0] = (
            2000.0  # An accepted PAUSED cut can release after its old deadline.
        )
        c.owner.release_live_owned(c.paths, c.runner, state, revision=revision)
    assert c.owner.runner is None
    assert c.events == ["graph", "model", "source"]
    c.owner.close()
    assert c.events == ["graph", "model", "source"]


@pytest.mark.parametrize("loss", ["config", "control", "worker", "eviction"])
def test_live_loss_fences_instead_of_cold_fallback(
    context: Any, monkeypatch: pytest.MonkeyPatch, loss: str
) -> None:
    """Fence the whole incarnation when an authority or resource prerequisite fails."""
    c = context
    if loss == "config":
        c.paths.bootstrap_config_path.write_text('{"changed":true}')
    elif loss == "control":
        c.paths.control_path.write_text("{}")
    elif loss == "worker":
        value = read_object(live.root_path(c.paths))
        value["workers"]["growth"]["identity"] = {"replacement": True}
        atomic_json(live.root_path(c.paths), value)
    else:
        monkeypatch.setattr(runtime, "log_available_ram_guard", lambda **_: False)
    with pytest.raises(runtime.LiveGrowthRuntimeError):
        c.owner.evict_if_needed(1024) if loss == "eviction" else c.owner.select(c.paths)
    assert read_object(live.root_path(c.paths))["phase"] == "FAILED"
    assert c.owner.runner is None and c.events == ["graph", "model", "source"]


def test_live_acceptance_is_exactly_once(context: Any) -> None:
    """Reject a repeated logical acknowledgement without advancing science again."""
    c = context
    with growth_receipt_ownership(c.paths):
        accepted = advance(c, "one")
        with pytest.raises(runtime.LiveGrowthRuntimeError):
            c.owner.accept_live_owned(
                c.paths,
                c.runner,
                live.scientific_state(accepted),
                job_id="one",
                revision=accepted["revision"],
            )
    failed = read_object(live.root_path(c.paths))
    assert failed["phase"] == "FAILED" and live.scientific_state(failed).generation == 2
    assert c.owner.runner is None


def test_expired_admission_cannot_borrow_mutable_ram(context: Any) -> None:
    """Keep the original deadline authoritative after admission."""
    c = context
    with growth_receipt_ownership(c.paths):
        value = admit(c, "expired")
        c.clock[0] = 1001.0
        with pytest.raises(runtime.LiveGrowthRuntimeError):
            c.owner.begin_live_owned(
                c.paths,
                c.runner,
                live.scientific_state(value),
                job_id="expired",
                revision=value["revision"],
            )
    assert read_object(live.root_path(c.paths))["phase"] == "FAILED"


def test_replacement_incarnation_is_never_overwritten(context: Any) -> None:
    """Dispose old RAM without fencing its replacement incarnation."""
    c = context
    value = read_object(live.root_path(c.paths))
    value["incarnation"] = "replacement"
    atomic_json(live.root_path(c.paths), value)
    before = live.root_path(c.paths).read_bytes()
    with pytest.raises(runtime.LiveGrowthRuntimeError):
        c.owner.select(c.paths)
    assert live.root_path(c.paths).read_bytes() == before
    assert c.owner.runner is None


def test_close_preserves_primary_error_and_fences_under_ownership(
    context: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Preserve the original exception while fencing under publication ownership."""
    c = context
    fail = live.fail_owned

    def owned_failure(*args: Any, **kwargs: Any) -> None:
        with (
            (c.paths.pipeline_dir / ".growth_patch_consumer.lock").open("a+") as probe,
            pytest.raises(BlockingIOError),
        ):
            fcntl.flock(probe, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fail(*args, **kwargs)

    monkeypatch.setattr(live, "fail_owned", owned_failure)
    with pytest.raises(RuntimeError, match="primary failure"):
        try:
            message = "primary failure"
            raise RuntimeError(message)
        finally:
            c.owner.close()
    assert read_object(live.root_path(c.paths))["phase"] == "FAILED"
    assert c.events == ["graph", "model", "source"]
