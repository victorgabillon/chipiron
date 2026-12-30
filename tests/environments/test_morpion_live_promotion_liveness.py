"""Real-service witnesses for promotion versus an adversarial rolling producer.

These finite adversarial schedules exercise the production admission gate. IPC
orders genuine services; no loss, packet, clock or comparison is fabricated.
Progress bounds assume fair scheduling and terminating work, not a time promise.
"""

import fcntl
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from chipiron.environments.morpion.bootstrap import (
    continuous_publication,
    live_state,
    reevaluation_queue,
)
from chipiron.environments.morpion.bootstrap.bootstrap_args import MorpionBootstrapArgs
from chipiron.environments.morpion.bootstrap.continuous_contract import (
    Comparison,
    ControlRecord,
    Reservation,
    record_ref,
)
from chipiron.environments.morpion.bootstrap.execution_profile import (
    bootstrap_execution,
)
from chipiron.environments.morpion.bootstrap.generation_publication_io import (
    growth_receipt_ownership,
)
from chipiron.environments.morpion.bootstrap.live_growth import initialize_live_growth
from chipiron.environments.morpion.bootstrap.pipeline_artifacts import (
    load_reevaluation_patch,
)
from chipiron.environments.morpion.bootstrap.promotion import reservation
from chipiron.environments.morpion.bootstrap.reevaluation_transaction import (
    TRANSACTION_KEY,
)
from chipiron.environments.morpion.bootstrap.run_state import load_bootstrap_run_state
from chipiron.environments.morpion.players.evaluators.neural_networks import (
    MorpionRegressorArgs,
    build_morpion_regressor,
    save_morpion_model_bundle,
)
from tests.environments.test_morpion_committed_evaluator_restore import fingerprint
from tests.environments.test_morpion_live_runtime import (
    _reply,
    _run,
    native_cut,
    native_runtime,
)
from tests.environments.test_morpion_unique_node_budget import payload


def _observe(runtime: tuple[Any, ...]) -> dict[str, Any]:
    """Authenticate current bindings and the complete bounded producer queue."""
    _, paths, growth, _, owner, _ = runtime
    with growth_receipt_ownership(paths):
        root = live_state.read_owned(paths, growth.incarnation)
        state = live_state.scientific_state(root)
        frame = continuous_publication.load_frame(paths, state)
        reserved = reservation(paths, state)
        comparison = None
        if reserved is not None:
            assert isinstance(reserved.payload, Reservation)
            assert reserved.payload.phase == "VERIFIED"
            assert reserved.payload.comparison is not None
            comparison = continuous_publication.read_record(
                paths, reserved.payload.comparison, reserved.context
            )
            assert isinstance(comparison, ControlRecord)
            assert isinstance(comparison.payload, Comparison)
        queued = reevaluation_queue.plan(paths, state)
        return {
            "generation": state.generation,
            "cycle": state.cycle_index,
            "nodes": owner.runner.current_tree_size(),
            "epoch": frame.state.incumbent_epoch,
            "learning": {
                "pending_source": None
                if frame.state.pending_source is None
                else frame.state.pending_source.to_metadata(),
                "consumed_generation": frame.state.last_consumed_generation,
                "accepted_round": frame.state.last_accepted_round,
            },
            "deadline": root["deadline"],
            "reservation": None
            if reserved is None
            else record_ref(reserved).to_metadata(),
            "comparison": None
            if comparison is None
            else comparison.payload.to_metadata(),
            "cursor": state.metadata[TRANSACTION_KEY]["accepted_cursor"],
            "queued": [
                {
                    "id": chunk.patch.patch_id,
                    "sha256": chunk.sha256,
                    "source": chunk.patch.tree_generation,
                    "model": chunk.patch.model_bundle_path,
                    "next": chunk.patch.metadata[TRANSACTION_KEY]["next_cursor"],
                    "path": str(chunk.path),
                }
                for chunk in queued.chunks
            ],
            "applications": _applications(owner.runner.prediction_origins()),
        }


def _applications(tracker: Any) -> dict[str, Any]:
    """Detach accepted EMA receipts before the next actual owner mutation."""
    assert tracker is not None
    return json.loads(json.dumps(tracker.live_applications))


def _compare(
    runtime: tuple[Any, ...], *, decision: str = "promote", queued_batches: int = 0
) -> dict[str, Any]:
    """Earn a reservation using real dataset, candidate training and comparison."""
    _, _, _, children, _, advance = runtime
    assert advance()
    assert _run(children["dataset_worker"])
    assert _run(children["training_worker"])
    for _ in range(queued_batches):
        assert _run(children["reevaluation"])
    assert _run(children["training_worker"])
    result = _observe(runtime)
    assert result["comparison"]["decision"] == decision
    assert (
        result["comparison"]["candidate_loss"] < result["comparison"]["incumbent_loss"]
    ) == (decision == "promote")
    return result


def test_real_repeated_promotions_close_refill_and_resume_both_workers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every producer attempt wins the gap; the actual gate still bounds drain."""
    observations = []
    monkeypatch.setenv("CHIPIRON_BOOTSTRAP_TRACE_DIR", str(tmp_path / "diagnostics"))
    monkeypatch.setenv("CHIPIRON_BOOTSTRAP_GRAPH_HISTORY_MAX_BYTES", "65536")
    with native_runtime(
        tmp_path / "refill", monkeypatch, reevaluation_rows=16
    ) as runtime:
        _, _, _, children, _, advance = runtime
        # Two actual successive improvements; later genuine comparisons may
        # retain the incumbent, which the separate retain control protects.
        for round_number in range(1, 3):
            original = _compare(runtime, queued_batches=2)
            assert original["learning"]["accepted_round"] == round_number
            packets = original["queued"]
            assert len(packets) == 2
            # The producer runs at every eligible gap, never being held idle by
            # the fixture. The production gate must refuse before job admission.
            assert not _run(children["reevaluation"])
            assert _observe(runtime) == original
            assert advance()
            drained = _observe(runtime)
            for key in (
                "cycle",
                "nodes",
                "epoch",
                "reservation",
                "deadline",
                "learning",
            ):
                assert drained[key] == original[key], key
            assert drained["generation"] == original["generation"] + 1
            assert drained["cursor"] == packets[-1]["next"]
            assert drained["queued"] == []
            assert all(not Path(packet["path"]).exists() for packet in packets)
            assert not _run(children["reevaluation"])
            assert _observe(runtime) == drained
            assert advance()
            promoted = _observe(runtime)
            assert promoted["epoch"] == round_number
            assert promoted["reservation"] is None
            assert promoted["cycle"] == original["cycle"]
            assert promoted["learning"] == original["learning"]
            assert promoted["cursor"] == drained["cursor"]
            assert promoted["applications"] == drained["applications"]
            assert _run(children["reevaluation"])
            new_packet = _observe(runtime)["queued"][0]
            assert new_packet["model"] != packets[-1]["model"]
            assert advance()
            resumed = _observe(runtime)
            assert resumed["cycle"] == original["cycle"] + 1
            assert resumed["cursor"] == new_packet["next"]
            assert resumed["deadline"] == original["deadline"]
            observations.extend((original, drained, promoted, resumed))
        native_cut(runtime, reason="pause")
    (tmp_path / "refill-witness.json").write_text(json.dumps(observations, indent=2))


@pytest.mark.parametrize("reevaluation_rows", [2, 128])
def test_next_comparison_cannot_starve_reevaluation_behind_growth_debt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, reevaluation_rows: int
) -> None:
    """Favor Growth/learning; a current-model packet must precede new closure."""
    from chipiron.environments.morpion.bootstrap.promotion import (
        current_model_reevaluated,
    )

    with native_runtime(
        tmp_path / "fair", monkeypatch, reevaluation_rows=reevaluation_rows
    ) as runtime:
        _, paths, growth, children, _, advance = runtime
        _compare(runtime, queued_batches=1)
        assert not _run(children["reevaluation"])
        assert advance()  # Drain the first incumbent's packet.
        assert not _run(children["reevaluation"])
        assert advance()  # Activate, but deliberately give Reevaluation no turn.
        assert advance()  # Favor Growth, Dataset and Training immediately.
        assert _run(children["dataset_worker"])
        assert _run(children["training_worker"])
        before = _observe(runtime)
        assert before["epoch"] == 1 and before["reservation"] is None
        assert not _run(children["training_worker"])
        assert _observe(runtime) == before
        # The existing two-cycle promotion-debt gate is reached, not relaxed.
        assert advance()
        assert advance()
        assert not advance()
        # A newer Ready must not bypass the serial learner's pending comparison.
        # Discovery yields rather than offering a cohort that admission rejects.
        assert _run(children["dataset_worker"])
        assert not _run(children["training_worker"])
        waiting = _observe(runtime)
        assert waiting["reservation"] is None
        native_cut(runtime)
        saved = load_bootstrap_run_state(paths.run_state_path)
        assert not current_model_reevaluated(paths, saved)
        cold, restored, sources, models = initialize_live_growth(
            growth.launcher, paths, saved
        )
        try:
            assert restored == saved
            assert not current_model_reevaluated(paths, restored)
        finally:
            cold.discard_uncommitted_runtime()
            models.close()
            sources.close()
        assert _run(children["reevaluation"])
        packet = _observe(runtime)["queued"][0]
        packet_path = Path(packet["path"])
        original_packet = packet_path.read_bytes()
        original_root = live_state.root_path(paths).read_bytes()
        # The prerequisite uses the same identity validator as later acceptance;
        # a forged model envelope, cursor or scientific source cannot open it.
        for field in ("model", "cursor", "source"):
            damaged = json.loads(original_packet)
            envelope = damaged["metadata"][TRANSACTION_KEY]
            if field == "model":
                envelope["model"]["sha256"] = "0" * 64
            elif field == "cursor":
                envelope["next_cursor"]["evaluator_name"] = "another-model"
            else:
                envelope["source"]["source"]["generation"] += 1
            packet_path.write_text(json.dumps(damaged))
            with growth_receipt_ownership(paths):
                current = live_state.scientific_state(
                    live_state.read_owned(paths, growth.incarnation)
                )
                with pytest.raises(ValueError):
                    current_model_reevaluated(paths, current)
            assert live_state.root_path(paths).read_bytes() == original_root
            packet_path.write_bytes(original_packet)
        native_cut(runtime)
        queued_cut = load_bootstrap_run_state(paths.run_state_path)
        cold, restored, sources, models = initialize_live_growth(
            growth.launcher, paths, queued_cut
        )
        try:
            assert restored == queued_cut
            with growth_receipt_ownership(paths):
                assert current_model_reevaluated(paths, restored)
        finally:
            cold.discard_uncommitted_runtime()
            models.close()
            sources.close()
        # No accepted current-model cursor yet, and ordinary Growth is blocked.
        assert not advance()
        assert _run(children["training_worker"])
        compared = _observe(runtime)
        assert compared["comparison"] is not None
        decision = compared["comparison"]["decision"]
        assert decision == (
            "promote"
            if compared["comparison"]["candidate_loss"]
            < compared["comparison"]["incumbent_loss"]
            else "retain"
        )
        assert advance()  # Accepted drain, or genuine retain resolution.
        assert advance()  # Activation, or normal Growth applying the packet.
        after = _observe(runtime)
        assert after["cursor"] == packet["next"]
        assert after["reservation"] is None
        assert after["epoch"] == 1 + int(decision == "promote")
        assert after["deadline"] == before["deadline"]
        assert advance()
        assert _observe(runtime)["cycle"] > waiting["cycle"]
        native_cut(runtime, reason="pause")


def test_real_retention_resolves_without_draining_or_synthetic_growth(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A genuine stronger incumbent is retained without mutating queued EMA work."""
    model_args = MorpionRegressorArgs(
        model_kind="linear", feature_subset_name="zero_moves", feature_names=("moves",)
    )
    seed = tmp_path / "incumbent"
    with bootstrap_execution(
        MorpionBootstrapArgs(
            tmp_path / "retain",
            training_device="cpu",
            execution_profile="strict_math",
            torch_intra_op_threads=1,
            torch_inter_op_threads=1,
        ),
        process_start=True,
    ):
        model = build_morpion_regressor(model_args)
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.zero_()
            list(model.parameters())[-1].fill_(50.0)
        save_morpion_model_bundle(model, seed, model_args=model_args)
    with native_runtime(tmp_path / "retain", monkeypatch, seed_model=seed) as runtime:
        _, _, _, children, owner, advance = runtime
        _compare(runtime, decision="retain")
        assert _run(children["reevaluation"])
        before = _observe(runtime)
        graph = fingerprint(owner.runner)
        assert advance()
        after = _observe(runtime)
        assert after["reservation"] is None
        for key in (
            "generation",
            "cycle",
            "nodes",
            "epoch",
            "cursor",
            "queued",
            "applications",
            "deadline",
        ):
            assert after[key] == before[key], key
        assert fingerprint(owner.runner) == graph
        native_cut(runtime, reason="pause")


def test_pending_promotion_cut_restores_comparison_cursor_and_graph(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A real cut preserves an unresolved authentic promotion and accepted EMA."""
    with native_runtime(tmp_path / "pending-cut", monkeypatch) as runtime:
        _, paths, growth, children, owner, advance = runtime
        original = _compare(runtime, queued_batches=1)
        assert not _run(children["reevaluation"])
        assert advance()
        before = _observe(runtime)
        assert before["reservation"] == original["reservation"]
        authority_bytes = live_state.root_path(paths).read_bytes()
        with (
            growth_receipt_ownership(paths),
            pytest.raises(ValueError, match="another incarnation"),
        ):
            live_state.admit_owned(
                paths, "obsolete-incarnation", "growth", growth.identity, "obsolete-job"
            )
        assert live_state.root_path(paths).read_bytes() == authority_bytes
        graph, native = fingerprint(owner.runner), payload(owner.runner)
        native_cut(runtime, reason="pause")
        saved = load_bootstrap_run_state(paths.run_state_path)
        cold, restored, sources, models = initialize_live_growth(
            growth.launcher, paths, saved
        )
        try:
            assert restored == saved
            assert fingerprint(cold) == graph and payload(cold) == native
            reserved = reservation(paths, restored)
            assert (
                reserved is not None
                and record_ref(reserved).to_metadata() == before["reservation"]
            )
            assert (
                restored.metadata[TRANSACTION_KEY]["accepted_cursor"]
                == before["cursor"]
            )
            assert _applications(cold.prediction_origins()) == before["applications"]
        finally:
            cold.discard_uncommitted_runtime()
            models.close()
            sources.close()


@pytest.mark.parametrize(
    "failure", ["interruption", "expired_deadline", "stale_revision"]
)
def test_unaccepted_promotion_drain_never_acknowledges_packet(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    """A mutation interrupted before acceptance fences RAM and retains recovery."""
    with native_runtime(tmp_path / failure, monkeypatch) as runtime:
        _, paths, growth, children, owner, advance = runtime
        _compare(runtime, queued_batches=1)
        native_cut(runtime)
        durable = paths.run_state_path.read_bytes()
        assert not _run(children["reevaluation"])
        before = _observe(runtime)
        packets = {
            Path(p["path"]): Path(p["path"]).read_bytes() for p in before["queued"]
        }
        assert packets
        accept = live_state.accept_owned

        def interrupted(*args: Any, **kwargs: Any) -> Any:
            if failure == "interruption":
                message = "controlled pre-accept drain interruption"
                raise KeyboardInterrupt(message)
            if failure == "stale_revision":
                live_state.request_barrier_owned(
                    paths, growth.incarnation, reason="pause"
                )
                return accept(*args, **kwargs)
            with monkeypatch.context() as clock:
                clock.setattr(
                    live_state,
                    "time",
                    SimpleNamespace(monotonic=lambda: before["deadline"]),
                )
                return accept(*args, **kwargs)

        with monkeypatch.context() as fault:
            fault.setattr(live_state, "accept_owned", interrupted)
            with pytest.raises((KeyboardInterrupt, ValueError)) as caught:
                advance()
        if failure != "interruption":
            assert "lost its job, revision, deadline" in str(caught.value)
        root = json.loads(live_state.root_path(paths).read_bytes())
        assert root["phase"] == "FAILED"
        assert root["deadline"] == before["deadline"]
        assert root["state"]["generation"] == before["generation"]
        assert paths.run_state_path.read_bytes() == durable
        assert {p: p.read_bytes() for p in packets} == packets
        assert (
            _applications(owner.runner.prediction_origins()) == before["applications"]
        )
        with (
            growth_receipt_ownership(paths),
            pytest.raises(ValueError, match="authority missing"),
        ):
            live_state.read_owned(paths, growth.incarnation)


def test_real_inflight_batch_and_partial_pass_activation_boundaries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A real admitted inference survives closure; later dispatches must refuse."""
    observations: list[dict[str, Any]] = []
    with native_runtime(
        tmp_path / "admitted_packets", monkeypatch, reevaluation_rows=16
    ) as runtime:
        _, paths, growth, children, owner, advance = runtime
        assert advance()
        assert _run(children["reevaluation"])
        first = _observe(runtime)
        first_packet = first["queued"][0]
        assert advance()
        first_accepted = _observe(runtime)
        assert first_accepted["cursor"] == first_packet["next"]
        assert first_accepted["cursor"]["next_node_cursor"] is not None
        child = children["reevaluation"]
        assert child.stdin is not None
        child.stdin.write("run_paused_inference\n")
        child.stdin.flush()
        paused = _reply(child)
        assert paused["paused"] == "admitted_inference"
        with growth_receipt_ownership(paths):
            inflight = live_state.read_owned(paths, growth.incarnation)
            assert inflight["workers"]["reevaluation"]["job"] is not None
        with (
            (paths.pipeline_dir / ".reevaluation_producer.lock").open("a+b") as lock,
            pytest.raises(BlockingIOError),
        ):
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        # Training publishes the real winner while the earlier producer holds
        # its existing producer lock, before the next admission decision.
        assert _run(children["dataset_worker"])
        assert _run(children["training_worker"])
        assert _run(children["training_worker"])
        ready = _observe(runtime)
        assert ready["comparison"]["decision"] == "promote"
        assert ready["cursor"] == first_accepted["cursor"]
        assert _run(child, "continue")
        pending = _observe(runtime)
        packet = pending["queued"][0]
        assert packet["source"] == first_packet["source"]
        assert packet["model"] == first_packet["model"]
        assert advance()
        drained = _observe(runtime)
        assert drained["cursor"] == packet["next"]
        assert drained["cursor"]["next_node_cursor"] is not None
        observations.extend((ready, pending, drained))
        assert not _run(child)
        assert _observe(runtime) == drained
        assert drained["queued"] == []
        assert drained["cursor"]["next_node_cursor"] is not None
        before_switch = drained
        assert advance()
        promoted = _observe(runtime)
        assert promoted["epoch"] == 1 and promoted["reservation"] is None
        assert promoted["cursor"] == before_switch["cursor"]
        assert promoted["applications"] == before_switch["applications"]
        assert promoted["deadline"] == ready["deadline"]
        assert promoted["cycle"] == ready["cycle"]
        assert promoted["nodes"] == ready["nodes"]
        assert _run(child)
        resumed = _observe(runtime)
        following = resumed["queued"][0]
        assert following["model"] != packet["model"]
        assert following["source"] == packet["source"]
        patch = load_reevaluation_patch(Path(following["path"]))
        assert patch.start_cursor == before_switch["cursor"]["next_node_cursor"]
        assert not set(paused["nodes"]) & {row.node_id for row in patch.rows}
        assert advance()
        accepted = _observe(runtime)
        assert accepted["cursor"] == following["next"]
        assert accepted["cycle"] == ready["cycle"] + 1
        observations.extend((promoted, resumed, accepted))
        graph, native = fingerprint(owner.runner), payload(owner.runner)
        native_cut(runtime, reason="pause")
        saved = load_bootstrap_run_state(paths.run_state_path)
        cold, restored, sources, models = initialize_live_growth(
            growth.launcher, paths, saved
        )
        try:
            assert restored == saved
            assert fingerprint(cold) == graph and payload(cold) == native
            assert (
                restored.metadata[TRANSACTION_KEY]["accepted_cursor"]
                == accepted["cursor"]
            )
            assert _applications(cold.prediction_origins()) == accepted["applications"]
        finally:
            cold.discard_uncommitted_runtime()
            models.close()
            sources.close()
    (tmp_path / "admitted-packets-witness.json").write_text(
        json.dumps(
            {
                "production_gate_implemented": True,
                "policy": "admitted_packets",
                "already_admitted_batch_nodes": paused["nodes"],
                "new_batches_after_ready": 0,
                "observations": observations,
            },
            indent=2,
        )
    )


@pytest.mark.parametrize("boundary", ["activation_before_accept", "drain_before_ack"])
def test_real_boundary_interruption_keeps_last_durable_cut(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, boundary: str
) -> None:
    """Live refusal is fenced; cold recovery replays the prior complete cut only."""
    with native_runtime(tmp_path / boundary, monkeypatch) as runtime:
        _, paths, growth, children, owner, advance = runtime
        _compare(runtime, queued_batches=int(boundary == "drain_before_ack"))
        native_cut(runtime)
        saved = load_bootstrap_run_state(paths.run_state_path)
        durable = paths.run_state_path.read_bytes()
        graph, native = fingerprint(owner.runner), payload(owner.runner)
        durable_applications = _applications(owner.runner.prediction_origins())
        assert not _run(children["reevaluation"])
        before = _observe(runtime)
        packets = {
            Path(p["path"]): Path(p["path"]).read_bytes() for p in before["queued"]
        }

        def interrupt(*_args: Any, **_kwargs: Any) -> Any:
            raise KeyboardInterrupt(boundary)

        with monkeypatch.context() as fault:
            if boundary == "activation_before_accept":
                fault.setattr(live_state, "accept_owned", interrupt)
            else:
                fault.setattr(reevaluation_queue, "acknowledge", interrupt)
            with pytest.raises(KeyboardInterrupt, match=boundary):
                advance()
        failed = json.loads(live_state.root_path(paths).read_bytes())
        assert failed["phase"] == "FAILED"
        assert failed["deadline"] == before["deadline"]
        assert failed["state"]["generation"] == before["generation"] + int(
            boundary == "drain_before_ack"
        )
        assert paths.run_state_path.read_bytes() == durable
        assert {p: p.read_bytes() for p in packets} == packets
        with (
            growth_receipt_ownership(paths),
            pytest.raises(ValueError, match="authority missing"),
        ):
            live_state.read_owned(paths, growth.incarnation)
        cold, restored, sources, models = initialize_live_growth(
            growth.launcher, paths, saved
        )
        try:
            assert restored == saved
            assert fingerprint(cold) == graph and payload(cold) == native
            assert _applications(cold.prediction_origins()) == durable_applications
        finally:
            cold.discard_uncommitted_runtime()
            models.close()
            sources.close()
