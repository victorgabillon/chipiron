"""Real-service witnesses for promotion versus an adversarial rolling producer.

These finite schedules characterize current admission semantics, not an infinite
historical stall. IPC orders genuine services; no loss, packet, clock or comparison
is fabricated in the refill witness. A later admission-policy correction must
replace its starvation expectation with a finite activation bound.
"""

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


def _compare(runtime: tuple[Any, ...], *, decision: str = "promote") -> dict[str, Any]:
    """Earn a reservation using real dataset, candidate training and comparison."""
    _, _, _, children, _, advance = runtime
    assert advance()
    assert _run(children["dataset_worker"])
    assert _run(children["training_worker"])
    assert _run(children["training_worker"])
    result = _observe(runtime)
    assert result["comparison"]["decision"] == decision
    assert (
        result["comparison"]["candidate_loss"] < result["comparison"]["incumbent_loss"]
    ) == (decision == "promote")
    return result


def test_real_completed_pass_refill_can_defer_verified_promotion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Three finite passes delay a real winner; leaving one empty turn activates it."""
    observations = []
    with native_runtime(
        tmp_path / "refill", monkeypatch, reevaluation_rows=128
    ) as runtime:
        _, _, _, children, owner, advance = runtime
        original = _compare(runtime)
        observations.append(original)
        packet_ids: set[str] = set()
        sources = []
        # This is a fixed finite adversarial schedule, not a time-based retry.
        for pass_number in range(1, 4):
            before_pass = _observe(runtime)
            source_generation = before_pass["generation"]
            sources.append(source_generation)
            # At most one packet per source node; the actual producer decides
            # rows, cursor continuation and completion. No synthetic packet.
            for _ in range(before_pass["nodes"]):
                assert _run(children["reevaluation"])
                queued = _observe(runtime)
                assert len(queued["queued"]) == 1
                packet = queued["queued"][0]
                assert packet["source"] == source_generation
                assert packet["id"] not in packet_ids
                packet_ids.add(packet["id"])
                assert advance()
                drained = _observe(runtime)
                observations.extend((queued, drained))
                assert drained["generation"] == queued["generation"] + 1
                assert drained["cycle"] == original["cycle"]
                assert drained["nodes"] == original["nodes"]
                assert drained["epoch"] == original["epoch"] == 0
                assert drained["reservation"] == original["reservation"]
                assert drained["comparison"] == original["comparison"]
                assert drained["deadline"] == original["deadline"]
                assert drained["queued"] == []
                assert drained["cursor"] == packet["next"]
                assert not Path(packet["path"]).exists()
                accepted = [
                    entry["application"]["patch_id"]
                    for entry in drained["applications"].values()
                ]
                assert len(accepted) == len(set(accepted))
                assert set(accepted) == packet_ids
                if drained["cursor"]["next_node_cursor"] is None:
                    assert drained["cursor"]["completed_full_pass_count"] == pass_number
                    break
            else:
                pytest.fail("Real rolling pass exceeded its finite source-node bound")
        assert sources == sorted(set(sources))
        before_switch = _observe(runtime)
        assert advance()  # No producer admission between this drain and Growth.
        promoted = _observe(runtime)
        observations.append(promoted)
        assert promoted["epoch"] == 1 and promoted["reservation"] is None
        assert promoted["generation"] == before_switch["generation"] + 1
        assert promoted["cycle"] == original["cycle"]
        assert promoted["nodes"] == original["nodes"]
        assert promoted["applications"] == before_switch["applications"]
        assert owner.runner is not None
        assert advance()
        assert _observe(runtime)["cycle"] == original["cycle"] + 1
        native_cut(runtime, reason="pause")
    (tmp_path / "refill-witness.json").write_text(json.dumps(observations, indent=2))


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
        original = _compare(runtime)
        assert _run(children["reevaluation"])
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
        _compare(runtime)
        native_cut(runtime)
        durable = paths.run_state_path.read_bytes()
        assert _run(children["reevaluation"])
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
