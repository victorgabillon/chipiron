"""Queued real neural predictions retain the native checkpoint/EMA contract."""

from dataclasses import replace
from typing import TYPE_CHECKING, Any

import pytest

from chipiron.environments.morpion.bootstrap import reevaluation_queue as queue
from chipiron.environments.morpion.bootstrap.checkpoint_patch_receipts import (
    receipt_ledger,
)
from chipiron.environments.morpion.bootstrap.generation_publication_io import (
    growth_receipt_ownership,
)
from chipiron.environments.morpion.bootstrap.model_activation import (
    activate_model,
    prepare_model_activation_request,
)
from chipiron.environments.morpion.bootstrap.pipeline_artifacts import (
    load_reevaluation_patch,
)
from chipiron.environments.morpion.bootstrap.reevaluation_prediction_cache import (
    PredictionCache,
)
from chipiron.environments.morpion.bootstrap.reevaluation_transaction import (
    TRANSACTION_KEY,
)
from chipiron.environments.morpion.bootstrap.run_state import (
    load_bootstrap_run_state,
    save_bootstrap_run_state,
)
from tests.environments.morpion_activation_helpers import setup_activation
from tests.environments.morpion_fenced_dataset_helpers import local_leaderboard
from tests.environments.test_morpion_payload_retirement import grow
from tests.environments.test_morpion_rolling_reevaluation import inventory, propose

if TYPE_CHECKING:
    from pathlib import Path


def setup(root: Path, monkeypatch: Any) -> Any:
    """Prepare a disposable rolling EMA fixture with native model activation."""
    local_leaderboard(monkeypatch, root)
    return setup_activation(
        root,
        count=8,
        rolling_reevaluation=True,
        model_only_activation=True,
        blend_alpha=0.1,
    )


def enable(paths: Any, *, capacity: int = 4) -> None:
    """Explicit opt-in on a quiescent disposable fixture, never a production run."""
    state = load_bootstrap_run_state(paths.run_state_path)
    state = replace(
        state,
        metadata={
            **state.metadata,
            queue.KEY: {
                **queue.DEFAULT_POLICY,
                "capacity_rows": capacity,
                "chunk_rows": 1,
            },
        },
    )
    save_bootstrap_run_state(state, paths.run_state_path, durable=True)


def queued(paths: Any) -> Any:
    """Inspect the speculative queue while holding Growth receipt ownership."""
    with growth_receipt_ownership(paths):
        return queue.plan(paths, load_bootstrap_run_state(paths.run_state_path))


def test_fresh_queue_flag_is_sealed_and_restored(
    tmp_path: Path, monkeypatch: Any
) -> None:
    """The owner recipe enables real producers without modifying saved metadata."""
    from chipiron.environments.morpion.bootstrap.config import load_bootstrap_config
    from chipiron.environments.morpion.bootstrap.generation_publication_io import (
        capsule_path,
        publication_records,
        read_object,
        validate_capsule,
    )
    from chipiron.environments.morpion.bootstrap.launcher import _scientific_args

    root = tmp_path / "work"
    local_leaderboard(monkeypatch, root)
    args, paths, _ = setup_activation(
        root,
        count=8,
        model_only_activation=True,
        blend_alpha=0.1,
        queued_reevaluation=True,
    )
    state = load_bootstrap_run_state(paths.run_state_path)
    config = load_bootstrap_config(paths.bootstrap_config_path)
    assert queue.policy(state) == config.metadata[queue.KEY] == queue.DEFAULT_POLICY
    record = publication_records(state.metadata)[0]
    validate_capsule(root, record)
    sealed = read_object(capsule_path(root, record["id"], 3) / "bootstrap_config.json")
    assert sealed["metadata"][queue.KEY] == queue.DEFAULT_POLICY
    restored = _scientific_args(replace(args, queued_reevaluation=False), config)
    assert restored.queued_reevaluation
    before = paths.run_state_path.read_bytes()
    assert propose(restored).patch_written and propose(restored).patch_written
    assert len(queued(paths).chunks) == 2
    assert paths.run_state_path.read_bytes() == before
    grow(paths)
    assert not queued(paths).chunks


def test_cli_queue_opt_in_cannot_upgrade_old_configuration(tmp_path: Path) -> None:
    """Reject enabling the queue while restoring a pre-queue configuration."""
    from chipiron.environments.morpion.bootstrap.bootstrap_args import (
        MorpionBootstrapArgs,
    )
    from chipiron.environments.morpion.bootstrap.config import (
        bootstrap_config_from_args,
    )
    from chipiron.environments.morpion.bootstrap.launcher import (
        _bootstrap_args_with_persisted_config,
        launcher_args_from_cli,
    )

    parsed = launcher_args_from_cli([
        "--scientific",
        "--scientific-operation",
        "prepare-continuous",
        "--work-dir",
        str(tmp_path / "fresh"),
        "--queued-reevaluation",
    ])
    assert parsed.bootstrap_args.queued_reevaluation
    original = MorpionBootstrapArgs(work_dir=tmp_path / "old")
    old_config = bootstrap_config_from_args(original)
    assert queue.KEY not in old_config.metadata
    with pytest.raises(ValueError, match="fresh preparation"):
        _bootstrap_args_with_persisted_config(
            parsed.bootstrap_args, persisted_config=old_config
        )


def test_compute_ahead_grouped_native_commit_and_continue(
    tmp_path: Path, monkeypatch: Any
) -> None:
    """Commit computed chunks together and resume from the accepted cursor."""
    args, paths, _ = setup(tmp_path / "work", monkeypatch)
    enable(paths, capacity=2)
    initial = paths.run_state_path.read_bytes()
    source = inventory(paths, 1)
    assert propose(args).patch_written
    assert propose(args).patch_written
    pending = queued(paths)
    assert [r.node_id for c in pending.chunks for r in c.patch.rows] == list(source[:2])
    assert len(pending.chunks) == 2
    assert not paths.pipeline_reevaluation_patch_path.exists()
    assert paths.run_state_path.read_bytes() == initial
    assert propose(args).reason == "queue_full"
    before_bytes = paths.run_state_path.read_bytes()
    with growth_receipt_ownership(paths):
        queue.promote(paths, load_bootstrap_run_state(paths.run_state_path))
    group = load_reevaluation_patch(paths.pipeline_reevaluation_patch_path)
    assert len(group.rows) == 2 and len(group.metadata[queue.GROUP_KEY]) == 2
    assert paths.run_state_path.read_bytes() == before_bytes
    state = grow(paths)
    receipt = receipt_ledger(state)[group.patch_id]
    assert receipt.rows_requested == 2
    assert (
        state.metadata[TRANSACTION_KEY]["accepted_cursor"]
        == group.metadata[TRANSACTION_KEY]["next_cursor"]
    )
    assert not list(queue.directory(paths).glob("*.json"))
    assert not paths.pipeline_reevaluation_patch_path.exists()
    assert propose(args).patch_written
    assert queued(paths).chunks[0].patch.start_cursor == source[2]


def test_compute_while_group_is_pending_and_tail_survives_ack(
    tmp_path: Path, monkeypatch: Any
) -> None:
    """Keep the uncommitted tail when Growth acknowledges an earlier group."""
    args, paths, _ = setup(tmp_path / "work", monkeypatch)
    enable(paths)
    assert propose(args).patch_written
    with growth_receipt_ownership(paths):
        queue.promote(paths, load_bootstrap_run_state(paths.run_state_path))
    group = paths.pipeline_reevaluation_patch_path.read_bytes()
    assert propose(args).patch_written
    assert paths.pipeline_reevaluation_patch_path.read_bytes() == group
    assert len(queued(paths).chunks) == 2
    grow(paths)
    remaining = queued(paths).chunks
    assert len(remaining) == 1
    grow(paths)
    assert not queued(paths).chunks


def test_ack_interruption_replays_no_second_ema(
    tmp_path: Path, monkeypatch: Any
) -> None:
    """Recover partial acknowledgement without applying a second EMA observation."""
    args, paths, _ = setup(tmp_path / "work", monkeypatch)
    enable(paths)
    assert propose(args).patch_written and propose(args).patch_written
    original = queue.acknowledge
    receipts = []

    def interrupt(paths: Any, patch: Any) -> None:
        state = load_bootstrap_run_state(paths.run_state_path)
        receipts.append(receipt_ledger(state)[patch.patch_id])
        first = queue.directory(paths) / (
            patch.metadata[queue.GROUP_KEY][0]["id"] + ".json"
        )
        first.unlink()  # crash after part of acknowledgement, not before commit
        message = "injected acknowledgement interruption"
        raise OSError(message)

    with monkeypatch.context() as fault:
        fault.setattr(queue, "acknowledge", interrupt)
        with pytest.raises(OSError, match="injected"):
            grow(paths)
    committed = load_bootstrap_run_state(paths.run_state_path)
    assert receipts and receipts[0].committed_generation == committed.generation
    assert paths.pipeline_reevaluation_patch_path.exists()
    assert propose(args).reason == "queue_acknowledgement_pending"
    assert queue.acknowledge is original
    grow(paths)
    assert (
        receipt_ledger(load_bootstrap_run_state(paths.run_state_path))[
            receipts[0].patch_id
        ]
        == receipts[0]
    )
    assert not list(queue.directory(paths).glob("*.json"))


def test_activation_drains_legacy_mailbox_and_queued_tail(
    tmp_path: Path, monkeypatch: Any
) -> None:
    """Drain both publication forms before activating a different model."""
    args, paths, _ = setup(tmp_path / "work", monkeypatch)
    assert propose(args).patch_written  # pre-upgrade legacy singleton
    legacy = load_reevaluation_patch(paths.pipeline_reevaluation_patch_path)
    enable(paths)
    assert propose(args).patch_written and propose(args).patch_written
    tail = queued(paths).chunks[-1].patch
    request = prepare_model_activation_request(paths, training_generation=1)
    state = activate_model(paths, request)
    ledger = receipt_ledger(state)
    assert legacy.patch_id in ledger and tail.patch_id in ledger
    assert not list(queue.directory(paths).glob("*.json"))
    assert not paths.pipeline_reevaluation_patch_path.exists()
    assert (
        state.metadata[TRANSACTION_KEY]["accepted_cursor"]
        == tail.metadata[TRANSACTION_KEY]["next_cursor"]
    )
    assert propose(args).patch_written
    assert (
        queued(paths).chunks[0].patch.metadata[TRANSACTION_KEY]["model"]
        == request["candidate"]
    )


def test_forged_queue_chain_refuses_without_mutating_authority(
    tmp_path: Path, monkeypatch: Any
) -> None:
    """Refuse a damaged cursor chain without advancing committed run state."""
    import json

    args, paths, _ = setup(tmp_path / "work", monkeypatch)
    enable(paths)
    assert propose(args).patch_written and propose(args).patch_written
    second = queued(paths).chunks[1].path
    data = json.loads(second.read_text())
    data["metadata"][TRANSACTION_KEY]["expected_cursor_sha256"] = "0" * 64
    second.write_text(json.dumps(data))
    before = paths.run_state_path.read_bytes()
    with pytest.raises(ValueError, match="fork or a missing"):
        grow(paths)
    assert paths.run_state_path.read_bytes() == before


def test_raw_prediction_cache_reopens_and_rejects_position_alias(
    tmp_path: Path,
) -> None:
    """Reuse persisted raw predictions only for the same model and position."""
    path = tmp_path / "predictions.sqlite3"
    with PredictionCache(path, max_bytes=1024 * 1024).batch() as cache:
        assert cache.get("model1:recipe", "0", "position") is None
        cache.put("model1:recipe", "0", "position", 65.0)
    with PredictionCache(path, max_bytes=1024 * 1024).batch() as cache:
        assert cache.get("model1:recipe", "0", "position") == 65.0
        assert cache.get("model2:recipe", "0", "position") is None
        with pytest.raises(ValueError, match="different position"):
            cache.get("model1:recipe", "0", "other-position")


def test_reader_cache_tracks_frozen_sweep_and_queued_next_source(
    tmp_path: Path,
) -> None:
    """Keep the reader on its fixed sweep while Growth advances independently."""
    import json

    from chipiron.environments.morpion.bootstrap.reevaluation_reader_source import (
        reader_source,
    )

    state: dict[str, Any] = {
        "latest_tree_snapshot_path": "head-54",
        "metadata": {
            "atomic_reevaluation": {
                "schema_version": 3,
                "accepted_cursor": {
                    "tree_generation": 36,
                    "next_node_cursor": "103221",
                },
            },
            "durable_generation_publication_v1": {
                "generations": [
                    {"generation": 36, "tree_snapshot_path": "sweep-36"},
                    {"generation": 53, "tree_snapshot_path": "sweep-53"},
                ]
            },
        },
    }
    path = tmp_path / "run_state.json"
    path.write_text(json.dumps(state))
    assert reader_source(tmp_path) == "sweep-36"
    state["metadata"]["atomic_reevaluation"]["accepted_cursor"]["next_node_cursor"] = (
        None
    )
    state["metadata"][queue.KEY] = queue.DEFAULT_POLICY
    folder = tmp_path / "pipeline" / queue.KEY
    folder.mkdir(parents=True)
    (folder / "chunk.json").write_text(json.dumps({"tree_generation": 53}))
    path.write_text(json.dumps(state))
    assert reader_source(tmp_path) == "sweep-53"


def test_damaged_prediction_cache_value_refuses(tmp_path: Path) -> None:
    """Refuse a cached value whose recorded integrity digest no longer matches."""
    path = tmp_path / "cache.sqlite3"
    with PredictionCache(path, max_bytes=1024 * 1024).batch() as cache:
        cache.put("model:recipe", "0", "input", 65.0)
        cache.connection.execute("UPDATE predictions SET value=6.5")
    with (
        PredictionCache(path, max_bytes=1024 * 1024).batch() as cache,
        pytest.raises(ValueError, match="invalid value"),
    ):
        cache.get("model:recipe", "0", "input")
