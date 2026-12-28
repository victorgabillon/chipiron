"""Small real SQLite limits, transaction failures and deterministic recomputation."""

import json
import sqlite3
from typing import TYPE_CHECKING, Any

import pytest
import torch

from chipiron.environments.morpion.bootstrap.reevaluation_prediction_cache import (
    PredictionCache,
)

if TYPE_CHECKING:
    from pathlib import Path


def test_saturation_rotation_reopen_and_rollback(tmp_path: Path) -> None:
    """Several inference generations saturate without growing or losing authority."""
    path = tmp_path / "predictions.sqlite3"
    limit = 128 * 1024
    previous = None
    for generation in range(4):
        observation = f"model-{generation}:recipe"
        with PredictionCache(path, max_bytes=limit).batch(
            observation=observation, allow_recompute=True
        ) as cache:
            if previous is not None:
                assert (
                    cache.connection.execute(
                        "SELECT count(*) FROM predictions WHERE observation=?",
                        (previous,),
                    ).fetchone()[0]
                    == 0
                )
            for index in range(600):
                node = str(index)
                assert cache.get(observation, node, "position") is None
                cache.put(observation, node, "position", index / 7)
            assert 0 < cache.skipped_writes < 600
            assert cache.get(observation, "0", "position") == 0.0
            assert cache.connection.execute("PRAGMA page_count").fetchone()[0] <= 32
        assert path.stat().st_size <= limit
        with PredictionCache(path, max_bytes=limit).batch(
            observation=observation, allow_recompute=True
        ) as reopened:
            assert reopened.get(observation, "0", "position") == 0.0
            assert reopened.get(observation, "599", "position") is None
        previous = observation
    with (
        pytest.raises(RuntimeError, match="before packet publication"),
        PredictionCache(path, max_bytes=limit).batch(
            observation="next-model", allow_recompute=True
        ) as cache,
    ):
        cache.put("next-model", "new", "position", 8.0)
        message = "crash before packet publication"
        raise RuntimeError(message)
    with PredictionCache(path, max_bytes=limit).batch(
        observation="next-model", allow_recompute=True
    ) as cache:
        assert cache.get("next-model", "new", "position") is None
        cache.put("next-model", "new", "position", 8.0)
    with PredictionCache(path, max_bytes=limit).batch() as cache:
        assert cache.get("next-model", "new", "position") == 8.0


def test_unverified_inference_refuses_capacity_and_keeps_old_identity(
    tmp_path: Path,
) -> None:
    """Historical/non-deterministic callers cannot silently evict or recompute."""
    path = tmp_path / "cache.sqlite3"
    with PredictionCache(path, max_bytes=128 * 1024).batch() as cache:
        cache.put("old", "0", "position", 1.0)
    with (
        pytest.raises(ValueError, match="capacity exhausted"),
        PredictionCache(path, max_bytes=128 * 1024).batch(observation="new") as cache,
    ):
        for index in range(600):
            cache.put("new", str(index), "position", 2.0)
    with PredictionCache(path, max_bytes=128 * 1024).batch() as cache:
        assert cache.get("old", "0", "position") == 1.0
        assert cache.get("new", "0", "position") is None


@pytest.mark.parametrize(
    "code", [sqlite3.SQLITE_FULL, sqlite3.SQLITE_IOERR, sqlite3.SQLITE_CORRUPT]
)
def test_sqlite_failures_propagate_and_rollback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, code: int
) -> None:
    """SQLite FULL is ambiguous; never reinterpret an actual write error as a miss."""
    path = tmp_path / "cache.sqlite3"
    real_connect = sqlite3.connect

    class FaultConnection(sqlite3.Connection):
        fail = False

        def execute(self, sql: str, parameters: Any = (), /) -> sqlite3.Cursor:
            if self.fail and sql.startswith("INSERT"):
                error = sqlite3.OperationalError("injected storage failure")
                error.sqlite_errorcode = code
                raise error
            return super().execute(sql, parameters)

    monkeypatch.setattr(
        sqlite3, "connect", lambda path: real_connect(path, factory=FaultConnection)
    )
    with (
        pytest.raises(sqlite3.OperationalError, match="injected") as failure,
        PredictionCache(path, max_bytes=128 * 1024).batch(
            observation="model", allow_recompute=True
        ) as cache,
    ):
        cache.put("model", "0", "position", 1.0)
        assert isinstance(cache.connection, FaultConnection)
        cache.connection.fail = True
        cache.put("model", "1", "position", 2.0)
    assert failure.value.sqlite_errorcode == code
    with PredictionCache(path, max_bytes=128 * 1024).batch() as cache:
        assert cache.get("model", "0", "position") is None


def test_configured_cap_cannot_be_raised_by_existing_database(tmp_path: Path) -> None:
    """SQLite cannot lower max_page_count below extant pages; refuse that mismatch."""
    path = tmp_path / "cache.sqlite3"
    with PredictionCache(path, max_bytes=1024 * 1024).batch() as cache:
        for index in range(1000):
            cache.put("model", str(index), "position", 1.0)
    before = path.read_bytes()
    with pytest.raises(ValueError, match="configured byte limit"):
        PredictionCache(path, max_bytes=8192)
    assert path.read_bytes() == before


def test_real_sqlite_full_rolls_back_without_publishing_partial_cache(
    tmp_path: Path,
) -> None:
    """Reproduce SQLite's automatic transaction rollback, not just its error text."""
    path = tmp_path / "cache.sqlite3"
    with (
        pytest.raises(sqlite3.OperationalError) as failure,
        PredictionCache(path, max_bytes=128 * 1024).batch(
            observation="model", allow_recompute=True
        ) as cache,
    ):
        # Fault injection: a stricter engine limit than the admission policy.
        cache.connection.execute("PRAGMA max_page_count=2")
        for index in range(600):
            cache.put("model", str(index), "position", 1.0)
    assert failure.value.sqlite_errorcode == sqlite3.SQLITE_FULL
    with PredictionCache(path, max_bytes=128 * 1024).batch() as cache:
        assert (
            cache.connection.execute("SELECT count(*) FROM predictions").fetchone()[0]
            == 0
        )
        assert cache.connection.execute("PRAGMA integrity_check").fetchone()[0] == "ok"


def test_interrupted_bounded_retirement_can_be_reopened(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Partial cache-only maintenance never becomes partial scientific acceptance."""
    path = tmp_path / "cache.sqlite3"
    with PredictionCache(path, max_bytes=4 * 1024 * 1024).batch() as cache:
        for index in range(5000):
            cache.put("old", str(index), "position", 1.0)
    real_connect = sqlite3.connect

    class InterruptedConnection(sqlite3.Connection):
        deletes = 0

        def execute(self, sql: str, parameters: Any = (), /) -> sqlite3.Cursor:
            if sql.startswith("DELETE"):
                self.deletes += 1
                if self.deletes == 2:
                    message = "interrupted cache maintenance"
                    raise OSError(message)
            return super().execute(sql, parameters)

    with monkeypatch.context() as fault:
        fault.setattr(
            sqlite3,
            "connect",
            lambda path: real_connect(path, factory=InterruptedConnection),
        )
        with (
            pytest.raises(OSError, match="interrupted"),
            PredictionCache(path, max_bytes=4 * 1024 * 1024).batch(
                observation="z-new", allow_recompute=True
            ),
        ):
            pytest.fail("maintenance must fail before inference")
    with PredictionCache(path, max_bytes=4 * 1024 * 1024).batch() as cache:
        assert (
            cache.connection.execute("SELECT count(*) FROM predictions").fetchone()[0]
            == 5000 - 2048
        )
    with PredictionCache(path, max_bytes=4 * 1024 * 1024).batch(
        observation="z-new", allow_recompute=True
    ) as cache:
        assert (
            cache.connection.execute("SELECT count(*) FROM predictions").fetchone()[0]
            == 0
        )
        cache.put("z-new", "0", "position", 2.0)


def test_batch_identity_is_fixed(tmp_path: Path) -> None:
    """A cache maintenance decision cannot silently span two active models."""
    with PredictionCache(tmp_path / "cache.sqlite3", max_bytes=128 * 1024).batch(
        observation="model", allow_recompute=True
    ) as cache:
        with pytest.raises(ValueError, match="identity changed"):
            cache.get("other-model", "0", "position")
        with pytest.raises(ValueError, match="identity changed"):
            cache.put("other-model", "0", "position", 1.0)


def test_native_prediction_recompute_is_exact_without_rng_consumption(
    tmp_path: Path,
) -> None:
    """Actual model/scoring path agrees uncached, saturated and after cold reload."""
    from chipiron.environments.morpion.bootstrap.reevaluation_transaction import (
        GROWTH_NUMERIC_POLICY,
    )
    from chipiron.environments.morpion.bootstrap.reevaluation_worker import (
        MorpionActiveModelNodeReevaluationEvaluator,
    )
    from chipiron.environments.morpion.players.evaluators.neural_evaluator import (
        MorpionRegressorMasterEvaluator,
    )
    from chipiron.learning.torch_runtime import (
        TorchExecutionProfileError,
        configure_torch_process_threads,
        torch_execution_profile,
    )
    from tests.environments.test_morpion_anemone_runner import _make_model_bundle
    from tests.environments.test_morpion_bootstrap_reevaluation_worker import (
        _make_training_snapshot,
    )

    # strict_math scopes numerical policy, not the process-lifetime thread pools.
    # Match the native CPU worker recipe without relying on pytest CLI options.
    configure_torch_process_threads(intra_op=1, inter_op=1)
    with torch.random.fork_rng(devices=[]), torch_execution_profile("strict_math"):
        model = _make_model_bundle(tmp_path / "model")
        adapter = MorpionActiveModelNodeReevaluationEvaluator(
            model, GROWTH_NUMERIC_POLICY
        )
        assert adapter.can_recompute_predictions()
        snapshot = _make_training_snapshot(tuple(str(i) for i in range(100)))
        before = torch.get_rng_state().clone()
        expected = adapter.evaluate_node_window(snapshot.nodes)
        for identity in ("model-A", "model-B", "model-A"):
            adapter.observation_identity = identity
            with PredictionCache(
                tmp_path / "cache.sqlite3", max_bytes=128 * 1024
            ).batch(
                observation=identity,
                allow_recompute=adapter.can_recompute_predictions(),
            ) as cache:
                adapter.prediction_cache = cache
                assert adapter.evaluate_node_window(snapshot.nodes) == expected
                assert cache.skipped_writes > 0
            adapter.prediction_cache = None
        assert torch.equal(before, torch.get_rng_state())
        cold = MorpionActiveModelNodeReevaluationEvaluator(model, GROWTH_NUMERIC_POLICY)
        assert cold.can_recompute_predictions()
        assert cold.evaluate_node_window(snapshot.nodes) == expected
        loaded = cold.resolved_evaluator()
        assert isinstance(loaded, MorpionRegressorMasterEvaluator)
        assert isinstance(loaded.regressor, torch.nn.Module)
        loaded.regressor.train()
        assert not cold.can_recompute_predictions()
        loaded.regressor.eval()
        # A cached loaded module must not bypass the sealed execution profile.
        manifest_path = model / "morpion_manifest.json"
        manifest = json.loads(manifest_path.read_text())
        manifest["metadata"]["torch_execution_profile"]["intra_op_threads"] = 2
        manifest_path.write_text(json.dumps(manifest))
        with pytest.raises(
            TorchExecutionProfileError, match="profile provenance differs"
        ):
            cold.can_recompute_predictions()
    assert not cold.can_recompute_predictions()
