"""Actual game learning, configuration and cold continuation through one coordinator."""

import io
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import pytest
import torch

from chipiron.bootstrap.attempts import Pending
from chipiron.bootstrap.bounded_contract import Ref
from chipiron.bootstrap.compact.artifacts import (
    ownership,
    put_bytes,
    put_json,
    read_bytes,
    read_json,
)
from chipiron.bootstrap.compact.learning import load_candidate
from chipiron.bootstrap.compact.problem import Candidate, Settings, holdout, partition
from chipiron.bootstrap.compact.recovery import fresh, restore, save
from chipiron.bootstrap.compact.runner import (
    Application,
    demonstrate,
    load_settings,
    next_operation,
)
from chipiron.environments.integer_reduction.bootstrap.__main__ import (
    APPLICATION as INTEGER,
)
from chipiron.environments.nim.bootstrap.__main__ import APPLICATION as NIM
from chipiron.environments.nim.bootstrap.evaluation import report
from chipiron.environments.nim.bootstrap.learning import exact_rows, problem
from chipiron.environments.nim.bootstrap.search import NimBackend
from chipiron.learning.torch_runtime import configure_torch_process_threads

if TYPE_CHECKING:
    from pathlib import Path


@pytest.fixture(autouse=True, scope="module")
def cpu_threads() -> None:
    """Use the declared contributor CPU execution identity."""
    configure_torch_process_threads(intra_op=1, inter_op=1)


def test_nim_three_rounds_two_cold_processes(tmp_path: Path) -> None:
    """Learn from partial proof, activate, grow, and preserve both candidate lineages."""
    result = demonstrate(tmp_path, NIM)
    assert result["complete_roots_equal"] and result["cold_processes"] == 2
    rounds = result["second"]["rounds"]
    assert [r["round"] for r in rounds] == [1, 2, 3]
    assert rounds[0]["comparison"]["promoted"]
    assert rounds[0]["nodes_after_growth"] > rounds[0]["nodes_before_growth"]
    assert rounds[0]["reevaluation"]["applied"] > 0
    assert result["second"]["pending_updates"] == 1
    assert result["next"]["report"]["pending_updates"] == 0
    assert result["next"]["report"]["oracle"]["proved_values_correct"]
    assert result["next"]["report"]["oracle"]["optimal"]
    root = tmp_path / "uninterrupted"
    prior = {}
    for entry in rounds:
        training = read_json(root, Ref.from_metadata(entry["training"]))
        for name, metadata in training["candidates"].items():
            value = read_json(root, Ref.from_metadata(metadata))
            assert value["steps"] == entry["round"] * 32
            if name in prior:
                assert value["before"] == {
                    key: prior[name][key] for key in ("weights", "adam", "steps")
                }
                assert value["rng_before"] == prior[name]["rng_after"]
            prior[name] = value
    assert len({value["weights"] for value in prior.values()}) == 2
    assert len({value["adam"] for value in prior.values()}) == 2
    assert len({value["rng_after"] for value in prior.values()}) == 2


def test_integer_four_rounds_three_models_without_coordinator_changes(
    tmp_path: Path,
) -> None:
    """Vary model count, widths, activation and rounds with one immutable recipe."""
    settings = Settings(
        rounds=4,
        candidates=(
            Candidate("a", 3, 0.03, 72),
            Candidate("b", 5, 0.02, 93, "tanh"),
            Candidate("c", 7, 0.01, 114),
        ),
        validation_keys=(),
    )
    result = demonstrate(tmp_path, INTEGER, settings=settings)
    assert result["complete_roots_equal"]
    assert result["second"]["accepted_rounds"] == 4
    assert set(result["second"]["candidates"]) == {"a", "b", "c"}
    assert all(
        value["steps"] == 128 for value in result["second"]["candidates"].values()
    )
    with ownership(tmp_path / "restored"), pytest.raises(ValueError, match="recipe"):
        restore(
            tmp_path / "restored",
            problem=INTEGER.problem,
            settings=replace(settings, rounds=5),
            backend=INTEGER.backend("python", INTEGER.profile),
        )


@pytest.mark.parametrize("turn", ["white", "black"])
def test_winning_nim_learning_and_recovery(turn: str, tmp_path: Path) -> None:
    """A winning root has one optimal action, unlike the all-actions losing root."""
    backend = NimBackend(root_stones=11, turn=turn)
    science = problem(11, turn)
    settings = replace(NIM.defaults, rounds=2)
    with ownership(tmp_path):
        run = fresh(tmp_path, problem=science, settings=settings, backend=backend)
        run.run_round()
        run.enqueue_reevaluation()
        save(run)
        expected = run.search.fingerprint()
        run = restore(tmp_path, problem=science, settings=settings, backend=backend)
        assert run.search.fingerprint() == expected
        run.run_round()
        save(run)
        result = report(run)
        assert result["oracle"]["optimal_actions"] == ["3"]
        assert result["oracle"]["recommendation"] == "3"
        assert result["oracle"]["proved_values_correct"]
        assert all(value["steps"] == 64 for value in result["candidates"].values())


def test_holdout_excludes_every_physical_occurrence() -> None:
    """Transpositions at different depths cannot leak a held-out game into training."""
    search = NimBackend().fresh(lambda _: 20.0)
    search.grow(6)
    rows = exact_rows(search.observe(limit=512))
    keys = [row.key for row in rows]
    key = next(row.key for row in rows if keys.count(row.key) > 1 and not row.terminal)
    validation = holdout(rows, replace(NIM.defaults, validation_keys=(key,)))
    training = partition(rows, validation)
    assert all(row.key != key for row in training)
    assert training == tuple(row for row in rows if row.key != key)


def test_strict_parsley_settings_and_invalid_configuration(tmp_path: Path) -> None:
    """Use the installed public parser to construct nested candidates and reject typos."""
    config = tmp_path / "settings.yaml"
    config.write_text(
        "rounds: 4\ncandidates:\n  - {name: solo, width: 7, learning_rate: 0.02, seed: 9, activation: tanh}\nvalidation_keys: []\n"
    )
    settings = load_settings(config, NIM.defaults)
    assert settings.rounds == 4 and len(settings.candidates) == 1
    assert settings.candidates[0].activation == "tanh"
    assert settings.initial_growth_steps == NIM.defaults.initial_growth_steps
    config.write_text("rounnds: 4\n")
    with pytest.raises((ValueError, TypeError)):
        load_settings(config, NIM.defaults)
    with pytest.raises(ValueError, match="repeated candidate"):
        Settings(
            candidates=(Candidate("same", 3, 0.01, 1), Candidate("same", 4, 0.01, 2))
        )


def test_nim_rust_refuses_before_workspace(tmp_path: Path) -> None:
    """No silent algorithm or provider substitution for the missing native binding."""
    with pytest.raises(ValueError, match="no Python binding"):
        demonstrate(tmp_path / "missing", NIM, backend_name="rust")
    assert not (tmp_path / "missing").exists()


@pytest.mark.parametrize("application", [INTEGER, NIM])
def test_problem_and_backend_root_mismatch_refuses(
    application: Application, tmp_path: Path
) -> None:
    """The accepted scientific recipe must describe the graph actually constructed."""
    science = replace(
        application.problem, root_identity=(11, application.problem.root_identity[1])
    )
    with ownership(tmp_path), pytest.raises(ValueError, match="root disagrees"):
        fresh(
            tmp_path,
            problem=science,
            settings=application.defaults,
            backend=application.backend("python", application.profile),
        )
    assert not (tmp_path / "accepted.json").exists()


def test_failed_next_operation_requires_cold_restore(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Never save partly mutated continuation after growth fails beyond accepted work."""
    with ownership(tmp_path):
        run = fresh(
            tmp_path,
            problem=NIM.problem,
            settings=NIM.defaults,
            backend=NIM.backend("python", NIM.profile),
        )
        run.run_round()
        run.enqueue_reevaluation()
        save(run)
        accepted = (tmp_path / "accepted.json").read_bytes()

        def fail_growth(steps: int = 1) -> None:
            message = "injected growth failure"
            raise RuntimeError(message)

        monkeypatch.setattr(run.search, "grow", fail_growth)
        with pytest.raises(RuntimeError, match="growth failure"):
            next_operation(run, NIM.report)
        assert run.failed
        with pytest.raises(ValueError):
            save(run)
        assert (tmp_path / "accepted.json").read_bytes() == accepted
        restored = restore(
            tmp_path,
            problem=NIM.problem,
            settings=NIM.defaults,
            backend=NIM.backend("python", NIM.profile),
        )
        assert len(restored.pending) == 1


def test_other_candidate_rng_and_false_parent_lineage_refuse(tmp_path: Path) -> None:
    """Reject valid but foreign RNG bytes and a false resumed-candidate RNG claim."""
    with ownership(tmp_path):
        run = fresh(
            tmp_path,
            problem=NIM.problem,
            settings=NIM.defaults,
            backend=NIM.backend("python", NIM.profile),
        )
        run.run_round()
        save(run)
        parents = [run.parents[spec.name] for spec in run.settings.candidates]
        assert all(parent is not None for parent in parents)
        first, second = [
            read_json(tmp_path, parent) for parent in parents if parent is not None
        ]
        assert first["rng_after"] != second["rng_after"]

        def checkpoint(manifest: dict[str, Any]) -> dict[str, Any]:
            return torch.load(
                io.BytesIO(read_bytes(tmp_path, Ref.from_metadata(manifest["state"]))),
                weights_only=True,
            )

        altered = checkpoint(second)
        altered["rng"] = checkpoint(first)["rng"]
        buffer = io.BytesIO()
        torch.save(altered, buffer)
        second["state"] = put_bytes(tmp_path, buffer.getvalue(), "pt").to_metadata()
        before = (tmp_path / "accepted.json").read_bytes()
        with pytest.raises(ValueError, match="Candidate RNG changed"):
            load_candidate(
                tmp_path, put_json(tmp_path, second), run.settings.candidates[1]
            )
        assert (tmp_path / "accepted.json").read_bytes() == before

        ready, _ = run.prepare_dataset(2)
        with run.admit_training(ready, 2) as admitted:
            assert isinstance(admitted, Pending)
            result = run.publish_training(
                admitted.attempt, run.compute_training(admitted.attempt)
            )
            forged = read_json(tmp_path, result)
            name = run.settings.candidates[0].name
            manifest = read_json(
                tmp_path, Ref.from_metadata(forged["candidates"][name])
            )
            manifest["rng_before"] = second["rng_after"]
            forged["candidates"][name] = put_json(tmp_path, manifest).to_metadata()
            with pytest.raises(ValueError, match="optimizer/RNG history"):
                run.accept_training(put_json(tmp_path, forged))
            assert run.frame.state.last_accepted_round == 1
            run.accept_training(result)
            assert run.frame.state.last_accepted_round == 2
