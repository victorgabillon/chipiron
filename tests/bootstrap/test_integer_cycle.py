"""One cold-process witness and compact refusal checks on actual production composition."""

import copy
import io
import json
import shutil
from typing import TYPE_CHECKING

import pytest
import torch

from chipiron.bootstrap.attempts import Pending
from chipiron.bootstrap.bounded_contract import Ref
from chipiron.environments.integer_reduction.bootstrap.__main__ import demonstrate
from chipiron.environments.integer_reduction.bootstrap.artifacts import (
    ROOT_NAME,
    ownership,
    put_bytes,
    put_json,
    read_bytes,
    read_json,
    root_digest,
)
from chipiron.environments.integer_reduction.bootstrap.cycle import IntegerBootstrap
from chipiron.environments.integer_reduction.bootstrap.learning import (
    CANDIDATES,
    load_candidate,
)
from chipiron.environments.integer_reduction.bootstrap.recovery import (
    fresh,
    restore,
    save,
)
from chipiron.learning.torch_runtime import configure_torch_process_threads

if TYPE_CHECKING:
    from pathlib import Path

    from chipiron.environments.integer_reduction.bootstrap.cycle import Admission
    from chipiron.environments.integer_reduction.bootstrap.learning import Trained


@pytest.fixture(scope="module")
def accepted_first_round(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Share one immutable fixture; every refusal gets its own disposable copy."""
    configure_torch_process_threads(intra_op=1, inter_op=1)
    root = tmp_path_factory.mktemp("integer-first")
    with ownership(root):
        run = fresh(root)
        run.run_round()
        save(run)
    return root


@pytest.fixture
def root(accepted_first_round: Path, tmp_path: Path) -> Path:
    """Preserve the accepted source fixture, including failed-attempt evidence."""
    target = tmp_path / "run"
    shutil.copytree(accepted_first_round, target)
    return target


def test_two_rounds_two_cold_processes_and_next_native_operation(
    tmp_path: Path,
) -> None:
    """Compare complete accepted roots, graph/order/RNG, models, Adam and recommendations."""
    configure_torch_process_threads(intra_op=1, inter_op=1)
    result = demonstrate(tmp_path)
    assert result["cold_processes"] == 2 and result["complete_roots_equal"]
    first, second = result["first"], result["second"]
    assert first["accepted_rounds"] == 1
    assert [r["round"] for r in first["rounds"]] == [1]
    assert [r["round"] for r in second["rounds"]] == [1, 2]
    assert first["rounds"][0]["comparison"]["promoted"]
    for round_evidence in second["rounds"]:
        assert round_evidence["reevaluation"]["applied"] > 0
        assert round_evidence["reevaluation"]["ancestors"] > 0
        assert (
            round_evidence["nodes_after_growth"] > round_evidence["nodes_before_growth"]
        )
        assert (
            round_evidence["recommendation_before"]
            == round_evidence["recommendation_after_activation"]
        )
    assert (
        first["rounds"][0]["reevaluation"]["root_before"]
        != first["rounds"][0]["reevaluation"]["root_after"]
    )
    for name in (c.name for c in CANDIDATES):
        assert second["candidates"][name]["before"] == {
            key: first["candidates"][name][key] for key in ("weights", "adam", "steps")
        }
        assert second["candidates"][name]["steps"] == 64
    assert (
        result["next"]["recommendation"]
        in result["next"]["report"]["oracle"]["optimal_actions"]
    )
    assert second["pending_updates"] == 1
    assert result["next"]["report"]["pending_updates"] == 0
    for item in result["next"]["report"]["oracle"]["states"]:
        if item["exact"]:
            assert item["effective"] == item["optimal_value"]


@pytest.mark.parametrize(
    "field", ["game", "codec", "objective", "backend", "source_sha256", "execution"]
)
def test_foreign_scientific_identity_refuses(root: Path, field: str) -> None:
    """No codec or algorithm substitution is an ordinary resume."""
    document = json.loads((root / ROOT_NAME).read_text())
    document["science"]["recipe"][field] = "different"
    (root / ROOT_NAME).write_text(json.dumps(document))
    with (
        ownership(root),
        pytest.raises(ValueError, match="game, codec, objective, backend"),
    ):
        restore(root)


def test_changed_rows_and_omitted_optimizer_closure_refuse(
    root: Path, tmp_path: Path
) -> None:
    """Existing bytes alone cannot substitute for complete accepted recovery evidence."""
    document = json.loads((root / ROOT_NAME).read_text())
    candidate_ref = Ref.from_metadata(document["science"]["parents"]["small"])
    optimizer_ref = Ref.from_metadata(read_json(root, candidate_ref)["state"])
    incomplete = copy.deepcopy(document)
    incomplete["closure"] = [
        r for r in incomplete["closure"] if r["path"] != optimizer_ref.path
    ]
    (root / ROOT_NAME).write_text(json.dumps(incomplete))
    with ownership(root), pytest.raises(ValueError, match="omits"):
        restore(root)
    # A separate copy tests changed row bytes while retaining the original receipt.
    altered = tmp_path / "rows"
    shutil.copytree(root, altered)
    (altered / ROOT_NAME).write_text(json.dumps(document))
    dataset_ref = Ref.from_metadata(document["science"]["history"][0]["dataset"])
    rows = Ref.from_metadata(read_json(altered, dataset_ref)["rows"])
    (altered / rows.path).write_bytes(b"changed rows\n")
    with ownership(altered), pytest.raises(ValueError, match="changed"):
        restore(altered)


def test_stale_parents_incumbent_and_rows_refuse_before_cohort_acceptance(
    root: Path,
) -> None:
    """The real acceptance method rejects retargeting after actual training/publication."""
    with ownership(root):
        run = restore(root)
        ready, _ = run.prepare_dataset(2)
        with run.admit_training(ready, 2) as admitted:
            assert isinstance(admitted, Pending)
            result = run.publish_training(
                admitted.attempt, run.compute_training(admitted.attempt)
            )
            parents = dict(run.parents)
            incumbent = run.incumbent
            run.parents["wide"] = parents["small"]
            with pytest.raises(ValueError, match="Stale candidate parents"):
                run.accept_training(result)
            run.parents = parents
            assert parents["wide"] is not None
            run.incumbent = parents["wide"]
            with pytest.raises(ValueError, match="Stale incumbent"):
                run.accept_training(result)
            run.incumbent = incumbent
            forged = read_json(root, result)
            forged["rows"] = incumbent.to_metadata()
            with pytest.raises(ValueError, match="Changed training rows"):
                run.accept_training(put_json(root, forged))
            assert run.frame.state.last_accepted_round == 1
            run.accept_training(result)
            assert run.frame.state.last_accepted_round == 2


def test_missing_adam_never_reinitializes_and_duplicate_patch_is_inert(
    root: Path,
) -> None:
    """Corrupt model continuation and already-consumed inference cannot mutate science."""
    with ownership(root):
        run = restore(root)
        parent = run.parents["small"]
        assert parent is not None
        manifest = read_json(root, parent)
        checkpoint = torch.load(
            io.BytesIO(read_bytes(root, Ref.from_metadata(manifest["state"]))),
            weights_only=True,
        )
        del checkpoint["adam"]
        buffer = io.BytesIO()
        torch.save(checkpoint, buffer)
        manifest["state"] = put_bytes(root, buffer.getvalue(), "pt").to_metadata()
        with pytest.raises(ValueError, match="Missing optimizer state"):
            load_candidate(root, put_json(root, manifest), CANDIDATES[0])
        before = run.search.fingerprint()
        with pytest.raises(ValueError, match="Duplicate"):
            run.apply_reevaluation(run.applied[0])
        assert run.search.fingerprint() == before


def test_interrupted_publication_never_accepts_orphans(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Real computation/publication followed by death retains the previous complete root."""
    original = IntegerBootstrap.publish_training

    def interrupt(
        run: IntegerBootstrap, admission: Admission, trained: tuple[Trained, ...]
    ) -> Ref:
        original(run, admission, trained)
        message = "interrupted publication"
        raise RuntimeError(message)

    with ownership(root):
        run = restore(root)
        previous = root_digest(root)
        before = run.search.fingerprint()
        monkeypatch.setattr(IntegerBootstrap, "publish_training", interrupt)
        with pytest.raises(RuntimeError, match="interrupted"):
            run.run_round()
        assert root_digest(root) == previous
        with pytest.raises(ValueError, match="Failed incarnation"):
            save(run)
        restored = restore(root)
        assert restored.frame.state.last_accepted_round == 1
        assert restored.search.fingerprint() == before


def test_uncertain_commit_fences_until_cold_restore(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An error after pointer replacement cannot authorize continuing the old owner."""
    from chipiron.environments.integer_reduction.bootstrap import recovery

    original = recovery.atomic_json

    def interrupt(path: Path, data: dict[str, object]) -> None:
        original(path, data)
        message = "uncertain directory sync"
        raise OSError(message)

    with ownership(root):
        run = restore(root)
        run.enqueue_reevaluation()
        monkeypatch.setattr(recovery, "atomic_json", interrupt)
        with pytest.raises(OSError, match="uncertain"):
            save(run)
        with pytest.raises(ValueError, match="Failed incarnation"):
            run.run_round()
        restored = restore(root)
        assert restored.pending == run.pending
        assert restored.search.fingerprint() == run.search.fingerprint()
