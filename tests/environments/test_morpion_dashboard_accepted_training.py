"""Accepted learning views must never treat an orphan proposal as scientific progress."""

import hashlib
import json
from typing import TYPE_CHECKING, Any

import pytest

if TYPE_CHECKING:
    from pathlib import Path

from chipiron.environments.morpion.bootstrap.dashboard.accepted_training_history import (
    load_accepted_training,
)
from chipiron.environments.morpion.bootstrap.dashboard.performance_evidence import (
    EvidenceReader,
)


def _fixture(root: Path, *, live: bool) -> tuple[dict[str, Any], Path]:
    attempt = "a" * 32
    path = root / "training_publications_v1/objects" / attempt / "proposal.json"
    path.parent.mkdir(parents=True)
    proposal = {
        "admission": {"attempt_id": attempt, "generation": 7, "round_number": 3},
        "status": {
            "generation": 7,
            "status": "done",
            "evaluator_results": {
                "linear_5": {"train_loss": 2.0, "validation_loss": 3.0}
            },
            "metadata": {
                "learned_cohort_v1": {"round_number": 3},
                "round_performance": {"started_unix_s": 10.0, "finished_unix_s": 20.0},
            },
        },
        "models": {"linear_5": {"path": "model", "sha256": "b" * 64}},
    }
    raw = json.dumps(proposal).encode()
    path.write_bytes(raw)
    record = {
        "generation": 7,
        "source": {"generation": 7},
        "accepted_training": {
            "attempt_id": attempt,
            "descriptor_sha256": hashlib.sha256(raw).hexdigest(),
        },
    }
    key = "live_checkpoint_v1" if live else "durable_generation_publication_v1"
    payload = (
        {"mode": "live", "sources": [record]} if live else {"generations": [record]}
    )
    return {"metadata": {key: payload}}, path


@pytest.mark.parametrize("live", [False, True])
def test_accepted_training_keeps_metrics_and_inherited_identity(
    tmp_path: Path, live: bool
) -> None:
    """Both accepted authorities preserve losses and scientific round identity."""
    state, _ = _fixture(tmp_path, live=live)
    warnings: list[str] = []
    rows = load_accepted_training(EvidenceReader(tmp_path, warnings), state, {"a" * 32})
    assert len(rows) == 1
    assert rows[0]["evaluator_results"]["linear_5"]["validation_loss"] == 3.0
    assert rows[0]["_dashboard"]["learning_round"] == 3
    assert rows[0]["_dashboard"]["inherited"] is True
    assert rows[0]["_dashboard"]["finished_unix_s"] == 20.0
    assert not warnings


@pytest.mark.parametrize(
    "damage", ["missing", "corrupt", "unfinished", "identity", "round"]
)
def test_accepted_training_refuses_bad_evidence(tmp_path: Path, damage: str) -> None:
    """Missing/tampered bytes or rehashed inconsistent proposals are not accepted."""
    state, path = _fixture(tmp_path, live=True)
    if damage == "missing":
        path.unlink()
    elif damage == "corrupt":
        path.write_text("{")
    else:
        proposal = json.loads(path.read_text())
        if damage == "unfinished":
            proposal["status"]["status"] = "running"
        elif damage == "identity":
            proposal["admission"]["attempt_id"] = "c" * 32
        else:
            proposal["status"]["metadata"]["learned_cohort_v1"]["round_number"] = 4
        raw = json.dumps(proposal).encode()
        path.write_bytes(raw)
        state["metadata"]["live_checkpoint_v1"]["sources"][0]["accepted_training"][
            "descriptor_sha256"
        ] = hashlib.sha256(raw).hexdigest()
    warnings: list[str] = []
    assert not load_accepted_training(EvidenceReader(tmp_path, warnings), state, set())
    assert warnings


def test_orphans_and_duplicate_copies_do_not_create_learning_rounds(
    tmp_path: Path,
) -> None:
    """A durable/live duplicate counts once; unselected proposals count zero times."""
    state, _ = _fixture(tmp_path, live=True)
    reader = EvidenceReader(tmp_path, [])
    assert not load_accepted_training(reader, {"metadata": {}}, set())
    record = state["metadata"]["live_checkpoint_v1"]["sources"][0]
    state["metadata"]["durable_generation_publication_v1"] = {"generations": [record]}
    assert len(load_accepted_training(reader, state, set())) == 1
    other = {**record, "generation": 8}
    state["metadata"]["durable_generation_publication_v1"] = {"generations": [other]}
    assert not load_accepted_training(reader, state, set())
