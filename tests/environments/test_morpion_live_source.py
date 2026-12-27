"""Logical input bytes need accepted authority and never claim checkpoint identity."""

from dataclasses import replace
from typing import TYPE_CHECKING

import pytest

from chipiron.environments.morpion.bootstrap import (
    continuous_publication as publication,
)
from chipiron.environments.morpion.bootstrap import live_source
from chipiron.environments.morpion.bootstrap.bootstrap_args import MorpionBootstrapArgs
from chipiron.environments.morpion.bootstrap.bootstrap_paths import (
    MorpionBootstrapPaths,
)
from chipiron.environments.morpion.bootstrap.config import (
    bootstrap_config_from_args,
    bootstrap_config_sha256,
    save_bootstrap_config,
)
from chipiron.environments.morpion.bootstrap.continuous_contract import Policy, Source
from chipiron.environments.morpion.bootstrap.continuous_publication import put_proof
from chipiron.environments.morpion.bootstrap.continuous_transitions import initialize
from chipiron.environments.morpion.bootstrap.generation_publication_io import (
    object_digest,
)
from chipiron.environments.morpion.bootstrap.learning_policy import (
    MorpionContinualLearningPolicy,
)
from chipiron.environments.morpion.bootstrap.live_state import KEY
from chipiron.environments.morpion.bootstrap.reevaluation_transaction import (
    TRANSACTION_KEY,
    initial_transaction,
)
from chipiron.environments.morpion.bootstrap.run_state import (
    initialize_bootstrap_run_state,
)
from chipiron.environments.morpion.bootstrap.worker_result_io import workspace_epoch
from tests.environments.test_morpion_continuous_runtime import candidate_family

if TYPE_CHECKING:
    from pathlib import Path


def test_orphan_or_changed_input_descriptor_cannot_become_authority(
    tmp_path: Path,
) -> None:
    """Only the exact record accepted by the scientific owner grants consumer input."""
    paths = MorpionBootstrapPaths.from_work_dir(tmp_path)
    config, model = "a" * 64, "b" * 64
    state = replace(
        initialize_bootstrap_run_state(),
        metadata={KEY: {"mode": "live"}, "bootstrap_config_hash": config},
    )
    input_ref = put_proof(paths, {"fixture": "owner-created selected facts"})
    record = live_source.prepare_source(
        paths,
        state,
        incarnation="run-1",
        producer={"config_sha256": config, "evaluator": model},
        model={"sha256": model},
        inputs={"selected": input_ref},
        cycle=1,
        incumbent_epoch=0,
    )
    source = Source.from_metadata(record["source"])
    with pytest.raises(ValueError, match="Missing or ambiguous"):
        live_source.read_source(paths, state, source)
    accepted = replace(
        state,
        generation=1,
        cycle_index=0,
        metadata={**state.metadata, KEY: {"mode": "live", "sources": [record]}},
    )
    descriptor = live_source.read_source(paths, accepted, source)
    assert descriptor["inputs"]["selected"] == input_ref.to_metadata()
    assert "checkpoint_sha256" not in descriptor
    assert descriptor["contract"] == "live_scientific_v1"
    with pytest.raises(ValueError, match="identity differs"):
        live_source.read_source(paths, accepted, replace(source, incumbent_epoch=1))
    path = paths.work_dir / record["descriptor"]["path"]
    path.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="bytes changed"):
        live_source.read_source(paths, accepted, source)


def test_continuous_source_uses_live_identity_and_actual_policy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Existing continuous scheduling binds a logical source without a fake capsule."""
    paths = MorpionBootstrapPaths.from_work_dir(tmp_path)
    policy = Policy()
    monkeypatch.setenv("CHIPIRON_SHARED_PREPARATION", "1")
    config = bootstrap_config_from_args(
        MorpionBootstrapArgs(
            work_dir=tmp_path,
            learning_schedule=policy,
            continual_learning=MorpionContinualLearningPolicy(
                automatic_activation=True
            ),
            pipeline_mode="artifact_pipeline",
            runtime_checkpoint_format="sharded",
            training_export_mode="sharded",
            save_after_seconds=0.0,
            evaluators_config=candidate_family(),
        )
    )
    save_bootstrap_config(config, paths.bootstrap_config_path)
    digest, model = bootstrap_config_sha256(config), "b" * 64
    previous = replace(
        initialize_bootstrap_run_state(),
        metadata={
            KEY: {"mode": "live"},
            "bootstrap_config_hash": digest,
            TRANSACTION_KEY: initial_transaction(),
            "continual_learning": {
                "schema_version": 4,
                "learning_schedule_sha256": policy.digest(),
            },
        },
    )
    frame = initialize(object_digest(workspace_epoch(previous)), digest, policy=policy)
    previous = replace(
        previous,
        metadata={**previous.metadata, publication.KEY: frame.state.to_metadata()},
    )
    record = live_source.prepare_source(
        paths,
        previous,
        incarnation="actual-policy",
        producer={"config_sha256": digest, "evaluator": model},
        model={"sha256": model},
        inputs={"selected": put_proof(paths, {"facts": []})},
        cycle=1,
        incumbent_epoch=0,
    )
    accepted = replace(
        previous,
        generation=1,
        cycle_index=0,
        metadata={**previous.metadata, KEY: {"mode": "live", "sources": [record]}},
    )
    source = publication.source(paths, accepted, 1)
    assert source == Source.from_metadata(record["source"])
    assert publication.authenticate_source(paths, accepted, source) == record
    assert "generation_publication" not in accepted.metadata
    with pytest.raises(ValueError, match="scientific clocks"):
        publication.source(paths, replace(accepted, cycle_index=-1), 1)
