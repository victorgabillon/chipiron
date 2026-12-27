"""Logical input bytes need accepted authority and never claim checkpoint identity."""

from dataclasses import replace
from typing import TYPE_CHECKING

import pytest

from chipiron.environments.morpion.bootstrap import live_source
from chipiron.environments.morpion.bootstrap.bootstrap_paths import (
    MorpionBootstrapPaths,
)
from chipiron.environments.morpion.bootstrap.continuous_contract import Source
from chipiron.environments.morpion.bootstrap.continuous_publication import put_proof
from chipiron.environments.morpion.bootstrap.live_state import KEY
from chipiron.environments.morpion.bootstrap.run_state import (
    initialize_bootstrap_run_state,
)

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
