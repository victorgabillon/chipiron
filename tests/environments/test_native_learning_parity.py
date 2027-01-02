"""Small real paired learning witness, reusing the existing application comparison."""

import copy
import json
import os
import subprocess
import sys
from dataclasses import fields
from pathlib import Path

import pytest


@pytest.mark.parametrize("variant", ["5T", "5D"])
def test_two_round_learning_and_cold_choice_parity(
    tmp_path: Path, variant: str
) -> None:
    """Two actual learning rounds, independent Adam histories and cold next choices."""
    extension, source = (
        os.getenv("ANEMONE_NATIVE_EXTENSION"),
        os.getenv("ANEMONE_NATIVE_SOURCE"),
    )
    if not extension or not source:
        pytest.skip("explicit optional bridge and reviewed source required")
    output = tmp_path / "paired"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "examples.native_shadow.learning_compare",
            "--anemone-source",
            source,
            "--extension",
            extension,
            "--output",
            str(output),
            "--variant",
            variant,
            "--opening",
            "selective_natural",
        ],
        check=True,
        timeout=160,
    )
    from chipiron.environments.morpion.bootstrap.prediction_origin_tracking import (
        GrowthPredictionOrigins,
    )

    volatile = {f.name for f in fields(GrowthPredictionOrigins) if not f.init}
    python_cut = json.loads((output / "python/cut/python/shadow.json").read_text())
    native_cut = json.loads((output / "native/cut/learning.json").read_text())
    assert volatile.isdisjoint(python_cut["observer"])
    assert volatile.isdisjoint(native_cut["data"]["observer"])
    result = json.loads((output / "comparison.json").read_text())
    assert (
        result["equivalent"]
        and result["randomness"] == "shared typed Python decision tapes"
    )
    from examples.native_shadow.support import reference_source

    reference_source(Path(source))
    from tests.controlled_search.trace import first_difference

    warm = json.loads((output / "python/warm-result.json").read_text())
    cold = json.loads((output / "python/cold-result.json").read_text())
    decisions = cold["rounds"][0]["selected"]
    assert decisions == warm["rounds"][1]["selected"] and decisions
    changed = copy.deepcopy(decisions)
    changed[0] = "deliberately different restored choice"
    # Keep all numerical evidence equal: decisions are independently significant.
    original = {
        "scores": warm["rounds"][1]["comparison"],
        "restored_choices": decisions,
    }
    altered = {"scores": original["scores"], "restored_choices": changed}
    divergence = first_difference(original, altered)
    assert divergence is not None and "restored_choices" in divergence
    (tmp_path / "first-divergence.txt").write_text(divergence + "\n")
