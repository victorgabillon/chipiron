"""The cost probe must apply fresh predictions, not time duplicate-update skips."""

import argparse
import importlib.util
import json
from pathlib import Path

import pytest

from tests.environments.test_morpion_payload_retirement import grow
from tests.environments.test_morpion_rolling_reevaluation import propose

_SPEC = importlib.util.spec_from_file_location(
    "measure_queued_reevaluation",
    Path(__file__).resolve().parents[2] / "scripts/measure_queued_reevaluation.py",
)
assert _SPEC is not None and _SPEC.loader is not None
probe = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(probe)


@pytest.mark.parametrize("mode", ["cold_256", "retained_2048"])
def test_probe_activates_distinct_weights_and_applies_actual_updates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    """Use the exact preparation helper and native application, without a benchmark."""
    args, paths, before, activation = probe.prepare_fixture(
        tmp_path, argparse.Namespace(mode=mode, nodes=8), monkeypatch
    )
    identities = activation["inference_sha256"]
    assert identities["candidate"] != identities["previous_model"]
    result = propose(args, limit=2048)
    assert result.patch_written and result.num_rows == before.tree_size_at_last_save
    grow(paths)
    applies = [
        json.loads(p.read_text())
        for p in (paths.work_dir / "pipeline/performance").glob(
            "generation_*/patch_apply-*.json"
        )
    ]
    evidence = probe.fresh_application_evidence(mode, result.num_rows, applies)
    assert evidence["rows_applied"] == result.num_rows > 1
    assert evidence["repeated_observations"] == 0


def test_probe_rejects_successful_but_duplicate_only_application() -> None:
    """The earlier one-real-update result cannot qualify refresh application cost."""
    duplicate = {
        "rows_requested": 2048,
        "rows_applied": 1,
        "counts": {"repeated_observations": 2047, "missing": 0},
        "elapsed_s": 0.05,
    }
    with pytest.raises(AssertionError, match="Unrepresentative refresh"):
        probe.fresh_application_evidence("retained_2048", 4104, [duplicate])
