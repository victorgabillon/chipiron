"""Diagnostic collection must preserve actionable command failures."""

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts/ci_runner_resources.py"
pytestmark = pytest.mark.fast


@pytest.mark.parametrize("status", [0, 7])
def test_resource_observer_preserves_output_and_exit(
    tmp_path: Path, status: int
) -> None:
    """A failing child remains failing, with its original traceback visible."""
    output = tmp_path / "resources.json"
    result = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--output",
            str(output),
            "--",
            sys.executable,
            "-c",
            f"import sys; print('contract witness', flush=True); sys.exit({status})",
        ],
        text=True,
        capture_output=True,
        timeout=5,
        check=False,
    )
    assert result.returncode == status and result.stdout == "contract witness\n"
    receipt = json.loads(output.read_text())
    assert receipt["exit_code"] == status and receipt["diagnostic_only"] is True
    assert receipt["host"]["affinity"]
    assert receipt["elapsed_seconds"] > 0


def test_missing_kernel_observation_remains_unknown(tmp_path: Path) -> None:
    """Missing counters must never look like measured zero consumption."""
    spec = importlib.util.spec_from_file_location("ci_resources_fixture", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.read_optional(str(tmp_path / "absent")) is None
