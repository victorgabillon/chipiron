"""Tiny correctness smoke for the owner cost probe, never its 100k-node benchmark."""

import json
import os
import subprocess
import sys
from pathlib import Path

SCRIPT = (
    Path(__file__).resolve().parents[2] / "scripts/measure_accepted_growth_runtime.py"
)
STEPS = ("grow1", "grow2", "activate", "grow3")


def test_cost_probe_fixed_work_and_cold_oracle(tmp_path: Path) -> None:
    """Independent processes must finish identical work and count actual restores."""
    seed = tmp_path / "seed"
    seed.mkdir()
    env = {
        **os.environ,
        "TMPDIR": str(tmp_path),
        "CHIPIRON_OUTPUT_DIR": str(tmp_path / "output"),
    }

    def run(kind: str, root: Path, mode: str) -> None:
        command = [
            sys.executable,
            "-I",
            "-B",
            str(SCRIPT),
            "--child",
            kind,
            "--fixture",
            str(root),
            "--mode",
            mode,
            "--nodes",
            "8",
        ]
        with (root / "smoke.log").open("w") as log:
            result = subprocess.run(
                command,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                timeout=45,
                check=False,
            )
        assert result.returncode == 0, (root / "smoke.log").read_text()[-5000:]

    run("prepare", seed, "cold_graph")
    results = []
    for mode in ("cold_graph", "accepted_graph_p2a"):
        root = tmp_path / mode
        root.mkdir()
        run("case", root, mode)
        results.append(json.loads((root / "oracle.json").read_text()))
        steps = [json.loads((root / f"{step}.json").read_text()) for step in STEPS]
        restores = sum(
            s["operations"].get("load_or_create", {}).get("calls", 0) for s in steps
        )
        assert restores == (4 if mode == "cold_graph" else 1)
        assert [s["generation"] for s in steps] == [2, 3, 5, 6]
        assert [len(s["retained_source_pins"]) for s in steps] == (
            [0] * 4 if mode == "cold_graph" else [2] * 4
        )
        assert not json.loads((root / "shutdown.json").read_text())[
            "retained_source_pins"
        ]
    assert results[0] == results[1]
