"""Tiny correctness smoke for the owner cost probe, never its 100k-node benchmark."""

import argparse
import importlib.metadata
import importlib.util
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import pytest

SCRIPT = (
    Path(__file__).resolve().parents[2] / "scripts/measure_accepted_growth_runtime.py"
)
STEPS = ("grow1", "grow2", "activate", "grow3")
SPEC = importlib.util.spec_from_file_location("accepted_runtime_probe", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
probe = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(probe)


@pytest.mark.parametrize("guard", ["time", "memory", "disk", "free-space", "child"])
def test_probe_preserves_failed_process_observation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, guard: str
) -> None:
    """Guard failures name their cause, count old output and reap the child."""
    previous = tmp_path / "previous"
    previous.mkdir()
    args = argparse.Namespace(memory_mib=16384, disk_mib=8192, reuse_from=previous)
    if guard == "memory":
        args.memory_mib = 0
    if guard == "disk":
        args.disk_mib = 1
        monkeypatch.setattr(probe, "retained_bytes", lambda _root: 2**20)
    if guard == "free-space":
        usage = probe.shutil.disk_usage(tmp_path)
        monkeypatch.setattr(
            probe.shutil, "disk_usage", lambda _root: usage._replace(free=0)
        )
    deadline = time.monotonic() + (-1 if guard == "time" else 10)
    code = "raise SystemExit(7)" if guard == "child" else "import time; time.sleep(30)"
    with pytest.raises(
        RuntimeError, match="Native fixture failed" if guard == "child" else guard
    ):
        probe.bounded(
            [sys.executable, "-I", "-B", "-c", code],
            tmp_path,
            tmp_path / "child.log",
            deadline,
            dict(os.environ),
            args,
        )
    result = json.loads((tmp_path / "child.resources.json").read_text())
    assert result["error"]
    assert result["returncode"] == 7 if guard == "child" else result["returncode"] < 0
    assert result["process_wall_s"] < 10
    if guard == "disk":
        assert result["last_sample"]["retained_disk_bytes"] == 2 * 2**20


def previous_probe(root: Path) -> dict[str, Any]:
    """Small receipt-only fixture; no native computation or historical input."""
    seed = root / "seed"
    seed.mkdir(parents=True)
    (seed / "work").mkdir()
    (seed / "work" / "immutable").write_text("seed")
    runtime = {
        "python": sys.executable,
        "source": str(probe.SOURCE / "src/chipiron/__init__.py"),
        "dependencies": {"pytest": importlib.metadata.version("pytest")},
    }
    probe.write(seed / "runtime.json", runtime)
    before = {"commit_tree": ["old", "tree"], "status": ""}
    receipt = {
        "status": "FAIL",
        "source": before,
        "bounds": {"nodes": 8},
        "runtime": runtime,
        "processes": {"preparation": {}, "cold_process": [{}] * 4, "cold_graph": [{}]},
    }
    probe.write(root / "source.json", before)
    probe.write(root / "RESULT.json", receipt)
    for mode in probe.MODES[:2]:
        case = root / mode
        case.mkdir()
        probe.write(case / "runtime.json", runtime)
        probe.write(case / "shutdown.json", {"retained_source_pins": []})
        for step, generation in zip(STEPS, [2, 3, 5, 6], strict=True):
            probe.write(case / f"{step}.json", {"generation": generation})
        probe.write(
            case / "oracle.json",
            {
                "accepted_graph": "graph",
                "next_selection_graph": "next",
                "final_generation": 6,
            },
        )
    return before


@pytest.mark.parametrize(
    "change",
    [None, "source", "timed_work", "nodes", "incomplete", "oracle", "dependency"],
)
def test_probe_reuse_checks_source_and_completed_controls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, change: str | None
) -> None:
    """Only identical work with complete matching control evidence can be reused."""
    before = previous_probe(tmp_path)
    old_script = SCRIPT.read_text()
    if change == "timed_work":
        old_script = old_script.replace(
            "    import torch\n", '    import torch\n    print("different")\n'
        )
    if change == "incomplete":
        (tmp_path / "cold_graph" / "grow3.json").unlink()
    if change == "oracle":
        p = tmp_path / "cold_graph" / "oracle.json"
        data = json.loads(p.read_text())
        data["accepted_graph"] = "other"
        probe.write(p, data)
    if change == "dependency":
        monkeypatch.setattr(importlib.metadata, "version", lambda _: "changed")

    def git(command: list[str], **_kwargs: Any) -> str:
        if command[1] == "rev-parse":
            return "tree"
        if command[1] == "diff":
            return (
                "src/changed.py"
                if change == "source"
                else str(SCRIPT.relative_to(probe.SOURCE))
            )
        assert command[1] == "show"
        return old_script

    monkeypatch.setattr(probe.subprocess, "check_output", git)
    if change is not None:
        with pytest.raises((AssertionError, FileNotFoundError)):
            probe.reusable_results(
                tmp_path, before, 9 if change == "nodes" else 8, Path(sys.executable)
            )
    else:
        assert set(
            probe.reusable_results(tmp_path, before, 8, Path(sys.executable))
        ) == {"preparation", *probe.MODES[:2]}
        digests = probe.reuse_inputs(tmp_path)
        (tmp_path / "seed" / "work" / "immutable").write_text("changed")
        assert probe.reuse_inputs(tmp_path) != digests


def test_probe_continuation_runs_only_fresh_warm_arms(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Completed controls and interrupted work remain untouched; new arms start clean."""
    previous = tmp_path / "previous"
    before = previous_probe(previous)
    interrupted = previous / "accepted_graph"
    interrupted.mkdir()
    (interrupted / "unfinished").write_text("preserve")
    originals = probe.reuse_inputs(previous)
    calls = []

    def git(command: list[str], **_kwargs: Any) -> bytes:
        return b"" if command[1] == "status" else b"old\ntree\n"

    monkeypatch.setattr(probe.subprocess, "check_output", git)
    monkeypatch.setattr(
        probe,
        "reusable_results",
        lambda *_: {"preparation": {}, "cold_process": [{}] * 4, "cold_graph": [{}]},
    )

    def run(command: list[str], *_args: Any) -> dict[str, Any]:
        mode = command[command.index("--mode") + 1]
        case = Path(command[command.index("--fixture") + 1])
        assert not (case / "work").exists()
        assert (case.parent / "seed" / "work" / "immutable").read_text() == "seed"
        calls.append(mode)
        for name in ("runtime.json", "oracle.json"):
            (case / name).write_bytes((previous / "cold_graph" / name).read_bytes())
        return {}

    monkeypatch.setattr(probe, "bounded", run)
    probe.owner(
        argparse.Namespace(
            python=Path(sys.executable),
            output_root=tmp_path,
            reuse_from=previous,
            nodes=8,
            max_seconds=10,
            memory_mib=16384,
            disk_mib=8192,
        )
    )
    assert calls == list(probe.MODES[2:])
    assert probe.reuse_inputs(previous) == originals
    assert (interrupted / "unfinished").read_text() == "preserve"
    result_path = next(tmp_path.glob("accepted-runtime-*/RESULT.json"))
    result = json.loads(result_path.read_text())
    assert result["status"] == "PASS" and result["source"] == before
    assert result["reused_from"] == str(previous)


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
