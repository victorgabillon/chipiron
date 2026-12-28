"""Run the bounded two-round development witness with two genuine cold processes."""

import argparse
import json
import logging
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

from chipiron.bootstrap.artifact_io import atomic_json
from chipiron.bootstrap.bounded_contract import require
from chipiron.learning.torch_runtime import configure_torch_process_threads

from .artifacts import ROOT_NAME
from .backends import PROFILES, select_backend
from .evaluation import report
from .recovery import fresh, ownership, restore, save

if TYPE_CHECKING:
    from .cycle import IntegerBootstrap

MODULE = "chipiron.environments.integer_reduction.bootstrap"


def second_round(run: IntegerBootstrap) -> dict[str, Any]:
    """Continue both accepted parents, then leave a real queued batch in the cut."""
    require(
        run.frame.state.last_accepted_round == 1, "Expected the first accepted round."
    )
    run.run_round()
    run.enqueue_reevaluation()
    save(run)
    return report(run)


def next_operation(run: IntegerBootstrap) -> dict[str, Any]:
    """After the second restore, consume queued work, grow and recommend for real."""
    run.check_owner()
    require(bool(run.pending), "The continuation witness requires queued work.")
    updates = [run.apply_reevaluation(ref) for ref in tuple(run.pending)]
    run.search.grow()
    recommendation = run.search.recommendation(run.recommendation_rng)
    save(run)
    return {
        "updates": updates,
        "recommendation": recommendation,
        "search": run.search.fingerprint(),
        "report": report(run),
    }


def _child(
    root: Path, action: str, output: Path, backend_name: str, profile: str
) -> dict[str, Any]:
    completed = subprocess.run(
        [
            sys.executable,
            "-B",
            "-m",
            MODULE,
            "--backend",
            backend_name,
            "--profile",
            profile,
            "--action",
            action,
            "--work-dir",
            str(root),
            "--result",
            str(output),
        ],
        capture_output=True,
        env={**os.environ, "PYTHONHASHSEED": "1" if action == "second" else "2"},
        text=True,
        timeout=30,
        check=False,
    )
    require(
        completed.returncode == 0,
        f"Cold process failed: {completed.stdout}\n{completed.stderr}",
    )
    result: dict[str, Any] = json.loads(output.read_text())
    return result


def demonstrate(
    directory: Path,
    *,
    backend_name: str = "python",
    profile: str = "almost_equal_logistic",
) -> dict[str, Any]:
    """Compare uninterrupted science with two fresh-process continuations."""
    backend = select_backend(backend_name, profile)
    require(
        not directory.exists() or not any(directory.iterdir()),
        "Development witness requires a new or empty destination.",
    )
    directory.mkdir(parents=True, exist_ok=True)
    control, resumed = directory / "uninterrupted", directory / "restored"
    with ownership(control):
        run = fresh(control, backend=backend)
        run.run_round()
        save(run)
        first = report(run)
        require(
            first["rounds"][0]["comparison"]["promoted"],
            "Controlled fixture did not actually beat its weak incumbent.",
        )
        # Copy a completed development fixture, never a live scientific run.
        shutil.copytree(control, resumed)
        second = second_round(run)
        second_root = json.loads((control / ROOT_NAME).read_text())
        expected = next_operation(run)
        final_root = json.loads((control / ROOT_NAME).read_text())
    actual_second = _child(
        resumed, "second", directory / "cold-second.json", backend_name, profile
    )
    require(actual_second == second, "Cold round-two observations differ.")
    require(
        json.loads((resumed / ROOT_NAME).read_text()) == second_root,
        "Complete round-two scientific recovery root differs.",
    )
    actual_next = _child(
        resumed, "next", directory / "cold-next.json", backend_name, profile
    )
    require(actual_next == expected, "Next native operation/recommendation differs.")
    require(
        json.loads((resumed / ROOT_NAME).read_text()) == final_root,
        "Complete continuation recovery root differs.",
    )
    result = {
        "backend": backend.identity,
        "profile": profile,
        "first": first,
        "second": second,
        "next": actual_next,
        "cold_processes": 2,
        "complete_roots_equal": True,
    }
    atomic_json(directory / "observed.json", result)
    return result


def main() -> None:
    """Expose a deliberately bounded contributor example, not an experiment launcher."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument(
        "--action", choices=("demo", "first", "second", "next"), default="demo"
    )
    parser.add_argument("--result", type=Path)
    parser.add_argument("--backend", choices=("python", "rust"), default="python")
    parser.add_argument("--profile", choices=PROFILES, default=PROFILES[0])
    args = parser.parse_args()
    backend = select_backend(args.backend, args.profile)
    configure_torch_process_threads(intra_op=1, inter_op=1)
    logging.disable(logging.INFO)
    if args.action == "demo":
        result = demonstrate(
            args.work_dir, backend_name=args.backend, profile=args.profile
        )
    else:
        with ownership(args.work_dir):
            if args.action == "first":
                run = fresh(args.work_dir, backend=backend)
                run.run_round()
                save(run)
                result = report(run)
            else:
                run = restore(args.work_dir, backend=backend)
                result = (
                    second_round(run)
                    if args.action == "second"
                    else next_operation(run)
                )
    require(
        not any(
            name.startswith("chipiron.environments.morpion") for name in sys.modules
        ),
        "Integer composition imported Morpion implementation.",
    )
    if args.result is not None:
        atomic_json(args.result, result)
    summary = {"action": args.action, "work_dir": str(args.work_dir)}
    if args.action == "demo":
        summary.update(
            cold_processes=2,
            complete_roots_equal=True,
            recommendation=result["next"]["recommendation"],
        )
    print(json.dumps(summary, sort_keys=True))


if __name__ == "__main__":
    main()
