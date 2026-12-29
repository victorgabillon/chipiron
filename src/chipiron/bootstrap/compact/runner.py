"""One bounded contributor CLI and cold-process witness for Integer and Nim."""

import argparse
import json
import logging
import os
import shutil
import subprocess
import sys
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

from chipiron.bootstrap.artifact_io import atomic_json
from chipiron.bootstrap.bounded_contract import require
from chipiron.bootstrap.search_backend import SearchFactory
from chipiron.learning.torch_runtime import configure_torch_process_threads

from .artifacts import ROOT_NAME, ownership
from .cycle import Bootstrap
from .problem import Candidate, Problem, Settings
from .recovery import fresh, restore, save


@dataclass(frozen=True)
class Application:
    """Explicit executable composition; diagnostics never feed search or training."""

    module: str
    problem: Problem
    backend: Callable[[str, str], SearchFactory]
    report: Callable[[Bootstrap], dict[str, Any]]
    defaults: Settings
    profile: str


def settings_from_payload(payload: dict[str, Any]) -> Settings:
    """Decode the persisted dataclass fields without a dynamic class or registry."""
    values = dict(payload)
    values["candidates"] = tuple(Candidate(**value) for value in values["candidates"])
    values["validation_keys"] = tuple(tuple(key) for key in values["validation_keys"])
    return Settings(**values)


def load_settings(path: Path, defaults: Settings) -> Settings:
    """Use Parsley0.5's strict nested dataclass construction for an optional YAML file."""
    import yaml
    from parsley import create_parsley

    payload = yaml.safe_load(path.read_text())
    require(isinstance(payload, dict), "Configuration must be a mapping.")
    values = {**asdict(defaults), **payload}
    # Parsley0.5 does not finalize deferred dataclass plans nested in a tuple.
    # Construct the concrete candidate schemas first; keep unknown-key checks.
    candidate_parser = create_parsley(
        Candidate, should_parse_command_line_arguments=False, strict_config=True
    )
    candidates = tuple(
        candidate_parser.parse_arguments(extra_args=item, argv=[], strict=True)
        for item in values.pop("candidates")
    )
    parser = create_parsley(
        Settings, should_parse_command_line_arguments=False, strict_config=True
    )
    settings = parser.parse_arguments(extra_args=values, argv=[], strict=True)
    return replace(settings, candidates=candidates)


def remaining_rounds(
    run: Bootstrap, report: Callable[[Bootstrap], dict[str, Any]]
) -> dict[str, Any]:
    """Continue all candidate lineages and leave a real pending batch in the cut."""
    while run.frame.state.last_accepted_round < run.settings.rounds:
        run.run_round()
        save(run)
    run.enqueue_reevaluation()
    save(run)
    return report(run)


def next_operation(
    run: Bootstrap, report: Callable[[Bootstrap], dict[str, Any]]
) -> dict[str, Any]:
    """Consume persisted predictions once, then actually grow and recommend."""
    run.check_owner()
    try:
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
    except BaseException:
        run.failed = True
        raise


def _child(
    root: Path,
    action: str,
    output: Path,
    application: Application,
    settings: Settings,
    backend_name: str,
    profile: str,
) -> dict[str, Any]:
    completed = subprocess.run(
        [
            sys.executable,
            "-B",
            "-m",
            application.module,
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
            "--settings-json",
            json.dumps(asdict(settings)),
        ],
        capture_output=True,
        env={**os.environ, "PYTHONHASHSEED": "1" if action == "second" else "2"},
        text=True,
        timeout=60,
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
    application: Application,
    *,
    settings: Settings | None = None,
    backend_name: str = "python",
    profile: str | None = None,
) -> dict[str, Any]:
    """Compare complete accepted roots across two real cold processes and hash seeds."""
    settings = application.defaults if settings is None else settings
    profile = application.profile if profile is None else profile
    backend = application.backend(backend_name, profile)
    require(
        not directory.exists() or not any(directory.iterdir()),
        "Development witness requires a new or empty destination.",
    )
    directory.mkdir(parents=True, exist_ok=True)
    control, resumed = directory / "uninterrupted", directory / "restored"
    with ownership(control):
        run = fresh(
            control, problem=application.problem, settings=settings, backend=backend
        )
        run.run_round()
        save(run)
        first = application.report(run)
        shutil.copytree(control, resumed)
        second = remaining_rounds(run, application.report)
        second_root = json.loads((control / ROOT_NAME).read_text())
        expected = next_operation(run, application.report)
        final_root = json.loads((control / ROOT_NAME).read_text())
    actual_second = _child(
        resumed,
        "second",
        directory / "cold-second.json",
        application,
        settings,
        backend_name,
        profile,
    )
    # Diagnostic observations are JSON values: normalize tuples only, never order or numbers.
    require(
        actual_second == json.loads(json.dumps(second)),
        "Cold remaining-round observations differ.",
    )
    require(
        json.loads((resumed / ROOT_NAME).read_text()) == second_root,
        "Complete learning recovery root differs.",
    )
    actual_next = _child(
        resumed,
        "next",
        directory / "cold-next.json",
        application,
        settings,
        backend_name,
        profile,
    )
    require(
        actual_next == json.loads(json.dumps(expected)),
        "Next native operation/recommendation differs.",
    )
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


def main(application: Application) -> None:
    """Expose the same bounded learning application, configuration and recovery commands."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument(
        "--action",
        choices=("demo", "first", "second", "next", "run", "resume"),
        default="demo",
    )
    parser.add_argument("--result", type=Path)
    parser.add_argument("--backend", choices=("python", "rust"), default="python")
    parser.add_argument(
        "--profile",
        choices=("almost_equal_logistic", "deterministic-best-v1"),
        default=application.profile,
    )
    parser.add_argument(
        "--config",
        type=Path,
        help="Strict Settings YAML; explicit CLI choices override it.",
    )
    parser.add_argument("--rounds", type=int)
    parser.add_argument(
        "--widths",
        type=int,
        nargs="+",
        help="One independently seeded candidate per hidden width.",
    )
    parser.add_argument("--activation", choices=("relu", "tanh"))
    parser.add_argument("--updates", type=int)
    parser.add_argument(
        "--auto-validation",
        action="store_true",
        help="Freeze first proved nonterminal identity, excluding every later occurrence.",
    )
    parser.add_argument("--settings-json", help=argparse.SUPPRESS)
    args = parser.parse_args()
    settings = application.defaults
    if args.action == "resume" and args.config is None and args.settings_json is None:
        settings = settings_from_payload(
            json.loads((args.work_dir / ROOT_NAME).read_text())["science"]["recipe"][
                "settings"
            ]
        )
    if args.config is not None:
        settings = load_settings(args.config, settings)
    if args.settings_json is not None:
        settings = settings_from_payload(json.loads(args.settings_json))
    overrides = {}
    if args.rounds is not None:
        overrides["rounds"] = args.rounds
    if args.updates is not None:
        overrides["updates_per_candidate"] = args.updates
    if args.auto_validation:
        overrides["validation_keys"] = ()
    if args.widths is not None:
        overrides["candidates"] = tuple(
            Candidate(
                f"candidate_{index}",
                width,
                0.03,
                72 + 21 * index,
                args.activation or "relu",
            )
            for index, width in enumerate(args.widths)
        )
    elif args.activation is not None:
        overrides["candidates"] = tuple(
            replace(candidate, activation=args.activation)
            for candidate in settings.candidates
        )
    settings = replace(settings, **overrides)
    backend = application.backend(args.backend, args.profile)
    configure_torch_process_threads(intra_op=1, inter_op=1)
    logging.disable(logging.INFO)
    if args.action == "demo":
        result = demonstrate(
            args.work_dir,
            application,
            settings=settings,
            backend_name=args.backend,
            profile=args.profile,
        )
    else:
        with ownership(args.work_dir):
            operation = fresh if args.action in ("first", "run") else restore
            run = operation(
                args.work_dir,
                problem=application.problem,
                settings=settings,
                backend=backend,
            )
            if args.action == "next":
                result = next_operation(run, application.report)
            elif args.action == "second":
                result = remaining_rounds(run, application.report)
            else:
                count = (
                    1
                    if args.action == "first"
                    else settings.rounds - run.frame.state.last_accepted_round
                )
                for _ in range(count):
                    run.run_round()
                    save(run)
                result = application.report(run)
    if args.result is not None:
        atomic_json(args.result, result)
    print(
        json.dumps(
            {
                "action": args.action,
                "work_dir": str(args.work_dir),
                "rounds": settings.rounds,
                "candidates": len(settings.candidates),
                "cold_processes": 2 if args.action == "demo" else 0,
            },
            sort_keys=True,
        )
    )
