"""Real child workers; test controls pause Growth while it owns its native lease."""

import json
import sys
import time
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING, Any

from chipiron.environments.morpion.bootstrap import launcher
from chipiron.environments.morpion.bootstrap.pipeline import stages

if TYPE_CHECKING:
    from collections.abc import Iterator


def main() -> int:
    """Run the stock persistent dispatcher with bounded timing/observation hooks."""
    root, signals, stage = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
    publication_overlap = sys.argv[4:] == ["publication"]
    dispatch_overlap = sys.argv[4:] == ["dispatch"]
    training_admission_overlap = sys.argv[4:] == ["training_admission"]
    dataset_admission_overlap = sys.argv[4:] == ["dataset_admission"]

    def wait_for(name: str) -> None:
        deadline = time.monotonic() + 60
        while not (signals / name).exists():
            if time.monotonic() >= deadline:
                message = f"Test controller did not signal {name}"
                raise TimeoutError(message)
            time.sleep(0.02)

    if (dispatch_overlap or training_admission_overlap) and stage != "growth":
        from chipiron.environments.morpion.bootstrap import continuous_lifecycle

        prepare = continuous_lifecycle.prepare_dispatch
        dispatches = 0

        def dispatch(*args: Any, **kwargs: Any) -> Any:
            nonlocal dispatches
            dispatches += 1
            if dispatch_overlap and dispatches == 1:
                # The earlier promotion/reconciliation acquisition has succeeded.
                (signals / "dispatch-entered").touch()
                wait_for("growth-owned")
            start = time.monotonic()
            result = prepare(*args, **kwargs)
            with (signals / "dispatch-results.jsonl").open("a") as stream:
                stream.write(
                    json.dumps({
                        "result": result,
                        "elapsed_s": time.monotonic() - start,
                    })
                    + "\n"
                )
            return result

        continuous_lifecycle.prepare_dispatch = dispatch
    if training_admission_overlap and stage == "training_worker":
        from chipiron.environments.morpion.bootstrap import training_publication

        admit = training_publication.admit_training
        admission_calls = 0

        @contextmanager
        def admitted(*args: Any, **kwargs: Any) -> Iterator[Any]:
            nonlocal admission_calls
            admission_calls += 1
            first = admission_calls == 1
            with (signals / "selected-training.jsonl").open("a") as stream:
                stream.write(json.dumps({"generation": args[1].generation}) + "\n")
            if first:
                # Promotion and prepare_dispatch have both returned successfully.
                (signals / "admission-entered").touch()
                wait_for("growth-owned")
            start = time.monotonic()
            try:
                with admit(*args, **kwargs) as result:
                    if isinstance(result, training_publication.TrainingAttempt):
                        with (signals / "training-attempts.jsonl").open("a") as stream:
                            stream.write(json.dumps(result.admission) + "\n")
                    yield result
            finally:
                if first:
                    (signals / "admission-elapsed.json").write_text(
                        json.dumps(time.monotonic() - start)
                    )

        training_publication.admit_training = admitted
    if publication_overlap and stage == "dataset_worker":
        from chipiron.environments.morpion.bootstrap import generation_publication_io

        original_ownership = generation_publication_io.growth_receipt_ownership
        original_accept = stages.accept_dataset
        acceptance_reference: dict[str, Any] | None = None

        def accepted(paths: Any, reference: dict[str, Any], **kwargs: Any) -> Any:
            nonlocal acceptance_reference
            acceptance_reference = dict(reference)
            try:
                return original_accept(paths, reference, **kwargs)
            finally:
                acceptance_reference = None

        @contextmanager
        def timed_ownership(*args: Any, **kwargs: Any) -> Iterator[None]:
            bounded = kwargs.get("wait_until") is not None
            reference = acceptance_reference
            if bounded and reference is not None:
                (signals / "acceptance-waiting").touch()
            start = time.monotonic()
            with original_ownership(*args, **kwargs):
                acquired = time.monotonic()
                yield
            if bounded:
                observation = {
                    "operation": "dataset_acceptance"
                    if reference is not None
                    else "other_bounded_publication",
                    "reference": reference,
                    "wait_s": acquired - start,
                    "deadline": kwargs["wait_until"],
                }
                with (signals / "bounded-waits.jsonl").open("a") as stream:
                    stream.write(json.dumps(observation) + "\n")
                if reference is not None:
                    # Preserve the measured acceptance; later Prepared/Ready
                    # acquisitions must never replace it. Duplicates fail closed.
                    with (signals / "acceptance-wait.json").open("x") as stream:
                        json.dump(observation, stream)

        generation_publication_io.growth_receipt_ownership = timed_ownership
        stages.accept_dataset = accepted
        publish = stages.publish_dataset

        def published(*args: Any, **kwargs: Any) -> Any:
            reference = publish(*args, **kwargs)
            with (signals / "published.jsonl").open("a") as stream:
                stream.write(json.dumps(reference) + "\n")
            deadline = time.monotonic() + 60
            while not (signals / "growth-owned").exists():
                if time.monotonic() >= deadline:
                    message = "Test Growth did not acquire publication ownership"
                    raise TimeoutError(message)
                time.sleep(0.02)
            return reference

        stages.publish_dataset = published
    if stage == "growth":
        if dispatch_overlap:
            wait_for("dispatch-entered")
        if training_admission_overlap:
            wait_for("admission-entered")
        owned = stages._run_pipeline_growth_stage_owned

        def paused(*args: Any, **kwargs: Any) -> Any:
            # Called INSIDE the real Growth flock, before real search/publication.
            (signals / "growth-owned").write_text("held")
            deadline = time.monotonic() + 60
            while not (signals / "release-growth").exists():
                if time.monotonic() >= deadline:
                    message = "Test controller did not release Growth"
                    raise TimeoutError(message)
                time.sleep(0.02)
            return owned(*args, **kwargs)

        stages._run_pipeline_growth_stage_owned = paused
    elif stage == "training_worker":
        training = launcher.run_next_pipeline_training_stage_once

        def observed_training(*args: Any, **kwargs: Any) -> Any:
            if (dispatch_overlap or training_admission_overlap) and (
                signals / "training-contended"
            ).exists():
                (signals / "next-poll-entered").touch()
                wait_for("resume-training")
            result = training(*args, **kwargs)
            with (signals / "training-results.jsonl").open("a") as stream:
                stream.write(json.dumps(asdict(result)) + "\n")
            if result.reason == "ownership_contended":
                (signals / "training-contended").write_text("no-work")
                # Controller releases Growth and publishes real Dataset input.
                # The next stock persistent poll must reload that new state.
                deadline = time.monotonic() + 60
                while (
                    not (dispatch_overlap or training_admission_overlap)
                    and not (signals / "resume-training").exists()
                ):
                    if time.monotonic() >= deadline:
                        message = "Test controller did not resume Training"
                        raise TimeoutError(message)
                    time.sleep(0.02)
            return result

        launcher.run_next_pipeline_training_stage_once = observed_training
    else:
        dataset = launcher.run_next_pipeline_dataset_stage_once

        def observed(*args: Any, **kwargs: Any) -> Any:
            if (dispatch_overlap or dataset_admission_overlap) and (
                signals / "dataset-contended"
            ).exists():
                (signals / "next-poll-entered").touch()
                wait_for("resume-dataset")
            started = time.monotonic()
            result = dataset(*args, **kwargs)
            if dataset_admission_overlap:
                with (signals / "dataset-timeline.jsonl").open("a") as stream:
                    stream.write(
                        json.dumps({
                            "started": started,
                            "finished": time.monotonic(),
                            "result": asdict(result),
                        })
                        + "\n"
                    )
            with (signals / "dataset-results.jsonl").open("a") as stream:
                stream.write(json.dumps(asdict(result)) + "\n")
            if result.reason == "ownership_contended":
                (signals / "dataset-contended").write_text("no-work")
            return result

        launcher.run_next_pipeline_dataset_stage_once = observed
    return launcher.main([
        "--work-dir",
        str(root),
        "--scientific",
        "--pipeline-stage",
        stage,
        "--persistent-worker",
        "--worker-max-jobs",
        "1"
        if publication_overlap or sys.argv[4:] == ["single_job"]
        else {"growth": "1", "training_worker": "2"}.get(stage, "3"),
        "--worker-poll-seconds",
        "1",
        "--max-cycles",
        "1",
        "--no-print-startup-summary",
    ])


if __name__ == "__main__":
    raise SystemExit(main())
