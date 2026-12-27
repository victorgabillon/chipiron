"""Deterministic barriers around native Dataset admission and Ready publication."""

import json
import sys
import time
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING, Any

from chipiron.environments.morpion.bootstrap.bootstrap_paths import (
    MorpionBootstrapPaths,
)
from chipiron.environments.morpion.bootstrap.generation_publication_io import (
    growth_receipt_ownership,
    growth_tree_ownership,
)

if TYPE_CHECKING:
    from collections.abc import Iterator


def wait(path: Path) -> None:
    """Bound the test barrier; this is not a production retry mechanism."""
    end = time.monotonic() + 60
    while not path.exists():
        if time.monotonic() >= end:
            message = f"Controller did not release {path.name}"
            raise TimeoutError(message)
        time.sleep(0.01)


def main() -> int:
    """Run the existing persistent dispatcher with real locks and narrow hooks."""
    root, signals, mode = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
    paths = MorpionBootstrapPaths.from_work_dir(root)
    if mode == "holder":
        # Model Growth's owned publication/activation section, not its unlocked
        # computation. Both leases are the real production kernel flocks.
        with growth_tree_ownership(paths), growth_receipt_ownership(paths):
            (signals / "owned").touch()
            wait(signals / "release")
        return 0

    from chipiron.environments.morpion.bootstrap import launcher
    from chipiron.environments.morpion.bootstrap import prepared_dataset as prepared
    from chipiron.environments.morpion.bootstrap.pipeline import stages
    from tests.environments import dataset_admission_workload

    publish = stages.publish_dataset
    extract = stages._run_pipeline_dataset_stage
    save = prepared._save

    def extracted(*args: Any, **kwargs: Any) -> Any:
        with (signals / "extraction-starts.jsonl").open("a") as stream:
            stream.write(json.dumps({"generation": kwargs["generation"]}) + "\n")
        return extract(*args, **kwargs)

    def published(*args: Any, **kwargs: Any) -> Any:
        result = publish(*args, **kwargs)
        with (signals / "extractions.jsonl").open("a") as stream:
            stream.write(json.dumps(result) + "\n")
        return result

    def saved(*args: Any, **kwargs: Any) -> None:
        save(*args, **kwargs)
        if args[3]["phase"] == "COMPLETE":
            with (signals / "ready-commits.jsonl").open("a") as stream:
                stream.write(json.dumps(args[3]) + "\n")

    stages.publish_dataset = published
    stages._run_pipeline_dataset_stage = extracted
    prepared._save = saved
    if mode == "admission":
        admit = stages.admit_dataset
        dataset = launcher.run_next_pipeline_dataset_stage_once
        first = True

        @contextmanager
        def admitted(*args: Any, **kwargs: Any) -> Iterator[Any]:
            nonlocal first
            selected = first
            first = False
            if selected:
                (signals / "waiting").touch()
                wait(signals / "owned")
            start = time.monotonic()
            try:
                with admit(*args, **kwargs) as result:
                    yield result
            finally:
                if selected:
                    (signals / "admission-elapsed.json").write_text(
                        json.dumps(time.monotonic() - start)
                    )

        def observed(*args: Any, **kwargs: Any) -> Any:
            result = dataset(*args, **kwargs)
            if result.reason == "ownership_contended":
                (signals / "contended.json").write_text(json.dumps(asdict(result)))
                wait(signals / "resume")
            return result

        stages.admit_dataset = admitted
        launcher.run_next_pipeline_dataset_stage_once = observed
    else:
        ownership = prepared.growth_receipt_ownership
        read_unowned = prepared._read_unowned
        reading = False
        selected_once = False

        def fresh_read(*args: Any, **kwargs: Any) -> Any:
            nonlocal reading
            previous = reading
            reading = True
            try:
                return read_unowned(*args, **kwargs)
            finally:
                reading = previous

        prepared._read_unowned = fresh_read
        if mode == "expiry":
            from chipiron.environments.morpion.bootstrap import prepared_dataset_intent

            deadline = prepared_dataset_intent._deadline
            captured: tuple[float, float] | None = None

            def short_budget(*args: Any, **kwargs: Any) -> tuple[float, float]:
                nonlocal captured
                if captured is None:
                    end, wall = deadline(*args, **kwargs)
                    reduction = max(0.0, end - time.monotonic() - 20)
                    captured = end - reduction, wall - reduction
                return captured

            prepared_dataset_intent._deadline = short_budget

        @contextmanager
        def owned(*args: Any, **kwargs: Any) -> Iterator[None]:
            nonlocal selected_once
            from tests.environments.test_morpion_prepared_dataset import one

            selected = False
            if not reading and not selected_once:
                key, _record = one(paths)
                ready = (prepared.storage.directory(paths, key) / "ready.json").exists()
                selected = ready == (mode != "preparation_start")
                selected_once = selected
            if selected:
                (signals / "waiting").touch()
                wait(signals / "owned")
                (signals / "acquiring").touch()
            start = time.monotonic()
            with ownership(*args, **kwargs):
                acquired = time.monotonic()
                yield
            if selected:
                (signals / "wait.json").write_text(
                    json.dumps({
                        "wait_s": acquired - start,
                        "deadline": kwargs.get("wait_until"),
                    })
                )

        prepared.growth_receipt_ownership = owned
    # Reuse the stock persistent poll and existing test observation wrapper.
    sys.argv = [sys.argv[0], str(root), str(signals), "dataset_worker"]
    if mode != "admission":
        sys.argv.append("single_job")
    return dataset_admission_workload.main()


if __name__ == "__main__":
    raise SystemExit(main())
