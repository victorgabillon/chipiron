"""Bind each runtime artifact to its lane, immutable candidate and CI attempt."""

import hashlib
import json
import os
import platform
import subprocess
import sys
from pathlib import Path


def main() -> None:
    """Record attribution before tests, including the candidate's test tree."""
    candidate = os.environ["GITHUB_SHA"]
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    if head != candidate:
        message = f"Evidence candidate {candidate} differs from checkout {head}"
        raise RuntimeError(message)
    identities = {
        path: subprocess.check_output(
            ["git", "rev-parse", f"{candidate}:{path}"], text=True
        ).strip()
        for path in (
            "tests",
            "specs",
            "examples",
            ".github/anemone-contracts.json",
            "src/chipiron",
            "scripts",
            ".github/scripts",
            "Makefile",
            "pyproject.toml",
            "requirements-ci.txt",
            ".github/ci-source-contracts.json",
            ".github/ci-cpu-constraints.txt",
            ".github/ci-test-durations.json",
            ".github/ci-pedantic-tests.json",
            ".github/ci-fast-pr-tests.json",
            ".github/workflows/ci.yaml",
        )
    }
    output = Path(".ci-reports")
    output.mkdir(exist_ok=True)
    workers = json.loads(os.environ["CI_COVERED_WORKERS"])
    lane = os.environ["CI_TEST_LANE"]
    if lane.startswith("full-") and "GITHUB_ENV" in os.environ:
        count = (
            workers[int(lane.removeprefix("full-"))]
            if isinstance(workers, list)
            else workers
        )
        with Path(os.environ["GITHUB_ENV"]).open("a") as stream:
            stream.write(f"CI_LANE_WORKERS={int(count)}\n")
    (output / "candidate.json").write_text(
        json.dumps(
            {
                "candidate": candidate,
                "tree": subprocess.check_output(
                    ["git", "rev-parse", f"{candidate}^{{tree}}"], text=True
                ).strip(),
                "parents": subprocess.check_output(
                    ["git", "show", "-s", "--format=%P", candidate], text=True
                ).split(),
                "lane": os.environ["CI_TEST_LANE"],
                "profile": os.environ.get("CHIPIRON_CI_PROFILE", "pedantic"),
                "run_plan": {
                    "covered_workers": workers,
                    "installer": os.environ["CI_INSTALLER"],
                    "torch_threads": 1,
                },
                "run_id": os.environ["GITHUB_RUN_ID"],
                "run_attempt": os.environ["GITHUB_RUN_ATTEMPT"],
                "event": os.environ["GITHUB_EVENT_NAME"],
                "distribution_artifact": os.environ["CI_DISTRIBUTION_ARTIFACT"],
                "distributions": {
                    path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                    for path in sorted(Path(".ci-dist").iterdir())
                    if path.is_file()
                },
                "environment": {
                    "python": sys.version,
                    "implementation": sys.implementation.name,
                    "platform": sys.platform,
                    "machine": platform.machine(),
                    # These mixed-case names are GitHub runner inputs.
                    "runner_image": os.environ["ImageOS"],  # noqa: SIM112
                    "runner_image_version": os.environ["ImageVersion"],  # noqa: SIM112
                },
                "git_objects": identities,
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
