"""Retry-aware accounting over retained native growth measurements."""

import runpy
from pathlib import Path
from typing import Any

import pytest


def attempt(generation: int, finished: float, steps: object) -> dict[str, Any]:
    """Keep physical attempts distinct even when their resulting trees agree."""
    return {
        "generation": generation,
        "cycle_index": 4,
        "node_count_after": 1578,
        "branch_count_after": 1593,
        "growth_steps": steps,
        "started_unix_s": finished - 0.1,
        "finished_unix_s": finished,
        "process_identity": f"worker-{finished}",
    }


def boundary() -> dict[str, Any]:
    """Represent a committed cycle after two same-result physical attempts."""
    return {
        "generation": 6,
        "cycle_index": 4,
        "timestamp_utc": "1970-01-01T00:00:04+00:00",
        "tree": {"num_nodes": 1578},
        "metadata": {"tree": {"branch_count": 1593}},
    }


def observer() -> dict[str, Any]:
    """Load report code without model work, workspace writes or a CLI invocation."""
    return runpy.run_path(
        str(Path(__file__).parents[2] / "docs/research/t2/observe.py")
    )


def test_retry_cost_includes_all_measured_work_and_excludes_future_work() -> None:
    """Both identical-result retries count; an earlier generation cannot satisfy the join."""
    growth = [
        attempt(5, 0.5, 7),
        attempt(6, 1.0, 2),
        attempt(6, 3.0, 2),
        attempt(7, 5.0, 99),
    ]
    assert observer()["growth_cost"](boundary(), growth) == {
        "native_growth_steps": 11,
        "native_growth_attempts": 3,
        "matching_growth_attempts": 2,
    }


@pytest.mark.parametrize("steps", [None, True, -1])
def test_missing_or_invalid_attempt_counts_are_not_inferred(steps: object) -> None:
    """Endpoint identity and requested budgets cannot replace measured call counts."""
    with pytest.raises(AssertionError, match="Missing measured"):
        observer()["growth_cost"](boundary(), [attempt(6, 1.0, steps)])


def test_duplicate_physical_records_are_rejected() -> None:
    """A copied measurement is different from two distinct native worker attempts."""
    record = attempt(6, 1.0, 2)
    with pytest.raises(AssertionError, match="Duplicate physical"):
        observer()["growth_cost"](boundary(), [record, dict(record)])


def test_committed_generation_requires_its_own_completed_measurement() -> None:
    """Wrong-generation and future matching trees do not establish cycle evidence."""
    with pytest.raises(AssertionError, match="Missing native"):
        observer()["growth_cost"](boundary(), [attempt(5, 1.0, 2), attempt(6, 5.0, 2)])
