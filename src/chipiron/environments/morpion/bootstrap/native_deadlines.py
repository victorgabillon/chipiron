"""Original native allowances for operational waits, never publication authority.

A wait inherits the earliest caller/job/session deadline. Unmanaged callers keep
their existing finite fallback; observing a heartbeat never renews either clock.
The monitor remains independent of workers blocked in Python or kernel I/O.
"""

import math
import os


def work_deadline(explicit: float | None = None) -> float | None:
    """Use original work bounds instead of starting another local wait allowance.

    An explicit caller bound replaces the legacy fallback, while every inherited
    native bound can only shorten it. These values grant no ownership or recovery
    permission; callers still acquire kernel locks and validate their authority.
    """
    deadlines = [] if explicit is None else [explicit]
    for key in (
        "MORPION_CLUSTER_WORK_DEADLINE",
        "MORPION_LIVE_DEADLINE",
        "MORPION_GROWTH_HARD_DEADLINE",
        "MORPION_GROWTH_JOB_DEADLINE",
    ):
        value = os.environ.get(key)
        if value is not None:
            deadlines.append(float(value))
    if any(isinstance(value, bool) or not math.isfinite(value) for value in deadlines):
        message = "Invalid original native work deadline"
        raise ValueError(message)
    return min(deadlines) if deadlines else None


def closure_deadline(explicit: float) -> float:
    """Keep a short failure-fencing allowance inside the original absolute cap.

    Failure recording is not scientific work admission. It may outlive the work
    cutoff, but neither a new heartbeat nor this fence can extend native closure.
    """
    raw = os.environ.get("MORPION_CLUSTER_ABSOLUTE_DEADLINE")
    absolute = explicit if raw is None else float(raw)
    if isinstance(explicit, bool) or not all(map(math.isfinite, (explicit, absolute))):
        message = "Invalid original native closure deadline"
        raise ValueError(message)
    return min(explicit, absolute)
