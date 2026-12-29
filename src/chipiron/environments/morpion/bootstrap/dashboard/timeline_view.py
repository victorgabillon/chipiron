"""Pure shared coordinates for retained observations, independent of UI filters."""

import math
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Any
from zoneinfo import ZoneInfo

from .experiment_clock import ClockPoint, ExperimentClock

if TYPE_CHECKING:
    from .view_model import BootstrapDashboardSnapshot

PARIS = ZoneInfo("Europe/Paris")
ACTIVE = "Active elapsed"
BUDGET = "Experiment budget"
ORDER = "Observation order"
WALL = "Wall time"


def _stamp(value: object) -> datetime | None:
    if isinstance(value, str):
        try:
            value = datetime.fromisoformat(value)
        except ValueError:
            return None
    if not isinstance(value, datetime) or value.utcoffset() is None:
        return None
    return value.astimezone(UTC)


def _observed(row: dict[str, Any]) -> datetime | None:
    for key in ("observed_at", "time", "updated_at_utc", "timestamp_utc"):
        if (stamp := _stamp(row.get(key))) is not None:
            return stamp
    return None


def _rows(snapshot: BootstrapDashboardSnapshot) -> list[dict[str, Any]]:
    rows = []
    for key in (
        "records",
        "graph",
        "training",
        "timeline",
        "activations",
        "clock_observations",
    ):
        rows.extend(snapshot.scientific_history.get(key, ()))
    rows.extend(snapshot.training_history)
    rows.extend(snapshot.history)
    rows.extend(row for row in (snapshot.training, snapshot.record) if row)
    return rows


def time_origin(snapshot: BootstrapDashboardSnapshot) -> datetime | None:
    """Use all retained observations, including accepted training, before filtering."""
    return min(
        (stamp for row in _rows(snapshot) if (stamp := _observed(row)) is not None),
        default=None,
    )


def _offset(row: dict[str, Any]) -> timedelta | None:
    value = row.get("offset_seconds")
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        try:
            if math.isfinite(value):
                return timedelta(seconds=value)
        except OverflowError:
            return None
    return None


def _point(clock: ExperimentClock, row: dict[str, Any]) -> ClockPoint | None:
    stamp, offset = _observed(row), _offset(row)
    key = row.get("segment")
    if isinstance(key, str):
        return clock.locate(key, stamp=stamp, offset=offset)
    # A boundary shared by adjacent sessions is ambiguous without identity.
    if stamp is None:
        return None
    matches = [
        point
        for start, _end in clock.boundaries()
        if (point := clock.locate(start.segment, stamp=stamp)) is not None
    ]
    return matches[0] if len(matches) == 1 else None


def _clock(
    snapshot: BootstrapDashboardSnapshot,
) -> tuple[ExperimentClock | None, str]:
    evidence = snapshot.scientific_history.get("clock", {})
    reasons = "; ".join(str(reason) for reason in evidence.get("reasons", ()))
    if not evidence.get("prefix_complete"):
        return None, reasons or "Experiment intervals or their prefix are incomplete."
    try:
        clock = ExperimentClock(
            tuple(evidence.get("spans", ())),
            prefix_complete=evidence["prefix_complete"],
        )
    except (ValueError, TypeError, AttributeError, OverflowError) as error:
        return None, str(error)
    if not clock.boundaries():
        return None, "No verified session intervals are available."
    return (
        clock,
        reasons or "Verified elapsed prefix; placement is checked per observation.",
    )


def _mode(snapshot: BootstrapDashboardSnapshot, mode: str | None) -> str:
    requested = mode or getattr(snapshot, "time_mode", ACTIVE)
    if requested == ACTIVE and _clock(snapshot)[0] is None:
        return ORDER
    return requested


def _ordered_dates(snapshot: BootstrapDashboardSnapshot) -> list[datetime]:
    """Ordinal ranks of retained recorded dates, never estimates of elapsed work."""
    return sorted({
        stamp for row in _rows(snapshot) if (stamp := _observed(row)) is not None
    })


def _observed_charge(row: dict[str, Any]) -> float | None:
    """Use a recorded launch-bound observation, never a final credit receipt."""
    anchor = row.get("clock_anchor")
    if (
        not isinstance(anchor, dict)
        or anchor.get("scope") != "managed-launch-monotonic-observation"
        or not row.get("charged_clock_evidence")
    ):
        return None
    values = [
        row.get("charged_elapsed_s"),
        row.get("monotonic_s"),
        anchor.get("started_monotonic_s"),
        anchor.get("consumed_seconds"),
        anchor.get("authorized_seconds"),
    ]
    numbers: list[float] = []
    for value in values:
        if (
            not isinstance(value, (int, float))
            or isinstance(value, bool)
            or not math.isfinite(value)
            or value < 0
        ):
            return None
        numbers.append(float(value))
    charge = numbers[0]
    observed = numbers[1]
    started = numbers[2]
    consumed = numbers[3]
    authorized = numbers[4]
    if (
        observed < started
        or consumed > authorized
        or authorized <= 0
        or not math.isclose(charge, consumed + observed - started, abs_tol=0.000001)
    ):
        return None
    return charge


def _budget_available(snapshot: BootstrapDashboardSnapshot) -> bool:
    return bool(budget_limit(snapshot)) and (
        bool(snapshot.scientific_history.get("clock", {}).get("prefix_complete"))
        or any(_observed_charge(row) is not None for row in _rows(snapshot))
    )


def active_available(snapshot: BootstrapDashboardSnapshot) -> bool:
    """Expose the same eligibility decision to controls and every chart."""
    return _clock(snapshot)[0] is not None


def timeline_status(snapshot: BootstrapDashboardSnapshot) -> str:
    """Distinguish ordinal position, exact elapsed placement and original dates."""
    requested = getattr(snapshot, "time_mode", ACTIVE)
    if requested == BUDGET:
        if not _budget_available(snapshot):
            return "Experiment budget timing unavailable · Observation order fallback for dated observations; learning rounds for losses. No duration is inferred."
        if any(_observed_charge(row) is not None for row in _rows(snapshot)):
            return (
                "Observed cumulative charge · retained same-boot monotonic observations "
                "plus the managed launch's prior consumed credit. Includes saving and "
                "shutdown; excludes stopped intervals. These are observations, not final "
                "accounting receipts or scientific exposure time. Unplaced losses use rounds."
            )
        return (
            "Cumulative experiment budget · interruptions excluded. Session durations and credit come from supervisor receipts. "
            "Calendar placement estimated from native session creation timestamps; scientific values are unchanged. "
            "Restart lines mark continuations. Unplaceable losses use learning rounds."
        )
    mode = _mode(snapshot, requested)
    if mode == ORDER:
        prefix = (
            ("Active placement unavailable (" + _clock(snapshot)[1] + "); ")
            if requested == ACTIVE
            else ""
        )
        return (
            prefix
            + "Observation order · recorded-date ranks, not elapsed time or work. Equal spacing does not establish downtime. Undated evidence remains in tables; Wall time preserves original intervals."
        )
    if mode == WALL:
        return "Wall time · original recorded dates and gaps; a gap does not prove an interruption."
    clock, _reason = _clock(snapshot)
    assert clock is not None
    observations = [
        row
        for row in _rows(snapshot)
        if _observed(row) is not None or _offset(row) is not None
    ]
    placed = sum(_point(clock, row) is not None for row in observations)
    return f"Exact active time · {placed} of {len(observations)} retained dated/offset observations placed. Unplaceable observations are not assigned an active time; use Observation order or Wall time for their scientific curves. Session events are available under Operations."


def _paris(stamp: datetime | None) -> str:
    return (
        stamp.astimezone(PARIS).strftime("%d %b %Y %H:%M:%S %Z")
        if stamp is not None
        else "Wall time unavailable"
    )


def _segment(
    row: dict[str, Any], point: ClockPoint | None, stamp: datetime | None
) -> str:
    key = point.segment if point is not None else row.get("segment")
    identity = [str(row.get(name, "")) for name in ("branch", "run", "session")]
    if not isinstance(key, str) or not key:
        series = row.get("observation_series")
        if isinstance(series, str) and series:
            # A visual guide within verified history does not assert continuous
            # execution. Known session/branch boundaries still split the curve.
            key = "observed-series:" + series
        else:
            key = "unplaced-session:" + str(row.get("source", "")) + ":" + str(stamp)
    return repr((*identity, key))


def _wall_segment(
    snapshot: BootstrapDashboardSnapshot, row: dict[str, Any]
) -> str | None:
    """Use unique anchored membership for line breaks, even without a full prefix."""
    segment = row.get("segment")
    if isinstance(segment, str):
        return segment
    stamp = _observed(row)
    if stamp is None:
        return None
    matches = [
        span.key
        for span in snapshot.scientific_history.get("clock", {}).get("spans", ())
        if span.start is not None
        and span.end is not None
        and span.start.astimezone(UTC) <= stamp <= span.end.astimezone(UTC)
    ]
    return matches[0] if len(matches) == 1 else None


def project_rows(
    snapshot: BootstrapDashboardSnapshot,
    rows: list[dict[str, Any]],
    mode: str | None = None,
) -> list[dict[str, Any]]:
    """Position only evidenced observations; never date by refresh or file mtime."""
    if (mode or getattr(snapshot, "time_mode", ACTIVE)) == BUDGET:
        if _budget_available(snapshot):
            return budget_rows(snapshot, rows)
        return project_rows(snapshot, rows, mode=ORDER)
    mode = _mode(snapshot, mode)
    clock = _clock(snapshot)[0] if mode == ACTIVE else None
    ordered = {stamp: index + 1 for index, stamp in enumerate(_ordered_dates(snapshot))}
    start = time_origin(snapshot)
    evidence = snapshot.scientific_history.get("clock", {})
    segments = {segment["key"]: segment for segment in evidence.get("segments", ())}
    result = []
    for row in rows:
        stamp = _observed(row)
        point = _point(clock, row) if clock is not None else None
        if clock is not None:
            if point is None:
                continue
            value = point.active.total_seconds() / 3600
            stamp = point.observed
        elif mode == ORDER:
            if stamp is None or stamp not in ordered:
                continue
            value = ordered[stamp]
        elif stamp is not None and start is not None:
            value = (stamp - start).total_seconds() / 3600
        else:
            continue
        segment_key = point.segment if point else _wall_segment(snapshot, row)
        segment = segments.get(segment_key, {})
        enriched = {
            **row,
            "segment": segment_key,
            "run": row.get("run", row.get("run_id", segment.get("run"))),
            "session": row.get("session", segment.get("session")),
            "source": row.get("source", row.get("origin", "Unknown source")),
        }
        result.append({
            **enriched,
            "time": value,
            "segment": _segment(enriched, point, stamp),
            "observed_at": next(
                (
                    row[k]
                    for k in ("observed_at", "time", "updated_at_utc", "timestamp_utc")
                    if _stamp(row.get(k)) is not None
                ),
                stamp.isoformat() if stamp is not None else None,
            ),
            "paris_time": _paris(stamp),
            "position_kind": mode,
            "elapsed_origin": "Recorded-date rank · not elapsed time or work"
            if mode == ORDER
            else "Verified experiment start"
            if clock is not None
            else "Reference: " + (start.isoformat() if start else "unavailable"),
        })
    return result


def timeline_axis(
    snapshot: BootstrapDashboardSnapshot, mode: str | None = None
) -> dict[str, Any]:
    """Use fixed shared bounds and paired restart labels, never filtered bounds."""
    if (mode or getattr(snapshot, "time_mode", ACTIVE)) == BUDGET:
        seconds = budget_limit(snapshot)
        if not _budget_available(snapshot):
            return timeline_axis(snapshot, mode=ORDER)
        return {
            "range": [0, seconds / 3600],
            "title": "Cumulative budget (hours)",
            "tickvals": [seconds / 3600 * i / 5 for i in range(6)],
            "tickformat": ".1f",
        }
    mode = _mode(snapshot, mode)
    if mode == ORDER:
        dates = _ordered_dates(snapshot)
        indexes = sorted({0, (len(dates) - 1) // 2, len(dates) - 1}) if dates else []
        return {
            "range": [1, max(1, len(dates))],
            "tickvals": [index + 1 for index in indexes],
            "ticktext": [
                f"#{index + 1}<br>{dates[index].astimezone(PARIS).strftime('%d %b %Y<br>%H:%M %Z')}"
                for index in indexes
            ],
            "title": "Observation order · recorded dates, not duration",
        }
    clock = _clock(snapshot)[0] if mode == ACTIVE else None
    if clock is not None:
        ticks: dict[float, list[str]] = {}
        for pair in clock.boundaries():
            for point in pair:
                value = point.active.total_seconds() / 3600
                label = _paris(point.observed)
                if label not in ticks.setdefault(value, []):
                    ticks[value].append(label)
        return {
            "range": [0, clock.duration.total_seconds() / 3600],
            "tickvals": list(ticks),
            "ticktext": [
                f"{hour:g} h<br>" + " → ".join(labels) for hour, labels in ticks.items()
            ],
            "title": "Active elapsed hours · Paris dates",
        }
    start = time_origin(snapshot)
    stamps = [stamp for row in _rows(snapshot) if (stamp := _observed(row)) is not None]
    if start is None:
        return {
            "range": [0, 0],
            "tickvals": [],
            "ticktext": [],
            "title": "Wall time unavailable",
        }
    duration = (max(stamps) - start).total_seconds() / 3600
    values = [duration * index / 2 for index in range(3)] if duration else [0.0]
    return {
        "range": [0, duration],
        "tickvals": values,
        "ticktext": [
            f"{hour:.1f} h<br>{(start + timedelta(hours=hour)).astimezone(PARIS).strftime('%d %b %Y<br>%H:%M %Z')}"
            for hour in values
        ],
        "title": "Wall elapsed hours · Paris dates",
    }


def budget_limit(snapshot: BootstrapDashboardSnapshot) -> float:
    """Use the original authorization, never scale the chart to filtered samples."""
    segments = snapshot.scientific_history.get("clock", {}).get("segments", ())
    values = [s.get("authorized_seconds") for s in segments]
    values.extend(
        row["clock_anchor"]["authorized_seconds"]
        for row in _rows(snapshot)
        if _observed_charge(row) is not None
    )
    return next(
        (float(v) for v in values if isinstance(v, (int, float)) and v > 0), 0.0
    )


def budget_rows(
    snapshot: BootstrapDashboardSnapshot, rows: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Estimate positions from sealed session IDs; never estimate metric values.

    Native IDs are time.time_ns() just before the monotonic session starts.
    The small startup offset is unknown. This mapping therefore stays explicitly
    estimated even when worker wall/monotonic pairs happen to agree.
    """
    evidence = snapshot.scientific_history.get("clock", {})
    segments = evidence.get("segments", ())
    result = []
    for row in rows:
        stamp = _observed(row)
        charge = _observed_charge(row)
        if charge is not None:
            result.append({
                **row,
                "time": charge / 3600,
                "segment": row.get("history_segment", row.get("session_id")),
                "observed_at": stamp.isoformat() if stamp is not None else None,
                "paris_time": _paris(stamp),
                "position_kind": "Observed cumulative charge · not finalized accounting",
                "elapsed_origin": "Managed launch offset + same-boot monotonic observation",
            })
            continue
        if not evidence.get("prefix_complete"):
            continue
        display = row.get("display_budget_seconds")
        if (
            isinstance(display, (int, float))
            and math.isfinite(display)
            and display >= 0
        ):
            result.append({
                **row,
                "time": min(display, budget_limit(snapshot)) / 3600,
                "segment": "retained-history",
                "branch": row.get("branch", "selected"),
                "observed_at": None,
                "paris_time": "Measurement calendar time unavailable",
                "position_kind": row.get("position_note", "Estimated display position"),
                "elapsed_origin": row.get(
                    "position_note", "Estimated display position"
                ),
            })
            continue
        incarnation = row.get("incarnation")
        if incarnation is None and isinstance(row.get("origin"), dict):
            incarnation = row["origin"].get("incarnation")
        candidates = []
        for segment in segments:
            if incarnation and incarnation != segment.get("incarnation"):
                continue
            start = segment.get("estimated_start_unix_s")
            if start is None or stamp is None:
                continue
            offset = stamp.timestamp() - start
            if 0 <= offset <= segment["elapsed_seconds"]:
                candidates.append((segment, offset))
        if len(candidates) != 1:
            continue
        assert stamp is not None
        segment, offset = candidates[0]
        position = segment["budget_start_seconds"] + offset
        result.append({
            **row,
            "time": min(position, budget_limit(snapshot)) / 3600,
            "segment": "retained-history",
            "branch": row.get("branch", "selected"),
            "session": segment["session"],
            "run": segment["run"],
            "observed_at": stamp.isoformat(),
            "paris_time": _paris(stamp),
            "position_kind": "Estimated display position · native session creation timestamp",
            "elapsed_origin": "Estimated position; measured value unchanged",
        })
    return sorted(result, key=lambda row: row["time"])


def restart_marks(snapshot: BootstrapDashboardSnapshot) -> list[dict[str, Any]]:
    """Pair each retained continuation boundary with its Paris calendar reference."""
    segments = snapshot.scientific_history.get("clock", {}).get("segments", ())
    return [
        {
            "hours": segment["budget_start_seconds"] / 3600,
            "paris": _paris(
                datetime.fromtimestamp(segment["estimated_start_unix_s"], UTC)
            )
            if segment.get("estimated_start_unix_s") is not None
            else "Calendar time unavailable",
            "session": segment["session"],
        }
        for segment in segments[1:]
        if "budget_start_seconds" in segment
    ]
