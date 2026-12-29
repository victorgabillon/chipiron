"""One display clock for already verified, chronological experiment intervals.

The reader owns authority, continuity and completeness. Pass each interval once,
including charged work later rolled back. Omit only verified downtime. This module
never reads a workspace, checks a PID, calls now(), or grants experiment credit.
"""

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta, tzinfo


def _utc(stamp: datetime) -> datetime:
    if stamp.utcoffset() is None:
        message = "Experiment timestamps need an explicit UTC offset."
        raise ValueError(message)
    return stamp.astimezone(UTC)


def _elapsed(delta: timedelta) -> str:
    hours, seconds = divmod(int(delta.total_seconds()), 3600)
    minutes, seconds = divmod(seconds, 60)
    return f"{hours}h {minutes:02}m" + (f" {seconds:02}s" if seconds else "")


@dataclass(frozen=True, slots=True)
class ActiveSpan:
    """One trusted interval with a unique run/session/segment identity.

    Duration comes from the supervisor, never from adjacent metric timestamps.
    Provide a UTC pair only when both clocks agree throughout this interval.
    An unanchored interval retains its duration but cannot position UTC samples.
    """

    key: str
    duration: timedelta
    start: datetime | None = None
    end: datetime | None = None

    def __post_init__(self) -> None:
        """Validate interval identity and the agreement of supplied time anchors."""
        if not self.key.strip() or self.duration <= timedelta():
            message = "Missing session identity or nonpositive interval."
            raise ValueError(message)
        if self.start is None and self.end is None:
            return
        if (
            self.start is None
            or self.end is None
            or _utc(self.end) - _utc(self.start) != self.duration
        ):
            message = "UTC anchors disagree with measured elapsed time."
            raise ValueError(message)


@dataclass(frozen=True, slots=True)
class ClockPoint:
    """A plot coordinate. Different segments may share one X at a restart."""

    segment: str
    active: timedelta
    observed: datetime | None

    def labels(self, zone: tzinfo) -> tuple[str, str]:
        """Keep both time labels available for ticks and accessible tooltips."""
        absolute = (
            self.observed.astimezone(zone).strftime("%d %b %Y %H:%M:%S %Z")
            if self.observed is not None
            else "Wall time unavailable"
        )
        return _elapsed(self.active), absolute


class ExperimentClock:
    """Map all panels against the same accepted session sequence in linear time."""

    def __init__(
        self, spans: tuple[ActiveSpan, ...], *, prefix_complete: bool = True
    ) -> None:
        """Require authoritative order and a complete prefix, never inferred gaps.

        The reader verifies completeness. An unresolved prefix must use another
        display axis rather than assigning a false cumulative elapsed origin.
        """
        if not prefix_complete:
            message = "Incomplete experiment prefix has no cumulative elapsed axis."
            raise ValueError(message)
        self._index: dict[str, tuple[ActiveSpan, timedelta]] = {}
        elapsed = timedelta()
        previous: datetime | None = None
        for span in spans:
            if span.key in self._index:
                message = "Duplicate interval would double count a continuation."
                raise ValueError(message)
            if span.start is not None and span.end is not None:
                if previous is not None and _utc(span.start) < previous:
                    message = "Overlapping or reversed session boundaries."
                    raise ValueError(message)
                previous = _utc(span.end)
            self._index[span.key] = (span, elapsed)
            elapsed += span.duration
        self.duration = elapsed

    def locate(
        self,
        key: str,
        *,
        stamp: datetime | None = None,
        offset: timedelta | None = None,
    ) -> ClockPoint | None:
        """Use a scoped UTC observation or a measured offset inside that span.

        Missing, ambiguous or inconsistent evidence stays outside timed plots.
        A known offset can locate an event even when no UTC mapping survives.
        """
        entry = self._index.get(key)
        if entry is None:
            return None
        span, base = entry
        if stamp is not None and stamp.utcoffset() is None:
            return None
        if span.start is not None:
            if stamp is not None:
                wall_offset = _utc(stamp) - _utc(span.start)
                if offset is not None and wall_offset != offset:
                    return None
                offset = wall_offset
            elif offset is not None and timedelta() <= offset <= span.duration:
                stamp = _utc(span.start) + offset
        if offset is None or not timedelta() <= offset <= span.duration:
            return None
        return ClockPoint(key, base + offset, stamp)

    def boundaries(self) -> tuple[tuple[ClockPoint, ClockPoint], ...]:
        """Supply both sides of each break for alignment, hover and annotation."""
        edges = []
        for span, base in self._index.values():
            edges.append((
                ClockPoint(span.key, base, span.start),
                ClockPoint(span.key, base + span.duration, span.end),
            ))
        return tuple(edges)
