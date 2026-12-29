"""Display-only checks for paused, resumed and independently dated observations."""

from datetime import UTC, datetime, timedelta
from unittest import TestCase
from zoneinfo import ZoneInfo

from chipiron.environments.morpion.bootstrap.dashboard.experiment_clock import (
    ActiveSpan,
    ExperimentClock,
)

HOUR = timedelta(hours=1)
START = datetime(2026, 12, 28, 8, tzinfo=UTC)
FIRST = ActiveSpan("parent/A", HOUR, START, START + HOUR)
SECOND = ActiveSpan("child/B", 2 * HOUR, START + 9 * HOUR, START + 11 * HOUR)


class ExperimentClockTest(TestCase):
    """Verify common origins, source fencing, sparse data and paired labels."""

    def test_pause_has_zero_width_and_two_dates(self) -> None:
        """A restart shares X but retains separate provenance and calendar labels."""
        clock = ExperimentClock((FIRST, SECOND))
        (_, left), (right, _) = clock.boundaries()
        self.assertEqual(left.active, right.active)
        self.assertNotEqual(left.segment, right.segment)
        paris = ZoneInfo("Europe/Paris")
        self.assertEqual(left.labels(paris), ("1h 00m", "28 Dec 2026 10:00:00 CET"))
        self.assertEqual(right.labels(paris), ("1h 00m", "28 Dec 2026 18:00:00 CET"))
        self.assertEqual(clock.duration, 3 * HOUR)

    def test_sparse_running_period_and_charged_rollback_stay_visible(self) -> None:
        """No metric frequency, generation number or restored round sets the clock."""
        clock = ExperimentClock((FIRST, SECOND))
        second = clock.locate(SECOND.key, offset=HOUR)
        self.assertIsNotNone(second)
        assert second is not None
        self.assertEqual(second.active, 2 * HOUR)
        self.assertEqual(second, clock.locate(SECOND.key, stamp=START + 10 * HOUR))

    def test_stopped_refresh_and_unplaced_events(self) -> None:
        """Refuse refresh time, wrong session, missing times and pause samples."""
        clock = ExperimentClock((FIRST, SECOND))
        for stamp in (START + 4 * HOUR, START + 18 * HOUR, None):
            self.assertIsNone(clock.locate(SECOND.key, stamp=stamp))
        self.assertIsNone(clock.locate("unknown", stamp=START))
        self.assertIsNone(clock.locate(FIRST.key, stamp=START.replace(tzinfo=None)))
        self.assertIsNone(clock.locate(FIRST.key, stamp=START, offset=HOUR))
        self.assertIsNone(clock.locate(FIRST.key, offset=-HOUR))
        self.assertEqual(clock.duration, 3 * HOUR)

    def test_duplicate_reversed_and_inconsistent_intervals(self) -> None:
        """A repeated inherited source cannot silently inflate duration."""
        for spans in ((FIRST, FIRST), (SECOND, FIRST)):
            with self.assertRaises(ValueError):
                ExperimentClock(spans)
        with self.assertRaises(ValueError):
            ActiveSpan("bad", HOUR, START, START + 2 * HOUR)
        with self.assertRaises(ValueError):
            ActiveSpan("missing", HOUR, START)

    def test_clock_change_and_multiple_days(self) -> None:
        """Use UTC arithmetic over the Paris autumn transition and label the fold."""
        paris = ZoneInfo("Europe/Paris")
        start = datetime(2026, 10, 25, 2, 30, tzinfo=paris)
        span = ActiveSpan("fold", HOUR, start, start.replace(fold=1))
        clock = ExperimentClock((span, ActiveSpan("long", 25 * HOUR)))
        first, last = clock.boundaries()[0]
        self.assertIn("CEST", first.labels(paris)[1])
        self.assertIn("CET", last.labels(paris)[1])
        end = clock.boundaries()[-1][-1]
        self.assertEqual(end.labels(paris)[0], "26h 00m")

    def test_unanchored_monotonic_segment_preserves_known_work(self) -> None:
        """UTC cannot be invented from duration alone."""
        clock = ExperimentClock((FIRST, ActiveSpan("reboot", HOUR)))
        self.assertIsNone(clock.locate("reboot", stamp=START + 2 * HOUR))
        point = clock.locate("reboot", offset=HOUR)
        self.assertIsNotNone(point)
        assert point is not None
        self.assertEqual(point.active, 2 * HOUR)
        self.assertIsNone(point.observed)

    def test_empty(self) -> None:
        """No evidence means no positioned observations."""
        clock = ExperimentClock(())
        self.assertEqual(clock.boundaries(), ())
        self.assertIsNone(clock.locate("other", offset=HOUR))

    def test_missing_prefix_refuses_cumulative_origin(self) -> None:
        """Known later durations cannot establish the experiment's elapsed origin."""
        for spans in ((), (SECOND,)):
            with self.assertRaisesRegex(ValueError, "Incomplete experiment prefix"):
                ExperimentClock(spans, prefix_complete=False)

    def test_unanchored_offset_preserves_independent_observation_date(self) -> None:
        """A reboot permits measured offsets, without reconstructing a wall anchor."""
        clock = ExperimentClock((FIRST, ActiveSpan("reboot", HOUR)))
        observed = START + 10 * HOUR
        point = clock.locate("reboot", offset=HOUR / 2, stamp=observed)
        self.assertIsNotNone(point)
        assert point is not None
        self.assertEqual(point.active, HOUR + HOUR / 2)
        self.assertEqual(point.observed, observed)
        self.assertIsNone(clock.boundaries()[-1][0].observed)
        self.assertIsNone(clock.boundaries()[-1][1].observed)
        self.assertIsNone(clock.locate("reboot", offset=2 * HOUR, stamp=observed))

    def test_exact_anchor_resolution_and_interval_identity(self) -> None:
        """Do not round clock drift into agreement or accept empty work intervals."""
        with self.assertRaisesRegex(ValueError, "anchors disagree"):
            ActiveSpan("drift", HOUR, START, START + HOUR + timedelta(microseconds=1))
        for key, duration in ((" ", HOUR), ("zero", timedelta()), ("negative", -HOUR)):
            with self.assertRaisesRegex(ValueError, "identity or nonpositive"):
                ActiveSpan(key, duration)
        clock = ExperimentClock((FIRST,))
        self.assertIsNone(
            clock.locate(FIRST.key, stamp=START, offset=timedelta(microseconds=1))
        )
