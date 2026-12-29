"""Acquisition and target lock lifecycle for a parked robot."""

import logging
from collections.abc import Callable
from dataclasses import replace
from math import dist
from time import monotonic_ns
from uuid import uuid4

from nuuops_perception.model.acquisition_zone import AcquisitionZone
from nuuops_perception.model.ambiguous_match import AmbiguousMatch
from nuuops_perception.model.diagnostics.scan_outcome import ScanOutcome
from nuuops_perception.model.laser_pose import LaserPose
from nuuops_perception.model.parked_place import ParkedPlace
from nuuops_perception.model.person_candidate import PersonCandidate
from nuuops_perception.model.position_source import PositionSource
from nuuops_perception.model.scan_frame import INT64_MAX, ScanFrame
from nuuops_perception.model.search_state import SearchState
from nuuops_perception.model.target_observation import TargetObservation
from nuuops_perception.model.target_status import TargetStatus
from nuuops_perception.model.validation import check_int
from nuuops_perception.port.person_detector import PersonDetector
from nuuops_perception.port.target_tracker import TargetTracker
from nuuops_perception.service.background_memory import BackgroundMemory
from nuuops_perception.service.diagnostic_recorder import DiagnosticRecorder
from nuuops_perception.service.leg_bridge import LegBridge
from nuuops_perception.service.place_background import PlaceBackground
from nuuops_perception.service.scan_background import PERSON_RADIUS_MM, ScanBackground

DEFAULT_STALE_TIMEOUT_NS = 500_000_000
DEFAULT_STABLE_DURATION_NS = 200_000_000
DEFAULT_MISS_TOLERANCE_NS = 500_000_000
DEFAULT_BACKGROUND_DURATION_NS = 3_000_000_000
MIN_STABLE_FRAMES = 3
# A proposal that drifts farther than this from where it first appeared is not stable.
STABLE_RADIUS_MM = 150.0
# Longest scan time in which the legs alone keep the target. An estimate. Legs can be a chair,
# so the detector must find the person again.
LEG_BRIDGE_LIMIT_NS = 1_000_000_000
# A detection this near is the target or a second person, so the legs are not used. It is not
# less than the distance at which the tracker calls two persons ambiguous.
DETECTION_NEAR_TARGET_MM = 800.0
# Bounds the log line of an ambiguous end.
MAX_LOGGED_PERSONS = 5
_NS_PER_MS = 1_000_000

_LOG = logging.getLogger(__name__)

_PENDING = (TargetStatus.ACQUIRING, TargetStatus.AWAITING_CONFIRMATION)
_ACTIVE = (*_PENDING, TargetStatus.LOCKED)


class PerceptionSession:
    """Track at most one operator-confirmed target. Not thread safe: one owner calls it.

    Every method returns the observation that is valid after the call. After LOST, AMBIGUOUS
    or STALE, only acquire() or watch() starts a new acquisition.

    All durations except stale_timeout_ns are scan time. For background_duration_ns after
    acquire(), the session learns the static surroundings and proposes nothing. The acquisition
    zone must be empty in that time. The background applies to the search only, so it cannot
    hide a locked person who stops.

    A watch uses the background of its parked place again, if backgrounds holds one that fits
    the first scan. Sessions share that memory, so they must run on one thread.

    A person who was locked in a watch can stand still after the lock ends. The next watches of
    the robot do not learn or hide the points near the last measured position of that person.

    When the detector misses a locked person, the legs in the scan keep the target MEASURED for
    at most LEG_BRIDGE_LIMIT_NS after the last detection.

    A target without a matching scan is PREDICTED for at most miss_tolerance_ns.
    """

    # The composition root gives each dependency and limit by keyword.
    def __init__(  # noqa: PLR0913
        self,
        *,
        detector_factory: Callable[[], PersonDetector],
        tracker_factory: Callable[[tuple[float, float], int], TargetTracker],
        leg_bridge_factory: Callable[[], LegBridge] = LegBridge,
        clock_ns: Callable[[], int] = monotonic_ns,
        stale_timeout_ns: int = DEFAULT_STALE_TIMEOUT_NS,
        stable_duration_ns: int = DEFAULT_STABLE_DURATION_NS,
        miss_tolerance_ns: int = DEFAULT_MISS_TOLERANCE_NS,
        background_duration_ns: int = DEFAULT_BACKGROUND_DURATION_NS,
        diagnostics: DiagnosticRecorder | None = None,
        backgrounds: BackgroundMemory | None = None,
    ) -> None:
        check_int("stale_timeout_ns", stale_timeout_ns, 1, INT64_MAX)
        check_int("stable_duration_ns", stable_duration_ns, 1, INT64_MAX)
        check_int("miss_tolerance_ns", miss_tolerance_ns, 0, INT64_MAX)
        check_int("background_duration_ns", background_duration_ns, 0, INT64_MAX)

        self._clock_ns = clock_ns
        self._stale_timeout_ns = stale_timeout_ns
        self._stable_duration_ns = stable_duration_ns
        self._miss_tolerance_ns = miss_tolerance_ns
        self._background_duration_ns = background_duration_ns
        self._detector_factory = detector_factory
        self._tracker_factory = tracker_factory
        self._leg_bridge_factory = leg_bridge_factory
        self._diagnostics = diagnostics
        self._observation = TargetObservation(TargetStatus.IDLE)
        self._stream_id: int | None = None
        self._zone: AcquisitionZone | None = None
        self._deadline_ns = 0
        # Time that _process() used for the last scan.
        self._processing_ns = 0
        self._detection_ns = 0
        # Outlives an acquisition, so a new one cannot accept an older scan of the stream.
        self._last_frame: ScanFrame | None = None
        self._last_elapsed_ns: int | None = None
        self._background = ScanBackground(background_duration_ns)
        self._backgrounds = BackgroundMemory() if backgrounds is None else backgrounds
        # Only a watch has a place. Its background comes with the pose of the first scan.
        self._place: ParkedPlace | None = None
        self._place_background: PlaceBackground | None = None
        self._detector = detector_factory()
        self._tracker: TargetTracker | None = None
        self._legs = leg_bridge_factory()
        self._is_bridged = False
        # The last scan of the lock in which the detector found the target.
        self._detected_elapsed_ns = 0
        self._matched_mm = (0.0, 0.0)
        self._clear_target()

    @property
    def detection_ns(self) -> int:
        """Time that the person detector used for the last scan, or 0 when it did not finish."""
        return self._detection_ns

    def acquire(self, stream_id: int, zone: AcquisitionZone) -> TargetObservation:
        """Drop any target and look for a new one in the zone.

        Raises:
            TypeError: stream_id is not an int.
            ValueError: stream_id is out of range.
        """
        return self._start_search(stream_id, zone, None)

    def watch(self, stream_id: int, zone: AcquisitionZone, place: ParkedPlace) -> TargetObservation:
        """Drop any target and look for a new one, and say what the search sees.

        The laser must stay where it is until the lock. If its pose changes, the watch drops
        the candidate and learns the surroundings again.

        Before the lock an old scan or a gap in the scans drops the candidate, and the search
        goes on. It does not end with STALE, so the caller must end a watch that gets no
        scans. From the lock on, the target ends with STALE as after acquire().

        Raises:
            TypeError: stream_id is not an int.
            ValueError: stream_id is out of range.
        """
        return self._start_search(stream_id, zone, place)

    def observe(
        self, frame: ScanFrame, *, age_ns: int = 0, waited_ns: int = 0
    ) -> TargetObservation:
        """Process a scan that is age_ns old. Ignore other streams and out-of-order scans.

        waited_ns is the part of age_ns that the scan waited at the caller after its
        arrival. The deadline of the scan before it is judged at the arrival, so a busy
        caller does not end a target whose scan came in time. The deadline of this scan
        is judged at the current time.

        Raises:
            TypeError: age_ns or waited_ns is not an int.
            ValueError: age_ns is out of range, or waited_ns is not from 0 to age_ns.
            Exception: Detection or tracking failed. The target is LOST.
        """
        check_int("age_ns", age_ns, 0, INT64_MAX)
        check_int("waited_ns", waited_ns, 0, age_ns)

        # Without an active target every scan is ignored. Recording those scans would evict the
        # one that explains why the target ended.
        if self._diagnostics is None or self._observation.status not in _ACTIVE:
            self._observe(frame, age_ns, waited_ns)
        else:
            self._observe_recorded(frame, age_ns, waited_ns, self._diagnostics)

        return self._observation

    def confirm(self, candidate_id: str) -> TargetObservation:
        """Lock the pending proposal. A wrong or expired candidate_id locks nothing.

        A PREDICTED proposal is not locked, because the last scan did not show the person.
        """
        self._expire()
        pending = self._observation
        if (
            pending.status is TargetStatus.AWAITING_CONFIRMATION
            and pending.candidate_id == candidate_id
            and pending.position_source is PositionSource.MEASURED
        ):
            self._observation = replace(
                pending, status=TargetStatus.LOCKED, velocity_mm_s=self._velocity_mm_s
            )
            self._remember_person()

        return self._observation

    def current(self) -> TargetObservation:
        self._expire()
        return self._observation

    def cancel(self) -> TargetObservation:
        self._finish(TargetStatus.IDLE)
        return self._observation

    def interrupt(self, stream_id: int) -> TargetObservation:
        """Clear the target if the interrupted stream is the one in use.

        Raises:
            TypeError: stream_id is not an int.
            ValueError: stream_id is out of range.
        """
        check_int("stream_id", stream_id, 0, INT64_MAX)
        self._expire()
        if stream_id == self._stream_id and self._observation.status in _ACTIVE:
            self._finish(TargetStatus.LOST)

        return self._observation

    def _start_search(
        self, stream_id: int, zone: AcquisitionZone, place: ParkedPlace | None
    ) -> TargetObservation:
        check_int("stream_id", stream_id, 0, INT64_MAX)
        self._place = place
        self._place_background = None
        self._keep_searching(SearchState.LEARNING)
        self._stream_id = stream_id
        self._zone = zone
        self._deadline_ns = self._clock_ns() + self._stale_timeout_ns
        self._last_elapsed_ns = None
        self._background = ScanBackground(self._background_duration_ns)
        # A detector remembers the scans of its search, so each search gets a new one.
        self._detector = self._detector_factory()

        return self._observation

    def _observe_recorded(
        self, frame: ScanFrame, age_ns: int, waited_ns: int, diagnostics: DiagnosticRecorder
    ) -> None:
        diagnostics.begin_scan()
        try:
            outcome = self._observe(frame, age_ns, waited_ns)
        except Exception as error:
            diagnostics.finish_scan(
                frame,
                age_ns=age_ns,
                outcome=ScanOutcome.FAILED,
                observation=self._observation,
                error=error,
            )
            raise
        diagnostics.finish_scan(
            frame, age_ns=age_ns, outcome=outcome, observation=self._observation
        )

    def _observe(self, frame: ScanFrame, age_ns: int, waited_ns: int) -> ScanOutcome:
        self._detection_ns = 0
        self._expire(waited_ns)
        if not self._accepts(frame):
            if self._observation.status is TargetStatus.STALE:
                return ScanOutcome.EXPIRED
            return ScanOutcome.IGNORED

        last_elapsed_ns = self._last_elapsed_ns
        self._last_frame = frame
        self._last_elapsed_ns = frame.elapsed_ns
        self._deadline_ns = self._clock_ns() - age_ns + self._stale_timeout_ns
        self._processing_ns = 0

        # Scans delivered in a burst can hide a gap in the stream.
        gap_ns = 0 if last_elapsed_ns is None else frame.elapsed_ns - last_elapsed_ns
        if gap_ns >= self._stale_timeout_ns:
            # The search states change with each scan, so a watch logs only a lost candidate.
            if not self._is_watch_before_lock() or self._has_candidate():
                _LOG.info("the scans have a gap of %d ms", gap_ns // _NS_PER_MS)
            self._reject_stale()

        self._expire()
        if self._observation.status in _ACTIVE:
            started_ns = self._clock_ns()
            self._process(frame)
            self._processing_ns = self._clock_ns() - started_ns
            # Detection takes time, in which the scan can expire.
            self._expire()

        if self._observation.status is TargetStatus.STALE:
            return ScanOutcome.EXPIRED
        return ScanOutcome.PROCESSED

    def _accepts(self, frame: ScanFrame) -> bool:
        if self._observation.status not in _ACTIVE or frame.stream_id != self._stream_id:
            return False

        previous = self._last_frame
        if previous is None or previous.stream_id != frame.stream_id:
            return True

        return frame.sequence > previous.sequence and frame.elapsed_ns > previous.elapsed_ns

    def _process(self, frame: ScanFrame) -> None:
        try:
            if self._observation.status in _PENDING:
                self._search(frame)
            else:
                self._follow(frame, self._detect(frame))
        except AmbiguousMatch:
            self._finish(TargetStatus.AMBIGUOUS)
        except Exception:
            self._finish(TargetStatus.LOST)
            raise

    def _detect(self, frame: ScanFrame) -> tuple[PersonCandidate, ...]:
        started_ns = self._clock_ns()
        candidates = self._detector.detect(frame)
        self._detection_ns = self._clock_ns() - started_ns
        return candidates

    def _search(self, frame: ScanFrame) -> None:
        zone = self._zone
        foreground = self._extract_foreground(frame)
        if zone is None or foreground is None:
            return

        candidates = self._detect(foreground)
        in_zone = tuple(
            candidate for candidate in candidates if zone.contains(candidate.position_mm)
        )
        if len(in_zone) > 1:
            self._keep_searching(SearchState.SEVERAL)
            return

        if self._extend_proposal(frame, in_zone):
            self._propose(frame)
            return

        if in_zone:
            self._keep_searching(SearchState.ONE_UNSTABLE)
            self._start_proposal(frame, in_zone[0].position_mm)
        else:
            self._keep_searching(SearchState.NOBODY)

    def _extract_foreground(self, frame: ScanFrame) -> ScanFrame | None:
        """Return the scan without background points, or None while the background is learned."""
        if self._place is None:
            return self._background.extract_foreground(frame)

        background = self._place_background
        if background is None or not background.is_at(frame.laser_pose):
            background = self._enter_pose(self._place, frame.laser_pose)

        person_mm = self._backgrounds.last_person_mm(self._place.robot_id)
        foreground = background.extract_foreground(frame, person_mm)
        if foreground is not None:
            if self._backgrounds.recall(self._place, frame.laser_pose) is not background:
                _LOG.info(
                    "robot %s: the surroundings of %r are learned",
                    self._place.robot_id,
                    self._place.place_id,
                )
            self._backgrounds.keep(background)
        return foreground

    def _enter_pose(self, place: ParkedPlace, pose: LaserPose) -> PlaceBackground:
        """Take the kept background of this pose, or start to learn a new one."""
        if self._place_background is not None:
            _LOG.info("robot %s: the pose changed, the watch starts again", place.robot_id)
            self._keep_searching(SearchState.LEARNING)
            # The old detector remembers scans from the old pose.
            self._detector = self._detector_factory()

        background = self._backgrounds.recall(place, pose)
        if background is None:
            background = PlaceBackground(place, pose, self._background_duration_ns)
        else:
            _LOG.info(
                "robot %s: the surroundings of %r are known from an earlier watch",
                place.robot_id,
                place.place_id,
            )
        self._log_last_person(place)
        self._place_background = background
        return background

    def _log_last_person(self, place: ParkedPlace) -> None:
        person_mm = self._backgrounds.last_person_mm(place.robot_id)
        if person_mm is not None:
            _LOG.info(
                "robot %s: a person was last locked at (%.0f, %.0f), "
                "so the points within %.0f mm stay visible",
                place.robot_id,
                *person_mm,
                PERSON_RADIUS_MM,
            )

    def _start_proposal(self, frame: ScanFrame, position_mm: tuple[float, float]) -> None:
        self._tracker = self._tracker_factory(position_mm, frame.elapsed_ns)
        self._anchor_mm = position_mm
        self._position_mm = position_mm
        self._first_elapsed_ns = frame.elapsed_ns
        self._matched_elapsed_ns = frame.elapsed_ns
        self._frame_count = 1

    def _extend_proposal(self, frame: ScanFrame, in_zone: tuple[PersonCandidate, ...]) -> bool:
        """Return whether the scan agrees with the proposal or is a tolerated miss."""
        near = tuple(
            candidate for candidate in in_zone if self._is_near_anchor(candidate.position_mm)
        )
        if not self._advance(frame, near):
            return False

        if self._matched_elapsed_ns == frame.elapsed_ns:
            self._frame_count += 1
            return True
        # A candidate elsewhere in the zone contradicts the proposal. An empty zone does not.
        return not in_zone and self._is_near_anchor(self._position_mm)

    def _is_near_anchor(self, position_mm: tuple[float, float]) -> bool:
        return dist(position_mm, self._anchor_mm) <= STABLE_RADIUS_MM

    def _propose(self, frame: ScanFrame) -> None:
        # Only the time between sightings counts, so misses do not make a candidate stable.
        stable_ns = self._matched_elapsed_ns - self._first_elapsed_ns
        if self._frame_count < MIN_STABLE_FRAMES or stable_ns < self._stable_duration_ns:
            return

        candidate_id = self._observation.candidate_id or uuid4().hex
        self._show(frame, TargetStatus.AWAITING_CONFIRMATION, candidate_id, None)

    def _follow(self, frame: ScanFrame, candidates: tuple[PersonCandidate, ...]) -> None:
        candidate_id = self._observation.candidate_id
        legs = self._find_legs(frame, candidates)
        if legs is not None:
            candidates = (*candidates, legs)
        try:
            is_followed = candidate_id is not None and self._advance(frame, candidates)
        except AmbiguousMatch:
            x_mm, y_mm = self._position_mm
            _LOG.info(
                "the target at (%.0f, %.0f) is ambiguous. %s",
                x_mm,
                y_mm,
                self._describe_nearest(candidates),
            )
            raise
        if candidate_id is None or not is_followed:
            unmatched_ns = frame.elapsed_ns - self._matched_elapsed_ns
            x_mm, y_mm = self._position_mm
            # This tells a person that the detector missed from one that did not match.
            _LOG.info(
                "the target had no match for %d ms, expected near (%.0f, %.0f). %s",
                unmatched_ns // _NS_PER_MS,
                x_mm,
                y_mm,
                self._describe_nearest(candidates),
            )
            self._finish(TargetStatus.LOST)
            return

        self._show(frame, TargetStatus.LOCKED, candidate_id, self._velocity_mm_s)
        if legs is None and self._matched_elapsed_ns == frame.elapsed_ns:
            self._end_leg_bridge(frame)
            self._legs.remember(self._foreground_points(frame), self._position_mm)
            # The legs can be a chair, so they do not say where a person was.
            self._remember_person()

    def _find_legs(
        self, frame: ScanFrame, candidates: tuple[PersonCandidate, ...]
    ) -> PersonCandidate | None:
        """Return the target from its legs when the detector found nobody near it."""
        if self._tracker is None:
            return None

        if frame.elapsed_ns - self._detected_elapsed_ns > LEG_BRIDGE_LIMIT_NS:
            return None

        expected_mm, _ = self._tracker.predict(frame.elapsed_ns)
        is_seen = any(
            dist(candidate.position_mm, place_mm) <= DETECTION_NEAR_TARGET_MM
            for candidate in candidates
            for place_mm in (expected_mm, self._matched_mm)
        )
        if is_seen:
            return None

        legs = self._legs.find(self._foreground_points(frame), expected_mm)
        if legs is not None and not self._is_bridged:
            self._is_bridged = True
            _LOG.info(
                "the detector missed the target, its legs are at (%.0f, %.0f)", *legs.position_mm
            )
        return legs

    def _end_leg_bridge(self, frame: ScanFrame) -> None:
        if self._is_bridged:
            gap_ns = frame.elapsed_ns - self._detected_elapsed_ns
            _LOG.info("the detector found the target again after %d ms", gap_ns // _NS_PER_MS)
        self._is_bridged = False
        self._detected_elapsed_ns = frame.elapsed_ns

    def _foreground_points(self, frame: ScanFrame) -> tuple[tuple[int, int], ...]:
        """Return the points that are not of the learned surroundings."""
        if self._place_background is None:
            foreground = self._background.extract_foreground(frame)
        else:
            foreground = self._place_background.extract_foreground(frame, None)
        return () if foreground is None else foreground.points_mm

    def _remember_person(self) -> None:
        """Keep the position of a locked person now, because a broken call has no end here."""
        shown = self._observation
        if (
            self._place is not None
            and shown.position_mm is not None
            and shown.position_source is PositionSource.MEASURED
        ):
            self._backgrounds.remember_person(self._place.robot_id, shown.position_mm)

    def _describe_nearest(self, candidates: tuple[PersonCandidate, ...]) -> str:
        """Return the persons nearest to the target, which can explain its end."""
        nearest = sorted(
            candidates, key=lambda candidate: dist(candidate.position_mm, self._position_mm)
        )
        persons = ", ".join(
            "({:.0f}, {:.0f}) score {:.2f}".format(*candidate.position_mm, candidate.score)
            for candidate in nearest[:MAX_LOGGED_PERSONS]
        )
        return f"Nearest of {len(candidates)} persons: {persons or 'none'}"

    def _advance(self, frame: ScanFrame, candidates: tuple[PersonCandidate, ...]) -> bool:
        """Update the target from the scan, or predict it. False when it is missed for too long."""
        if self._tracker is None:
            return False

        match = self._tracker.advance(candidates, frame.elapsed_ns)
        if match is not None:
            self._matched_elapsed_ns = frame.elapsed_ns
            self._matched_mm, _ = match
        elif frame.elapsed_ns - self._matched_elapsed_ns > self._miss_tolerance_ns:
            return False
        else:
            match = self._tracker.predict(frame.elapsed_ns)

        self._position_mm, self._velocity_mm_s = match
        return True

    def _show(
        self,
        frame: ScanFrame,
        status: TargetStatus,
        candidate_id: str,
        velocity_mm_s: tuple[float, float] | None,
    ) -> None:
        age_ns = frame.elapsed_ns - self._matched_elapsed_ns
        self._observation = TargetObservation(
            status,
            stream_id=frame.stream_id,
            sequence=frame.sequence,
            candidate_id=candidate_id,
            position_mm=self._position_mm,
            velocity_mm_s=velocity_mm_s,
            position_source=PositionSource.PREDICTED if age_ns else PositionSource.MEASURED,
            measurement_age_ns=age_ns,
        )

    def _expire(self, waited_ns: int = 0) -> None:
        judged_at_ns = self._clock_ns() - waited_ns
        if self._observation.status not in _ACTIVE or judged_at_ns < self._deadline_ns:
            return

        if self._is_watch_before_lock() and self._has_candidate():
            age_ns = judged_at_ns - self._deadline_ns + self._stale_timeout_ns
            _LOG.info(
                "the candidate is too old: its scan is %d ms old, the search took %d ms",
                age_ns // _NS_PER_MS,
                self._processing_ns // _NS_PER_MS,
            )
        self._reject_stale()

    def _reject_stale(self) -> None:
        """End the target. A watch before the lock drops only the candidate and its evidence."""
        if self._is_watch_before_lock():
            self._keep_searching(self._observation.search_state or SearchState.ONE_UNSTABLE)
        else:
            self._finish(TargetStatus.STALE)

    def _is_watch_before_lock(self) -> bool:
        return self._place is not None and self._observation.status in _PENDING

    def _has_candidate(self) -> bool:
        return self._observation.status is TargetStatus.AWAITING_CONFIRMATION

    def _keep_searching(self, state: SearchState) -> None:
        """Drop the candidate and search on. Only a watch reports the state."""
        self._clear_target()
        self._observation = TargetObservation(
            TargetStatus.ACQUIRING, search_state=None if self._place is None else state
        )

    def _finish(self, status: TargetStatus) -> None:
        self._clear_target()
        self._observation = TargetObservation(status)

    def _clear_target(self) -> None:
        self._tracker = None
        self._legs = self._leg_bridge_factory()
        self._is_bridged = False
        self._detected_elapsed_ns = 0
        self._matched_mm = (0.0, 0.0)
        self._anchor_mm = (0.0, 0.0)
        self._position_mm = (0.0, 0.0)
        self._velocity_mm_s = (0.0, 0.0)
        self._first_elapsed_ns = 0
        self._matched_elapsed_ns = 0
        self._frame_count = 0
