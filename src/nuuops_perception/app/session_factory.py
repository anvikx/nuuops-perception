"""Wire a perception session to its adapters."""

from collections.abc import Callable
from time import monotonic_ns

from nuuops_perception.detection.leg_pair_detector import LegPairDetector
from nuuops_perception.service.perception_session import (
    DEFAULT_STABLE_DURATION_NS,
    DEFAULT_STALE_TIMEOUT_NS,
    PerceptionSession,
)
from nuuops_perception.tracking.stone_soup_tracker import StoneSoupTracker


def create_session(
    *,
    clock_ns: Callable[[], int] = monotonic_ns,
    stale_timeout_ns: int = DEFAULT_STALE_TIMEOUT_NS,
    stable_duration_ns: int = DEFAULT_STABLE_DURATION_NS,
) -> PerceptionSession:
    """Create a session with geometric leg detection and Stone Soup tracking."""
    return PerceptionSession(
        detector=LegPairDetector(),
        tracker_factory=StoneSoupTracker,
        clock_ns=clock_ns,
        stale_timeout_ns=stale_timeout_ns,
        stable_duration_ns=stable_duration_ns,
    )
