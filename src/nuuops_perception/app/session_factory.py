"""Wire a perception session to its adapters."""

from collections.abc import Callable
from functools import partial
from time import monotonic_ns

import numpy as np
from numpy.typing import NDArray

from nuuops_perception.detection.dr_spaam_detector import DrSpaamDetector
from nuuops_perception.detection.dr_spaam_network import DrSpaamNetwork
from nuuops_perception.detection.map_filtered_detector import MapFilteredDetector
from nuuops_perception.port.person_detector import PersonDetector
from nuuops_perception.service.background_memory import BackgroundMemory
from nuuops_perception.service.diagnostic_recorder import DiagnosticRecorder
from nuuops_perception.service.leg_bridge import LegBridge
from nuuops_perception.service.perception_session import (
    DEFAULT_BACKGROUND_DURATION_NS,
    DEFAULT_MISS_TOLERANCE_NS,
    DEFAULT_STABLE_DURATION_NS,
    DEFAULT_STALE_TIMEOUT_NS,
    PerceptionSession,
)
from nuuops_perception.tracking.stone_soup_tracker import StoneSoupTracker


# The caller names each limit, as in PerceptionSession.
def create_session(  # noqa: PLR0913
    network: DrSpaamNetwork,
    *,
    map_points_mm: NDArray[np.float64] | None = None,
    clock_ns: Callable[[], int] = monotonic_ns,
    stale_timeout_ns: int = DEFAULT_STALE_TIMEOUT_NS,
    stable_duration_ns: int = DEFAULT_STABLE_DURATION_NS,
    miss_tolerance_ns: int = DEFAULT_MISS_TOLERANCE_NS,
    background_duration_ns: int = DEFAULT_BACKGROUND_DURATION_NS,
    diagnostics: DiagnosticRecorder | None = None,
    backgrounds: BackgroundMemory | None = None,
) -> PerceptionSession:
    """Create a session with DR-SPAAM person detection and Stone Soup tracking.

    Sessions can share the network, because each search keeps its own scan
    memory. Give a recorder to keep diagnostics of each scan. Use one recorder per session.

    Give the static map points to drop the persons and the legs that the map explains. The
    recorder keeps the persons from before this filter.

    Give the same backgrounds to the sessions of one thread, so that a watch can use the
    background of an earlier watch at its parked place.
    """

    def create_detector() -> PersonDetector:
        detector = DrSpaamDetector(network, diagnostics)
        if map_points_mm is None:
            return detector
        return MapFilteredDetector(detector, map_points_mm)

    return PerceptionSession(
        detector_factory=create_detector,
        tracker_factory=partial(StoneSoupTracker, diagnostics=diagnostics),
        leg_bridge_factory=partial(LegBridge, map_points_mm),
        clock_ns=clock_ns,
        stale_timeout_ns=stale_timeout_ns,
        stable_duration_ns=stable_duration_ns,
        miss_tolerance_ns=miss_tolerance_ns,
        background_duration_ns=background_duration_ns,
        diagnostics=diagnostics,
        backgrounds=backgrounds,
    )
