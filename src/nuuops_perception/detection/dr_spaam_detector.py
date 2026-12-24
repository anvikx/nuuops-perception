"""Person detection with the DR-SPAAM network and the memory of one search."""

import numpy as np
import torch
from numpy.typing import NDArray

from nuuops_perception.detection.beam_grid import BeamGrid
from nuuops_perception.detection.dr_spaam_network import DrSpaamNetwork
from nuuops_perception.detection.person_suppressor import PersonSuppressor
from nuuops_perception.detection.scan_cutter import ScanCutter
from nuuops_perception.model.diagnostics.detection_diagnostic import DetectionDiagnostic
from nuuops_perception.model.person_candidate import PersonCandidate
from nuuops_perception.model.scan_frame import ScanFrame
from nuuops_perception.port.diagnostic_sink import DiagnosticSink

# The offline comparison on real scans used these two limits. The score limit is high because a
# false person can take the lock or end it. At 10 m the beams are 87 mm apart, so only one or
# two of them hit a leg. The network gives float32 scores, and the float32 value of 0.9 is a
# little below the float64 value, so the score limit is also a float32.
MIN_SCORE = np.float32(0.9)
MAX_RANGE_M = 10.0
# Bounds the diagnostics of one scan. Nearly every beam gives a prediction with a low score.
MAX_REJECTED_DIAGNOSTICS = 5


def _to_candidates(
    positions_mm: NDArray[np.float64], scores: NDArray[np.float64]
) -> tuple[PersonCandidate, ...]:
    return tuple(
        PersonCandidate(position_mm=(float(x), float(y)), score=float(score))
        for (x, y), score in zip(positions_mm, scores, strict=True)
    )


def _describe_detection(
    candidates: tuple[PersonCandidate, ...],
    rejected_mm: NDArray[np.float64],
    rejected_scores: NDArray[np.float64],
) -> DetectionDiagnostic:
    # The suppressor sorts by score, so the first ones are the best ones.
    return DetectionDiagnostic(
        candidates=candidates,
        rejected=_to_candidates(
            rejected_mm[:MAX_REJECTED_DIAGNOSTICS], rejected_scores[:MAX_REJECTED_DIAGNOSTICS]
        ),
    )


class DrSpaamDetector:
    """Finds persons in the scans of one search.

    The network reads each scan together with the memory of the scans before it. Make a new
    detector for each search, or the persons of one search change the scores of the next. The
    network itself holds no memory, so several detectors can use the same one.
    """

    def __init__(self, network: DrSpaamNetwork, diagnostics: DiagnosticSink | None = None) -> None:
        self._network = network
        self._diagnostics = diagnostics
        self._cutter = ScanCutter()
        self._suppressor = PersonSuppressor()
        self._memory: torch.Tensor | None = None

    def detect(self, frame: ScanFrame) -> tuple[PersonCandidate, ...]:
        """Return the persons of the next scan, best score first.

        A scan with no points also goes into the memory: the laser saw nothing there. Two
        persons closer than MIN_DISTANCE_M of the suppressor can give one candidate.

        An error in the network leaves the memory as it was. After a later error, the memory
        already holds this scan.
        """
        grid = BeamGrid(frame.laser_pose, frame.points_mm)
        ranges_m = grid.ranges_m()
        angles_rad = grid.angles_rad()

        with torch.inference_mode():
            cutouts = self._cutter.cut(torch.from_numpy(ranges_m), torch.from_numpy(angles_rad))
            score, offset, self._memory = self._network(cutouts, self._memory)

        centres_m, scores = self._suppressor.suppress(
            ranges_m.astype(np.float64), angles_rad, score.numpy(), offset.numpy()
        )
        distances_m = np.hypot(centres_m[:, 0], centres_m[:, 1])
        accepted = (scores >= MIN_SCORE) & (distances_m <= MAX_RANGE_M)

        candidates = _to_candidates(grid.to_map_mm(centres_m[accepted]), scores[accepted])

        if self._diagnostics is not None:
            self._diagnostics.record_detection(
                lambda: _describe_detection(
                    candidates, grid.to_map_mm(centres_m[~accepted]), scores[~accepted]
                )
            )
        return candidates
