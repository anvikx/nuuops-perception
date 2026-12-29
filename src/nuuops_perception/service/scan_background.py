"""Static surroundings of a parked robot."""

from collections import Counter
from dataclasses import replace
from math import dist

from nuuops_perception.model.scan_frame import ScanFrame

CELL_SIZE_MM = 50
# A person who crosses a cell during learning fills it for fewer scans than furniture does.
MIN_OCCUPANCY_PERCENT = 30
# Far above the cells of one room. Bounds the memory of a long learning time.
MAX_CELLS = 100_000
# In simulated scans the leg points of a still person were up to 264 mm from the last measured
# position. The rest is for a small move after it. Not measured on real persons.
PERSON_RADIUS_MM = 400.0


def _to_cell(point_mm: tuple[int, int]) -> tuple[int, int]:
    x_mm, y_mm = point_mm
    return x_mm // CELL_SIZE_MM, y_mm // CELL_SIZE_MM


def _is_of_person(point_mm: tuple[int, int], person_mm: tuple[float, float] | None) -> bool:
    return person_mm is not None and dist(point_mm, person_mm) <= PERSON_RADIUS_MM


class ScanBackground:
    """Learn the occupied cells of the first scans, then remove their points from later scans.

    Use one instance per robot pose. A person who stands still while it learns becomes
    background, unless the caller knows where the person is. duration_ns is scan time from
    the first scan. Zero learns nothing.
    """

    def __init__(self, duration_ns: int) -> None:
        self._duration_ns = duration_ns
        self._started_ns: int | None = None
        self._scan_count = 0
        self._scans_per_cell: Counter[tuple[int, int]] = Counter()
        self._background: frozenset[tuple[int, int]] | None = None

    def extract_foreground(
        self, frame: ScanFrame, person_mm: tuple[float, float] | None = None
    ) -> ScanFrame | None:
        """Return the scan without background points, or None while the background is learned.

        Points within PERSON_RADIUS_MM of person_mm are not learned and not removed.

        Raises:
            ValueError: The learned scans fill more than MAX_CELLS cells.
        """
        if self._background is None:
            if self._started_ns is None:
                self._started_ns = frame.elapsed_ns
            if frame.elapsed_ns - self._started_ns < self._duration_ns:
                self._learn(frame, person_mm)
                return None
            self._background = self._build_background()
        # A learned background can get scans of a new stream, whose time starts again.
        background = self._background

        return replace(
            frame,
            points_mm=tuple(
                point_mm
                for point_mm in frame.points_mm
                if _to_cell(point_mm) not in background or _is_of_person(point_mm, person_mm)
            ),
        )

    def _learn(self, frame: ScanFrame, person_mm: tuple[float, float] | None) -> None:
        self._scan_count += 1
        self._scans_per_cell.update(
            {
                _to_cell(point_mm)
                for point_mm in frame.points_mm
                if not _is_of_person(point_mm, person_mm)
            }
        )
        if len(self._scans_per_cell) > MAX_CELLS:
            msg = f"background has more than {MAX_CELLS} cells"
            raise ValueError(msg)

    def _build_background(self) -> frozenset[tuple[int, int]]:
        occupied = [
            cell
            for cell, scan_count in self._scans_per_cell.items()
            if 100 * scan_count >= MIN_OCCUPANCY_PERCENT * self._scan_count
        ]
        # Sensor noise can move a point across the edge of its cell, so include the neighbours.
        return frozenset(
            (column + column_step, row + row_step)
            for column, row in occupied
            for column_step in (-1, 0, 1)
            for row_step in (-1, 0, 1)
        )
