"""Reads the static points of a robot map file."""

from pathlib import Path

import numpy as np
from numpy.typing import NDArray

_FORMAT_PREFIX = "2D-Map"
_COUNT_PREFIX = "NumPoints:"
_POINTS_SECTION = "DATA"


class MapFileReader:
    """Reads a map in the text format of the robot: a header, objects, lines and then points."""

    def __init__(self, path: Path) -> None:
        self._path = path

    def read_points_mm(self) -> NDArray[np.float64]:
        """Return the points of the map, one row (x, y) for each, in map millimetres.

        Raises:
            ValueError: The file cannot be read, is not a map, or does not hold the number of
                points that its header gives.
        """
        header, points = self._split(self._read_lines())
        expected_count = self._read_count(header)

        try:
            points_mm = np.array([[int(value) for value in line.split()] for line in points])
        except ValueError as error:
            msg = f"the map file {self._path} has a point that is not two whole numbers: {error}"
            raise ValueError(msg) from error

        if expected_count < 1 or points_mm.shape != (expected_count, 2):
            msg = (
                f"the map file {self._path} must hold {expected_count} points of two numbers "
                f"and at least one point, got an array of shape {points_mm.shape}"
            )
            raise ValueError(msg)
        return points_mm.astype(np.float64)

    def _read_lines(self) -> list[str]:
        try:
            # Object names can have any encoding. The header and the points are ASCII.
            text = self._path.read_text(encoding="utf-8", errors="replace")
        except OSError as error:
            msg = f"cannot read the map file {self._path}: {error}"
            raise ValueError(msg) from error
        return [line.strip() for line in text.splitlines()]

    def _split(self, lines: list[str]) -> tuple[list[str], list[str]]:
        if not lines or not lines[0].startswith(_FORMAT_PREFIX) or _POINTS_SECTION not in lines:
            msg = f"{self._path} is not a map file with a {_POINTS_SECTION} section"
            raise ValueError(msg)

        section = lines.index(_POINTS_SECTION)
        return lines[:section], [line for line in lines[section + 1 :] if line]

    def _read_count(self, header: list[str]) -> int:
        for line in header:
            if line.startswith(_COUNT_PREFIX):
                text = line.removeprefix(_COUNT_PREFIX).strip()
                if text.isascii() and text.isdecimal():
                    return int(text)

        msg = f"the map file {self._path} has no valid {_COUNT_PREFIX} header"
        raise ValueError(msg)
