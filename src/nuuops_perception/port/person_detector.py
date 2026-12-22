"""Port for person candidate detection."""

from typing import Protocol

from nuuops_perception.model.scan_frame import ScanFrame


class PersonDetector(Protocol):
    def detect(self, frame: ScanFrame) -> tuple[tuple[float, float], ...]:
        """Return all person candidates of one scan in map millimetres."""
