"""Port for person candidate detection."""

from typing import Protocol

from nuuops_perception.model.person_candidate import PersonCandidate
from nuuops_perception.model.scan_frame import ScanFrame


class PersonDetector(Protocol):
    def detect(self, frame: ScanFrame) -> tuple[PersonCandidate, ...]:
        """Return all person candidates of one scan."""
