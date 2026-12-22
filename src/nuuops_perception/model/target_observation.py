"""One report about the target."""

from dataclasses import dataclass

from nuuops_perception.model.scan_frame import INT64_MAX
from nuuops_perception.model.target_status import TargetStatus
from nuuops_perception.model.validation import check_finite_pair, check_int

_SOURCE_FIELDS = frozenset({"stream_id", "sequence"})
_CANDIDATE_FIELDS = _SOURCE_FIELDS | {"candidate_id", "position_mm"}
_REQUIRED_FIELDS = {
    TargetStatus.AWAITING_CONFIRMATION: _CANDIDATE_FIELDS,
    TargetStatus.LOCKED: _CANDIDATE_FIELDS | {"velocity_mm_s"},
}


def _check_candidate_id(value: object) -> None:
    if value is None:
        return
    if type(value) is not str:
        msg = f"candidate_id must be a str, not {type(value).__name__}"
        raise TypeError(msg)
    if not value:
        msg = "candidate_id must not be empty"
        raise ValueError(msg)


def _check_status(value: object) -> None:
    # A plain str compares equal to a StrEnum member, so check the type.
    if type(value) is not TargetStatus:
        msg = f"status must be a TargetStatus, not {type(value).__name__}"
        raise TypeError(msg)


@dataclass(frozen=True, slots=True)
class TargetObservation:
    """Target status with the source scan and, if a target is shown, its map position.

    candidate_id is the confirmation token and the track reference for one acquisition.
    Only AWAITING_CONFIRMATION and LOCKED carry it.

    Raises:
        TypeError: A field has the wrong type.
        ValueError: A value is invalid, or a field does not agree with the status.
    """

    status: TargetStatus
    stream_id: int | None = None
    sequence: int | None = None
    candidate_id: str | None = None
    position_mm: tuple[float, float] | None = None
    velocity_mm_s: tuple[float, float] | None = None

    def __post_init__(self) -> None:
        _check_status(self.status)
        if self.stream_id is not None:
            check_int("stream_id", self.stream_id, 0, INT64_MAX)
        if self.sequence is not None:
            check_int("sequence", self.sequence, 0, INT64_MAX)
        _check_candidate_id(self.candidate_id)
        if self.position_mm is not None:
            check_finite_pair("position_mm", self.position_mm)
        if self.velocity_mm_s is not None:
            check_finite_pair("velocity_mm_s", self.velocity_mm_s)
        self._check_fields_for_status()

    def _check_fields_for_status(self) -> None:
        required = _REQUIRED_FIELDS.get(self.status, frozenset())
        fields: dict[str, object] = {
            "stream_id": self.stream_id,
            "sequence": self.sequence,
            "candidate_id": self.candidate_id,
            "position_mm": self.position_mm,
            "velocity_mm_s": self.velocity_mm_s,
        }
        for name, value in fields.items():
            if name in required and value is None:
                msg = f"{self.status} requires {name}"
                raise ValueError(msg)
            # A source ID is optional for a status that does not require it.
            if name not in required | _SOURCE_FIELDS and value is not None:
                msg = f"{self.status} forbids {name}"
                raise ValueError(msg)
