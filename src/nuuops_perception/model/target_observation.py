"""One report about the target."""

from dataclasses import dataclass

from nuuops_perception.model.position_source import PositionSource
from nuuops_perception.model.scan_frame import INT64_MAX
from nuuops_perception.model.search_state import SearchState
from nuuops_perception.model.target_status import TargetStatus
from nuuops_perception.model.validation import check_finite_pair, check_int

_SOURCE_FIELDS = frozenset({"stream_id", "sequence"})
_CANDIDATE_FIELDS = _SOURCE_FIELDS | {
    "candidate_id",
    "position_mm",
    "position_source",
    "measurement_age_ns",
}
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


def _check_measurement(source: object, age_ns: object) -> None:
    if source is not None and type(source) is not PositionSource:
        msg = f"position_source must be a PositionSource, not {type(source).__name__}"
        raise TypeError(msg)
    if age_ns is not None:
        check_int("measurement_age_ns", age_ns, 0, INT64_MAX)
    if source is None or age_ns is None:
        return
    if (source is PositionSource.MEASURED) is not (age_ns == 0):
        msg = f"measurement_age_ns {age_ns} does not agree with {source}"
        raise ValueError(msg)


def _check_search_state(value: object, status: TargetStatus) -> None:
    if value is None:
        return
    if type(value) is not SearchState:
        msg = f"search_state must be a SearchState, not {type(value).__name__}"
        raise TypeError(msg)
    if status is not TargetStatus.ACQUIRING:
        msg = f"{status} forbids search_state"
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

    stream_id and sequence identify the processed scan. If position_source is PREDICTED, that
    scan did not show the target. measurement_age_ns is the scan time since the last scan that
    did, and 0 for MEASURED. It does not include the time since the processed scan.

    search_state is only for ACQUIRING. A watch always gives it, and a search without a watch
    never does.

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
    position_source: PositionSource | None = None
    measurement_age_ns: int | None = None
    search_state: SearchState | None = None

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
        _check_measurement(self.position_source, self.measurement_age_ns)
        _check_search_state(self.search_state, self.status)
        self._check_fields_for_status()

    def _check_fields_for_status(self) -> None:
        required = _REQUIRED_FIELDS.get(self.status, frozenset())
        fields: dict[str, object] = {
            "stream_id": self.stream_id,
            "sequence": self.sequence,
            "candidate_id": self.candidate_id,
            "position_mm": self.position_mm,
            "velocity_mm_s": self.velocity_mm_s,
            "position_source": self.position_source,
            "measurement_age_ns": self.measurement_age_ns,
        }
        for name, value in fields.items():
            if name in required and value is None:
                msg = f"{self.status} requires {name}"
                raise ValueError(msg)
            # A source ID is optional for a status that does not require it.
            if name not in required | _SOURCE_FIELDS and value is not None:
                msg = f"{self.status} forbids {name}"
                raise ValueError(msg)
