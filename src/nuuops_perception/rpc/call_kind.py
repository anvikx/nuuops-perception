"""What the client asks of one call."""

from enum import Enum, auto


class CallKind(Enum):
    """An attempt must lock in time. A watch runs until the operator locks a person."""

    ATTEMPT = auto()
    WATCH = auto()
