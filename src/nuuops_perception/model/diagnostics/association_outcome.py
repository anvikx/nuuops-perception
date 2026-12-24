"""Result of matching one scan to the target."""

from enum import StrEnum


class AssociationOutcome(StrEnum):
    """One person matched, no person matched, or a second person was too near to choose."""

    MATCHED = "MATCHED"
    NO_MATCH = "NO_MATCH"
    AMBIGUOUS = "AMBIGUOUS"
