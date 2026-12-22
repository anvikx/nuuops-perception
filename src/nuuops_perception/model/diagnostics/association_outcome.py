"""Result of matching one scan to the target."""

from enum import StrEnum


class AssociationOutcome(StrEnum):
    """One, none, or more than one plausible measurement."""

    MATCHED = "MATCHED"
    NO_MATCH = "NO_MATCH"
    AMBIGUOUS = "AMBIGUOUS"
