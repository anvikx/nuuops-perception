"""Result of matching one scan to the target."""

from enum import StrEnum


class AssociationOutcome(StrEnum):
    """Plausible measurements of one object, of none, or of more than one.

    One object can give several plausible measurements. The first one was used.
    """

    MATCHED = "MATCHED"
    NO_MATCH = "NO_MATCH"
    AMBIGUOUS = "AMBIGUOUS"
