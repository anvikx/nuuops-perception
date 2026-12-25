"""What a watch sees while it has no candidate."""

from enum import StrEnum


class SearchState(StrEnum):
    """Reason why a watch shows no candidate."""

    LEARNING = "LEARNING"
    NOBODY = "NOBODY"
    ONE_UNSTABLE = "ONE_UNSTABLE"
    SEVERAL = "SEVERAL"
