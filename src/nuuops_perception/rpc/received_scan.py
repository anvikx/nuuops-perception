"""What the call knows about a scan when it comes."""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class ReceivedScan:
    """One new scan of a call.

    The server cannot see how long a scan waited in the gRPC transport. A scan that comes
    directly after the last reply can be one that waited.
    """

    sequence: int
    receipt_ns: int
    age_at_send_ns: int
    # Time from the last sent reply to the receipt.
    reply_gap_ns: int
    # Sequence numbers between the scan before it and this one, which the server never got.
    skipped_count: int

    def measured_ago_ns(self, now_ns: int) -> int:
        """Return the age of the scan, without a wait in the gRPC transport."""
        return now_ns - self.receipt_ns + self.age_at_send_ns
