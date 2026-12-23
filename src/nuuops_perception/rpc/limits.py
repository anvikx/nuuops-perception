"""Bounds and time limits of the adapter. The wire contract fixes each value."""

NANOSECONDS_PER_SECOND = 1_000_000_000
NANOSECONDS_PER_MILLISECOND = 1_000_000

# These bound the tracking parameters that the client sends in AcquireTarget.
MIN_STALE_TIMEOUT_NS = 100 * NANOSECONDS_PER_MILLISECOND
MAX_STALE_TIMEOUT_NS = 2 * NANOSECONDS_PER_SECOND
MIN_MISS_TOLERANCE_NS = 0
MAX_MISS_TOLERANCE_NS = 2 * NANOSECONDS_PER_SECOND

# This is the same bound as the Java laser decoder, so a scan that Java accepts always fits.
MAX_SCAN_POINTS = 2000

# This limit counts from the creation of the call to its AcquireTarget.
OPEN_LIMIT_NS = 2 * NANOSECONDS_PER_SECOND
# This limit counts from the opening to the lock. A changed candidate does not extend it.
LOCK_LIMIT_NS = 30 * NANOSECONDS_PER_SECOND
# This limit counts from the first proposal of one candidate to its confirmation.
CONFIRM_LIMIT_NS = 10 * NANOSECONDS_PER_SECOND
# This limit counts from the creation of the call, also while the target is locked.
CALL_LIMIT_NS = 600 * NANOSECONDS_PER_SECOND
