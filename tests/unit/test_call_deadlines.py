"""Each limit must end the call at its own time, and only new measurements extend freshness."""

import pytest

from nuuops_perception.rpc.call_deadlines import CallDeadlines
from nuuops_perception.rpc.call_expiry import CallExpiry
from nuuops_perception.rpc.call_kind import CallKind
from nuuops_perception.rpc.limits import (
    CALL_LIMIT_NS,
    CONFIRM_LIMIT_NS,
    LOCK_LIMIT_NS,
    MAX_STALE_TIMEOUT_NS,
    OPEN_LIMIT_NS,
    STUCK_CORE_LIMIT_NS,
)

# Not zero: a limit that compares with an absolute time and not a difference then fails.
CREATED_NS = 7_000_000_000_000
OPENED_NS = CREATED_NS + 1_000_000
STALE_TIMEOUT_NS = 500_000_000
OTHER_STALE_TIMEOUT_NS = 800_000_000
SCAN_PERIOD_NS = 100_000_000
MS = 1_000_000


def open_call(stale_timeout_ns=STALE_TIMEOUT_NS):
    deadlines = CallDeadlines(CREATED_NS)
    deadlines.opened(OPENED_NS, stale_timeout_ns)
    return deadlines


def feed_scans(deadlines, until_ns, age_at_send_ns=0, from_ns=OPENED_NS):
    """Send a fresh scan each period, so only a policy limit can end the call.

    The first scan comes one period after from_ns. A test that changes the call between two
    feeds gives the time of the change as from_ns, because a change at a stale time has no
    effect.
    """
    now_ns = from_ns
    sequence = (from_ns - OPENED_NS) // SCAN_PERIOD_NS
    while now_ns + SCAN_PERIOD_NS <= until_ns:
        now_ns += SCAN_PERIOD_NS
        sequence += 1
        assert deadlines.expiry(now_ns) is None
        deadlines.accept_scan(
            sequence=sequence,
            elapsed_ns=sequence * SCAN_PERIOD_NS,
            age_at_send_ns=age_at_send_ns,
            receipt_ns=now_ns,
        )
    return sequence


def test_call_with_no_acquisition_ends_at_the_open_limit():
    deadlines = CallDeadlines(CREATED_NS)

    assert deadlines.expiry(CREATED_NS + OPEN_LIMIT_NS - 1) is None
    assert deadlines.expiry(CREATED_NS + OPEN_LIMIT_NS) is CallExpiry.OPEN
    assert deadlines.next_deadline_ns() == CREATED_NS + OPEN_LIMIT_NS


def test_open_limit_stops_at_the_acquisition():
    deadlines = open_call()
    feed_scans(deadlines, CREATED_NS + OPEN_LIMIT_NS + SCAN_PERIOD_NS)

    assert deadlines.expiry(CREATED_NS + OPEN_LIMIT_NS + SCAN_PERIOD_NS) is None


@pytest.mark.parametrize("stale_timeout_ns", [STALE_TIMEOUT_NS, OTHER_STALE_TIMEOUT_NS])
def test_acquisition_with_no_scan_is_stale_at_the_timeout(stale_timeout_ns):
    deadlines = open_call(stale_timeout_ns)

    assert deadlines.expiry(OPENED_NS + stale_timeout_ns - 1) is None
    assert deadlines.expiry(OPENED_NS + stale_timeout_ns) is CallExpiry.STALE


def test_timeout_of_one_call_does_not_carry_over_to_the_next_call():
    open_call(OTHER_STALE_TIMEOUT_NS)
    next_call = open_call(STALE_TIMEOUT_NS)

    assert next_call.expiry(OPENED_NS + STALE_TIMEOUT_NS) is CallExpiry.STALE


@pytest.mark.parametrize(
    ("age_at_send_ns", "is_stale_at_receipt"),
    [(0, False), (STALE_TIMEOUT_NS - MS, False), (STALE_TIMEOUT_NS, True)],
)
def test_age_at_send_counts_against_the_timeout(age_at_send_ns, is_stale_at_receipt):
    deadlines = open_call()
    receipt_ns = OPENED_NS + SCAN_PERIOD_NS

    deadlines.accept_scan(
        sequence=0, elapsed_ns=0, age_at_send_ns=age_at_send_ns, receipt_ns=receipt_ns
    )

    assert (deadlines.expiry(receipt_ns) is CallExpiry.STALE) == is_stale_at_receipt
    stale_at_ns = receipt_ns - age_at_send_ns + STALE_TIMEOUT_NS
    assert deadlines.next_deadline_ns() == stale_at_ns


def test_new_scan_extends_freshness_from_its_measurement():
    deadlines = open_call()
    receipt_ns = OPENED_NS + 400 * MS

    assert deadlines.accept_scan(
        sequence=3, elapsed_ns=50, age_at_send_ns=20 * MS, receipt_ns=receipt_ns
    )

    stale_at_ns = receipt_ns - 20 * MS + STALE_TIMEOUT_NS
    assert deadlines.expiry(stale_at_ns - 1) is None
    assert deadlines.expiry(stale_at_ns) is CallExpiry.STALE


@pytest.mark.parametrize(
    ("sequence", "elapsed_ns"),
    [(5, 900), (4, 900), (6, 800), (6, 700), (5, 800)],
    ids=["same sequence", "lower sequence", "same time", "lower time", "repeated scan"],
)
def test_scan_that_is_not_newer_does_not_extend_freshness(sequence, elapsed_ns):
    # A repeated or reordered frame is no new measurement of the scene.
    deadlines = open_call()
    first_receipt_ns = OPENED_NS + SCAN_PERIOD_NS
    deadlines.accept_scan(sequence=5, elapsed_ns=800, age_at_send_ns=0, receipt_ns=first_receipt_ns)

    accepted = deadlines.accept_scan(
        sequence=sequence,
        elapsed_ns=elapsed_ns,
        age_at_send_ns=0,
        receipt_ns=first_receipt_ns + 300 * MS,
    )

    assert not accepted
    assert deadlines.expiry(first_receipt_ns + STALE_TIMEOUT_NS) is CallExpiry.STALE


def test_sequence_gaps_are_new_scans():
    deadlines = open_call()
    deadlines.accept_scan(sequence=5, elapsed_ns=800, age_at_send_ns=0, receipt_ns=OPENED_NS)

    assert deadlines.accept_scan(
        sequence=90, elapsed_ns=801, age_at_send_ns=0, receipt_ns=OPENED_NS + 1
    )


def test_scan_before_the_acquisition_is_a_programming_error():
    deadlines = CallDeadlines(CREATED_NS)

    with pytest.raises(RuntimeError, match="open call"):
        deadlines.accept_scan(sequence=0, elapsed_ns=0, age_at_send_ns=0, receipt_ns=CREATED_NS)


def test_search_with_fresh_scans_ends_at_the_limit_to_lock():
    deadlines = open_call()
    feed_scans(deadlines, OPENED_NS + LOCK_LIMIT_NS - 1)

    assert deadlines.expiry(OPENED_NS + LOCK_LIMIT_NS - 1) is None
    assert deadlines.expiry(OPENED_NS + LOCK_LIMIT_NS) is CallExpiry.ACQUISITION


def test_changed_candidate_does_not_extend_the_limit_to_lock():
    deadlines = open_call()
    first_ns = OPENED_NS + LOCK_LIMIT_NS - 2 * SCAN_PERIOD_NS
    second_ns = first_ns + SCAN_PERIOD_NS
    feed_scans(deadlines, first_ns)
    deadlines.proposed("c-1", first_ns)
    feed_scans(deadlines, second_ns, from_ns=first_ns)
    deadlines.proposed("c-2", second_ns)

    assert deadlines.expiry(OPENED_NS + LOCK_LIMIT_NS - 1) is None
    assert deadlines.expiry(OPENED_NS + LOCK_LIMIT_NS) is CallExpiry.ACQUISITION


def test_proposal_ends_at_the_limit_to_confirm():
    deadlines = open_call()
    proposed_ns = OPENED_NS + SCAN_PERIOD_NS
    deadlines.proposed("c-1", proposed_ns)
    feed_scans(deadlines, proposed_ns + CONFIRM_LIMIT_NS - 1)

    assert deadlines.expiry(proposed_ns + CONFIRM_LIMIT_NS - 1) is None
    assert deadlines.expiry(proposed_ns + CONFIRM_LIMIT_NS) is CallExpiry.CONFIRMATION


def test_repeated_proposal_does_not_restart_the_limit_to_confirm():
    deadlines = open_call()
    proposed_ns = OPENED_NS + SCAN_PERIOD_NS
    repeated_ns = proposed_ns + CONFIRM_LIMIT_NS - SCAN_PERIOD_NS
    deadlines.proposed("c-1", proposed_ns)
    feed_scans(deadlines, repeated_ns)
    deadlines.proposed("c-1", repeated_ns)

    assert deadlines.expiry(proposed_ns + CONFIRM_LIMIT_NS) is CallExpiry.CONFIRMATION


def test_new_candidate_gets_its_own_limit_to_confirm():
    deadlines = open_call()
    second_ns = OPENED_NS + 5 * SCAN_PERIOD_NS
    deadlines.proposed("c-1", OPENED_NS + SCAN_PERIOD_NS)
    feed_scans(deadlines, second_ns)
    deadlines.proposed("c-2", second_ns)
    feed_scans(deadlines, second_ns + CONFIRM_LIMIT_NS - 1, from_ns=second_ns)

    assert deadlines.expiry(second_ns + CONFIRM_LIMIT_NS - 1) is None
    assert deadlines.expiry(second_ns + CONFIRM_LIMIT_NS) is CallExpiry.CONFIRMATION


def test_ended_proposal_stops_the_limit_to_confirm():
    deadlines = open_call()
    ended_ns = OPENED_NS + 2 * SCAN_PERIOD_NS
    deadlines.proposed("c-1", OPENED_NS + SCAN_PERIOD_NS)
    deadlines.proposal_ended(ended_ns)
    feed_scans(deadlines, OPENED_NS + LOCK_LIMIT_NS - 1, from_ns=ended_ns)

    assert deadlines.expiry(OPENED_NS + LOCK_LIMIT_NS - 1) is None


def test_lock_stops_the_limits_to_lock_and_to_confirm():
    deadlines = open_call()
    locked_ns = OPENED_NS + 2 * SCAN_PERIOD_NS
    deadlines.proposed("c-1", OPENED_NS + SCAN_PERIOD_NS)
    deadlines.locked(locked_ns)
    feed_scans(deadlines, OPENED_NS + LOCK_LIMIT_NS + SCAN_PERIOD_NS, from_ns=locked_ns)

    assert deadlines.expiry(OPENED_NS + LOCK_LIMIT_NS + SCAN_PERIOD_NS) is None


def test_locked_call_is_still_stale_with_no_scan():
    deadlines = open_call()
    deadlines.locked(OPENED_NS + 1)

    assert deadlines.expiry(OPENED_NS + STALE_TIMEOUT_NS) is CallExpiry.STALE


def test_locked_call_ends_at_the_call_limit():
    deadlines = open_call()
    deadlines.locked(OPENED_NS + 1)
    feed_scans(deadlines, CREATED_NS + CALL_LIMIT_NS - 1)

    assert deadlines.expiry(CREATED_NS + CALL_LIMIT_NS - 1) is None
    assert deadlines.expiry(CREATED_NS + CALL_LIMIT_NS) is CallExpiry.CALL_LIMIT


def test_earliest_reached_limit_wins():
    # A late check sees two reached limits. The one that came first ended the call.
    deadlines = open_call()
    proposed_ns = OPENED_NS + LOCK_LIMIT_NS - CONFIRM_LIMIT_NS - SCAN_PERIOD_NS
    feed_scans(deadlines, proposed_ns)
    deadlines.proposed("c-1", proposed_ns)
    feed_scans(deadlines, proposed_ns + CONFIRM_LIMIT_NS - 1, from_ns=proposed_ns)

    assert deadlines.expiry(OPENED_NS + LOCK_LIMIT_NS) is CallExpiry.CONFIRMATION


def test_missing_scans_win_over_a_policy_limit_at_the_same_instant():
    deadlines = open_call()
    lock_limit_ns = OPENED_NS + LOCK_LIMIT_NS
    # The last scan comes one stale timeout before the limit to lock.
    feed_scans(deadlines, lock_limit_ns - STALE_TIMEOUT_NS)

    assert deadlines.next_deadline_ns() == lock_limit_ns
    assert deadlines.expiry(lock_limit_ns) is CallExpiry.STALE


@pytest.mark.parametrize(
    ("proposed_early_by_ns", "expected"),
    [(0, CallExpiry.ACQUISITION), (1, CallExpiry.CONFIRMATION)],
    ids=["same instant", "limit to confirm 1 ns earlier"],
)
def test_limit_to_lock_wins_over_the_limit_to_confirm_only_at_the_same_instant(
    proposed_early_by_ns, expected
):
    # The second case proves that the proposal counts, so the first case is a real tie.
    deadlines = open_call()
    lock_limit_ns = OPENED_NS + LOCK_LIMIT_NS
    proposed_ns = lock_limit_ns - CONFIRM_LIMIT_NS - proposed_early_by_ns
    feed_scans(deadlines, proposed_ns)
    deadlines.proposed("c-1", proposed_ns)
    feed_scans(deadlines, lock_limit_ns - 2, from_ns=proposed_ns)

    assert deadlines.expiry(lock_limit_ns) is expected


def test_next_check_is_the_earliest_limit():
    deadlines = open_call()

    assert deadlines.next_deadline_ns() == OPENED_NS + STALE_TIMEOUT_NS


def test_missing_scans_win_over_the_call_limit_at_the_same_instant():
    deadlines = open_call()
    deadlines.locked(OPENED_NS + 1)
    call_limit_ns = CREATED_NS + CALL_LIMIT_NS
    last = feed_scans(deadlines, call_limit_ns - STALE_TIMEOUT_NS - 1)
    deadlines.accept_scan(
        sequence=last + 1,
        elapsed_ns=(last + 1) * SCAN_PERIOD_NS,
        age_at_send_ns=0,
        receipt_ns=call_limit_ns - STALE_TIMEOUT_NS,
    )

    assert deadlines.expiry(call_limit_ns - 1) is None
    assert deadlines.expiry(call_limit_ns) is CallExpiry.STALE


def test_tie_order_is_the_order_of_the_contract():
    # The limits of this version cannot put each pair at one instant, so the order is pinned here.
    order = sorted(CallExpiry, key=lambda expiry: expiry.value)

    assert order == [
        CallExpiry.OPEN,
        CallExpiry.STALE,
        CallExpiry.CALL_LIMIT,
        CallExpiry.ACQUISITION,
        CallExpiry.CONFIRMATION,
    ]


def test_refused_scan_does_not_change_what_counts_as_newer():
    deadlines = open_call()
    deadlines.accept_scan(sequence=5, elapsed_ns=800, age_at_send_ns=0, receipt_ns=OPENED_NS + 1)
    deadlines.accept_scan(sequence=6, elapsed_ns=700, age_at_send_ns=0, receipt_ns=OPENED_NS + 2)

    assert deadlines.accept_scan(
        sequence=6, elapsed_ns=900, age_at_send_ns=0, receipt_ns=OPENED_NS + 3
    )


def test_next_check_is_a_policy_limit_when_it_comes_before_the_stale_time():
    deadlines = open_call()
    proposed_ns = OPENED_NS + SCAN_PERIOD_NS
    deadlines.proposed("c-1", proposed_ns)
    feed_scans(deadlines, proposed_ns + CONFIRM_LIMIT_NS - 1)

    assert deadlines.next_deadline_ns() == proposed_ns + CONFIRM_LIMIT_NS


@pytest.mark.parametrize("late_by_ns", [0, 400 * MS], ids=["at the stale time", "after it"])
def test_scan_at_or_after_the_stale_time_does_not_revive_the_call(late_by_ns):
    # A late check must not let a new scan hide that the call was already too old.
    deadlines = open_call()
    late_ns = OPENED_NS + STALE_TIMEOUT_NS + late_by_ns

    accepted = deadlines.accept_scan(sequence=0, elapsed_ns=0, age_at_send_ns=0, receipt_ns=late_ns)

    assert not accepted
    assert deadlines.expiry(late_ns) is CallExpiry.STALE


def test_acquisition_after_the_open_limit_does_not_open_the_call():
    deadlines = CallDeadlines(CREATED_NS)
    late_ns = CREATED_NS + OPEN_LIMIT_NS

    deadlines.opened(late_ns, STALE_TIMEOUT_NS)

    assert deadlines.expiry(late_ns) is CallExpiry.OPEN


def test_lock_after_the_limit_to_confirm_does_not_revive_the_call():
    deadlines = open_call()
    proposed_ns = OPENED_NS + SCAN_PERIOD_NS
    deadlines.proposed("c-1", proposed_ns)
    feed_scans(deadlines, proposed_ns + CONFIRM_LIMIT_NS - 1)
    late_ns = proposed_ns + CONFIRM_LIMIT_NS

    deadlines.locked(late_ns)

    assert deadlines.expiry(late_ns) is CallExpiry.CONFIRMATION


@pytest.mark.parametrize("change", ["new candidate", "proposal ended"])
def test_change_after_the_limit_to_confirm_does_not_revive_the_call(change):
    deadlines = open_call()
    proposed_ns = OPENED_NS + SCAN_PERIOD_NS
    deadlines.proposed("c-1", proposed_ns)
    feed_scans(deadlines, proposed_ns + CONFIRM_LIMIT_NS - 1)
    late_ns = proposed_ns + CONFIRM_LIMIT_NS

    if change == "new candidate":
        deadlines.proposed("c-2", late_ns)
    else:
        deadlines.proposal_ended(late_ns)

    assert deadlines.expiry(late_ns) is CallExpiry.CONFIRMATION


def test_lock_after_the_limit_to_lock_does_not_revive_the_call():
    deadlines = open_call()
    feed_scans(deadlines, OPENED_NS + LOCK_LIMIT_NS - 1)
    late_ns = OPENED_NS + LOCK_LIMIT_NS

    deadlines.locked(late_ns)

    assert deadlines.expiry(late_ns) is CallExpiry.ACQUISITION


def test_candidate_that_comes_back_keeps_its_first_limit_to_confirm():
    # The limit counts from the first proposal of an ID, also when another ID came between.
    deadlines = open_call()
    first_ns = OPENED_NS + SCAN_PERIOD_NS
    back_ns = first_ns + 6 * SCAN_PERIOD_NS
    deadlines.proposed("c-1", first_ns)
    deadlines.proposed("c-2", first_ns + 3 * SCAN_PERIOD_NS)
    feed_scans(deadlines, back_ns)
    deadlines.proposed("c-1", back_ns)
    feed_scans(deadlines, first_ns + CONFIRM_LIMIT_NS - 1, from_ns=back_ns)

    assert deadlines.expiry(first_ns + CONFIRM_LIMIT_NS - 1) is None
    assert deadlines.expiry(first_ns + CONFIRM_LIMIT_NS) is CallExpiry.CONFIRMATION


def test_scan_just_before_the_stale_time_is_accepted():
    deadlines = open_call()
    stale_ns = OPENED_NS + STALE_TIMEOUT_NS

    accepted = deadlines.accept_scan(
        sequence=0, elapsed_ns=0, age_at_send_ns=0, receipt_ns=stale_ns - 1
    )

    assert accepted
    assert deadlines.expiry(stale_ns) is None


def test_scan_after_the_open_limit_of_a_call_that_never_opened_is_refused():
    # The reached limit is the answer. The missing acquisition is no programming error then.
    deadlines = CallDeadlines(CREATED_NS)
    late_ns = CREATED_NS + OPEN_LIMIT_NS

    accepted = deadlines.accept_scan(sequence=0, elapsed_ns=0, age_at_send_ns=0, receipt_ns=late_ns)

    assert not accepted
    assert deadlines.expiry(late_ns) is CallExpiry.OPEN


def test_acquisition_just_before_the_open_limit_opens_the_call():
    deadlines = CallDeadlines(CREATED_NS)
    opened_ns = CREATED_NS + OPEN_LIMIT_NS - 1

    deadlines.opened(opened_ns, STALE_TIMEOUT_NS)

    assert deadlines.expiry(CREATED_NS + OPEN_LIMIT_NS) is None
    assert deadlines.next_deadline_ns() == opened_ns + STALE_TIMEOUT_NS


def test_lock_just_before_the_limit_to_lock_counts():
    deadlines = open_call()
    lock_limit_ns = OPENED_NS + LOCK_LIMIT_NS
    feed_scans(deadlines, lock_limit_ns - 1)

    deadlines.locked(lock_limit_ns - 1)

    assert deadlines.expiry(lock_limit_ns) is None


def test_proposal_end_just_before_the_limit_to_confirm_counts():
    deadlines = open_call()
    proposed_ns = OPENED_NS + SCAN_PERIOD_NS
    confirm_limit_ns = proposed_ns + CONFIRM_LIMIT_NS
    deadlines.proposed("c-1", proposed_ns)
    feed_scans(deadlines, confirm_limit_ns - 1)

    deadlines.proposal_ended(confirm_limit_ns - 1)

    assert deadlines.expiry(confirm_limit_ns) is None


def test_proposal_just_before_the_stale_time_counts():
    deadlines = open_call()
    proposed_ns = OPENED_NS + STALE_TIMEOUT_NS - 1
    sequence = (proposed_ns - OPENED_NS) // SCAN_PERIOD_NS

    deadlines.proposed("c-1", proposed_ns)
    deadlines.accept_scan(
        sequence=sequence,
        elapsed_ns=sequence * SCAN_PERIOD_NS,
        age_at_send_ns=0,
        receipt_ns=proposed_ns,
    )
    feed_scans(deadlines, proposed_ns + CONFIRM_LIMIT_NS - 1, from_ns=proposed_ns)

    assert deadlines.expiry(proposed_ns + CONFIRM_LIMIT_NS) is CallExpiry.CONFIRMATION


def test_candidate_that_is_proposed_again_after_its_proposal_ended_keeps_its_first_limit():
    # The contract counts from the first proposal of an ID. A candidate that the tracker
    # keeps across a short miss must not get a new 10 s each time it comes back.
    deadlines = open_call()
    first_ns = OPENED_NS + SCAN_PERIOD_NS
    ended_ns = first_ns + 2 * SCAN_PERIOD_NS
    back_ns = first_ns + 6 * SCAN_PERIOD_NS
    deadlines.proposed("c-1", first_ns)
    feed_scans(deadlines, ended_ns)
    deadlines.proposal_ended(ended_ns)
    feed_scans(deadlines, back_ns, from_ns=ended_ns)
    deadlines.proposed("c-1", back_ns)
    feed_scans(deadlines, first_ns + CONFIRM_LIMIT_NS - 1, from_ns=back_ns)

    assert deadlines.expiry(first_ns + CONFIRM_LIMIT_NS - 1) is None
    assert deadlines.expiry(first_ns + CONFIRM_LIMIT_NS) is CallExpiry.CONFIRMATION


def test_proposal_on_a_locked_call_is_a_programming_error():
    # The contract has no proposal after the lock. A silent one would end a locked call
    # with the limit to confirm.
    deadlines = open_call()
    locked_ns = OPENED_NS + SCAN_PERIOD_NS
    deadlines.locked(locked_ns)

    with pytest.raises(RuntimeError, match="locked call"):
        deadlines.proposed("c-1", locked_ns)


def test_stuck_core_ends_a_watch_before_a_longer_stale_timeout():
    """The client waits 2 s for a reply, so a long timeout must not hide a stuck core."""
    deadlines = CallDeadlines(CREATED_NS)
    deadlines.opened(OPENED_NS, MAX_STALE_TIMEOUT_NS, CallKind.WATCH)

    deadlines.core_started(OPENED_NS)

    assert deadlines.expiry(OPENED_NS + STUCK_CORE_LIMIT_NS - 1) is None
    assert deadlines.expiry(OPENED_NS + STUCK_CORE_LIMIT_NS) is CallExpiry.STALE


def test_answer_after_the_stuck_limit_does_not_revive_a_watch():
    deadlines = CallDeadlines(CREATED_NS)
    deadlines.opened(OPENED_NS, STALE_TIMEOUT_NS, CallKind.WATCH)
    deadlines.core_started(OPENED_NS)

    deadlines.core_answered(OPENED_NS + STUCK_CORE_LIMIT_NS)

    assert deadlines.expiry(OPENED_NS + STUCK_CORE_LIMIT_NS) is CallExpiry.STALE
