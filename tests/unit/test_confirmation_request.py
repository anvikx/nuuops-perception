"""A target must lock only in the time that the operator opened for this one candidate."""

from nuuops_perception.rpc.confirmation_request import ConfirmationRequest
from nuuops_perception.rpc.limits import CONFIRM_LIMIT_NS

NOW_NS = 7_000_000_000_000
PERIOD_NS = 100_000_000


def showing(candidate_id="a"):
    request = ConfirmationRequest()
    request.show(candidate_id)
    return request


def opened():
    request = showing()
    request.open("a", NOW_NS)
    return request


def test_shown_candidate_alone_opens_nothing():
    request = showing()

    assert not request.allows("a", NOW_NS)
    assert request.left_ns(NOW_NS) is None


def test_open_request_allows_only_its_candidate():
    request = opened()

    assert request.allows("a", NOW_NS)
    assert not request.allows("b", NOW_NS)
    assert request.left_ns(NOW_NS) == CONFIRM_LIMIT_NS


def test_other_candidate_opens_nothing_and_keeps_the_open_request():
    request = showing()
    request.open("b", NOW_NS)
    assert request.left_ns(NOW_NS) is None

    request.open("a", NOW_NS)
    request.open("b", NOW_NS + PERIOD_NS)
    assert request.left_ns(NOW_NS + PERIOD_NS) == CONFIRM_LIMIT_NS - PERIOD_NS


def test_request_ends_at_its_limit():
    request = opened()

    assert request.allows("a", NOW_NS + CONFIRM_LIMIT_NS - 1)
    assert not request.allows("a", NOW_NS + CONFIRM_LIMIT_NS)
    assert request.left_ns(NOW_NS + CONFIRM_LIMIT_NS) is None


def test_repeated_request_does_not_extend_the_limit():
    request = opened()

    request.open("a", NOW_NS + PERIOD_NS)

    assert request.left_ns(NOW_NS + PERIOD_NS) == CONFIRM_LIMIT_NS - PERIOD_NS


def test_request_after_the_limit_gets_the_full_time():
    request = opened()
    later_ns = NOW_NS + CONFIRM_LIMIT_NS

    request.open("a", later_ns)

    assert request.left_ns(later_ns) == CONFIRM_LIMIT_NS


def test_withdrawn_request_can_be_opened_again():
    request = opened()

    request.withdraw()
    assert not request.allows("a", NOW_NS)

    request.open("a", NOW_NS + PERIOD_NS)
    assert request.left_ns(NOW_NS + PERIOD_NS) == CONFIRM_LIMIT_NS


def test_same_candidate_keeps_the_request():
    request = opened()

    request.show("a")

    assert request.allows("a", NOW_NS)


def test_end_of_the_candidate_ends_the_request():
    request = opened()

    request.show(None)
    request.show("a")

    assert not request.allows("a", NOW_NS)


def test_new_candidate_does_not_inherit_the_request():
    request = opened()

    request.show("b")

    assert not request.allows("a", NOW_NS)
    assert not request.allows("b", NOW_NS)


def test_request_with_no_candidate_opens_nothing():
    request = ConfirmationRequest()

    request.open("a", NOW_NS)

    assert request.left_ns(NOW_NS) is None
