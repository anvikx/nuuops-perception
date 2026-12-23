"""Two calls must never own one robot, and an old call must not free a new one."""

import time
from threading import Thread

from nuuops_perception.rpc.robot_slots import RobotSlots

ROBOT = "nuusku"
CONTENDERS = 16
# Bounds the wait for all contenders together. It passes in full only when a test fails.
THREAD_WAIT_S = 10


def test_second_call_for_the_same_robot_gets_no_slot():
    slots = RobotSlots()

    assert slots.claim(ROBOT) is not None
    assert slots.claim(ROBOT) is None


def test_robots_do_not_block_each_other():
    slots = RobotSlots()
    slots.claim(ROBOT)

    assert slots.claim("other") is not None


def test_released_robot_can_be_claimed_again():
    slots = RobotSlots()
    first = slots.claim(ROBOT)

    assert slots.release(ROBOT, first)
    assert slots.claim(ROBOT) is not None


def test_slot_is_released_only_once():
    slots = RobotSlots()
    claim = slots.claim(ROBOT)
    slots.release(ROBOT, claim)

    assert not slots.release(ROBOT, claim)


def test_old_call_cannot_release_the_slot_of_the_next_call():
    # The cleanup of a call can run late, after a new call took the robot.
    slots = RobotSlots()
    old = slots.claim(ROBOT)
    slots.release(ROBOT, old)
    slots.claim(ROBOT)

    assert not slots.release(ROBOT, old)
    assert slots.claim(ROBOT) is None


def test_release_of_a_robot_with_no_call_changes_nothing():
    assert not RobotSlots().release(ROBOT, 1)


def test_only_one_of_many_calls_at_the_same_time_gets_the_slot():
    # This does not prove the lock: with the interpreter lock, the fault that the lock
    # prevents almost never shows. It proves the claim rule when the callers are threads.
    slots = RobotSlots()
    claims = []
    # Daemon threads: a contender that hangs must fail the test, not block its end.
    contenders = [
        Thread(target=lambda: claims.append(slots.claim(ROBOT)), daemon=True)
        for _ in range(CONTENDERS)
    ]

    for contender in contenders:
        contender.start()
    wait_until = time.monotonic() + THREAD_WAIT_S
    for contender in contenders:
        contender.join(max(0.0, wait_until - time.monotonic()))

    assert not any(contender.is_alive() for contender in contenders)
    assert len(claims) == CONTENDERS
    assert sum(claim is not None for claim in claims) == 1
