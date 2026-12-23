"""Shared test doubles."""

from dataclasses import replace

import pytest

from nuuops_perception.model.target_observation import TargetObservation
from nuuops_perception.model.target_status import TargetStatus


class ScriptedSession:
    """Stands in for the perception core: a test sets its answers and reads what it was asked.

    Set on_scan to a function of the frame that returns the next observation, or that
    raises or blocks as a detector can.
    """

    def __init__(self):
        self.observation = TargetObservation(TargetStatus.ACQUIRING)
        self.on_scan = None
        self.acquired = []
        self.frames = []
        self.ages_ns = []
        self.waits_ns = []
        self.confirmed = []
        self.interrupted = []

    def acquire(self, stream_id, zone):
        self.acquired.append((stream_id, zone))
        return self.observation

    def observe(self, frame, *, age_ns=0, waited_ns=0):
        self.frames.append(frame)
        self.ages_ns.append(age_ns)
        self.waits_ns.append(waited_ns)
        if self.on_scan is not None:
            self.observation = self.on_scan(frame)
        return self.observation

    def confirm(self, candidate_id):
        self.confirmed.append(candidate_id)
        pending = self.observation
        if (
            pending.status is TargetStatus.AWAITING_CONFIRMATION
            and pending.candidate_id == candidate_id
        ):
            self.observation = replace(
                pending, status=TargetStatus.LOCKED, velocity_mm_s=(0.0, 0.0)
            )
        return self.observation

    def current(self):
        return self.observation

    def cancel(self):
        self.observation = TargetObservation(TargetStatus.IDLE)
        return self.observation

    def interrupt(self, stream_id):
        self.interrupted.append(stream_id)
        self.observation = TargetObservation(TargetStatus.LOST)
        return self.observation


@pytest.fixture
def session():
    return ScriptedSession()
