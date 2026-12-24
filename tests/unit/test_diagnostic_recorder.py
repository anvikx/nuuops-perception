"""Diagnostics must stay bounded, and a broken diagnostic must never reach the tracking code."""

import pytest

from nuuops_perception.model.diagnostics.detection_diagnostic import DetectionDiagnostic
from nuuops_perception.model.diagnostics.scan_outcome import ScanOutcome
from nuuops_perception.model.laser_pose import LaserPose
from nuuops_perception.model.scan_frame import ScanFrame
from nuuops_perception.model.target_observation import TargetObservation
from nuuops_perception.model.target_status import TargetStatus
from nuuops_perception.service.diagnostic_recorder import DiagnosticRecorder

POSE = LaserPose(0, 0, 0.0)
EMPTY_DETECTION = DetectionDiagnostic(candidates=(), rejected=())


def finish(recorder, sequence, error=None):
    recorder.finish_scan(
        ScanFrame(1, sequence, sequence, ((1, 2),), POSE),
        age_ns=0,
        outcome=ScanOutcome.PROCESSED if error is None else ScanOutcome.FAILED,
        observation=TargetObservation(TargetStatus.ACQUIRING),
        error=error,
    )


def test_starts_empty():
    recorder = DiagnosticRecorder()

    assert recorder.frames == ()
    assert recorder.latest is None
    assert recorder.evicted_count == 0


def test_keeps_newest_frames():
    recorder = DiagnosticRecorder(capacity=2)

    for sequence in (1, 2, 3, 5):
        recorder.begin_scan()
        finish(recorder, sequence)

    assert [frame.sequence for frame in recorder.frames] == [3, 5]
    assert recorder.latest.sequence == 5
    assert recorder.evicted_count == 2


def test_snapshot_does_not_change():
    recorder = DiagnosticRecorder(capacity=1)
    recorder.begin_scan()
    finish(recorder, 1)
    snapshot = recorder.frames

    recorder.begin_scan()
    finish(recorder, 2)

    assert [frame.sequence for frame in snapshot] == [1]


@pytest.mark.parametrize(
    ("capacity", "error"), [(0, ValueError), (1001, ValueError), (True, TypeError)]
)
def test_rejects_invalid_capacity(capacity, error):
    with pytest.raises(error, match="capacity"):
        DiagnosticRecorder(capacity=capacity)


def test_contains_failed_record():
    recorder = DiagnosticRecorder()

    recorder.begin_scan()
    recorder.record_association(lambda: 1 // 0)
    recorder.record_detection(lambda: EMPTY_DETECTION)
    finish(recorder, 1)
    recorder.begin_scan()
    finish(recorder, 2)

    broken, clean = recorder.frames
    assert broken.association is None
    assert broken.detection is EMPTY_DETECTION
    assert broken.record_error.startswith("ZeroDivisionError: ")
    assert clean.record_error is None
    assert clean.detection is None


@pytest.mark.parametrize("failing_call", [1, 2])
def test_contains_failed_timer(failing_call):
    calls = 0

    def timer_ns():
        nonlocal calls
        calls += 1
        if calls == failing_call:
            msg = "no timer"
            raise OSError(msg)
        return calls

    recorder = DiagnosticRecorder(timer_ns=timer_ns)
    recorder.begin_scan()
    recorder.record_detection(lambda: EMPTY_DETECTION)
    finish(recorder, 1)
    recorder.begin_scan()
    finish(recorder, 2)

    broken, clean = recorder.frames
    assert broken.processing_ns is None
    assert broken.detection is EMPTY_DETECTION
    assert broken.record_error == "OSError: no timer"
    assert clean.processing_ns == 1
    assert clean.record_error is None


def test_unfinished_scan_does_not_leak():
    recorder = DiagnosticRecorder()
    recorder.begin_scan()
    recorder.record_detection(lambda: EMPTY_DETECTION)

    recorder.begin_scan()
    finish(recorder, 2)

    assert recorder.latest.detection is None


def test_error_text_is_bounded():
    recorder = DiagnosticRecorder()
    recorder.begin_scan()

    finish(recorder, 1, error=RuntimeError("x" * 100_000))

    assert recorder.latest.error.startswith("RuntimeError: xxx")
    assert len(recorder.latest.error) == 500
