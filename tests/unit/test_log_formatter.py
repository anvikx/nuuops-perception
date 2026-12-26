import logging
import sys
import time

import pytest

from nuuops_perception.rpc.log_formatter import LogFormatter

LOGGED_AT_S = 1_766_698_587.111


@pytest.fixture(autouse=True)
def zone_two_hours_ahead(monkeypatch):
    # POSIX zones have the opposite sign: UTC-2 is two hours ahead of UTC.
    with monkeypatch.context() as patch:
        patch.setenv("TZ", "UTC-2")
        time.tzset()
        yield
    time.tzset()


def make_record(name, level, message, exc_info=None):
    record = logging.LogRecord(name, level, __file__, 1, message, None, exc_info)
    record.created = LOGGED_AT_S
    return record


def test_line_has_the_time_with_its_zone_the_level_the_module_and_the_message():
    record = make_record("nuuops_perception.rpc.track_call", logging.INFO, "robot r1: locked")

    assert LogFormatter().format(record) == (
        "2025-12-25T23:36:27.111+02:00 INFO    track_call         robot r1: locked"
    )


def test_messages_of_other_modules_and_levels_start_in_the_same_column():
    lines = [
        LogFormatter().format(make_record(name, level, "MESSAGE"))
        for name, level in (
            ("nuuops_perception.service.perception_session", logging.INFO),
            ("nuuops_perception.rpc.inference_worker", logging.WARNING),
            ("__main__", logging.ERROR),
        )
    ]

    assert len({line.index("MESSAGE") for line in lines}) == 1


def test_start_module_is_named_main():
    line = LogFormatter().format(make_record("__main__", logging.INFO, "started"))

    assert line.split()[2] == "main"


def test_logger_of_a_library_keeps_its_full_name():
    """The last part alone does not tell which library wrote the line."""
    line = LogFormatter().format(make_record("grpc._cython.cygrpc", logging.ERROR, "failed"))

    assert line.split()[2] == "grpc._cython.cygrpc"


def test_failure_keeps_its_stack_trace():
    try:
        int("no number")
    except ValueError:
        record = make_record("nuuops_perception.rpc.track_call", logging.ERROR, "x", sys.exc_info())

    text = LogFormatter().format(record)

    assert "Traceback" in text
    assert "ValueError: invalid literal" in text
