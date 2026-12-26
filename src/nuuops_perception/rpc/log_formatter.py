"""Layout of the server log."""

import logging
from datetime import datetime
from typing import override

_START_MODULE = "__main__"
_OWN_PACKAGE = "nuuops_perception."
_LEVEL_WIDTH = len("WARNING")
_MODULE_WIDTH = len("perception_service")


class LogFormatter(logging.Formatter):
    """Writes the time, the level, the module and the message in aligned columns.

    The time has the same form as in the NuuOps log, so the lines of both logs can be compared.
    """

    @override
    def formatMessage(self, record: logging.LogRecord) -> str:
        logged_at = datetime.fromtimestamp(record.created).astimezone()
        time = logged_at.isoformat(timespec="milliseconds")
        module = _module_name(record.name)
        level = record.levelname
        return f"{time} {level:<{_LEVEL_WIDTH}} {module:<{_MODULE_WIDTH}} {record.message}"


def _module_name(logger_name: str) -> str:
    if logger_name == _START_MODULE:
        return "main"
    if logger_name.startswith(_OWN_PACKAGE):
        return logger_name.rpartition(".")[2]
    # The last part alone does not tell which library wrote the line.
    return logger_name
