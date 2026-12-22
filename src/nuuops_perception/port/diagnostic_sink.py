"""Port for optional diagnostics of one scan."""

from collections.abc import Callable
from typing import Protocol

from nuuops_perception.model.diagnostics.association_diagnostic import AssociationDiagnostic
from nuuops_perception.model.diagnostics.detection_diagnostic import DetectionDiagnostic


class DiagnosticSink(Protocol):
    """Receives results that detection and tracking already computed.

    The arguments are builders, so the sink can contain a failure to build a record. A sink
    must not raise and must call the builder before it returns, or not at all.
    """

    def record_detection(self, build: Callable[[], DetectionDiagnostic]) -> None: ...

    def record_association(self, build: Callable[[], AssociationDiagnostic]) -> None: ...
