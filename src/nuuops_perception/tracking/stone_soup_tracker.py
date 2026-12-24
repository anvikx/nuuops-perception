"""Constant-velocity tracking of one target with Stone Soup."""

import math
from datetime import UTC, datetime, timedelta

from stonesoup.hypothesiser.distance import DistanceHypothesiser
from stonesoup.measures import Mahalanobis
from stonesoup.models.measurement.linear import LinearGaussian
from stonesoup.models.transition.linear import (
    CombinedLinearGaussianTransitionModel,
    ConstantVelocity,
)
from stonesoup.predictor.kalman import KalmanPredictor
from stonesoup.types.detection import Detection
from stonesoup.types.hypothesis import SingleHypothesis
from stonesoup.types.multihypothesis import MultipleHypothesis
from stonesoup.types.state import GaussianState
from stonesoup.updater.kalman import KalmanUpdater

from nuuops_perception.model.ambiguous_match import AmbiguousMatch
from nuuops_perception.model.diagnostics.association_diagnostic import AssociationDiagnostic
from nuuops_perception.model.diagnostics.association_outcome import AssociationOutcome
from nuuops_perception.model.diagnostics.measurement_diagnostic import MeasurementDiagnostic
from nuuops_perception.model.diagnostics.measurement_verdict import MeasurementVerdict
from nuuops_perception.model.person_candidate import PersonCandidate
from nuuops_perception.port.diagnostic_sink import DiagnosticSink

MM_PER_M = 1000.0
NS_PER_US = 1000
# Stone Soup needs datetimes. Only differences from this arbitrary epoch are used.
EPOCH = datetime(2000, 1, 1, tzinfo=UTC)

# The tuning values are estimates for a walking person. They are not measured on the LD-90.
ACCELERATION_NOISE_M2_PER_S3 = 1.0
MEASUREMENT_SIGMA_M = 0.05
INITIAL_SPEED_SIGMA_M_PER_S = 1.5
# 99 % gate for two degrees of freedom. The distance is not squared.
GATE_MAHALANOBIS = 3.035
# The statistical gate grows with the time since the last measurement. This limit does not.
MAX_JUMP_M = 0.5
# The detector can give one candidate for two persons who are less than 500 mm apart, and that
# candidate can move the track to the wrong person. This distance is larger, so that the rule
# can act before that.
AMBIGUITY_DISTANCE_MM = 800
# Bounds the diagnostics of one scan.
MAX_MEASUREMENT_DIAGNOSTICS = 256

# State vector layout is [x, vx, y, vy].
POSITION_INDICES = (0, 2)
VELOCITY_INDICES = (1, 3)


def _to_metres(position_mm: tuple[float, float]) -> tuple[float, float]:
    x_mm, y_mm = position_mm
    if not (math.isfinite(x_mm) and math.isfinite(y_mm)):
        msg = f"position must be finite, got {position_mm}"
        raise ValueError(msg)
    return x_mm / MM_PER_M, y_mm / MM_PER_M


def _to_timestamp(elapsed_ns: int) -> datetime:
    return EPOCH + timedelta(microseconds=elapsed_ns // NS_PER_US)


def _pair_mm(state: GaussianState, indices: tuple[int, int]) -> tuple[float, float]:
    first, second = (float(state.state_vector[index, 0]) * MM_PER_M for index in indices)
    return first, second


def _distance_m(prediction: GaussianState, detection: Detection) -> float:
    predicted_m = (float(prediction.state_vector[index, 0]) for index in POSITION_INDICES)
    detected_m = (float(value) for value in detection.state_vector[:, 0])
    return math.dist(tuple(predicted_m), tuple(detected_m))


def _describe_measurement(
    candidate_mm: tuple[float, float], jump_m: float, gate_distance: float | None
) -> MeasurementDiagnostic:
    verdict = MeasurementVerdict.PLAUSIBLE
    if gate_distance is None:
        verdict = MeasurementVerdict.OUTSIDE_GATE
    elif jump_m > MAX_JUMP_M:
        verdict = MeasurementVerdict.JUMP_TOO_FAR

    return MeasurementDiagnostic(
        position_mm=candidate_mm,
        jump_mm=jump_m * MM_PER_M,
        gate_distance=gate_distance,
        verdict=verdict,
    )


def _judge(
    last_position_mm: tuple[float, float],
    candidates: tuple[PersonCandidate, ...],
    matches: list[SingleHypothesis],
) -> AssociationOutcome:
    near_count = sum(
        math.dist(candidate.position_mm, last_position_mm) < AMBIGUITY_DISTANCE_MM
        for candidate in candidates
    )
    # The gate can reach past the ambiguity distance from the last position, because it is
    # around the prediction. So each count can find a second person that the other one misses.
    if near_count > 1 or len(matches) > 1:
        return AssociationOutcome.AMBIGUOUS
    return AssociationOutcome.MATCHED if matches else AssociationOutcome.NO_MATCH


def _describe_association(
    outcome: AssociationOutcome,
    candidates: list[tuple[PersonCandidate, Detection]],
    hypotheses: MultipleHypothesis,
    matches: list[SingleHypothesis],
    filtered: tuple[tuple[float, float], tuple[float, float]] | None,
) -> AssociationDiagnostic:
    # The hypothesiser drops each detection outside the gate. The missed detection always stays,
    # and all hypotheses of one scan have the same prediction.
    prediction = hypotheses[0].prediction
    gate_distances = {
        id(hypothesis.measurement): float(hypothesis.distance)
        for hypothesis in hypotheses
        if hypothesis
    }
    ranks = {id(match.measurement): rank for rank, match in enumerate(matches)}
    matches_first = sorted(
        candidates, key=lambda candidate: ranks.get(id(candidate[1]), len(matches))
    )

    position_mm, velocity_mm_s = (None, None) if filtered is None else filtered
    return AssociationDiagnostic(
        outcome=outcome,
        predicted_position_mm=_pair_mm(prediction, POSITION_INDICES),
        predicted_velocity_mm_s=_pair_mm(prediction, VELOCITY_INDICES),
        measurements=tuple(
            _describe_measurement(
                candidate.position_mm,
                _distance_m(prediction, detection),
                gate_distances.get(id(detection)),
            )
            for candidate, detection in matches_first[:MAX_MEASUREMENT_DIAGNOSTICS]
        ),
        measurement_count=len(candidates),
        filtered_position_mm=position_mm,
        filtered_velocity_mm_s=velocity_mm_s,
    )


class StoneSoupTracker:
    """Track one target from its first position, without a state history.

    Positions are map-frame millimetres. A scan without a match does not change the estimate,
    so a prediction never becomes evidence. The owner decides when the target is lost and
    makes a new instance to reset it.

    Raises:
        ValueError: The position is not finite.
    """

    def __init__(
        self,
        position_mm: tuple[float, float],
        elapsed_ns: int,
        diagnostics: DiagnosticSink | None = None,
    ) -> None:
        x_m, y_m = _to_metres(position_mm)
        position_variance = MEASUREMENT_SIGMA_M**2
        speed_variance = INITIAL_SPEED_SIGMA_M_PER_S**2

        axis_model = ConstantVelocity(ACCELERATION_NOISE_M2_PER_S3)
        self._predictor = KalmanPredictor(
            CombinedLinearGaussianTransitionModel([axis_model, axis_model])
        )
        self._measurement_model = LinearGaussian(
            ndim_state=4,
            mapping=POSITION_INDICES,
            noise_covar=[[position_variance, 0.0], [0.0, position_variance]],
        )
        self._updater = KalmanUpdater(self._measurement_model, force_symmetric_covariance=True)
        self._hypothesiser = DistanceHypothesiser(
            self._predictor,
            self._updater,
            Mahalanobis(state_covar_inv_cache_size=0),
            missed_distance=GATE_MAHALANOBIS,
        )
        self._estimate = GaussianState(
            [x_m, 0.0, y_m, 0.0],
            [
                [position_variance, 0.0, 0.0, 0.0],
                [0.0, speed_variance, 0.0, 0.0],
                [0.0, 0.0, position_variance, 0.0],
                [0.0, 0.0, 0.0, speed_variance],
            ],
            timestamp=_to_timestamp(elapsed_ns),
        )
        self._elapsed_ns = elapsed_ns
        self._diagnostics = diagnostics

    def advance(
        self, candidates: tuple[PersonCandidate, ...], elapsed_ns: int
    ) -> tuple[tuple[float, float], tuple[float, float]] | None:
        """Match one scan to the target.

        Returns the filtered position in mm and velocity in mm/s, or None when no candidate
        is inside the gate. The estimate changes only when a value is returned.

        Raises:
            AmbiguousMatch: More than one candidate is inside the gate, or is nearer than
                AMBIGUITY_DISTANCE_MM to the position of the last match.
            ValueError: elapsed_ns did not increase, or a candidate is not finite.
        """
        if elapsed_ns <= self._elapsed_ns:
            msg = f"elapsed_ns must increase: {self._elapsed_ns} then {elapsed_ns}"
            raise ValueError(msg)

        timestamp = _to_timestamp(elapsed_ns)
        detections = [
            Detection(
                list(_to_metres(candidate.position_mm)),
                timestamp=timestamp,
                measurement_model=self._measurement_model,
            )
            for candidate in candidates
        ]
        self._elapsed_ns = elapsed_ns

        hypotheses = self._hypothesiser.hypothesise(self._estimate, detections, timestamp)
        # A false hypothesis is the missed detection that the hypothesiser always adds.
        matches = [
            hypothesis
            for hypothesis in hypotheses
            if hypothesis
            and _distance_m(hypothesis.prediction, hypothesis.measurement) <= MAX_JUMP_M
        ]
        outcome = _judge(_pair_mm(self._estimate, POSITION_INDICES), candidates, matches)
        filtered = None
        if outcome is AssociationOutcome.MATCHED:
            filtered = self._update(matches[0])

        if self._diagnostics is not None:
            self._diagnostics.record_association(
                lambda: _describe_association(
                    outcome,
                    list(zip(candidates, detections, strict=True)),
                    hypotheses,
                    matches,
                    filtered,
                )
            )
        if outcome is AssociationOutcome.AMBIGUOUS:
            msg = f"a second person is too near to the target, {len(matches)} are inside the gate"
            raise AmbiguousMatch(msg)
        return filtered

    def _update(self, match: SingleHypothesis) -> tuple[tuple[float, float], tuple[float, float]]:
        posterior = self._updater.update(match)
        # A plain state drops the links to the hypothesis and to earlier states.
        self._estimate = GaussianState(
            posterior.state_vector, posterior.covar, timestamp=posterior.timestamp
        )
        return (
            _pair_mm(self._estimate, POSITION_INDICES),
            _pair_mm(self._estimate, VELOCITY_INDICES),
        )

    def predict(self, elapsed_ns: int) -> tuple[tuple[float, float], tuple[float, float]]:
        """Return the expected position in mm and velocity in mm/s. Never evidence of the target.

        The estimate does not change. elapsed_ns is not before the last match.
        """
        prediction = self._predictor.predict(self._estimate, timestamp=_to_timestamp(elapsed_ns))
        return _pair_mm(prediction, POSITION_INDICES), _pair_mm(prediction, VELOCITY_INDICES)
