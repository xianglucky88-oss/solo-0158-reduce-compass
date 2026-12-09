"""Top-level convenience shim for the Reduce Compass calibration feature.

The implementation lives in :mod:`reducecompass.calibration`; this module
re-exports its public API so scripts and tests can also use
``import calibration`` from the repository root.
"""

from reducecompass.calibration import (  # noqa: F401
    CalibrationConfig,
    CalibrationConsistencyError,
    CalibrationCurve,
    CalibrationEnd,
    CalibrationRecord,
    CalibrationResult,
    CommunicationReport,
    ConsistencyReport,
    LabelInterval,
    RecordProbability,
    accumulate_summary,
    add_summary,
    assign_score_bins,
    centralized_calibration,
    compare_calibration_results,
    federated_calibration,
    fit_curve,
    grade_distribution_check,
    grade_probabilities_from_thresholds,
    payload_width,
    publish_calibration,
    resolve_prior,
    threshold_decisions,
)
