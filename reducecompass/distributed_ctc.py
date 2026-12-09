"""Descriptive re-export module for the segmented CTC runtime.

The canonical implementation lives in :mod:`reducecompass.ctc` (exact CTC
math and full-recording reference) and :mod:`reducecompass.ctc_round`
(segmented boundary-wave round and publication).  Importing this module gives
the whole public API under the ``distributed_ctc`` feature name.
"""

from .ctc import (  # noqa: F401
    DEFAULT_BLANK,
    CtcError,
    CtcInfeasible,
    CtcLoss,
    CtcGraph,
    ctc_gradients,
    ctc_loss,
    ctc_loss_and_grad,
    ctc_nll,
    expanded_target,
    log_softmax_row,
    minimum_valid_frames,
    softmax_row,
)
from .ctc_round import (  # noqa: F401
    COORDINATOR,
    BoundaryMessage,
    CtcPublication,
    CtcRound,
    CtcRoundRejected,
    CtcTrace,
    FrameRange,
    Recording,
    RecordingSpec,
    RoundProblem,
    Segment,
    Shard,
    Utterance,
    FrameSegment,
    SegmentShard,
    run_ctc_batch,
    segments_for_recording,
    split_frames,
    segmented_ctc,
    segment_ctc,
    ctc_batch,
    run_segmented_ctc,
)

# A callable alias with the same name as this module is intentionally provided
# as an attribute of the module only; the package root does not re-export it
# under this name so that ``reducecompass.distributed_ctc`` stays the module.
distributed_ctc = run_ctc_batch

__all__ = [
    "DEFAULT_BLANK",
    "COORDINATOR",
    "CtcError",
    "CtcInfeasible",
    "CtcLoss",
    "CtcGraph",
    "CtcRound",
    "CtcRoundRejected",
    "CtcPublication",
    "CtcTrace",
    "BoundaryMessage",
    "RoundProblem",
    "Recording",
    "RecordingSpec",
    "Utterance",
    "Segment",
    "Shard",
    "FrameSegment",
    "SegmentShard",
    "FrameRange",
    "split_frames",
    "segments_for_recording",
    "ctc_gradients",
    "ctc_loss",
    "ctc_loss_and_grad",
    "ctc_nll",
    "expanded_target",
    "log_softmax_row",
    "minimum_valid_frames",
    "softmax_row",
    "run_ctc_batch",
    "segmented_ctc",
    "segment_ctc",
    "distributed_ctc",
    "ctc_batch",
    "run_segmented_ctc",
]
