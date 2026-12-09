"""Top-level shim for the segmented CTC round runtime (``import ctc_round``)."""

from reducecompass.ctc_round import (  # noqa: F401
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
    run_ctc_batch,
    segments_for_recording,
    split_frames,
)
from reducecompass.ctc import (  # noqa: F401
    CtcError,
    CtcInfeasible,
    CtcGraph,
    CtcLoss,
    ctc_gradients,
    ctc_loss,
    ctc_loss_and_grad,
    ctc_nll,
)
