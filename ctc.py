"""Top-level shim so ``import ctc`` resolves to the Reduce Compass CTC core.

The supported public API is the ``reducecompass`` package; this file only
provides a convenient standalone module name for callers that load the task
implementation directly from the repository root.
"""

from reducecompass.ctc import (  # noqa: F401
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
from reducecompass.ctc_round import (  # noqa: F401
    CtcRound,
    CtcPublication,
    CtcRoundRejected,
    CtcTrace,
    BoundaryMessage,
    Recording,
    Segment,
    run_ctc_batch,
    split_frames,
    segments_for_recording,
)
