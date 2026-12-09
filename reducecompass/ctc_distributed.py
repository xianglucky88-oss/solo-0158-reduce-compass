"""Alias module: segmented distributed CTC runtime.

All canonical implementation lives in :mod:`reducecompass.ctc` and
:mod:`reducecompass.ctc_round`; this module re-exports the public API under a
name matching the feature description.
"""

from .distributed_ctc import *  # noqa: F401,F403
from .distributed_ctc import (  # noqa: F401
    CtcRound,
    CtcPublication,
    CtcRoundRejected,
    CtcTrace,
    BoundaryMessage,
    RoundProblem,
    Recording,
    RecordingSpec,
    Segment,
    run_ctc_batch,
    split_frames,
    segments_for_recording,
    ctc_loss_and_grad,
    ctc_nll,
    ctc_gradients,
)
