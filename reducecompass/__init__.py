"""Deterministic gradient collective reference, network-cost simulator and
segmented distributed CTC training runtime."""
from .chunks import split_chunks
from .contribution import contribution
from .execution import reduce
from .field import Field
from .hot_links import hot_links
from .link import Link
from .plan import plan_for
from .rounds import Rounds
from .schema import Schema
from .selection import rank_plans
from .simulation import simulate
from .topology import Topology
from .wire import Wire
from .workload import compare_workloads

from .ctc import (
    DEFAULT_BLANK,
    CtcError,
    CtcInfeasible,
    CtcGraph,
    CtcLoss,
    ctc_gradients,
    ctc_loss,
    ctc_loss_and_grad,
    ctc_nll,
    expanded_target,
    log_softmax_row,
    minimum_valid_frames,
    softmax_row,
)
from .ctc_round import (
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
    ctc_batch,
    run_ctc_batch,
    run_segmented_ctc,
    segment_ctc,
    segmented_ctc,
    segments_for_recording,
    split_frames,
)

__all__ = [
    # collective reduction runtime
    "split_chunks",
    "contribution",
    "reduce",
    "Field",
    "hot_links",
    "Link",
    "plan_for",
    "Rounds",
    "Schema",
    "rank_plans",
    "simulate",
    "Topology",
    "Wire",
    "compare_workloads",
    # segmented CTC runtime
    "DEFAULT_BLANK",
    "COORDINATOR",
    "CtcError",
    "CtcInfeasible",
    "CtcGraph",
    "CtcLoss",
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
    "ctc_batch",
    "run_segmented_ctc",
]
