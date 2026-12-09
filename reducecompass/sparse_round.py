"""Compatibility entry point for the sharded Sparsemax round.

The implementation lives in :mod:`reducecompass.sparsemax`; this module
re-exports its public API so callers may import either path.
"""

from .sparsemax import (
    COORDINATOR,
    DistributedSparsemax,
    ShardedSparsemax,
    Sparsemax,
    SparsemaxBatch,
    SparsemaxCoordinator,
    SparsemaxGradientShards,
    SparsemaxLoss,
    SparsemaxMessage,
    SparsemaxOutcome,
    SparsemaxRound,
    SparsemaxRoundError,
    SparsemaxResult,
    SparsemaxSession,
    SparsemaxTrace,
    ScoreShard,
    centralized_sparsemax,
    distributed_sparsemax,
    publish_sparsemax,
    run_sparsemax_round,
    shard_scores,
    sharded_sparsemax,
    sparsemax,
    sparsemax_backward,
    sparsemax_gradient,
    sparsemax_loss,
    sparsemax_loss_and_grad,
    sparsemax_loss_and_gradient,
    sparsemax_parts,
    sparsemax_reference,
    sparsemax_round,
    sparsemax_support,
    sparsemax_threshold,
)

__all__ = [
    'COORDINATOR', 'DistributedSparsemax', 'ShardedSparsemax', 'Sparsemax',
    'SparsemaxBatch', 'SparsemaxCoordinator', 'SparsemaxGradientShards',
    'SparsemaxLoss', 'SparsemaxMessage', 'SparsemaxOutcome', 'SparsemaxRound',
    'SparsemaxRoundError', 'SparsemaxResult', 'SparsemaxSession', 'SparsemaxTrace',
    'ScoreShard', 'centralized_sparsemax', 'distributed_sparsemax',
    'publish_sparsemax', 'run_sparsemax_round', 'shard_scores',
    'sharded_sparsemax', 'sparsemax', 'sparsemax_backward', 'sparsemax_gradient',
    'sparsemax_loss', 'sparsemax_loss_and_grad', 'sparsemax_loss_and_gradient',
    'sparsemax_parts', 'sparsemax_reference', 'sparsemax_round',
    'sparsemax_support', 'sparsemax_threshold',
]
