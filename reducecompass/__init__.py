"""Deterministic gradient collective reference and network-cost simulator."""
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
    sparsemax as sparsemax_projection,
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
# Keep the submodule reachable as ``reducecompass.sparsemax``; the projection
# function is exported above as ``sparsemax_projection`` and as the callable
# ``Sparsemax`` class so the module name stays a namespace.
from . import sparsemax
from .topology import Topology
from .wire import Wire
from .workload import compare_workloads

__all__ = [
    'Field', 'Link', 'Rounds', 'Schema', 'Topology', 'Wire',
    'compare_workloads', 'contribution', 'hot_links', 'plan_for', 'rank_plans',
    'reduce', 'simulate', 'split_chunks',
    # Sharded Sparsemax round
    'COORDINATOR', 'DistributedSparsemax', 'ShardedSparsemax', 'Sparsemax',
    'SparsemaxBatch', 'SparsemaxCoordinator', 'SparsemaxGradientShards',
    'SparsemaxLoss', 'SparsemaxMessage', 'SparsemaxOutcome', 'SparsemaxRound',
    'SparsemaxRoundError', 'SparsemaxResult', 'SparsemaxSession', 'SparsemaxTrace',
    'ScoreShard', 'centralized_sparsemax', 'distributed_sparsemax',
    'publish_sparsemax', 'run_sparsemax_round', 'shard_scores',
    'sharded_sparsemax', 'sparsemax', 'sparsemax_projection', 'sparsemax_backward',
    'sparsemax_gradient', 'sparsemax_loss', 'sparsemax_loss_and_grad',
    'sparsemax_loss_and_gradient', 'sparsemax_parts', 'sparsemax_reference',
    'sparsemax_round', 'sparsemax_support', 'sparsemax_threshold',
]
