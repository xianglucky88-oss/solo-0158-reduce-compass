"""Alias module for the sharded Sparsemax implementation.

The canonical implementation lives in :mod:`reducecompass.sparsemax`;
:mod:`reducecompass.sparse_round` documents the round-oriented entry point.
This module re-exports the same public API for callers that import the short
``reducecompass.sparse`` path.
"""

from .sparse_round import *  # noqa: F401,F403
from .sparse_round import __all__  # noqa: F401
