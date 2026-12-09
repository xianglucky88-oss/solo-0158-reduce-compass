from .execution import reduce
from .selection import rank_plans
from .wire import Wire


class Rounds:
    """Collect one revision at a time and publish only a numerically agreed result."""

    def __init__(self, topology, schema, *, revision=0):
        if type(revision) is not int or revision < 0:
            raise ValueError('initial revision must be a nonnegative integer')
        self._topology, self._schema = topology, schema
        self._revision = revision
        self._pending = {}
        self._latest = None

    @property
    def revision(self):
        return self._revision

    @property
    def latest(self):
        return self._latest

    @property
    def missing(self):
        return tuple(rank for rank in range(self._topology.ranks) if rank not in self._pending)

    def submit(self, item):
        if item.schema != self._schema or item.revision != self._revision or item.rank >= self._topology.ranks:
            raise ValueError('contribution outside the open round')
        previous = self._pending.get(item.rank)
        if previous is not None and previous != item:
            raise ValueError('conflicting contribution from the same rank')
        self._pending[item.rank] = item

    def publish(self, **options):
        if self.missing:
            raise ValueError('round is incomplete')
        # ``reduce`` keeps the dense Contribution path and dispatches
        # FieldContribution rounds (including all-empty forwarding rounds)
        # to the per-field weighted reduction.
        result = reduce(tuple(self._pending.values()), self._topology, self._revision, **options)
        if not result.agreement.within_tolerance:
            raise ArithmeticError('collective exceeds numerical tolerance')
        self._latest = result
        self._revision += 1
        self._pending = {}
        return result
