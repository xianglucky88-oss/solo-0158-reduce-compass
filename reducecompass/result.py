from dataclasses import dataclass
from types import MappingProxyType
from .comparison import Agreement
from .flatten import unflatten
from .schema import Schema
from .trace import Trace


@dataclass(frozen=True, slots=True)
class Result:
    revision: int
    schema: Schema
    algorithm: str
    rank_outputs: tuple
    examples: int
    agreement: Agreement
    trace: Trace

    def tensors(self, rank):
        if type(rank) is not int or not 0 <= rank < len(self.rank_outputs):
            raise IndexError('rank outside result')
        return unflatten(self.schema, self.rank_outputs[rank])


@dataclass(frozen=True, slots=True)
class FieldReport:
    """Per-field round outcome.

    ``values`` is the sample-weighted average gradient for the field.  It is
    ``None`` with ``status='absent'`` and ``examples == 0`` when no rank
    contributed the field at all, which is distinct from a contributed field
    whose weighted average cancels to an exact zero tuple.
    """

    name: str
    width: int
    examples: int
    values: tuple[float, ...] | None
    status: str
    contributors: tuple[int, ...] = ()

    @property
    def mean(self):
        return self.values

    @property
    def gradient(self):
        return self.values

    @property
    def sample_count(self):
        return self.examples

    @property
    def samples(self):
        return self.examples

    @property
    def contributed(self):
        return self.status == 'contributed'

    @property
    def present(self):
        return self.status == 'contributed'

    @property
    def absent(self):
        return self.status == 'absent'

    @property
    def missing(self):
        return self.status == 'absent'


@dataclass(frozen=True, slots=True)
class RoundResult:
    """The same per-field round result delivered to every rank."""

    revision: int
    schema: Schema
    algorithm: str
    reports: tuple[FieldReport, ...]
    rank_outputs: tuple[tuple[FieldReport, ...], ...]
    agreement: Agreement
    trace: Trace
    empty: bool

    @property
    def updated(self):
        return not self.empty

    @property
    def has_update(self):
        return not self.empty

    @property
    def is_empty(self):
        return self.empty

    @property
    def rank_reports(self):
        return self.rank_outputs

    @property
    def fields(self):
        return MappingProxyType({report.name: report for report in self.reports})

    def report(self, name):
        for report in self.reports:
            if report.name == name:
                return report
        raise KeyError(f'unknown field {name!r} in round result')

    def tensors(self, rank):
        """Return ``{field name: weighted mean or None for absent fields}``."""
        if type(rank) is not int or not 0 <= rank < len(self.rank_outputs):
            raise IndexError('rank outside result')
        return {report.name: report.values for report in self.rank_outputs[rank]}


# Descriptive aliases for the per-field round outcome.
FieldRoundResult = RoundResult
SparseResult = RoundResult
