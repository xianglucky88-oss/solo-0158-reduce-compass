from dataclasses import dataclass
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
