from dataclasses import dataclass
from .chunks import Chunk, split_chunks
from .doubling import doubling_phases
from .messages import Phase
from .ring import ring_phases
from .tree import tree_phases


@dataclass(frozen=True, slots=True)
class Plan:
    algorithm: str
    ranks: int
    width: int
    chunks: tuple[Chunk, ...]
    phases: tuple[Phase, ...]


def plan_for(algorithm, ranks, width):
    if type(ranks) is not int or ranks < 1 or type(width) is not int or width < 1:
        raise ValueError('a collective needs positive rank and width counts')
    if algorithm == 'ring':
        generator, chunks = ring_phases, split_chunks(width, ranks)
    elif algorithm == 'doubling':
        generator, chunks = doubling_phases, split_chunks(width, 1)
    elif algorithm == 'tree':
        generator, chunks = tree_phases, split_chunks(width, 1)
    else:
        raise ValueError('unknown collective algorithm')
    return Plan(algorithm, ranks, width, chunks, tuple(generator(ranks)))
