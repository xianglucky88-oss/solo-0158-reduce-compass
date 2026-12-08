from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Chunk:
    index: int
    start: int
    stop: int

    @property
    def width(self):
        return self.stop - self.start


def split_chunks(width, count):
    if type(width) is not int or width < 0 or type(count) is not int or count < 1:
        raise ValueError('invalid chunk partition')
    standard, extra = divmod(width, count)
    result = []
    cursor = 0
    for i in range(count):
        next_cursor = cursor + standard + (i < extra)
        result.append(Chunk(i, cursor, next_cursor))
        cursor = next_cursor
    return tuple(result)
