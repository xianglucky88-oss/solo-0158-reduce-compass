from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Wire:
    header_bytes: int = 16
    entry_bytes: int = 8

    def __post_init__(self):
        if type(self.header_bytes) is not int or self.header_bytes < 0 or type(self.entry_bytes) is not int or self.entry_bytes < 1:
            raise ValueError('invalid wire accounting')

    def message_bytes(self, chunk):
        return self.header_bytes + self.entry_bytes * chunk.width
