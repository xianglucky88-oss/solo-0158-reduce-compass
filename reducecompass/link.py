from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Link:
    sender: int
    receiver: int
    bytes_per_tick: int
    latency: int

    def __post_init__(self):
        if (any(type(x) is not int or x < 0 for x in (self.sender, self.receiver, self.latency))
                or self.sender == self.receiver or type(self.bytes_per_tick) is not int or self.bytes_per_tick < 1):
            raise ValueError('invalid directed link')

    def ticks(self, byte_count):
        return self.latency + (byte_count + self.bytes_per_tick - 1) // self.bytes_per_tick
