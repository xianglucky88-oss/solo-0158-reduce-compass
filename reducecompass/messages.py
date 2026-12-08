from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Message:
    sender: int
    receiver: int
    chunk: int
    reduce: bool


@dataclass(frozen=True, slots=True)
class Phase:
    name: str
    messages: tuple[Message, ...]
