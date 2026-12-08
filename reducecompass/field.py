from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Field:
    name: str
    width: int

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name or type(self.width) is not int or self.width < 1:
            raise ValueError('tensor fields require a name and positive width')
