from dataclasses import dataclass
from .field import Field


@dataclass(frozen=True, slots=True)
class Schema:
    fields: tuple[Field, ...]

    def __post_init__(self):
        fields = tuple(self.fields)
        if not fields or not all(isinstance(f, Field) for f in fields) or len({f.name for f in fields}) != len(fields):
            raise ValueError('schema fields must have unique names')
        object.__setattr__(self, 'fields', fields)

    @property
    def width(self):
        return sum(field.width for field in self.fields)

    def field(self, name):
        for field in self.fields:
            if field.name == name:
                return field
        raise KeyError(f'unknown field {name!r} in schema')

    def offsets(self):
        """Return ``{field name: (start, stop, Field)}`` flat-layout ranges."""
        layout = {}
        cursor = 0
        for field in self.fields:
            layout[field.name] = (cursor, cursor + field.width, field)
            cursor += field.width
        return layout
