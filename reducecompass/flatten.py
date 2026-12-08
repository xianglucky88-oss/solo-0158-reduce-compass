from math import isfinite


def flatten(schema, tensors):
    if {field.name for field in schema.fields} != set(tensors):
        raise ValueError('tensor names do not match the schema')
    values = []
    for field in schema.fields:
        data = tuple(map(float, tensors[field.name]))
        if len(data) != field.width or not all(map(isfinite, data)):
            raise ValueError(f'tensor {field.name} has invalid values or width')
        values.extend(data)
    return tuple(values)


def unflatten(schema, values):
    if len(values) != schema.width:
        raise ValueError('flat gradient width does not match schema')
    result = {}
    offset = 0
    for field in schema.fields:
        next_offset = offset + field.width
        result[field.name] = tuple(values[offset:next_offset])
        offset = next_offset
    return result
