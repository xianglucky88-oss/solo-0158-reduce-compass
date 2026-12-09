from .contribution import Contribution, FieldContribution, FieldPart


def ordered_contributions(contributions, ranks, revision):
    if type(ranks) is not int or ranks < 1 or type(revision) is not int or revision < 0:
        raise ValueError('rank count and revision must be valid integers')
    contributions = tuple(contributions)
    if len(contributions) != ranks or {item.rank for item in contributions} != set(range(ranks)):
        raise ValueError('collective needs exactly one input per rank')
    schema = contributions[0].schema
    if any(item.revision != revision or item.schema != schema for item in contributions):
        raise ValueError('mixed revision or tensor schema')
    ordered = tuple(sorted(contributions, key=lambda item: item.rank))
    if not sum(item.examples for item in ordered):
        raise ValueError('a collective needs at least one real example')
    return ordered


def _as_field_contribution(item):
    if isinstance(item, FieldContribution):
        return item
    if isinstance(item, Contribution):
        offset = 0
        parts = {}
        for field in item.schema.fields:
            parts[field.name] = FieldPart(tuple(item.values[offset:offset + field.width]), item.examples)
            offset += field.width
        return FieldContribution(item.schema, item.rank, item.revision, parts)
    raise ValueError('collective inputs must be Contribution or FieldContribution')


def ordered_field_contributions(contributions, ranks, revision):
    """Validate one partial-field input per rank and normalize to FieldContribution.

    Unlike :func:`ordered_contributions`, an all-empty round is valid: every
    rank may be a pure forwarding end and the round is still published.
    """
    if type(ranks) is not int or ranks < 1 or type(revision) is not int or revision < 0:
        raise ValueError('rank count and revision must be valid integers')
    raw = tuple(contributions)
    if len(raw) != ranks or {item.rank for item in raw} != set(range(ranks)):
        raise ValueError('collective needs exactly one input per rank')
    schema = raw[0].schema
    normalized = []
    for item in raw:
        if item.revision != revision or item.schema != schema:
            raise ValueError('mixed revision or tensor schema')
        normalized.append(_as_field_contribution(item))
    return tuple(sorted(normalized, key=lambda item: item.rank))
