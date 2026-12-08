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
