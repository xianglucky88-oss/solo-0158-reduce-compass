from .messages import Message, Phase


def doubling_phases(ranks):
    if ranks & (ranks - 1):
        raise ValueError('recursive doubling requires a power-of-two rank count')
    for exponent in range(ranks.bit_length() - 1):
        partner_bit = 1 << exponent
        yield Phase(f'doubling-{exponent}', tuple(Message(rank, rank ^ partner_bit, 0, True)
                                                  for rank in range(ranks)))
