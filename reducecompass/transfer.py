def transfer_phase(state, phase):
    deliveries = [(msg, state[msg.sender][msg.chunk]) for msg in phase.messages]
    for msg, packet in deliveries:
        previous = state[msg.receiver][msg.chunk]
        state[msg.receiver][msg.chunk] = previous.merge(packet) if msg.reduce else packet
