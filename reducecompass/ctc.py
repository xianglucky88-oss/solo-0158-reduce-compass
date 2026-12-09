"""Exact CTC negative log-likelihood and raw-logit gradients.

The implementation uses the canonical CTC lattice over the blank-inserted
expanded target

    pi = (blank, y_0, blank, y_1, ..., y_{L-1}, blank)

of length ``S = 2*L + 1``.  The forward recurrence gathers the previous time
row from states ``s`` (stay), ``s-1`` (advance one expanded position) and
``s-2`` (advance two positions, allowed only when ``pi[s] != pi[s-2]``).  The
last rule is what makes two *different* adjacent transcript tokens emittable in
consecutive frames while two equal adjacent tokens still require a blank frame
between them, exactly matching the CTC collapse map.

Everything here is deterministic and uses only the standard library.  The
row-wise routines are shared by the full-recording reference and by the
segmented protocol in :mod:`reducecompass.ctc_round`, so splitting a recording
into contiguous segments cannot change the answer.
"""

from dataclasses import dataclass
from math import exp, isfinite, log, log1p

NEG_INF = float("-inf")
DEFAULT_BLANK = 0


class CtcError(ValueError):
    """Invalid CTC input or an unfulfillable CTC request."""


class CtcInfeasible(CtcError):
    """No valid CTC alignment exists for the supplied frames and transcript."""


def log_sum_exp(a, b):
    """Numerically stable ``log(exp(a) + exp(b))`` with ``-inf`` support."""
    if a == NEG_INF:
        return b
    if b == NEG_INF:
        return a
    if a < b:
        a, b = b, a
    return a + log1p(exp(b - a))


def softmax_row(scores):
    """Stable softmax of one raw score row; returns probability tuples."""
    values = tuple(float(v) for v in scores)
    if not values:
        raise CtcError("a score row must not be empty")
    top = max(values)
    exponentials = tuple(exp(v - top) for v in values)
    denominator = sum(exponentials)
    return tuple(v / denominator for v in exponentials)


def log_softmax_row(scores):
    """Stable log-softmax of one raw score row."""
    values = tuple(float(v) for v in scores)
    if not values:
        raise CtcError("a score row must not be empty")
    top = max(values)
    shifted = tuple(v - top for v in values)
    log_normalizer = top + log(sum(exp(v) for v in shifted))
    return tuple(v - log_normalizer for v in values)


def expanded_target(transcript, blank=DEFAULT_BLANK):
    """Build the blank-inserted expanded sequence ``pi`` (length ``2L+1``)."""
    tokens = tuple(transcript)
    if type(blank) is not int or isinstance(blank, bool) or blank < 0:
        raise CtcError("blank id must be a nonnegative integer")
    for token in tokens:
        if type(token) is not int or isinstance(token, bool) or token < 0:
            raise CtcError("transcript tokens must be nonnegative integer class ids")
    expanded = [blank] * (2 * len(tokens) + 1)
    for index, token in enumerate(tokens):
        expanded[2 * index + 1] = token
    return tuple(expanded)


def minimum_valid_frames(transcript):
    """Smallest frame count that can realize the transcript under CTC.

    Every transcript token needs one frame.  Each pair of equal adjacent
    tokens additionally needs a separating blank frame, because the collapse
    map merges equal labels that are not separated by a blank run.
    """
    tokens = tuple(transcript)
    extra = sum(1 for i in range(1, len(tokens)) if tokens[i] == tokens[i - 1])
    return len(tokens) + extra


def _coerce_scores(scores):
    rows = tuple(tuple(float(v) for v in row) for row in scores)
    if not rows:
        raise CtcError("CTC requires at least one frame of scores")
    width = len(rows[0])
    if width < 2:
        raise CtcError("CTC vocabulary must contain at least two classes")
    for t, row in enumerate(rows):
        if len(row) != width:
            raise CtcError("score rows must share one class width (frame %d)" % t)
        if not all(isfinite(v) for v in row):
            raise CtcError("raw scores must be finite")
    return rows, width


@dataclass(frozen=True, slots=True)
class CtcLoss:
    """Full-recording CTC result.

    ``loss`` is the negative log-likelihood ``-log p(transcript | scores)``.
    ``gradients[t][c]`` is the gradient of that loss with respect to the raw,
    pre-softmax score ``scores[t][c]``.
    """

    loss: float
    log_likelihood: float
    gradients: tuple[tuple[float, ...], ...]
    transcript: tuple[int, ...]
    blank: int
    state_count: int

    def gradient_at(self, frame, class_id):
        return self.gradients[frame][class_id]


class CtcGraph:
    """Row-wise CTC lattice for one recording's transcript and vocabulary."""

    def __init__(self, transcript, classes, blank=DEFAULT_BLANK):
        if type(classes) is not int or isinstance(classes, bool) or classes < 2:
            raise CtcError("classes must be an integer >= 2")
        self.blank = blank
        self.transcript = tuple(transcript)
        self.pi = expanded_target(self.transcript, blank)
        self.states = len(self.pi)
        self.classes = classes
        if blank >= classes:
            raise CtcError("blank id %d is outside vocabulary of %d classes" % (blank, classes))
        for token in self.transcript:
            if token >= classes:
                raise CtcError("transcript token %d is outside vocabulary of %d classes" % (token, classes))

    def log_probs(self, score_row):
        row = tuple(float(v) for v in score_row)
        if len(row) != self.classes:
            raise CtcError("score row width %d != vocabulary %d" % (len(row), self.classes))
        if not all(isfinite(v) for v in row):
            raise CtcError("raw scores must be finite")
        return log_softmax_row(row)

    # ---- forward -----------------------------------------------------------

    def initial_forward_row(self, log_probs_row):
        """Forward row at the first frame (only expanded states 0 and 1 start)."""
        row = [NEG_INF] * self.states
        row[0] = log_probs_row[self.pi[0]]
        if self.states > 1:
            row[1] = log_probs_row[self.pi[1]]
        return tuple(row)

    def forward_step(self, previous, log_probs_row):
        """Advance the forward DP by one frame.

        ``previous`` is the alpha row at the preceding frame.
        """
        current = [NEG_INF] * self.states
        for state in range(self.states):
            accumulator = previous[state]  # stay at the same expanded state
            if state >= 1:
                accumulator = log_sum_exp(accumulator, previous[state - 1])  # +1 position
            if state >= 2 and self.pi[state] != self.pi[state - 2]:
                accumulator = log_sum_exp(accumulator, previous[state - 2])  # +2 positions
            current[state] = log_probs_row[self.pi[state]] + accumulator
        return tuple(current)

    def forward_segment(self, log_prob_rows, boundary=None, *, initial=False):
        """Run the forward DP over one contiguous frame segment.

        For the first segment (``initial=True``) the segment's first frame uses
        the CTC start convention.  Otherwise ``boundary`` is the global alpha
        row at frame ``start - 1`` and seeds the recurrence.  Returns the
        segment's alpha rows in original frame order.
        """
        rows = [tuple(lp) for lp in log_prob_rows]
        if not rows:
            return ()
        if initial:
            result = [self.initial_forward_row(rows[0])]
            previous = result[0]
            first = 1
        else:
            if boundary is None or len(boundary) != self.states:
                raise CtcError("forward segment requires a boundary alpha row of width %d" % self.states)
            previous = tuple(boundary)
            result = []
            first = 0
        for index in range(first, len(rows)):
            previous = self.forward_step(previous, rows[index])
            result.append(previous)
        return tuple(result)

    def log_likelihood(self, last_forward_row):
        """Total log-likelihood from the two admissible terminal states."""
        total = last_forward_row[self.states - 1]
        if self.states - 2 >= 0:
            total = log_sum_exp(total, last_forward_row[self.states - 2])
        return total

    # ---- backward ----------------------------------------------------------

    def terminal_backward_row(self, last_log_probs_row):
        """Backward row at the final frame: only the two terminal states."""
        row = [NEG_INF] * self.states
        row[self.states - 1] = last_log_probs_row[self.pi[self.states - 1]]
        if self.states - 2 >= 0:
            row[self.states - 2] = last_log_probs_row[self.pi[self.states - 2]]
        return tuple(row)

    def backward_step(self, next_row, log_probs_row):
        """Reverse one frame of the DP, mirroring :meth:`forward_step`."""
        current = [NEG_INF] * self.states
        for state in range(self.states):
            accumulator = next_row[state]  # stay
            if state + 1 < self.states:
                accumulator = log_sum_exp(accumulator, next_row[state + 1])  # +1 position
            if state + 2 < self.states and self.pi[state + 2] != self.pi[state]:
                accumulator = log_sum_exp(accumulator, next_row[state + 2])  # +2 positions
            current[state] = log_probs_row[self.pi[state]] + accumulator
        return tuple(current)

    def backward_segment(self, log_prob_rows, boundary=None, *, terminal=False):
        """Run the backward DP over one contiguous frame segment.

        For the last segment (``terminal=True``) the final frame is initialized
        with the CTC terminal convention.  Otherwise ``boundary`` is the beta
        row at frame ``end`` (the first frame of the following segment).
        Returns the segment's beta rows in original frame order.
        """
        rows = [tuple(lp) for lp in log_prob_rows]
        count = len(rows)
        if count == 0:
            return ()
        result = [None] * count
        if terminal:
            result[count - 1] = self.terminal_backward_row(rows[count - 1])
            next_row = result[count - 1]
            start = count - 2
        else:
            if boundary is None or len(boundary) != self.states:
                raise CtcError("backward segment requires a boundary beta row of width %d" % self.states)
            next_row = tuple(boundary)
            start = count - 1
        for index in range(start, -1, -1):
            next_row = self.backward_step(next_row, rows[index])
            result[index] = next_row
        return tuple(result)

    # ---- gradients ---------------------------------------------------------

    def gradients(self, forward_rows, backward_rows, log_prob_rows, log_likelihood):
        """Gradient of the NLL with respect to raw scores for every frame.

        ``dNLL/dz[t,c] = softmax(z[t])[c] - q[t,c]`` where ``q[t,c]`` is the
        posterior mass of CTC paths occupying an expanded state labelled ``c``
        at frame ``t``.
        """
        frame_count = len(log_prob_rows)
        if len(forward_rows) != frame_count or len(backward_rows) != frame_count:
            raise CtcError("forward/backward rows must align with frames")
        gradients = []
        for t in range(frame_count):
            alpha = forward_rows[t]
            beta = backward_rows[t]
            log_probs = log_prob_rows[t]
            probabilities = tuple(exp(value) for value in log_probs)  # softmax(raw scores)
            gradient_row = [0.0] * self.classes
            for class_id in range(self.classes):
                posterior_log = NEG_INF
                for state in range(self.states):
                    if self.pi[state] != class_id:
                        continue
                    # alpha[t,s] and beta[t,s] both include this frame's
                    # emission; subtract it once to count the path exactly.
                    path_log_prob = alpha[state] + beta[state] - log_probs[self.pi[state]]
                    posterior_log = log_sum_exp(posterior_log, path_log_prob)
                if posterior_log == NEG_INF:
                    posterior = 0.0
                else:
                    posterior = exp(posterior_log - log_likelihood)
                gradient_row[class_id] = probabilities[class_id] - posterior
            gradients.append(tuple(gradient_row))
        return tuple(gradients)


def ctc_loss_and_grad(scores, transcript, blank=DEFAULT_BLANK):
    """Compute full-recording CTC NLL and its raw-score gradient.

    This is the reference implementation that a segmented execution must match
    for every choice of segment boundaries, ownership and arrival order.
    """
    rows, width = _coerce_scores(scores)
    graph = CtcGraph(transcript, width, blank)
    log_prob_rows = tuple(graph.log_probs(row) for row in rows)
    forward = graph.forward_segment(log_prob_rows, initial=True)
    likelihood = graph.log_likelihood(forward[-1])
    if likelihood == NEG_INF:
        minimum = minimum_valid_frames(graph.transcript)
        raise CtcInfeasible(
            "recording transcript %s needs at least %d valid frames but got %d"
            % (graph.transcript, minimum, len(rows))
        )
    backward = graph.backward_segment(log_prob_rows, terminal=True)
    gradients = graph.gradients(forward, backward, log_prob_rows, likelihood)
    return CtcLoss(-likelihood, likelihood, gradients, graph.transcript, blank, graph.states)


def ctc_nll(scores, transcript, blank=DEFAULT_BLANK):
    """Return the full-recording CTC negative log-likelihood as a float."""
    return ctc_loss_and_grad(scores, transcript, blank).loss


# Common alternative name for the same scalar CTC loss.
ctc_loss = ctc_nll


def ctc_gradients(scores, transcript, blank=DEFAULT_BLANK):
    """Return the full-recording raw-score gradient rows."""
    return ctc_loss_and_grad(scores, transcript, blank).gradients
