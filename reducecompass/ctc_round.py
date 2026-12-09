"""Segmented distributed CTC rounds.

A recording's valid frames ``[0, frames)`` are partitioned into contiguous
segments; each worker holds at most one segment of a given recording together
with its raw (pre-softmax) scores.  The round runs the CTC forward and backward
DP as boundary waves: adjacent segments exchange only length-``2L+1`` log-domain
boundary rows (plus scalar likelihood control messages).  Raw scores and
per-frame gradients never leave the owning worker.

Because every cross-segment payload width depends only on the transcript length
and the number of segments -- never on the number of frames -- communication
volume is invariant to frame count once the batch transcripts and participating
workers are fixed.  A round that does not tile every recording into a valid
whole-sentence input (missing frames, gaps, overlaps, duplicate worker
segments, unknown recordings, infeasible transcripts, ...) is rejected and
publishes nothing.

The execution is a single-process simulation in the spirit of
:mod:`reducecompass.execution`: the coordinator sees metadata and boundary
messages, while each :class:`Segment` keeps its scores and the resulting
per-frame gradient bundle is returned per worker for verification.
"""

from dataclasses import dataclass, field
from math import isfinite
from typing import Hashable, Iterable, Mapping

from .ctc import (
    DEFAULT_BLANK,
    NEG_INF,
    CtcError,
    CtcGraph,
    minimum_valid_frames,
)
from .wire import Wire

COORDINATOR = "coordinator"
DIRECTION_FORWARD = "forward"
DIRECTION_BACKWARD = "backward"
DIRECTION_CONTROL = "control"

RecordingId = Hashable
WorkerId = Hashable


class CtcRoundRejected(CtcError):
    """A round cannot form valid whole-sentence training inputs.

    ``problems`` carries every locatable validation failure so callers can fix
    the exact recording/worker/range instead of guessing.
    """

    def __init__(self, problems):
        self.problems = tuple(problems)
        details = "; ".join(
            "%s%s%s: %s" % (
                problem.code,
                (" recording=" + repr(problem.recording)) if problem.recording is not None else "",
                (" worker=" + repr(problem.worker)) if problem.worker is not None else "",
                problem.detail,
            )
            for problem in self.problems
        )
        super().__init__("CTC round rejected with %d problem(s): %s" % (len(self.problems), details))


@dataclass(frozen=True, slots=True)
class Recording:
    """One recording in a batch.

    ``frames`` is the total number of valid frames (the union of its segments
    must cover exactly ``[0, frames)``).  ``transcript`` is the target token id
    sequence over the class vocabulary; ``blank`` is the CTC blank class id.
    """

    id: RecordingId
    transcript: tuple[int, ...]
    frames: int
    classes: int | None = None
    blank: int = DEFAULT_BLANK

    def __post_init__(self):
        if isinstance(self.id, bool) or not isinstance(self.id, (str, int)) or (
            isinstance(self.id, str) and not self.id
        ):
            raise CtcError("recording id must be a non-empty string or integer")
        tokens = tuple(self.transcript)
        for token in tokens:
            if type(token) is not int or isinstance(token, bool) or token < 0:
                raise CtcError("transcript tokens must be nonnegative integers")
        if type(self.frames) is not int or isinstance(self.frames, bool) or self.frames < 1:
            raise CtcError("recording frames must be a positive integer")
        if self.classes is not None and (type(self.classes) is not int or isinstance(self.classes, bool) or self.classes < 2):
            raise CtcError("classes must be None or an integer >= 2")
        if type(self.blank) is not int or isinstance(self.blank, bool) or self.blank < 0:
            raise CtcError("blank id must be a nonnegative integer")
        object.__setattr__(self, "transcript", tokens)


# Backwards/intuitive aliases.
RecordingSpec = Recording
Utterance = Recording


@dataclass(frozen=True, slots=True)
class Segment:
    """One contiguous frame fragment owned by a worker.

    The segment covers original frames ``[start, end)`` of recording
    ``recording``; ``scores[t]`` is the raw pre-normalization class score row
    for original frame ``start + t``.
    """

    recording: RecordingId
    worker: WorkerId
    start: int
    end: int
    scores: tuple[tuple[float, ...], ...]

    def __post_init__(self):
        if isinstance(self.recording, bool) or not isinstance(self.recording, (str, int)) or (
            isinstance(self.recording, str) and not self.recording
        ):
            raise CtcError("segment recording id must be a non-empty string or integer")
        if self.worker is None or isinstance(self.worker, bool) or not isinstance(self.worker, (str, int)):
            raise CtcError("segment worker must be a string or integer identifier")
        if type(self.start) is not int or isinstance(self.start, bool):
            raise CtcError("segment start must be an integer frame position")
        if type(self.end) is not int or isinstance(self.end, bool):
            raise CtcError("segment end must be an integer frame position")
        if self.start < 0 or self.end <= self.start:
            raise CtcError("segment must satisfy 0 <= start < end (got %d, %d)" % (self.start, self.end))
        rows = tuple(tuple(float(value) for value in row) for row in self.scores)
        expected = self.end - self.start
        if len(rows) != expected:
            raise CtcError(
                "segment %r/%s [%d,%d) has %d score rows but length is %d"
                % (self.recording, self.worker, self.start, self.end, len(rows), expected)
            )
        if not rows:
            raise CtcError("segment must contain at least one frame")
        width = len(rows[0])
        if width < 2:
            raise CtcError("CTC vocabulary must contain at least two classes")
        for offset, row in enumerate(rows):
            if len(row) != width:
                raise CtcError("segment score rows must share one class width (local row %d)" % offset)
            if not all(isfinite(value) for value in row):
                raise CtcError("raw scores must be finite")
        object.__setattr__(self, "scores", rows)

    @property
    def length(self):
        return self.end - self.start

    @property
    def width(self):
        return len(self.scores[0])


Shard = Segment
FrameSegment = Segment
SegmentShard = Segment


@dataclass(frozen=True, slots=True)
class FrameRange:
    """A half-open contiguous frame range ``[start, stop)``."""

    index: int
    start: int
    stop: int

    @property
    def width(self):
        return self.stop - self.start

    @property
    def length(self):
        return self.stop - self.start


def split_frames(frames, count):
    """Partition ``[0, frames)`` into ``count`` contiguous ranges.

    Remainder frames are distributed to the leading ranges, matching the
    convention of :func:`reducecompass.chunks.split_chunks`; empty ranges never
    occur because ``count <= frames`` is required.
    """
    if type(frames) is not int or isinstance(frames, bool) or frames < 1:
        raise CtcError("frame total must be a positive integer")
    if type(count) is not int or isinstance(count, bool) or count < 1:
        raise CtcError("segment count must be a positive integer")
    if count > frames:
        raise CtcError("cannot split %d frames into %d non-empty segments" % (frames, count))
    standard, extra = divmod(frames, count)
    result = []
    cursor = 0
    for index in range(count):
        next_cursor = cursor + standard + (index < extra)
        result.append(FrameRange(index, cursor, next_cursor))
        cursor = next_cursor
    return tuple(result)


def segments_for_recording(recording, scores, workers, *, ranges=None):
    """Build :class:`Segment` fragments for one recording from full scores.

    ``workers`` assigns one distinct worker per contiguous range; the number of
    workers must equal the number of ranges (either supplied via ``ranges`` or
    derived by :func:`split_frames` with ``len(workers)`` pieces).  The returned
    segments preserve original frame positions and keep each score slice with
    its owning worker.
    """
    spec = _coerce_recording(recording)
    rows = tuple(tuple(float(v) for v in row) for row in scores)
    if len(rows) != spec.frames:
        raise CtcError("scores have %d frames but recording %r declares %d valid frames"
                       % (len(rows), spec.id, spec.frames))
    worker_tuple = tuple(workers)
    if not worker_tuple:
        raise CtcError("at least one worker is required")
    if len(set(worker_tuple)) != len(worker_tuple):
        raise CtcError("each worker may hold at most one segment of a recording; "
                       "worker assignment must be distinct per range")
    if ranges is None:
        ranges = split_frames(spec.frames, len(worker_tuple))
    ranges = tuple(ranges)
    if len(ranges) != len(worker_tuple):
        raise CtcError("got %d ranges for %d workers" % (len(ranges), len(worker_tuple)))
    expected_start = 0
    for frame_range in ranges:
        if frame_range.start != expected_start or frame_range.stop <= frame_range.start:
            raise CtcError("ranges must form an ordered contiguous partition starting at 0")
        expected_start = frame_range.stop
    if expected_start != spec.frames:
        raise CtcError("ranges must cover exactly %d frames, ending at %d" % (spec.frames, expected_start))
    return tuple(
        Segment(spec.id, worker, frame_range.start, frame_range.stop,
                rows[frame_range.start:frame_range.stop])
        for frame_range, worker in zip(ranges, worker_tuple)
    )


@dataclass(frozen=True, slots=True)
class RoundProblem:
    """A locatable validation failure inside a CTC round."""

    code: str
    recording: RecordingId | None = None
    worker: WorkerId | None = None
    detail: str = ""


@dataclass(frozen=True, slots=True)
class BoundaryMessage:
    """One simulated wire message of the segmented CTC protocol.

    Boundary/control payloads are DP summaries only; they never contain raw
    scores or per-frame gradients.  ``width`` is the payload element count and
    ``size_bytes`` uses the configured :class:`~reducecompass.wire.Wire`
    accounting (header plus one float64 entry per element).
    """

    recording: RecordingId
    direction: str
    sender: WorkerId | str
    receiver: WorkerId | str
    anchor: int | None
    width: int
    values: tuple[float, ...]
    size_bytes: int


@dataclass(frozen=True, slots=True)
class CtcTrace:
    """Ordered protocol messages and their traffic accounting."""

    messages: tuple[BoundaryMessage, ...] = ()
    wire: Wire = field(default_factory=Wire)

    @property
    def bytes_on_wire(self):
        return sum(message.size_bytes for message in self.messages)

    @property
    def payload_floats(self):
        return sum(message.width for message in self.messages)

    @property
    def boundary_messages(self):
        return tuple(m for m in self.messages if m.direction in (DIRECTION_FORWARD, DIRECTION_BACKWARD))

    def of(self, recording=None, direction=None, participant=None):
        result = self.messages
        if recording is not None:
            result = tuple(m for m in result if m.recording == recording)
        if direction is not None:
            result = tuple(m for m in result if m.direction == direction)
        if participant is not None:
            result = tuple(m for m in result if m.sender == participant or m.receiver == participant)
        return result


@dataclass(frozen=True, slots=True)
class CtcPublication:
    """The published result of a complete, valid CTC round.

    ``loss`` is the batch loss with equal weight ``1/B`` per recording.
    ``gradients[worker][(recording_id, frame)]`` is the gradient of that batch
    loss with respect to the raw scores held by ``worker`` at the given
    original frame position (already scaled by ``1/B``).
    ``recording_gradients[recording][frame]`` is the unscaled gradient of the
    individual recording's CTC NLL.
    """

    revision: int
    loss: float
    batch_size: int
    recording_losses: Mapping[RecordingId, float]
    gradients: Mapping[WorkerId, Mapping[tuple[RecordingId, int], tuple[float, ...]]]
    recording_gradients: Mapping[RecordingId, Mapping[int, tuple[float, ...]]]
    trace: CtcTrace
    workers: tuple[WorkerId, ...]
    recordings: tuple[RecordingId, ...]

    @property
    def communication_bytes(self):
        return self.trace.bytes_on_wire

    @property
    def message_count(self):
        return len(self.trace.messages)

    def for_worker(self, worker):
        return dict(self.gradients.get(worker, {}))

    def gradient(self, worker, recording, frame):
        return self.gradients[worker][(recording, frame)]

    def communication_summary(self):
        raw_score_floats = 0
        for recording_id in self.recordings:
            frames = self.recording_gradients[recording_id]
            raw_score_floats += sum(len(row) for row in frames.values())
        return {
            "recordings": len(self.recordings),
            "workers": len(self.workers),
            "messages": self.message_count,
            "payload_floats": self.trace.payload_floats,
            "wire_bytes": self.communication_bytes,
            "raw_score_floats": raw_score_floats,
            "boundary_widths": sorted({m.width for m in self.trace.boundary_messages}),
        }


def _coerce_recording(spec):
    if isinstance(spec, Recording):
        return spec
    if isinstance(spec, Mapping):
        return Recording(**dict(spec))
    if isinstance(spec, (tuple, list)):
        return Recording(*tuple(spec))
    raise CtcError("recording specs must be Recording instances, mappings or tuples")


def _message(wire, recording, direction, sender, receiver, anchor, values):
    payload = tuple(float(value) for value in values)
    width = len(payload)
    return BoundaryMessage(
        recording=recording,
        direction=direction,
        sender=sender,
        receiver=receiver,
        anchor=anchor,
        width=width,
        values=payload,
        size_bytes=wire.header_bytes + wire.entry_bytes * width,
    )


def _tiling_problems(recording_id, spec, segments):
    """Validate that segments tile ``[0, spec.frames)`` exactly once."""
    problems = []
    ordered = sorted(segments, key=lambda segment: (segment.start, segment.end, str(segment.worker)))
    if not ordered:
        problems.append(RoundProblem("missing_recording", recording_id, None, "no segment submitted"))
        return problems
    if ordered[0].start != 0:
        problems.append(
            RoundProblem("missing_head", recording_id, ordered[0].worker,
                         "first segment starts at frame %d but valid frames begin at 0" % ordered[0].start)
        )
    cursor = 0
    for segment in ordered:
        if segment.end > spec.frames:
            problems.append(
                RoundProblem("frame_out_of_range", recording_id, segment.worker,
                             "segment [%d,%d) exceeds valid frame total %d" % (segment.start, segment.end, spec.frames))
            )
        if segment.start < cursor:
            problems.append(
                RoundProblem("overlapping_segments", recording_id, segment.worker,
                             "segment [%d,%d) overlaps coverage already reaching frame %d"
                             % (segment.start, segment.end, cursor))
            )
        elif segment.start > cursor:
            problems.append(
                RoundProblem("coverage_gap", recording_id, segment.worker,
                             "no segment covers frames [%d,%d)" % (cursor, segment.start))
            )
        if segment.end > cursor:
            cursor = segment.end
    if cursor < spec.frames:
        problems.append(
            RoundProblem("missing_tail", recording_id, None,
                         "coverage ends at frame %d but recording has %d valid frames" % (cursor, spec.frames))
        )
    return problems


def _assemble(recordings, segments, allow_empty_transcript):
    specs = [_coerce_recording(spec) for spec in recordings]
    spec_map = {}
    for spec in specs:
        if spec.id in spec_map:
            raise CtcError("duplicate recording id: %r" % (spec.id,))
        spec_map[spec.id] = spec

    identity = {}
    for segment in segments:
        if not isinstance(segment, Segment):
            raise CtcError("CTC round inputs must be Segment instances")
        key = (segment.recording, segment.worker, segment.start, segment.end)
        previous = identity.get(key)
        if previous is None:
            identity[key] = segment
        elif previous != segment:
            raise CtcRoundRejected((
                RoundProblem("conflicting_segment", segment.recording, segment.worker,
                             "same (recording, worker, range) carries different scores"),
            ))
    unique_segments = tuple(identity.values())

    problems = []
    by_recording = {recording_id: [] for recording_id in spec_map}
    for segment in unique_segments:
        if segment.recording not in spec_map:
            problems.append(RoundProblem(
                "unknown_recording", segment.recording, segment.worker,
                "segment references a recording absent from the batch spec",
            ))
            continue
        by_recording[segment.recording].append(segment)

    assembled = {}
    for recording_id, spec in spec_map.items():
        segments_of_recording = by_recording[recording_id]
        if not spec.transcript and not allow_empty_transcript:
            problems.append(RoundProblem(
                "empty_transcript", recording_id, None,
                "a sentence recording needs a non-empty transcription",
            ))
        if segments_of_recording:
            workers_seen = {}
            for segment in segments_of_recording:
                if segment.worker in workers_seen:
                    problems.append(RoundProblem(
                        "worker_multiple_segments", recording_id, segment.worker,
                        "a worker may hold at most one contiguous segment of a recording",
                    ))
                workers_seen[segment.worker] = segment
            widths = {segment.width for segment in segments_of_recording}
            if len(widths) > 1:
                problems.append(RoundProblem(
                    "inconsistent_class_width", recording_id, None,
                    "segment score widths %s differ" % sorted(widths),
                ))
            classes = spec.classes if spec.classes is not None else next(iter(widths))
            if spec.classes is not None and widths != {spec.classes}:
                problems.append(RoundProblem(
                    "class_width_mismatch", recording_id, None,
                    "recording declares %d classes but segments have widths %s" % (spec.classes, sorted(widths)),
                ))
            try:
                CtcGraph(spec.transcript, classes, spec.blank)
            except CtcError as error:
                problems.append(RoundProblem("invalid_transcript", recording_id, None, str(error)))
        else:
            classes = spec.classes
        problems.extend(_tiling_problems(recording_id, spec, segments_of_recording))
        ordered_segments = tuple(sorted(
            segments_of_recording, key=lambda segment: (segment.start, segment.end, str(segment.worker))))
        resolved_classes = classes if classes is not None else (
            segments_of_recording[0].width if segments_of_recording else None)
        assembled[recording_id] = (spec, ordered_segments, resolved_classes)

    if problems:
        raise CtcRoundRejected(problems)
    if any(value[2] is None for value in assembled.values()):
        raise CtcRoundRejected((RoundProblem("missing_recording", None, None, "batch has a recording without segments"),))
    return tuple(assembled[recording_id] for recording_id in spec_map)


def run_ctc_batch(recordings, segments, *, wire=None, revision=0, allow_empty_transcript=False):
    """Run one segmented CTC round and publish :class:`CtcPublication`.

    ``recordings`` is an iterable of :class:`Recording` specs (or mappings /
    tuples).  ``segments`` is an iterable of :class:`Segment` fragments carrying
    the raw scores at their owning workers.  Any invalid whole-sentence input
    raises :class:`CtcRoundRejected`; nothing is published.
    """
    if wire is None:
        wire = Wire()
    if not isinstance(wire, Wire):
        raise CtcError("wire must be a reducecompass.wire.Wire instance")
    assembly = _assemble(recordings, segments, allow_empty_transcript)
    if not assembly:
        raise CtcRoundRejected((RoundProblem("empty_batch", None, None, "a CTC batch needs at least one recording"),))

    messages = []
    recording_losses = {}
    recording_gradients = {}
    worker_gradients = {}
    all_workers = set()
    batch_size = len(assembly)

    for spec, ordered_segments, classes in assembly:
        rid = spec.id
        all_workers.update(segment.worker for segment in ordered_segments)
        graph = CtcGraph(spec.transcript, classes, spec.blank)
        log_prob_rows = tuple(
            tuple(graph.log_probs(row) for row in segment.scores)
            for segment in ordered_segments
        )

        # Forward boundary wave: segment k receives alpha at frame start-1.
        forward_rows = []
        boundary = None
        for index, segment in enumerate(ordered_segments):
            if index == 0:
                rows = graph.forward_segment(log_prob_rows[index], initial=True)
            else:
                previous_segment = ordered_segments[index - 1]
                messages.append(_message(
                    wire, rid, DIRECTION_FORWARD,
                    previous_segment.worker, segment.worker,
                    previous_segment.end - 1, boundary,
                ))
                rows = graph.forward_segment(log_prob_rows[index], boundary=boundary)
            forward_rows.append(rows)
            boundary = rows[-1]

        likelihood = graph.log_likelihood(boundary)
        if likelihood == NEG_INF:
            minimum = minimum_valid_frames(spec.transcript)
            raise CtcRoundRejected((RoundProblem(
                "infeasible_transcript", rid, None,
                "transcript %r requires at least %d valid frames but recording has %d"
                % (spec.transcript, minimum, spec.frames),
            ),))

        last_segment = ordered_segments[-1]
        messages.append(_message(
            wire, rid, DIRECTION_CONTROL,
            last_segment.worker, COORDINATOR, spec.frames - 1, (likelihood,),
        ))

        # Backward boundary wave: segment k receives beta at frame end.
        backward_rows = [None] * len(ordered_segments)
        backward_boundary = None
        for index in range(len(ordered_segments) - 1, -1, -1):
            segment = ordered_segments[index]
            if index == len(ordered_segments) - 1:
                rows = graph.backward_segment(log_prob_rows[index], terminal=True)
            else:
                next_segment = ordered_segments[index + 1]
                messages.append(_message(
                    wire, rid, DIRECTION_BACKWARD,
                    next_segment.worker, segment.worker,
                    next_segment.start, backward_boundary,
                ))
                rows = graph.backward_segment(log_prob_rows[index], boundary=backward_boundary)
            backward_rows[index] = rows
            backward_boundary = rows[0]

        # The coordinator distributes the global log-likelihood so each owner
        # can normalize its local posterior and emit its own frame gradients.
        for segment in ordered_segments:
            messages.append(_message(
                wire, rid, DIRECTION_CONTROL,
                COORDINATOR, segment.worker, segment.start, (likelihood,),
            ))

        loss = -likelihood
        recording_losses[rid] = loss
        per_recording_gradients = {}
        for index, segment in enumerate(ordered_segments):
            gradients = graph.gradients(
                forward_rows[index], backward_rows[index],
                log_prob_rows[index], likelihood,
            )
            bundle = worker_gradients.setdefault(segment.worker, {})
            for offset, frame in enumerate(range(segment.start, segment.end)):
                row = gradients[offset]
                per_recording_gradients[frame] = row
                bundle[(rid, frame)] = tuple(value / batch_size for value in row)
        recording_gradients[rid] = per_recording_gradients

    workers = tuple(sorted(all_workers, key=lambda worker: str(worker)))
    trace = CtcTrace(tuple(messages), wire)
    return CtcPublication(
        revision=0,
        loss=sum(recording_losses.values()) / batch_size,
        batch_size=batch_size,
        recording_losses=recording_losses,
        gradients=worker_gradients,
        recording_gradients=recording_gradients,
        trace=trace,
        workers=workers,
        recordings=tuple(spec.id for spec, _, _ in assembly),
    )


class CtcRound:
    """Stateful round: accept segment submissions in any order and publish once.

    Mirrors :class:`reducecompass.rounds.Rounds` semantics for the CTC setting:
    submissions are keyed by ``(recording, worker, start, end)``; identical
    retries are idempotent and conflicting payloads are rejected immediately;
    :meth:`publish` refuses to publish unless every recording forms a complete
    valid whole-sentence input.  A rejected publish leaves the round open and
    keeps the previous publication (``latest``).
    """

    def __init__(self, recordings=(), *, wire=None, revision=0, allow_empty_transcript=False):
        if type(revision) is not int or isinstance(revision, bool) or revision < 0:
            raise CtcError("initial revision must be a nonnegative integer")
        self._wire = wire if wire is not None else Wire()
        self._allow_empty = allow_empty_transcript
        self._specs = {}
        for spec in recordings:
            self.add_recording(spec)
        self._pending = {}
        self._revision = revision
        self._latest = None

    @property
    def revision(self):
        return self._revision

    @property
    def latest(self):
        return self._latest

    @property
    def recordings(self):
        return tuple(self._specs.values())

    @property
    def missing(self):
        """Recording ids whose submitted segments do not tile their frame range."""
        result = []
        for recording_id, spec in self._specs.items():
            segments = [segment for segment in self._pending.values() if segment.recording == recording_id]
            if _tiling_problems(recording_id, spec, segments):
                result.append(recording_id)
        return tuple(result)

    def add_recording(self, spec):
        recording = _coerce_recording(spec)
        if recording.id in self._specs:
            raise CtcError("recording id already registered: %r" % (recording.id,))
        self._specs[recording.id] = recording
        return recording

    def submit(self, segment):
        if not isinstance(segment, Segment):
            raise CtcError("CtcRound.submit expects a Segment")
        if segment.recording not in self._specs:
            raise CtcError("segment references unregistered recording %r" % (segment.recording,))
        key = (segment.recording, segment.worker, segment.start, segment.end)
        previous = self._pending.get(key)
        if previous is not None:
            if previous != segment:
                raise CtcError(
                    "conflicting segment submission for %r/%s [%d,%d): first payload differs"
                    % (segment.recording, segment.worker, segment.start, segment.end),
                )
            return segment
        self._pending[key] = segment
        return segment

    def publish(self):
        publication = run_ctc_batch(
            self._specs.values(),
            self._pending.values(),
            wire=self._wire,
            revision=self._revision,
            allow_empty_transcript=self._allow_empty,
        )
        self._latest = publication
        self._revision += 1
        self._pending.clear()
        return publication


# Descriptive aliases for the functional entry point.  These live in
# ctc_round so that importing them from the package root never shadows the
# ``reducecompass.distributed_ctc`` submodule of the same descriptive name.
segmented_ctc = run_ctc_batch
segment_ctc = run_ctc_batch
ctc_batch = run_ctc_batch
run_segmented_ctc = run_ctc_batch
