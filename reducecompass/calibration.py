"""Interval-label grade calibration and end-group out-of-fold probabilities.

复核标签可能只给出一个等级区间 ``[low, high]`` 而不是确切等级。本模块把
区间标签翻译成每个等级门槛上的可判定 0/1 投票：

* 区间整体高于门槛（``low >= k``）：确定达到门槛，目标为 1；
* 区间整体低于门槛（``high < k``）：确定未达到门槛，目标为 0；
* 门槛落在区间内部（``low < k <= high``）：该门槛不可判定，不计分。

对每个评分档 ``b`` 与门槛 ``k``，拟合量为门槛概率 ``p[b, k]``，目标函数为
加权概率平方误差加上按给定正权重对先验概率的平方偏差：

.. math::

    \\sum_i w_i (p_{b,k} - y_{i,k})^2
    + \\lambda_{b,k} (p_{b,k} - \\pi_k)^2

约束为评分越高、达到同一门槛的概率不得越低，即每个门槛上跨评分档单调不减。
该问题按门槛分解后是带二次锚点的加权保序回归，用加权 PAVA 求精确解。

折划分以工作端（rank/end）为单位：某条记录的折外拟合排除所有与它同折的
端。部署曲线使用全批数据；折外概率使用对应折之外的端。

分布式路径只在端之间交换定宽充分统计量（每折一个 ``B*T`` 的质量与正例块，
``T = grades - 1``），因此评分档、等级、折数、端数固定时通信标量数不随
样本数增长。聚合复用既有环形/加倍/树形集合归约引擎与链路记账。
"""

from bisect import bisect_right
from dataclasses import dataclass, field, replace
from math import fsum, isclose, isfinite
from typing import Any, Sequence

from .packet import Packet
from .plan import plan_for
from .simulation import simulate
from .topology import Topology
from .transfer import transfer_phase
from .wire import Wire

__all__ = [
    "CalibrationConfig",
    "CalibrationConsistencyError",
    "CalibrationCurve",
    "CalibrationEnd",
    "CalibrationRecord",
    "CalibrationResult",
    "CommunicationReport",
    "ConsistencyReport",
    "LabelInterval",
    "RecordProbability",
    "accumulate_summary",
    "add_summary",
    "assign_score_bins",
    "centralized_calibration",
    "compare_calibration_results",
    "federated_calibration",
    "fit_curve",
    "grade_probabilities_from_thresholds",
    "grade_distribution_check",
    "payload_width",
    "publish_calibration",
    "resolve_prior",
    "threshold_decisions",
]


class CalibrationError(ValueError):
    """校准配置、输入或发布过程不满足约束。"""


class CalibrationConsistencyError(CalibrationError):
    """联邦聚合结果与同一折划分下的集中拟合超出容差。"""


def _finite_nonnegative(value: Any, name: str) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite number") from exc
    if not isfinite(result) or result < 0:
        raise ValueError(f"{name} must be finite and nonnegative")
    return result


def _positive_number(value: Any, name: str) -> float:
    result = _finite_nonnegative(value, name)
    if result <= 0:
        raise ValueError(f"{name} must be strictly positive")
    return result


@dataclass(frozen=True, slots=True)
class LabelInterval:
    """Inclusive ordered grade interval ``[low, high]`` (0-based grades)."""

    low: int
    high: int

    def __post_init__(self):
        if type(self.low) is not int or type(self.high) is not int:
            raise TypeError("label interval endpoints must be integers")
        if self.low < 0 or self.high < self.low:
            raise ValueError("label interval must satisfy 0 <= low <= high")

    @classmethod
    def exact(cls, grade: int) -> "LabelInterval":
        if type(grade) is not int or grade < 0:
            raise ValueError("exact grade must be a nonnegative integer")
        return cls(grade, grade)

    def as_pair(self) -> tuple[int, int]:
        return (self.low, self.high)


def normalize_interval(label: Any, grades: int) -> LabelInterval:
    """Normalize an int / pair / :class:`LabelInterval` label."""
    if isinstance(label, LabelInterval):
        interval = label
    elif isinstance(label, int) and not isinstance(label, bool):
        interval = LabelInterval(label, label)
    elif isinstance(label, (tuple, list)) and len(label) == 2:
        low, high = label
        if type(low) is not int or type(high) is not int or isinstance(low, bool) or isinstance(high, bool):
            raise TypeError("interval label endpoints must be integers")
        interval = LabelInterval(low, high)
    else:
        raise TypeError("label must be an integer grade, a (low, high) pair or LabelInterval")
    if interval.high >= grades:
        raise ValueError(f"label interval {interval.as_pair()} is outside {grades} grades")
    return interval


def threshold_decisions(label: Any, grades: int) -> tuple[tuple[int, float], ...]:
    """Return ``(threshold_grade k, target)`` votes that the label can decide.

    ``k`` runs over the adjacent-grade boundaries ``1 .. grades-1``; target
    ``1.0`` means the record certainly reaches grade ``k``, ``0.0`` means it
    certainly does not.  Boundaries cut by an interval are omitted.
    """
    interval = normalize_interval(label, grades)
    decisions = []
    for k in range(1, grades):
        if interval.low >= k:
            decisions.append((k, 1.0))
        elif interval.high < k:
            decisions.append((k, 0.0))
    return tuple(decisions)


@dataclass(frozen=True, slots=True)
class CalibrationRecord:
    """One review record located in exactly one score bin."""

    bin: int
    label: Any
    weight: float = 1.0
    score: float | None = None

    def __post_init__(self):
        if type(self.bin) is not int or self.bin < 0:
            raise ValueError("record bin must be a nonnegative integer")
        weight = _finite_nonnegative(self.weight, "record weight")
        object.__setattr__(self, "weight", weight)
        if self.score is not None:
            try:
                score = float(self.score)
            except (TypeError, ValueError) as exc:
                raise ValueError("record score must be a finite number") from exc
            if not isfinite(score):
                raise ValueError("record score must be finite")
            object.__setattr__(self, "score", score)


@dataclass(frozen=True, slots=True)
class CalibrationEnd:
    """A working end (rank/worker) that keeps its own records locally."""

    end: int
    fold: int
    records: tuple[CalibrationRecord, ...]

    def __post_init__(self):
        if type(self.end) is not int or self.end < 0:
            raise ValueError("end id must be a nonnegative integer")
        if type(self.fold) is not int or self.fold < 0:
            raise ValueError("end fold must be a nonnegative integer")
        records = tuple(self.records)
        if not all(isinstance(record, CalibrationRecord) for record in records):
            raise TypeError("end records must be CalibrationRecord instances")
        object.__setattr__(self, "records", records)

    @property
    def record_count(self) -> int:
        return len(self.records)


@dataclass(frozen=True, slots=True)
class Summary:
    """Fixed-size sufficient statistics ``[bin][threshold]``.

    ``mass`` is the summed record weight of decidable votes; ``positive`` is
    the summed weight of votes whose threshold target is one.
    """

    mass: tuple[tuple[float, ...], ...]
    positive: tuple[tuple[float, ...], ...]

    def __post_init__(self):
        mass = tuple(tuple(float(value) for value in row) for row in self.mass)
        positive = tuple(tuple(float(value) for value in row) for row in self.positive)
        if not mass or not positive or len(mass) != len(positive):
            raise ValueError("summary must cover at least one bin")
        width = len(mass[0])
        if width < 1 or any(len(row) != width for row in mass) or any(len(row) != width for row in positive):
            raise ValueError("summary rows must have identical positive width")
        if not all(isfinite(value) for row in mass for value in row) or not all(
            isfinite(value) for row in positive for value in row
        ):
            raise ValueError("summary statistics must be finite")
        object.__setattr__(self, "mass", mass)
        object.__setattr__(self, "positive", positive)

    @property
    def bins(self) -> int:
        return len(self.mass)

    @property
    def thresholds(self) -> int:
        return len(self.mass[0])


def empty_summary(bins: int, thresholds: int) -> Summary:
    if type(bins) is not int or bins < 1 or type(thresholds) is not int or thresholds < 1:
        raise ValueError("summary dimensions must be positive integers")
    zero_row = (0.0,) * thresholds
    return Summary((zero_row,) * bins, (zero_row,) * bins)


def accumulate_summary(records: Sequence[CalibrationRecord], bins: int, grades: int) -> Summary:
    """Accumulate threshold-wise weighted sufficient statistics from records."""
    if type(bins) is not int or bins < 1:
        raise ValueError("bins must be a positive integer")
    if type(grades) is not int or grades < 2:
        raise ValueError("grades must be an integer with at least two levels")
    thresholds = grades - 1
    mass = [[0.0] * thresholds for _ in range(bins)]
    positive = [[0.0] * thresholds for _ in range(bins)]
    for position, record in enumerate(records):
        if not isinstance(record, CalibrationRecord):
            raise TypeError("accumulate_summary expects CalibrationRecord instances")
        if record.bin >= bins:
            raise ValueError(f"record {position} bin {record.bin} is outside {bins} score bins")
        for k, target in threshold_decisions(record.label, grades):
            t = k - 1
            mass[record.bin][t] += record.weight
            positive[record.bin][t] += record.weight * target
    return Summary(tuple(tuple(row) for row in mass), tuple(tuple(row) for row in positive))


def add_summary(left: Summary, right: Summary) -> Summary:
    if left.bins != right.bins or left.thresholds != right.thresholds:
        raise ValueError("cannot add summaries with different bin/threshold dimensions")
    return Summary(
        tuple(tuple(a + b for a, b in zip(left_row, right_row, strict=True))
              for left_row, right_row in zip(left.mass, right.mass, strict=True)),
        tuple(tuple(a + b for a, b in zip(left_row, right_row, strict=True))
              for left_row, right_row in zip(left.positive, right.positive, strict=True)),
    )


def normalize_prior_weights(spec: Any, bins: int, thresholds: int) -> tuple[tuple[float, ...], ...]:
    """Normalize the positive prior weight to a ``[bin][threshold]`` matrix.

    Accepted forms: one positive scalar (broadcast), a length-``thresholds``
    vector (per threshold), a nested ``bins x thresholds`` matrix, or a flat
    ``bins * thresholds`` vector.
    """
    if isinstance(spec, (int, float)) and not isinstance(spec, bool):
        weight = _positive_number(spec, "prior_weight")
        return tuple((weight,) * thresholds for _ in range(bins))
    if isinstance(spec, Sequence) and not isinstance(spec, (str, bytes, bytearray)):
        raw = tuple(spec)
        if raw and all(isinstance(row, Sequence) and not isinstance(row, (str, bytes, bytearray)) for row in raw):
            matrix = tuple(tuple(float(value) for value in row) for row in raw)
            if len(matrix) != bins or any(len(row) != thresholds for row in matrix):
                raise ValueError("prior_weight matrix must have shape bins x thresholds")
        else:
            flat = tuple(float(value) for value in raw)
            if len(flat) == bins * thresholds:
                matrix = tuple(flat[b * thresholds:(b + 1) * thresholds] for b in range(bins))
            elif len(flat) == thresholds:
                matrix = tuple(flat for _ in range(bins))
            else:
                raise ValueError(
                    f"prior_weight must be scalar, length {thresholds}, or length {bins * thresholds}"
                )
        for b, row in enumerate(matrix):
            for t, value in enumerate(row):
                if not isfinite(value) or value <= 0:
                    raise ValueError(f"prior_weight[{b}, {t}] must be strictly positive")
        return matrix
    raise TypeError("prior_weight must be a positive number or a sequence of positive numbers")


@dataclass(frozen=True, slots=True)
class CalibrationConfig:
    """Fixed calibration shape and fitting options.

    ``prior`` is either ``None`` (pooled empirical threshold prior computed
    from the fitted statistics), a scalar threshold prior, a length
    ``grades - 1`` threshold-prior vector, or a length ``grades`` grade
    probability vector (must sum to one).
    """

    bins: int
    grades: int
    folds: int
    prior: Any = None
    prior_weight: Any = 1.0
    algorithm: str = "ring"
    atol: float = 1e-10
    rtol: float = 1e-10
    prior_weights: tuple[tuple[float, ...], ...] = field(init=False, repr=False)

    def __post_init__(self):
        if type(self.bins) is not int or self.bins < 1:
            raise ValueError("bins must be a positive integer")
        if type(self.grades) is not int or self.grades < 2:
            raise ValueError("grades must be an integer >= 2")
        if type(self.folds) is not int or self.folds < 1:
            raise ValueError("folds must be a positive integer")
        if self.algorithm not in ("ring", "doubling", "tree"):
            raise ValueError("algorithm must be 'ring', 'doubling' or 'tree'")
        if not isfinite(self.atol) or self.atol < 0 or not isfinite(self.rtol) or self.rtol < 0:
            raise ValueError("tolerances must be finite and nonnegative")
        object.__setattr__(
            self,
            "prior_weights",
            normalize_prior_weights(self.prior_weight, self.bins, self.grades - 1),
        )

    @property
    def thresholds(self) -> int:
        return self.grades - 1

    @property
    def payload_width(self) -> int:
        return payload_width(self)


def payload_width(config: CalibrationConfig) -> int:
    """Flat scalar width of one end's fold-block summary (mass + positive)."""
    return 2 * config.folds * config.bins * (config.grades - 1)


def resolve_prior(config: CalibrationConfig, summary: Summary) -> tuple[float, ...]:
    """Resolve the threshold prior ``pi[k] = P(Y >= k)`` for one fit."""
    grades = config.grades
    thresholds = grades - 1
    if config.prior is None:
        prior = []
        for t in range(thresholds):
            numerator = fsum(summary.positive[b][t] for b in range(config.bins))
            denominator = fsum(summary.mass[b][t] for b in range(config.bins))
            if denominator > 0:
                prior.append(numerator / denominator)
            else:
                # Uniform grade distribution tail as the zero-information fallback.
                prior.append((grades - 1 - t) / grades)
        return tuple(prior)
    if isinstance(config.prior, (int, float)) and not isinstance(config.prior, bool):
        value = float(config.prior)
        if not isfinite(value) or not 0.0 <= value <= 1.0:
            raise ValueError("scalar prior probability must lie in [0, 1]")
        return (value,) * thresholds
    sequence = tuple(config.prior)
    if len(sequence) == grades:
        grade_prior = tuple(float(value) for value in sequence)
        if any(not isfinite(value) or value < 0 for value in grade_prior):
            raise ValueError("grade prior probabilities must be finite and nonnegative")
        if not isclose(fsum(grade_prior), 1.0, abs_tol=1e-9, rel_tol=0.0):
            raise ValueError("grade prior vector must sum to one")
        return tuple(fsum(grade_prior[k:]) for k in range(1, grades))
    if len(sequence) == thresholds:
        threshold_prior = tuple(float(value) for value in sequence)
        if any(not isfinite(value) or not 0.0 <= value <= 1.0 for value in threshold_prior):
            raise ValueError("threshold prior probabilities must lie in [0, 1]")
        return threshold_prior
    raise ValueError(
        f"prior must be None, a scalar, a length {thresholds} threshold vector "
        f"or a length {grades} grade vector"
    )


def grade_probabilities_from_thresholds(
    threshold_probabilities: Sequence[Sequence[float]], grades: int
) -> tuple[tuple[float, ...], ...]:
    """Convert survival probabilities ``P(Y >= k)`` into full grade masses."""
    if grades < 2:
        raise ValueError("grades must be >= 2")
    thresholds = grades - 1
    result = []
    for row in threshold_probabilities:
        values = tuple(float(value) for value in row)
        if len(values) != thresholds:
            raise ValueError(f"expected {thresholds} threshold probabilities, got {len(values)}")
        grade_probs = [1.0 - values[0]]
        for grade in range(1, grades - 1):
            grade_probs.append(values[grade - 1] - values[grade])
        grade_probs.append(values[-1])
        result.append(tuple(grade_probs))
    return tuple(result)


def assign_score_bins(scores: Sequence[float], edges: Sequence[float]) -> tuple[int, ...]:
    """Assign raw model scores to ``len(edges) + 1`` ordered score bins.

    ``edges`` are strictly increasing cut points.  With cuts ``e0 < e1 < ...``
    bin ``0`` holds ``score < e0``, bin ``b`` holds ``e[b-1] <= score < e[b]``
    (equality belongs to the upper bin), and the last bin holds
    ``score >= e[-1]``.
    """
    edge_tuple = tuple(float(edge) for edge in edges)
    if not edge_tuple or any(not isfinite(edge) for edge in edge_tuple):
        raise ValueError("score bin edges must be finite and non-empty")
    if any(left >= right for left, right in zip(edge_tuple, edge_tuple[1:])):
        raise ValueError("score bin edges must be strictly increasing")
    result = []
    for score in scores:
        value = float(score)
        if not isfinite(value):
            raise ValueError("scores must be finite")
        result.append(bisect_right(edge_tuple, value))
    return tuple(result)


@dataclass(frozen=True, slots=True)
class CalibrationCurve:
    """Fitted threshold curve and the derived complete grade distribution."""

    bins: int
    grades: int
    prior: tuple[float, ...]
    prior_weights: tuple[tuple[float, ...], ...]
    threshold_probabilities: tuple[tuple[float, ...], ...]
    grade_probabilities: tuple[tuple[float, ...], ...]
    pava_blocks: tuple[int, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "prior": list(self.prior),
            "pava_blocks": list(self.pava_blocks),
            "threshold_probabilities": [list(row) for row in self.threshold_probabilities],
            "grade_probabilities": [list(row) for row in self.grade_probabilities],
        }


def grade_distribution_check(curve: CalibrationCurve) -> dict[str, float | bool]:
    """Report whether every bin carries a valid complete grade distribution."""
    minimum = min(min(row) for row in curve.grade_probabilities)
    max_sum_error = max(abs(sum(row) - 1.0) for row in curve.grade_probabilities)
    return {
        "minimum_grade_probability": minimum,
        "maximum_sum_error": max_sum_error,
        "valid": minimum >= -1e-12 and max_sum_error <= 1e-12,
    }


def fit_curve(summary: Summary, config: CalibrationConfig) -> CalibrationCurve:
    """Minimize the weighted squared-error criterion under cross-bin isotonicity.

    For each threshold the cell objective is a quadratic
    ``W[b,t] * (p - mu[b,t])**2`` with ``W = mass + prior_weight`` and
    numerator ``N = positive + prior_weight * prior``.  Weighted PAVA pools
    adjacent bins whenever their unconstrained block means decrease.
    """
    if summary.bins != config.bins or summary.thresholds != config.thresholds:
        raise ValueError("summary dimensions do not match CalibrationConfig")
    prior = resolve_prior(config, summary)
    weights = config.prior_weights
    fitted = [[0.0] * config.thresholds for _ in range(config.bins)]
    block_counts = []
    for t in range(config.thresholds):
        # Each block is [total quadratic curvature, total numerator, cell count].
        blocks: list[list[float | int]] = []
        for b in range(config.bins):
            curvature = summary.mass[b][t] + weights[b][t]
            numerator = summary.positive[b][t] + weights[b][t] * prior[t]
            blocks.append([curvature, numerator, 1])
            while len(blocks) >= 2:
                left = blocks[-2]
                right = blocks[-1]
                if left[1] / left[0] <= right[1] / right[0]:
                    break
                blocks.pop()
                blocks.pop()
                blocks.append([left[0] + right[0], left[1] + right[1], int(left[2]) + int(right[2])])
        block_counts.append(len(blocks))
        row = []
        for curvature, numerator, size in blocks:
            block_probability = numerator / curvature
            row.extend([block_probability] * int(size))
        if len(row) != config.bins:
            raise RuntimeError("PAVA expansion lost a bin")
        for b in range(config.bins):
            fitted[b][t] = row[b]
    grade_probabilities = grade_probabilities_from_thresholds(fitted, config.grades)
    return CalibrationCurve(
        bins=config.bins,
        grades=config.grades,
        prior=prior,
        prior_weights=weights,
        threshold_probabilities=tuple(tuple(row) for row in fitted),
        grade_probabilities=grade_probabilities,
        pava_blocks=tuple(block_counts),
    )


@dataclass(frozen=True, slots=True)
class RecordProbability:
    """Out-of-fold complete grade probabilities for one record."""

    record_id: int
    end: int
    fold: int
    record_index: int
    bin: int
    score: float | None
    threshold_probabilities: tuple[float, ...]
    grade_probabilities: tuple[float, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "record_id": self.record_id,
            "end": self.end,
            "fold": self.fold,
            "record_index": self.record_index,
            "bin": self.bin,
            "score": self.score,
            "threshold_probabilities": list(self.threshold_probabilities),
            "grade_probabilities": list(self.grade_probabilities),
        }


@dataclass(frozen=True, slots=True)
class CommunicationReport:
    """Fixed-size traffic accounting for one calibration collective."""

    ends: int
    folds: int
    bins: int
    grades: int
    algorithm: str
    payload_width: int
    phases: int
    ticks: int
    bytes_on_links: int
    wire_header_bytes: int
    wire_entry_bytes: int
    collective_max_error: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "ends": self.ends,
            "folds": self.folds,
            "bins": self.bins,
            "grades": self.grades,
            "algorithm": self.algorithm,
            "payload_width": self.payload_width,
            "phases": self.phases,
            "ticks": self.ticks,
            "bytes_on_links": self.bytes_on_links,
            "wire_header_bytes": self.wire_header_bytes,
            "wire_entry_bytes": self.wire_entry_bytes,
            "collective_max_error": self.collective_max_error,
        }


@dataclass(frozen=True, slots=True)
class ConsistencyReport:
    """Comparison of the federated publication against centralized fitting."""

    max_absolute_error: float
    compared_values: int
    within_tolerance: bool
    atol: float
    rtol: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "max_absolute_error": self.max_absolute_error,
            "compared_values": self.compared_values,
            "within_tolerance": self.within_tolerance,
            "atol": self.atol,
            "rtol": self.rtol,
        }


@dataclass(frozen=True, slots=True)
class CalibrationResult:
    """Atomic publication carrying the deployment curve and all OOF probabilities."""

    config: CalibrationConfig
    ends: tuple[CalibrationEnd, ...]
    record_count: int
    deployment: CalibrationCurve
    oof_curves: tuple[CalibrationCurve, ...]
    oof_records: tuple[RecordProbability, ...]
    communication: CommunicationReport
    consistency: ConsistencyReport | None
    centralized: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "bins": self.config.bins,
            "grades": self.config.grades,
            "folds": self.config.folds,
            "ends": len(self.ends),
            "records": self.record_count,
            "algorithm": self.config.algorithm,
            "deployment": self.deployment.to_dict(),
            "oof_curves": [
                {"fold": fold, **curve.to_dict()} for fold, curve in enumerate(self.oof_curves)
            ],
            "oof_records": [record.to_dict() for record in self.oof_records],
            "communication": self.communication.to_dict(),
            "consistency": self.consistency.to_dict() if self.consistency is not None else None,
            "centralized": self.centralized,
        }


def validate_ends(ends: Sequence[CalibrationEnd], config: CalibrationConfig) -> tuple[CalibrationEnd, ...]:
    normalized = tuple(ends)
    if not normalized:
        raise CalibrationError("at least one calibration end is required")
    seen = set()
    total_records = 0
    for end in normalized:
        if not isinstance(end, CalibrationEnd):
            raise TypeError("ends must be CalibrationEnd instances")
        if end.end in seen:
            raise CalibrationError(f"duplicate end id {end.end}")
        seen.add(end.end)
        if not 0 <= end.fold < config.folds:
            raise CalibrationError(f"end {end.end} fold {end.fold} outside {config.folds} folds")
        total_records += end.record_count
    if seen != set(range(len(normalized))):
        raise CalibrationError("end ids must be exactly the contiguous ranks 0 .. ends-1")
    if total_records == 0:
        raise CalibrationError("calibration needs at least one record")
    return normalized


def fold_summaries_from_ends(ends: Sequence[CalibrationEnd], config: CalibrationConfig) -> tuple[Summary, ...]:
    """Directly accumulate one summary per fold group (centralized reference)."""
    fold_stats = [empty_summary(config.bins, config.thresholds) for _ in range(config.folds)]
    for end in ends:
        local = accumulate_summary(end.records, config.bins, config.grades)
        fold_stats[end.fold] = add_summary(fold_stats[end.fold], local)
    return tuple(fold_stats)


def _result_from_fold_stats(
    config: CalibrationConfig,
    ends: tuple[CalibrationEnd, ...],
    fold_stats: tuple[Summary, ...],
    communication: CommunicationReport,
    consistency: ConsistencyReport | None,
    centralized: bool,
) -> CalibrationResult:
    total = empty_summary(config.bins, config.thresholds)
    for summary in fold_stats:
        total = add_summary(total, summary)
    deployment = fit_curve(total, config)
    oof_curves = []
    for fold in range(config.folds):
        training = empty_summary(config.bins, config.thresholds)
        for other, summary in enumerate(fold_stats):
            if other != fold:
                training = add_summary(training, summary)
        oof_curves.append(fit_curve(training, config))
    oof_records = []
    record_id = 0
    for end in ends:
        curve = oof_curves[end.fold]
        for index, record in enumerate(end.records):
            oof_records.append(
                RecordProbability(
                    record_id=record_id,
                    end=end.end,
                    fold=end.fold,
                    record_index=index,
                    bin=record.bin,
                    score=record.score,
                    threshold_probabilities=curve.threshold_probabilities[record.bin],
                    grade_probabilities=curve.grade_probabilities[record.bin],
                )
            )
            record_id += 1
    return CalibrationResult(
        config=config,
        ends=ends,
        record_count=record_id,
        deployment=deployment,
        oof_curves=tuple(oof_curves),
        oof_records=tuple(oof_records),
        communication=communication,
        consistency=consistency,
        centralized=centralized,
    )


def _run_sum_collective(
    vectors: Sequence[tuple[float, ...]], topology: Topology, algorithm: str, wire: Wire
) -> tuple[tuple[tuple[float, ...], ...], Any]:
    """Run the library collective engine as a raw fixed-width sum reduction.

    The engine's ``reduce`` entry additionally applies example-weight scaling;
    calibration summaries already are the quantities to sum, so we drive the
    same plan/packet/transfer/trace machinery without that scaling.
    """
    ranks = topology.ranks
    if len(vectors) != ranks:
        raise ValueError("one summary vector is required per topology rank")
    width = len(vectors[0])
    if width == 0 or any(len(vector) != width for vector in vectors):
        raise ValueError("all summary vectors must share a positive width")
    plan = plan_for(algorithm, ranks, width)
    trace = simulate(plan, topology, wire=wire)
    state = [
        [Packet(tuple(vector[chunk.start:chunk.stop]), frozenset((rank,))) for chunk in plan.chunks]
        for rank, vector in enumerate(vectors)
    ]
    for phase in plan.phases:
        transfer_phase(state, phase)
    outputs = []
    for rank_state in state:
        flat = []
        for packet in rank_state:
            flat.extend(packet.values)
        outputs.append(tuple(flat))
    return tuple(outputs), trace


def measure_communication(
    config: CalibrationConfig,
    ends_count: int,
    topology: Topology | None = None,
    *,
    wire: Wire = Wire(),
    trace: Any = None,
    collective_max_error: float = 0.0,
) -> CommunicationReport:
    if type(ends_count) is not int or ends_count < 1:
        raise ValueError("ends count must be a positive integer")
    if topology is None:
        topology = Topology.mesh(ends_count)
    if topology.ranks != ends_count:
        raise ValueError("topology rank count must equal the end count")
    width = config.payload_width
    if trace is None:
        plan = plan_for(config.algorithm, ends_count, width)
        trace = simulate(plan, topology, wire=wire)
        phases = len(plan.phases)
    else:
        phases = len(trace.phases)
    return CommunicationReport(
        ends=ends_count,
        folds=config.folds,
        bins=config.bins,
        grades=config.grades,
        algorithm=config.algorithm,
        payload_width=width,
        phases=phases,
        ticks=trace.ticks,
        bytes_on_links=trace.bytes_on_links,
        wire_header_bytes=wire.header_bytes,
        wire_entry_bytes=wire.entry_bytes,
        collective_max_error=collective_max_error,
    )


def _pack_end_vector(end: CalibrationEnd, local: Summary, config: CalibrationConfig) -> tuple[float, ...]:
    """Pack one end's stats into its own fold block of the fixed payload."""
    block_width = config.bins * config.thresholds
    fold_offset = end.fold * block_width
    mass_block = [0.0] * (config.folds * block_width)
    positive_block = [0.0] * (config.folds * block_width)
    for b in range(config.bins):
        for t in range(config.thresholds):
            index = fold_offset + b * config.thresholds + t
            mass_block[index] = local.mass[b][t]
            positive_block[index] = local.positive[b][t]
    return tuple(mass_block) + tuple(positive_block)


def _unpack_fold_stats(merged: Sequence[float], config: CalibrationConfig) -> tuple[Summary, ...]:
    block_width = config.bins * config.thresholds
    total_width = config.folds * block_width
    if len(merged) != 2 * total_width:
        raise CalibrationError("collective output width does not match the calibration payload")
    mass_flat = merged[:total_width]
    positive_flat = merged[total_width:]
    fold_stats = []
    for fold in range(config.folds):
        offset = fold * block_width
        mass = tuple(
            tuple(mass_flat[offset + b * config.thresholds + t] for t in range(config.thresholds))
            for b in range(config.bins)
        )
        positive = tuple(
            tuple(positive_flat[offset + b * config.thresholds + t] for t in range(config.thresholds))
            for b in range(config.bins)
        )
        fold_stats.append(Summary(mass, positive))
    return tuple(fold_stats)


def federated_calibration(
    ends: Sequence[CalibrationEnd],
    config: CalibrationConfig,
    topology: Topology | None = None,
    *,
    wire: Wire = Wire(),
) -> CalibrationResult:
    """Run the fixed-width end summary collective and build both result sets.

    Records never leave their end: each end only accumulates local
    ``(mass, positive)`` statistics and contributes one fixed-width vector whose
    size depends on ``folds * bins * (grades - 1)``, not on record count.
    """
    normalized_ends = validate_ends(ends, config)
    ends_count = len(normalized_ends)
    if topology is None:
        topology = Topology.mesh(ends_count)
    if topology.ranks != ends_count:
        raise ValueError("topology rank count must equal the number of ends")
    vectors = []
    for end in normalized_ends:
        local = accumulate_summary(end.records, config.bins, config.grades)
        vectors.append(_pack_end_vector(end, local, config))
    outputs, trace = _run_sum_collective(vectors, topology, config.algorithm, wire)
    base_output = outputs[0]
    collective_max_error = max(
        (max(abs(a - b) for a, b in zip(output, base_output, strict=True)) for output in outputs[1:]),
        default=0.0,
    )
    fold_stats = _unpack_fold_stats(base_output, config)
    communication = measure_communication(
        config,
        ends_count,
        topology,
        wire=wire,
        trace=trace,
        collective_max_error=collective_max_error,
    )
    return _result_from_fold_stats(config, normalized_ends, fold_stats, communication, None, centralized=False)


def centralized_calibration(
    ends: Sequence[CalibrationEnd],
    config: CalibrationConfig,
    topology: Topology | None = None,
    *,
    wire: Wire = Wire(),
) -> CalibrationResult:
    """In-process reference: accumulate every fold group directly."""
    normalized_ends = validate_ends(ends, config)
    fold_stats = fold_summaries_from_ends(normalized_ends, config)
    communication = measure_communication(config, len(normalized_ends), topology, wire=wire)
    return _result_from_fold_stats(config, normalized_ends, fold_stats, communication, None, centralized=True)


def _iter_float_pairs(federated: CalibrationResult, centralized: CalibrationResult):
    curve_pairs = ((federated.deployment, centralized.deployment),)
    curve_pairs += tuple(zip(federated.oof_curves, centralized.oof_curves, strict=True))
    for f_curve, c_curve in curve_pairs:
        for f_row, c_row in zip(f_curve.threshold_probabilities, c_curve.threshold_probabilities, strict=True):
            yield from zip(f_row, c_row, strict=True)
        for f_row, c_row in zip(f_curve.grade_probabilities, c_curve.grade_probabilities, strict=True):
            yield from zip(f_row, c_row, strict=True)
    if len(federated.oof_records) != len(centralized.oof_records):
        raise CalibrationError("federated and centralized OOF record tables differ in length")
    for f_record, c_record in zip(federated.oof_records, centralized.oof_records, strict=True):
        if f_record.record_id != c_record.record_id or f_record.end != c_record.end:
            raise CalibrationError("OOF record alignment differs between federated and centralized")
        yield from zip(f_record.threshold_probabilities, c_record.threshold_probabilities, strict=True)
        yield from zip(f_record.grade_probabilities, c_record.grade_probabilities, strict=True)


def compare_calibration_results(
    federated: CalibrationResult, centralized: CalibrationResult
) -> ConsistencyReport:
    """Compare every fitted probability of the two publications."""
    config = federated.config
    if centralized.config != config:
        raise CalibrationError("cannot compare results built with different configs")
    max_error = 0.0
    compared = 0
    within = True
    for actual, expected in _iter_float_pairs(federated, centralized):
        error = abs(actual - expected)
        if error > max_error:
            max_error = error
        compared += 1
        if not isclose(actual, expected, abs_tol=config.atol, rel_tol=config.rtol):
            within = False
    return ConsistencyReport(max_error, compared, within, config.atol, config.rtol)


def publish_calibration(
    ends: Sequence[CalibrationEnd],
    config: CalibrationConfig,
    topology: Topology | None = None,
    *,
    wire: Wire = Wire(),
) -> CalibrationResult:
    """Build the federated publication and gate it on centralized agreement.

    The deployment curve (full batch) and the end-group out-of-fold table are
    produced in one fixed-width collective and are released together only when
    they agree with the centralized fit under the same fold partition.
    """
    federated = federated_calibration(ends, config, topology, wire=wire)
    centralized = centralized_calibration(ends, config, topology, wire=wire)
    report = compare_calibration_results(federated, centralized)
    if not report.within_tolerance:
        raise CalibrationConsistencyError(
            "federated calibration disagrees with the centralized fit "
            f"(max absolute error {report.max_absolute_error:.3e}, tolerance "
            f"atol={config.atol:g}, rtol={config.rtol:g})"
        )
    return replace(federated, consistency=report)
