"""Latency, throughput, memory, computation, and utilization metrics.

All timestamps are seconds.  Latency values are exposed in milliseconds.
Pass timestamps from a single clock; the default clock is ``time.monotonic``.
"""

from __future__ import annotations

import bisect
import itertools
import json
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Self

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Sequence

def _timestamp(value: float | None, clock: Callable[[], float]) -> float:
    return float(clock() if value is None else value)


def compute_ttft_ms(arrival_ts: float, first_token_ts: float | None) -> float | None:
    """Time from request arrival to the first generated token, in milliseconds."""

    if first_token_ts is None:
        return None
    if first_token_ts < arrival_ts:
        raise ValueError("first_token_ts must not precede arrival_ts")
    return (first_token_ts - arrival_ts) * 1000.0


def compute_itl_ms(token_timestamps: Sequence[float]) -> tuple[float, ...]:
    """Inter-token latencies between consecutive generated tokens, in milliseconds."""

    timestamps = [float(timestamp) for timestamp in token_timestamps]
    intervals: list[float] = []
    for previous, current in itertools.pairwise(timestamps):
        if current < previous:
            raise ValueError("token timestamps must be non-decreasing")
        intervals.append((current - previous) * 1000.0)
    return tuple(intervals)


def compute_tpot_ms(token_timestamps: Sequence[float]) -> float:
    """Average time per output token after the first token, in milliseconds.

    TPOT is the mean ITL, so a request with fewer than two generated tokens has
    no measurable post-first-token interval and returns ``0.0``.
    """

    timestamps = [float(timestamp) for timestamp in token_timestamps]
    if len(timestamps) < 2:
        return 0.0
    if any(current < previous for previous, current in itertools.pairwise(timestamps)):
        raise ValueError("token timestamps must be non-decreasing")
    return (timestamps[-1] - timestamps[0]) * 1000.0 / (len(timestamps) - 1)


def _percentile(sorted_values: Sequence[float], quantile: float) -> float:
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return sorted_values[0]

    rank = (len(sorted_values) - 1) * quantile
    lower = math.floor(rank)
    upper = math.ceil(rank)
    if lower == upper:
        return sorted_values[lower]
    weight = rank - lower
    return sorted_values[lower] * (1.0 - weight) + sorted_values[upper] * weight


@dataclass(frozen=True)
class LatencySummary:
    """Distribution summary for a latency metric."""

    count: int
    mean_ms: float
    p50_ms: float
    p95_ms: float
    p99_ms: float
    min_ms: float
    max_ms: float

    @classmethod
    def from_values(cls, values: Iterable[float]) -> LatencySummary:
        samples = sorted(float(value) for value in values)
        if not samples:
            return cls(
                count=0,
                mean_ms=0.0,
                p50_ms=0.0,
                p95_ms=0.0,
                p99_ms=0.0,
                min_ms=0.0,
                max_ms=0.0,
            )
        return cls(
            count=len(samples),
            mean_ms=sum(samples) / len(samples),
            p50_ms=_percentile(samples, 0.50),
            p95_ms=_percentile(samples, 0.95),
            p99_ms=_percentile(samples, 0.99),
            min_ms=samples[0],
            max_ms=samples[-1],
        )

    def to_dict(self) -> dict[str, float | int]:
        return asdict(self)


@dataclass
class RequestMetrics:
    """Per-request latency and lifecycle metrics."""

    request_id: str
    arrival_ts: float
    prompt_tokens: int = 0
    first_token_ts: float | None = None
    last_token_ts: float | None = None
    finished_ts: float | None = None
    output_tokens: int = 0
    finish_reason: str | None = None
    preemption_count: int = 0
    _itl_ms: list[float] = field(default_factory=list, repr=False)

    def __post_init__(self) -> None:
        self.arrival_ts = float(self.arrival_ts)
        self.prompt_tokens = max(0, int(self.prompt_tokens))
        self.output_tokens = max(0, int(self.output_tokens))
        self.preemption_count = max(0, int(self.preemption_count))

    def record_token(
        self,
        timestamp: float | None = None,
        *,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        """Record one generated token and update TTFT/ITL bookkeeping."""

        if self.finished_ts is not None:
            raise RuntimeError("cannot record a token after the request has finished")

        now = _timestamp(timestamp, clock)
        if now < self.arrival_ts:
            raise ValueError("token timestamp must not precede arrival_ts")

        if self.output_tokens == 0:
            self.first_token_ts = now
        else:
            previous = self.last_token_ts if self.last_token_ts is not None else self.first_token_ts
            if previous is None:
                previous = self.arrival_ts
            if now < previous:
                raise ValueError("token timestamps must be non-decreasing")
            self._itl_ms.append((now - previous) * 1000.0)

        self.last_token_ts = now
        self.output_tokens += 1

    def record_finish(
        self,
        timestamp: float | None = None,
        *,
        reason: str | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        """Mark the request finished and optionally set its finish reason."""

        if self.finished_ts is not None:
            raise RuntimeError("request has already finished")

        now = _timestamp(timestamp, clock)
        if now < self.arrival_ts:
            raise ValueError("finish timestamp must not precede arrival_ts")
        if self.last_token_ts is not None and now < self.last_token_ts:
            raise ValueError("finish timestamp must not precede the last token")

        self.finished_ts = now
        if reason is not None:
            self.finish_reason = reason

    def record_preemption(self, count: int = 1) -> None:
        self.preemption_count += max(0, int(count))

    @property
    def is_finished(self) -> bool:
        return self.finished_ts is not None

    @property
    def total_tokens(self) -> int:
        """Prompt plus generated tokens for this request."""

        return self.prompt_tokens + self.output_tokens

    @property
    def ttft_ms(self) -> float | None:
        return compute_ttft_ms(self.arrival_ts, self.first_token_ts)

    @property
    def itl_ms(self) -> tuple[float, ...]:
        return tuple(self._itl_ms)

    @property
    def mean_itl_ms(self) -> float:
        if not self._itl_ms:
            return 0.0
        return sum(self._itl_ms) / len(self._itl_ms)

    @property
    def tpot_ms(self) -> float:
        return self.mean_itl_ms

    @property
    def generation_time_ms(self) -> float:
        if self.first_token_ts is None or self.last_token_ts is None:
            return 0.0
        return (self.last_token_ts - self.first_token_ts) * 1000.0

    @property
    def e2e_latency_ms(self) -> float | None:
        end = self.finished_ts if self.finished_ts is not None else self.last_token_ts
        if end is None:
            return None
        return (end - self.arrival_ts) * 1000.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "request_id": self.request_id,
            "arrival_ts": self.arrival_ts,
            "prompt_tokens": self.prompt_tokens,
            "output_tokens": self.output_tokens,
            "total_tokens": self.total_tokens,
            "first_token_ts": self.first_token_ts,
            "last_token_ts": self.last_token_ts,
            "finished_ts": self.finished_ts,
            "finish_reason": self.finish_reason,
            "preemption_count": self.preemption_count,
            "ttft_ms": self.ttft_ms,
            "itl_ms": list(self._itl_ms),
            "mean_itl_ms": self.mean_itl_ms,
            "tpot_ms": self.tpot_ms,
            "generation_time_ms": self.generation_time_ms,
            "e2e_latency_ms": self.e2e_latency_ms,
        }


@dataclass(frozen=True)
class MemoryMetrics:
    """KV-cache block memory usage."""

    total_blocks: int
    free_blocks: int
    block_size: int = 16
    bytes_per_block: int | None = None

    def __post_init__(self) -> None:
        if self.total_blocks < 0:
            raise ValueError("total_blocks must be >= 0")
        if not 0 <= self.free_blocks <= self.total_blocks:
            raise ValueError("free_blocks must be between 0 and total_blocks")
        if self.block_size <= 0:
            raise ValueError("block_size must be > 0")
        if self.bytes_per_block is not None and self.bytes_per_block <= 0:
            raise ValueError("bytes_per_block must be > 0")

    @classmethod
    def from_block_manager(
        cls,
        block_manager: Any,
        *,
        bytes_per_block: int | None = None,
    ) -> MemoryMetrics:
        blocks = getattr(block_manager, "blocks", ())
        total_blocks = int(getattr(block_manager, "num_blocks", len(blocks)))
        num_free = getattr(block_manager, "num_free", None)
        if callable(num_free):
            free_blocks = int(num_free())
        else:
            free_blocks = len(getattr(block_manager, "free_block", ()))
        block_size = int(getattr(block_manager, "block_size", 16))
        return cls(
            total_blocks=total_blocks,
            free_blocks=free_blocks,
            block_size=block_size,
            bytes_per_block=bytes_per_block,
        )

    @property
    def used_blocks(self) -> int:
        return max(0, self.total_blocks - self.free_blocks)

    @property
    def usage_ratio(self) -> float:
        if self.total_blocks == 0:
            return 0.0
        return self.used_blocks / self.total_blocks

    @property
    def free_ratio(self) -> float:
        return 1.0 - self.usage_ratio

    @property
    def total_bytes(self) -> int | None:
        if self.bytes_per_block is None:
            return None
        return self.total_blocks * self.bytes_per_block

    @property
    def used_bytes(self) -> int | None:
        if self.bytes_per_block is None:
            return None
        return self.used_blocks * self.bytes_per_block

    @property
    def free_bytes(self) -> int | None:
        if self.total_bytes is None or self.used_bytes is None:
            return None
        return self.total_bytes - self.used_bytes

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_blocks": self.total_blocks,
            "free_blocks": self.free_blocks,
            "used_blocks": self.used_blocks,
            "block_size": self.block_size,
            "bytes_per_block": self.bytes_per_block,
            "total_bytes": self.total_bytes,
            "used_bytes": self.used_bytes,
            "free_bytes": self.free_bytes,
            "usage_ratio": self.usage_ratio,
            "free_ratio": self.free_ratio,
        }


@dataclass(frozen=True)
class ComputationMetrics:
    """Token work performed by one engine step."""

    prefill_tokens: int = 0
    decode_tokens: int = 0
    step_time_ms: float = 0.0

    def __post_init__(self) -> None:
        if self.prefill_tokens < 0 or self.decode_tokens < 0:
            raise ValueError("token counts must be >= 0")
        if self.step_time_ms < 0:
            raise ValueError("step_time_ms must be >= 0")

    @property
    def total_tokens(self) -> int:
        return self.prefill_tokens + self.decode_tokens

    @property
    def prefill_ratio(self) -> float:
        if self.total_tokens == 0:
            return 0.0
        return self.prefill_tokens / self.total_tokens

    @property
    def decode_ratio(self) -> float:
        if self.total_tokens == 0:
            return 0.0
        return self.decode_tokens / self.total_tokens

    @property
    def tokens_per_sec(self) -> float:
        if self.step_time_ms <= 0:
            return 0.0
        return self.total_tokens / (self.step_time_ms / 1000.0)

    def to_dict(self) -> dict[str, float | int]:
        return {
            "prefill_tokens": self.prefill_tokens,
            "decode_tokens": self.decode_tokens,
            "total_tokens": self.total_tokens,
            "step_time_ms": self.step_time_ms,
            "prefill_ratio": self.prefill_ratio,
            "decode_ratio": self.decode_ratio,
            "tokens_per_sec": self.tokens_per_sec,
        }


@dataclass(frozen=True)
class UtilizationMetrics:
    """Batch, token-budget, and KV-cache utilization for one step."""

    batch_size: int = 0
    max_num_seqs: int = 0
    total_tokens: int = 0
    max_num_batched_tokens: int = 0
    used_blocks: int = 0
    total_blocks: int = 0

    def __post_init__(self) -> None:
        values = (
            self.batch_size,
            self.max_num_seqs,
            self.total_tokens,
            self.max_num_batched_tokens,
            self.used_blocks,
            self.total_blocks,
        )
        if any(value < 0 for value in values):
            raise ValueError("utilization inputs must be >= 0")

    @staticmethod
    def _ratio(numerator: int, denominator: int) -> float:
        if denominator <= 0:
            return 0.0
        return numerator / denominator

    @property
    def batch_utilization(self) -> float:
        return self._ratio(self.batch_size, self.max_num_seqs)

    @property
    def token_budget_utilization(self) -> float:
        return self._ratio(self.total_tokens, self.max_num_batched_tokens)

    @property
    def kv_utilization(self) -> float:
        return self._ratio(self.used_blocks, self.total_blocks)

    @property
    def overall_utilization(self) -> float:
        values = (
            self.batch_utilization,
            self.token_budget_utilization,
            self.kv_utilization,
        )
        return sum(values) / len(values)

    def to_dict(self) -> dict[str, float | int]:
        return {
            "batch_size": self.batch_size,
            "max_num_seqs": self.max_num_seqs,
            "total_tokens": self.total_tokens,
            "max_num_batched_tokens": self.max_num_batched_tokens,
            "used_blocks": self.used_blocks,
            "total_blocks": self.total_blocks,
            "batch_utilization": self.batch_utilization,
            "token_budget_utilization": self.token_budget_utilization,
            "kv_utilization": self.kv_utilization,
            "overall_utilization": self.overall_utilization,
        }


@dataclass(frozen=True)
class StepMetrics:
    """All metrics emitted after one scheduler/executor step."""

    step: int = 0
    batch_size: int = 0
    prefill_tokens: int = 0
    decode_tokens: int = 0
    kv_blocks_free: int = 0
    kv_blocks_total: int = 0
    block_size: int = 16
    bytes_per_block: int | None = None
    preemptions: int = 0
    prefix_cache_hits: int = 0
    prefix_cache_queries: int = 0
    draft_proposals: int = 0
    draft_accepted: int = 0
    queue_depth: int = 0
    step_time_ms: float = 0.0
    max_num_seqs: int = 0
    max_num_batched_tokens: int = 0

    def __post_init__(self) -> None:
        non_negative = (
            self.step,
            self.batch_size,
            self.prefill_tokens,
            self.decode_tokens,
            self.kv_blocks_free,
            self.kv_blocks_total,
            self.preemptions,
            self.prefix_cache_hits,
            self.prefix_cache_queries,
            self.draft_proposals,
            self.draft_accepted,
            self.queue_depth,
            self.step_time_ms,
            self.max_num_seqs,
            self.max_num_batched_tokens,
        )
        if any(value < 0 for value in non_negative):
            raise ValueError("step metrics must be >= 0")
        if self.kv_blocks_free > self.kv_blocks_total:
            raise ValueError("kv_blocks_free must be <= kv_blocks_total")

    @property
    def total_tokens(self) -> int:
        return self.prefill_tokens + self.decode_tokens

    @property
    def prefix_cache_hit_rate(self) -> float:
        if self.prefix_cache_queries <= 0:
            return 0.0
        return self.prefix_cache_hits / self.prefix_cache_queries

    @property
    def draft_acceptance_rate(self) -> float:
        if self.draft_proposals <= 0:
            return 0.0
        return self.draft_accepted / self.draft_proposals

    @property
    def tokens_per_sec(self) -> float:
        return self.computation.tokens_per_sec

    @property
    def memory(self) -> MemoryMetrics:
        return MemoryMetrics(
            total_blocks=self.kv_blocks_total,
            free_blocks=self.kv_blocks_free,
            block_size=self.block_size,
            bytes_per_block=self.bytes_per_block,
        )

    @property
    def computation(self) -> ComputationMetrics:
        return ComputationMetrics(
            prefill_tokens=self.prefill_tokens,
            decode_tokens=self.decode_tokens,
            step_time_ms=self.step_time_ms,
        )

    @property
    def utilization(self) -> UtilizationMetrics:
        return UtilizationMetrics(
            batch_size=self.batch_size,
            max_num_seqs=self.max_num_seqs,
            total_tokens=self.total_tokens,
            max_num_batched_tokens=self.max_num_batched_tokens,
            used_blocks=self.kv_blocks_total - self.kv_blocks_free,
            total_blocks=self.kv_blocks_total,
        )

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = asdict(self)
        data.update(
            {
                "total_tokens": self.total_tokens,
                "tokens_per_sec": self.tokens_per_sec,
                "prefix_cache_hit_rate": self.prefix_cache_hit_rate,
                "draft_acceptance_rate": self.draft_acceptance_rate,
                "memory": self.memory.to_dict(),
                "computation": self.computation.to_dict(),
                "utilization": self.utilization.to_dict(),
            }
        )
        return data


class MetricsCollector:
    """Collect per-request and per-step metrics for JSON snapshots."""

    def __init__(self, *, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self._requests: dict[str, RequestMetrics] = {}
        self._steps: list[StepMetrics] = []

    def start_request(
        self,
        request_id: str,
        *,
        prompt_tokens: int = 0,
        arrival_ts: float | None = None,
    ) -> RequestMetrics:
        if request_id in self._requests:
            raise ValueError(f"request {request_id!r} is already being tracked")
        metrics = RequestMetrics(
            request_id=request_id,
            arrival_ts=_timestamp(arrival_ts, self._clock),
            prompt_tokens=prompt_tokens,
        )
        self._requests[request_id] = metrics
        return metrics

    def request(self, request_id: str) -> RequestMetrics:
        try:
            return self._requests[request_id]
        except KeyError as exc:
            raise KeyError(f"unknown request {request_id!r}") from exc

    def record_token(self, request_id: str, *, timestamp: float | None = None) -> None:
        self.request(request_id).record_token(timestamp, clock=self._clock)

    def finish_request(
        self,
        request_id: str,
        *,
        timestamp: float | None = None,
        reason: str | None = None,
    ) -> None:
        self.request(request_id).record_finish(timestamp, reason=reason, clock=self._clock)

    def record_preemption(self, request_id: str, count: int = 1) -> None:
        self.request(request_id).record_preemption(count)

    def discard_request(self, request_id: str) -> RequestMetrics | None:
        """Forget one tracked request and return its metrics, if present."""

        return self._requests.pop(request_id, None)

    def record_step(
        self,
        metrics: StepMetrics | None = None,
        **fields: Any,
    ) -> StepMetrics:
        if metrics is not None and fields:
            raise ValueError("pass a StepMetrics instance or fields, not both")
        if metrics is None:
            metrics = StepMetrics(**fields)
        self._steps.append(metrics)
        return metrics

    @property
    def requests(self) -> dict[str, RequestMetrics]:
        return dict(self._requests)

    @property
    def steps(self) -> tuple[StepMetrics, ...]:
        return tuple(self._steps)

    @property
    def latest_step(self) -> StepMetrics | None:
        return self._steps[-1] if self._steps else None

    def snapshot(self) -> dict[str, Any]:
        finished = [metrics for metrics in self._requests.values() if metrics.is_finished]
        ttft_values = [metrics.ttft_ms for metrics in finished if metrics.ttft_ms is not None]
        itl_values = [interval for metrics in finished for interval in metrics.itl_ms]
        tpot_values = [metrics.tpot_ms for metrics in finished if metrics.output_tokens > 0]

        return {
            "requests": [metrics.to_dict() for metrics in self._requests.values()],
            "steps": [metrics.to_dict() for metrics in self._steps],
            "summary": {
                "request_count": len(self._requests),
                "finished_request_count": len(finished),
                "output_tokens": sum(metrics.output_tokens for metrics in self._requests.values()),
                "prefill_tokens": sum(metrics.prefill_tokens for metrics in self._steps),
                "decode_tokens": sum(metrics.decode_tokens for metrics in self._steps),
                "preemptions": sum(metrics.preemptions for metrics in self._steps),
                "ttft_ms": LatencySummary.from_values(ttft_values).to_dict(),
                "itl_ms": LatencySummary.from_values(itl_values).to_dict(),
                "tpot_ms": LatencySummary.from_values(tpot_values).to_dict(),
            },
        }

    def to_json(self, *, indent: int | None = None) -> str:
        return json.dumps(self.snapshot(), indent=indent, sort_keys=True)

    def reset(self) -> None:
        self._requests.clear()
        self._steps.clear()

    def step_trace_json(self) -> str:
        """Render recorded steps as newline-delimited JSON (JSONL)."""

        return "".join(
            json.dumps(metrics.to_dict(), sort_keys=True) + "\n" for metrics in self._steps
        )

    def write_step_trace(self, path: str | Path, *, append: bool = False) -> Path:
        """Write all recorded steps to a JSONL trace for offline analysis.

        With ``append=True`` the full trace is appended to an existing file.
        For live tracing, use :class:`StepTraceWriter` instead.
        """

        trace_path = Path(path)
        mode = "a" if append else "w"
        with trace_path.open(mode, encoding="utf-8") as trace:
            trace.write(self.step_trace_json())
        return trace_path

    def prometheus_text(self, **kwargs: Any) -> str:
        """Render collected metrics in the Prometheus text exposition format."""

        return PrometheusExporter(self, **kwargs).render()


DEFAULT_LATENCY_BUCKETS_MS: tuple[float, ...] = (
    5.0,
    10.0,
    25.0,
    50.0,
    100.0,
    250.0,
    500.0,
    1000.0,
    2500.0,
    5000.0,
    10000.0,
)

DEFAULT_STEP_TIME_BUCKETS_MS: tuple[float, ...] = (
    1.0,
    2.5,
    5.0,
    10.0,
    25.0,
    50.0,
    100.0,
    250.0,
    500.0,
    1000.0,
)


def _format_number(value: float) -> str:
    number = float(value)
    if number.is_integer():
        return str(int(number))
    return f"{number:g}"


def _escape_label_value(value: Any) -> str:
    return str(value).replace("\\", "\\\\").replace("\n", "\\n").replace('"', '\\"')


def _metric_header(name: str, metric_type: str, help_text: str) -> list[str]:
    return [f"# HELP {name} {help_text}", f"# TYPE {name} {metric_type}"]


def _render_counter(name: str, help_text: str, value: float) -> list[str]:
    return [*_metric_header(name, "counter", help_text), f"{name} {_format_number(value)}"]


def _render_gauge(name: str, help_text: str, value: float) -> list[str]:
    return [*_metric_header(name, "gauge", help_text), f"{name} {_format_number(value)}"]


def _render_labeled_counter(
    name: str,
    help_text: str,
    values: dict[str, float | int],
    *,
    label: str,
) -> list[str]:
    lines = _metric_header(name, "counter", help_text)
    for label_value, value in sorted(values.items()):
        escaped = _escape_label_value(label_value)
        lines.append(f'{name}{{{label}="{escaped}"}} {_format_number(value)}')
    return lines


def _render_histogram(
    name: str,
    help_text: str,
    samples: Iterable[float],
    buckets: Sequence[float],
) -> list[str]:
    ordered = sorted(float(sample) for sample in samples)
    lines = _metric_header(name, "histogram", help_text)
    for bucket in buckets:
        count = bisect.bisect_right(ordered, float(bucket))
        lines.append(f'{name}_bucket{{le="{_format_number(bucket)}"}} {count}')
    lines.append(f'{name}_bucket{{le="+Inf"}} {len(ordered)}')
    lines.append(f"{name}_sum {_format_number(sum(ordered))}")
    lines.append(f"{name}_count {len(ordered)}")
    return lines


class PrometheusExporter:
    """Render collector state as Prometheus text exposition (no dependency)."""

    def __init__(
        self,
        collector: MetricsCollector,
        *,
        namespace: str = "inference_engine",
        latency_buckets_ms: Sequence[float] = DEFAULT_LATENCY_BUCKETS_MS,
        step_time_buckets_ms: Sequence[float] = DEFAULT_STEP_TIME_BUCKETS_MS,
    ) -> None:
        if not namespace or not namespace.replace("_", "").isalnum():
            raise ValueError("namespace must contain only letters, digits, and underscores")
        self._collector = collector
        self._namespace = namespace
        self._latency_buckets_ms = tuple(float(bucket) for bucket in latency_buckets_ms)
        self._step_time_buckets_ms = tuple(float(bucket) for bucket in step_time_buckets_ms)

    def _name(self, suffix: str) -> str:
        return f"{self._namespace}_{suffix}"

    def render(self) -> str:
        lines: list[str] = []
        lines.extend(self._render_request_metrics())
        lines.extend(self._render_step_metrics())
        return "\n".join(lines) + "\n"

    def write(self, path: str | Path) -> Path:
        metrics_path = Path(path)
        metrics_path.write_text(self.render(), encoding="utf-8")
        return metrics_path

    def _render_request_metrics(self) -> list[str]:
        requests = list(self._collector.requests.values())
        finished = [metrics for metrics in requests if metrics.is_finished]
        reasons: dict[str, int] = {}
        for metrics in finished:
            reason = metrics.finish_reason or "unknown"
            reasons[reason] = reasons.get(reason, 0) + 1

        ttft_values = [metrics.ttft_ms for metrics in finished if metrics.ttft_ms is not None]
        itl_values = [interval for metrics in finished for interval in metrics.itl_ms]
        tpot_values = [metrics.tpot_ms for metrics in finished if metrics.output_tokens > 0]

        lines: list[str] = []
        lines.extend(
            _render_counter(
                self._name("requests_started_total"),
                "Requests tracked since engine start.",
                len(requests),
            )
        )
        lines.extend(
            _render_labeled_counter(
                self._name("requests_finished_total"),
                "Finished requests by finish reason.",
                reasons,
                label="reason",
            )
        )
        lines.extend(
            _render_counter(
                self._name("request_prompt_tokens_total"),
                "Prompt tokens across tracked requests.",
                sum(metrics.prompt_tokens for metrics in requests),
            )
        )
        lines.extend(
            _render_counter(
                self._name("request_output_tokens_total"),
                "Generated tokens across tracked requests.",
                sum(metrics.output_tokens for metrics in requests),
            )
        )
        lines.extend(
            _render_counter(
                self._name("request_tokens_total"),
                "Prompt plus generated tokens across tracked requests.",
                sum(metrics.total_tokens for metrics in requests),
            )
        )
        lines.extend(
            _render_counter(
                self._name("request_preemptions_total"),
                "Preemptions across tracked requests.",
                sum(metrics.preemption_count for metrics in requests),
            )
        )
        lines.extend(
            _render_histogram(
                self._name("ttft_ms"),
                "Time to first token in milliseconds.",
                ttft_values,
                self._latency_buckets_ms,
            )
        )
        lines.extend(
            _render_histogram(
                self._name("itl_ms"),
                "Inter-token latency in milliseconds.",
                itl_values,
                self._latency_buckets_ms,
            )
        )
        lines.extend(
            _render_histogram(
                self._name("tpot_ms"),
                "Time per output token in milliseconds.",
                tpot_values,
                self._latency_buckets_ms,
            )
        )
        return lines

    def _render_step_metrics(self) -> list[str]:
        steps = self._collector.steps
        lines: list[str] = []
        lines.extend(
            _render_counter(
                self._name("steps_total"),
                "Scheduler/executor steps recorded.",
                len(steps),
            )
        )
        lines.extend(
            _render_counter(
                self._name("prefill_tokens_total"),
                "Prefill tokens processed across steps.",
                sum(metrics.prefill_tokens for metrics in steps),
            )
        )
        lines.extend(
            _render_counter(
                self._name("decode_tokens_total"),
                "Decode tokens processed across steps.",
                sum(metrics.decode_tokens for metrics in steps),
            )
        )
        lines.extend(
            _render_counter(
                self._name("preemptions_total"),
                "Preemptions across steps.",
                sum(metrics.preemptions for metrics in steps),
            )
        )
        lines.extend(
            _render_counter(
                self._name("prefix_cache_hits_total"),
                "Prefix-cache hits across steps.",
                sum(metrics.prefix_cache_hits for metrics in steps),
            )
        )
        lines.extend(
            _render_counter(
                self._name("prefix_cache_queries_total"),
                "Prefix-cache queries across steps.",
                sum(metrics.prefix_cache_queries for metrics in steps),
            )
        )
        lines.extend(
            _render_counter(
                self._name("draft_proposals_total"),
                "Draft tokens proposed across steps.",
                sum(metrics.draft_proposals for metrics in steps),
            )
        )
        lines.extend(
            _render_counter(
                self._name("draft_accepted_total"),
                "Draft tokens accepted across steps.",
                sum(metrics.draft_accepted for metrics in steps),
            )
        )
        lines.extend(
            _render_histogram(
                self._name("step_time_ms"),
                "Engine step time in milliseconds.",
                (metrics.step_time_ms for metrics in steps),
                self._step_time_buckets_ms,
            )
        )

        latest = self._collector.latest_step
        if latest is not None:
            lines.extend(
                _render_gauge(
                    self._name("batch_size"),
                    "Sequences in the latest step batch.",
                    latest.batch_size,
                )
            )
            lines.extend(
                _render_gauge(
                    self._name("kv_blocks_free"),
                    "Free KV blocks after the latest step.",
                    latest.kv_blocks_free,
                )
            )
            lines.extend(
                _render_gauge(
                    self._name("kv_blocks_used"),
                    "Allocated KV blocks after the latest step.",
                    latest.kv_blocks_total - latest.kv_blocks_free,
                )
            )
            lines.extend(
                _render_gauge(
                    self._name("queue_depth"),
                    "Waiting requests after the latest step.",
                    latest.queue_depth,
                )
            )
            lines.extend(
                _render_gauge(
                    self._name("prefix_cache_hit_rate"),
                    "Prefix-cache hit rate in the latest step.",
                    latest.prefix_cache_hit_rate,
                )
            )
            lines.extend(
                _render_gauge(
                    self._name("draft_acceptance_rate"),
                    "Draft acceptance rate in the latest step.",
                    latest.draft_acceptance_rate,
                )
            )
            lines.extend(
                _render_gauge(
                    self._name("batch_utilization"),
                    "Batch utilization in the latest step.",
                    latest.utilization.batch_utilization,
                )
            )
            lines.extend(
                _render_gauge(
                    self._name("token_budget_utilization"),
                    "Token-budget utilization in the latest step.",
                    latest.utilization.token_budget_utilization,
                )
            )
            lines.extend(
                _render_gauge(
                    self._name("kv_utilization"),
                    "KV-cache utilization in the latest step.",
                    latest.utilization.kv_utilization,
                )
            )
        return lines


class StepTraceWriter:
    """Append one JSON object per engine step to a JSONL trace file."""

    def __init__(self, path: str | Path, *, append: bool = True) -> None:
        self.path = Path(path)
        self._file = self.path.open("a" if append else "w", encoding="utf-8")

    def append(self, metrics: StepMetrics) -> None:
        self._file.write(json.dumps(metrics.to_dict(), sort_keys=True) + "\n")
        self._file.flush()

    def close(self) -> None:
        self._file.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()


__all__ = [
    "DEFAULT_LATENCY_BUCKETS_MS",
    "DEFAULT_STEP_TIME_BUCKETS_MS",
    "ComputationMetrics",
    "LatencySummary",
    "MemoryMetrics",
    "MetricsCollector",
    "PrometheusExporter",
    "RequestMetrics",
    "StepMetrics",
    "StepTraceWriter",
    "UtilizationMetrics",
    "compute_itl_ms",
    "compute_tpot_ms",
    "compute_ttft_ms",
]
