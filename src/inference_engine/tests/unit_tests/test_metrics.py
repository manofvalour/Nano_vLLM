import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from inference_engine.observability import (
    ComputationMetrics,
    LatencySummary,
    MemoryMetrics,
    MetricsCollector,
    PrometheusExporter,
    RequestMetrics,
    StepMetrics,
    StepTraceWriter,
    UtilizationMetrics,
    compute_itl_ms,
    compute_tpot_ms,
    compute_ttft_ms,
)


def test_compute_ttft_itl_and_tpot():
    assert compute_ttft_ms(10.0, 10.25) == pytest.approx(250.0)
    assert compute_ttft_ms(10.0, None) is None

    timestamps = [1.0, 1.1, 1.3]
    assert compute_itl_ms(timestamps) == pytest.approx((100.0, 200.0))
    assert compute_tpot_ms(timestamps) == pytest.approx(150.0)
    assert compute_itl_ms([1.0]) == ()
    assert compute_tpot_ms([1.0]) == 0.0


def test_compute_rejects_out_of_order_timestamps():
    with pytest.raises(ValueError):
        compute_ttft_ms(1.0, 0.5)
    with pytest.raises(ValueError):
        compute_itl_ms([1.0, 0.9])
    with pytest.raises(ValueError):
        compute_tpot_ms([1.0, 0.9])


def test_request_metrics_lifecycle():
    metrics = RequestMetrics("req-1", arrival_ts=0.0, prompt_tokens=4)

    metrics.record_token(0.2)
    metrics.record_token(0.5)
    metrics.record_token(0.9)
    metrics.record_preemption()

    assert metrics.output_tokens == 3
    assert metrics.ttft_ms == pytest.approx(200.0)
    assert metrics.itl_ms == pytest.approx((300.0, 400.0))
    assert metrics.mean_itl_ms == pytest.approx(350.0)
    assert metrics.tpot_ms == pytest.approx(350.0)
    assert metrics.generation_time_ms == pytest.approx(700.0)
    assert metrics.preemption_count == 1
    assert metrics.e2e_latency_ms == pytest.approx(900.0)
    assert not metrics.is_finished

    metrics.record_finish(1.0, reason="stop")
    assert metrics.is_finished
    assert metrics.e2e_latency_ms == pytest.approx(1000.0)
    assert metrics.to_dict()["finish_reason"] == "stop"

    with pytest.raises(RuntimeError):
        metrics.record_token(1.1)


def test_request_metrics_rejects_bad_timestamps():
    metrics = RequestMetrics("req-1", arrival_ts=1.0)

    with pytest.raises(ValueError):
        metrics.record_token(0.5)

    metrics.record_token(1.2)
    with pytest.raises(ValueError):
        metrics.record_token(1.1)


def test_memory_metrics():
    memory = MemoryMetrics(
        total_blocks=10,
        free_blocks=4,
        block_size=16,
        bytes_per_block=1024,
    )

    assert memory.used_blocks == 6
    assert memory.usage_ratio == pytest.approx(0.6)
    assert memory.free_ratio == pytest.approx(0.4)
    assert memory.total_bytes == 10 * 1024
    assert memory.used_bytes == 6 * 1024
    assert memory.free_bytes == 4 * 1024

    with pytest.raises(ValueError):
        MemoryMetrics(total_blocks=10, free_blocks=11)
    with pytest.raises(ValueError):
        MemoryMetrics(total_blocks=10, free_blocks=0, block_size=0)


def test_memory_metrics_from_block_manager():
    class FakeBlockManager:
        def __init__(self):
            self.num_blocks = 8
            self.block_size = 16
            self.free_block = [0, 1, 2]

        def num_free(self):
            return len(self.free_block)

    memory = MemoryMetrics.from_block_manager(FakeBlockManager(), bytes_per_block=512)

    assert memory.total_blocks == 8
    assert memory.free_blocks == 3
    assert memory.used_blocks == 5
    assert memory.used_bytes == 5 * 512


def test_computation_metrics():
    computation = ComputationMetrics(
        prefill_tokens=100,
        decode_tokens=20,
        step_time_ms=10.0,
    )

    assert computation.total_tokens == 120
    assert computation.prefill_ratio == pytest.approx(100 / 120)
    assert computation.decode_ratio == pytest.approx(20 / 120)
    assert computation.tokens_per_sec == pytest.approx(12_000.0)
    assert computation.to_dict()["total_tokens"] == 120


def test_utilization_metrics():
    utilization = UtilizationMetrics(
        batch_size=8,
        max_num_seqs=16,
        total_tokens=100,
        max_num_batched_tokens=200,
        used_blocks=50,
        total_blocks=100,
    )

    assert utilization.batch_utilization == pytest.approx(0.5)
    assert utilization.token_budget_utilization == pytest.approx(0.5)
    assert utilization.kv_utilization == pytest.approx(0.5)
    assert utilization.overall_utilization == pytest.approx(0.5)


def test_step_metrics_rollup():
    step = StepMetrics(
        step=3,
        batch_size=8,
        prefill_tokens=100,
        decode_tokens=20,
        kv_blocks_free=40,
        kv_blocks_total=100,
        block_size=16,
        preemptions=1,
        prefix_cache_hits=3,
        prefix_cache_queries=4,
        draft_proposals=10,
        draft_accepted=7,
        queue_depth=2,
        step_time_ms=10.0,
        max_num_seqs=16,
        max_num_batched_tokens=200,
    )

    assert step.total_tokens == 120
    assert step.prefix_cache_hit_rate == pytest.approx(0.75)
    assert step.draft_acceptance_rate == pytest.approx(0.7)
    assert step.tokens_per_sec == pytest.approx(12_000.0)
    assert step.memory.used_blocks == 60
    assert step.computation.total_tokens == 120
    assert step.utilization.batch_utilization == pytest.approx(0.5)

    payload = step.to_dict()
    assert payload["memory"]["used_blocks"] == 60
    assert payload["computation"]["tokens_per_sec"] == pytest.approx(12_000.0)
    assert payload["utilization"]["kv_utilization"] == pytest.approx(0.6)


def test_latency_summary_percentiles():
    summary = LatencySummary.from_values([1, 2, 3, 4, 5])

    assert summary.count == 5
    assert summary.mean_ms == pytest.approx(3.0)
    assert summary.p50_ms == pytest.approx(3.0)
    assert summary.p95_ms == pytest.approx(4.8)
    assert summary.p99_ms == pytest.approx(4.96)
    assert summary.min_ms == 1.0
    assert summary.max_ms == 5.0

    empty = LatencySummary.from_values([])
    assert empty.count == 0
    assert empty.p99_ms == 0.0


def test_metrics_collector_snapshot():
    collector = MetricsCollector(clock=lambda: 0.0)

    collector.start_request("req-1", prompt_tokens=4)
    collector.record_token("req-1", timestamp=0.1)
    collector.record_token("req-1", timestamp=0.3)
    collector.finish_request("req-1", timestamp=0.5, reason="stop")
    collector.record_step(
        step=1,
        batch_size=1,
        prefill_tokens=4,
        decode_tokens=2,
        kv_blocks_free=6,
        kv_blocks_total=8,
        step_time_ms=20.0,
        max_num_seqs=4,
        max_num_batched_tokens=100,
    )

    snapshot = collector.snapshot()
    assert snapshot["summary"]["request_count"] == 1
    assert snapshot["summary"]["finished_request_count"] == 1
    assert snapshot["summary"]["output_tokens"] == 2
    assert snapshot["summary"]["ttft_ms"]["mean_ms"] == pytest.approx(100.0)
    assert snapshot["summary"]["itl_ms"]["count"] == 1
    assert snapshot["summary"]["tpot_ms"]["mean_ms"] == pytest.approx(200.0)
    assert collector.latest_step is not None
    assert collector.latest_step.step == 1

    payload = json.loads(collector.to_json())
    assert payload["requests"][0]["request_id"] == "req-1"
    assert payload["steps"][0]["memory"]["used_blocks"] == 2


def test_metrics_collector_rejects_duplicate_requests():
    collector = MetricsCollector()
    collector.start_request("req-1")

    with pytest.raises(ValueError):
        collector.start_request("req-1")
    with pytest.raises(KeyError):
        collector.request("missing")


def test_request_total_tokens():
    metrics = RequestMetrics("req-1", arrival_ts=0.0, prompt_tokens=4)
    metrics.record_token(0.1)
    metrics.record_token(0.3)

    assert metrics.total_tokens == 6
    assert metrics.to_dict()["total_tokens"] == 6


def test_prometheus_export(tmp_path):
    collector = MetricsCollector(clock=lambda: 0.0)
    collector.start_request("req-1", prompt_tokens=4)
    collector.record_token("req-1", timestamp=0.1)
    collector.record_token("req-1", timestamp=0.3)
    collector.record_preemption("req-1", 2)
    collector.finish_request("req-1", timestamp=0.5, reason="stop")

    collector.start_request("req-2", prompt_tokens=2)
    collector.record_token("req-2", timestamp=0.2)
    collector.finish_request("req-2", timestamp=0.4, reason="length")

    collector.record_step(
        step=1,
        batch_size=1,
        prefill_tokens=4,
        decode_tokens=2,
        kv_blocks_free=6,
        kv_blocks_total=8,
        preemptions=1,
        prefix_cache_hits=1,
        prefix_cache_queries=2,
        draft_proposals=4,
        draft_accepted=3,
        queue_depth=2,
        step_time_ms=12.5,
        max_num_seqs=4,
        max_num_batched_tokens=100,
    )

    exporter = PrometheusExporter(collector)
    text = exporter.render()

    assert text == collector.prometheus_text()
    assert text.count("# TYPE inference_engine_ttft_ms histogram") == 1
    assert 'inference_engine_ttft_ms_bucket{le="100"} 1' in text
    assert 'inference_engine_ttft_ms_bucket{le="+Inf"} 2' in text
    assert "inference_engine_ttft_ms_sum 300" in text
    assert "inference_engine_ttft_ms_count 2" in text
    assert 'inference_engine_itl_ms_bucket{le="+Inf"} 1' in text
    assert "inference_engine_itl_ms_sum 200" in text

    assert "inference_engine_requests_started_total 2" in text
    assert 'inference_engine_requests_finished_total{reason="stop"} 1' in text
    assert 'inference_engine_requests_finished_total{reason="length"} 1' in text
    assert "inference_engine_request_prompt_tokens_total 6" in text
    assert "inference_engine_request_output_tokens_total 3" in text
    assert "inference_engine_request_tokens_total 9" in text
    assert "inference_engine_request_preemptions_total 2" in text

    assert "inference_engine_steps_total 1" in text
    assert "inference_engine_prefill_tokens_total 4" in text
    assert "inference_engine_decode_tokens_total 2" in text
    assert "inference_engine_preemptions_total 1" in text
    assert "inference_engine_prefix_cache_hits_total 1" in text
    assert "inference_engine_prefix_cache_queries_total 2" in text
    assert "inference_engine_draft_proposals_total 4" in text
    assert "inference_engine_draft_accepted_total 3" in text
    assert "inference_engine_step_time_ms_count 1" in text
    assert "inference_engine_step_time_ms_sum 12.5" in text

    assert "inference_engine_batch_size 1" in text
    assert "inference_engine_kv_blocks_free 6" in text
    assert "inference_engine_kv_blocks_used 2" in text
    assert "inference_engine_queue_depth 2" in text
    assert "inference_engine_prefix_cache_hit_rate 0.5" in text
    assert "inference_engine_draft_acceptance_rate 0.75" in text
    assert "inference_engine_batch_utilization 0.25" in text
    assert "inference_engine_token_budget_utilization 0.06" in text
    assert "inference_engine_kv_utilization 0.25" in text

    metrics_path = exporter.write(tmp_path / "metrics.prom")
    assert metrics_path.read_text(encoding="utf-8") == text

    with pytest.raises(ValueError):
        PrometheusExporter(collector, namespace="bad-name")


def test_step_trace_jsonl(tmp_path):
    collector = MetricsCollector(clock=lambda: 0.0)
    collector.record_step(step=1, batch_size=2)
    collector.record_step(step=2, batch_size=3)

    path = collector.write_step_trace(tmp_path / "steps.jsonl")
    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    first = json.loads(lines[0])
    assert first["step"] == 1
    assert first["batch_size"] == 2
    assert first["memory"]["total_blocks"] == 0

    collector.record_step(step=3, batch_size=4)
    collector.write_step_trace(path, append=True)
    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 5
    assert [json.loads(line)["step"] for line in lines] == [1, 2, 1, 2, 3]

    with StepTraceWriter(tmp_path / "live.jsonl") as writer:
        writer.append(StepMetrics(step=1, batch_size=2))
        writer.append(StepMetrics(step=2, batch_size=3))

    live = (tmp_path / "live.jsonl").read_text(encoding="utf-8").splitlines()
    assert [json.loads(line)["step"] for line in live] == [1, 2]
