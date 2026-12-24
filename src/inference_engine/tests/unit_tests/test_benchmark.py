import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from helpers import build_tiny_engine

from inference_engine.benchmark import (
    BenchmarkRow,
    build_parser,
    format_report,
    run_benchmark,
    summarize,
)


def test_run_benchmark_records_latencies_end_to_end():
    engine, _, _, _ = build_tiny_engine()

    rows = run_benchmark(
        engine,
        prompt="benchmark me",
        max_tokens=4,
        runs=2,
        use_chat_template=False,
    )

    assert len(rows) == 2
    for row in rows:
        assert row.output_tokens > 0
        assert row.ttft_ms is not None and row.ttft_ms >= 0.0
        assert len(row.itl_ms) == row.output_tokens - 1
        assert row.tpot_ms >= 0.0
        assert row.e2e_latency_ms is not None

    summary = summarize(rows)
    assert summary["runs"] == 2
    assert summary["ttft_ms"]["count"] == 2
    assert summary["tpot_ms"]["count"] == 2
    assert summary["itl_ms"]["count"] == sum(len(row.itl_ms) for row in rows)

    report = format_report(rows)
    assert "ttft=" in report
    assert "tpot=" in report
    assert "summary: n=2" in report


def test_summarize_handles_missing_ttft():
    """A request that finishes before sampling has no first-token timestamp."""

    row = BenchmarkRow(
        request_id="empty",
        prompt_tokens=3,
        output_tokens=0,
        finish_reason="length",
        ttft_ms=None,
        tpot_ms=0.0,
        itl_ms=(),
        e2e_latency_ms=1.5,
    )

    summary = summarize([row])
    assert summary["ttft_ms"]["count"] == 0
    assert summary["tpot_ms"]["count"] == 0
    assert summary["e2e_latency_ms"]["count"] == 1
    assert "ttft=n/a" in format_report([row])


def test_benchmark_parser_selects_attention_backend():
    parser = build_parser()
    defaults = parser.parse_args(["--model", "tiny"])
    assert defaults.attention_backend == "reference"

    selected = parser.parse_args(["--model", "tiny", "--attention-backend", "flashinfer"])
    assert selected.attention_backend == "flashinfer"
