"""End-to-end latency benchmark for the synchronous engine.

Measures time to first token (TTFT), inter-token latency (ITL), and time per
output token (TPOT) around real :meth:`LLMEngine.generate` calls. Requests run
one at a time, so the numbers are uncontended single-request latencies.

Usage:
    PYTHONPATH=src python -m inference_engine.benchmark \
        --model HuggingFaceTB/SmolLM2-135M-Instruct \
        --prompt "Explain paged attention in one sentence." --max-tokens 32
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from typing import TYPE_CHECKING

from inference_engine.config import SamplingParams
from inference_engine.engine import EngineConfig, GenerationResult, LLMEngine
from inference_engine.model_executor.attention.backend import available_attention_backends
from inference_engine.observability.metric import LatencySummary

if TYPE_CHECKING:
    from collections.abc import Sequence

    from inference_engine.frontend import Request

_DEFAULT_PROMPT = "Explain paged attention in one sentence."


@dataclass(frozen=True)
class BenchmarkRow:
    """Latency measurements for one completed request."""

    request_id: str
    prompt_tokens: int
    output_tokens: int
    finish_reason: str
    ttft_ms: float | None
    tpot_ms: float
    itl_ms: tuple[float, ...]
    e2e_latency_ms: float | None

    @classmethod
    def from_result(cls, result: GenerationResult) -> BenchmarkRow:
        return cls(
            request_id=result.request_id,
            prompt_tokens=result.prompt_tokens,
            output_tokens=result.completion_tokens,
            finish_reason=result.finish_reason,
            ttft_ms=result.ttft_ms,
            tpot_ms=result.tpot_ms,
            itl_ms=tuple(result.itl_ms),
            e2e_latency_ms=result.e2e_latency_ms,
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "request_id": self.request_id,
            "prompt_tokens": self.prompt_tokens,
            "output_tokens": self.output_tokens,
            "finish_reason": self.finish_reason,
            "ttft_ms": self.ttft_ms,
            "tpot_ms": self.tpot_ms,
            "itl_ms": list(self.itl_ms),
            "e2e_latency_ms": self.e2e_latency_ms,
        }


def run_benchmark(
    engine: LLMEngine,
    *,
    prompt: str = _DEFAULT_PROMPT,
    max_tokens: int = 32,
    runs: int = 1,
    warmup: int = 0,
    temperature: float = 0.0,
    use_chat_template: bool = True,
) -> list[BenchmarkRow]:
    """Generate from one prompt sequentially and return measured rows.

    ``warmup`` requests are run first and discarded. With the prefix cache
    enabled, warmups also populate the cache, so measured TTFT reflects reuse.
    
    Disable the cache (``EngineConfig.enable_prefix_cache=False``) for cold
    prefill latency.
    """

    if runs <= 0:
        raise ValueError("runs must be > 0")
    if warmup < 0:
        raise ValueError("warmup must be >= 0")

    def prepare_request() -> Request:
        params = SamplingParams(temperature=temperature, max_tokens=max_tokens)
        if use_chat_template:
            return engine.frontend.prepare_request(
                messages=[{"role": "user", "content": prompt}],
                sampling_params=params,
            )
        return engine.frontend.prepare_request(prompt=prompt, sampling_params=params)

    for _ in range(warmup):
        engine.generate(prepare_request())

    return [BenchmarkRow.from_result(engine.generate(prepare_request())) for _ in range(runs)]


def summarize(rows: Sequence[BenchmarkRow]) -> dict[str, object]:
    """Aggregate per-request latencies into distribution summaries."""

    ttft = [row.ttft_ms for row in rows if row.ttft_ms is not None]
    tpot = [row.tpot_ms for row in rows if row.output_tokens > 0]
    itl = [interval for row in rows for interval in row.itl_ms]
    e2e = [row.e2e_latency_ms for row in rows if row.e2e_latency_ms is not None]
    return {
        "runs": len(rows),
        "prompt_tokens": [row.prompt_tokens for row in rows],
        "output_tokens": [row.output_tokens for row in rows],
        "ttft_ms": LatencySummary.from_values(ttft).to_dict(),
        "tpot_ms": LatencySummary.from_values(tpot).to_dict(),
        "itl_ms": LatencySummary.from_values(itl).to_dict(),
        "e2e_latency_ms": LatencySummary.from_values(e2e).to_dict(),
    }


def format_report(rows: Sequence[BenchmarkRow]) -> str:
    """Render a human-readable report with per-run and summary lines."""

    lines: list[str] = []
    for index, row in enumerate(rows, 1):
        itl = LatencySummary.from_values(row.itl_ms)
        ttft = "n/a" if row.ttft_ms is None else f"{row.ttft_ms:.1f}"
        e2e = "n/a" if row.e2e_latency_ms is None else f"{row.e2e_latency_ms:.1f}"
        lines.append(
            f"run {index}: prompt={row.prompt_tokens} tok  output={row.output_tokens} tok  "
            f"finish={row.finish_reason}  ttft={ttft} ms  tpot={row.tpot_ms:.1f} ms  "
            f"itl p50={itl.p50_ms:.1f} ms p95={itl.p95_ms:.1f} ms  e2e={e2e} ms"
        )

    summary = summarize(rows)
    ttft = summary["ttft_ms"]
    tpot = summary["tpot_ms"]
    itl = summary["itl_ms"]
    e2e = summary["e2e_latency_ms"]
    lines.append(
        f"summary: n={summary['runs']}  "
        f"ttft mean={ttft['mean_ms']:.1f} p50={ttft['p50_ms']:.1f} "
        f"p95={ttft['p95_ms']:.1f} ms  "
        f"tpot mean={tpot['mean_ms']:.1f} p50={tpot['p50_ms']:.1f} ms  "
        f"itl mean={itl['mean_ms']:.1f} p50={itl['p50_ms']:.1f} "
        f"p95={itl['p95_ms']:.1f} ms  "
        f"e2e mean={e2e['mean_ms']:.1f} ms"
    )
    return "\n".join(lines)


def build_engine(args: argparse.Namespace) -> LLMEngine:
    """Construct an engine from parsed benchmark arguments."""

    return LLMEngine.from_pretrained(
        EngineConfig(
            model_id=args.model,
            device=args.device,
            dtype=args.dtype,
            num_blocks=args.num_blocks,
            max_num_seqs=args.max_num_seqs,
            max_num_batched_tokens=args.max_num_batched_tokens,
            max_prefill_chunk=args.max_prefill_chunk,
            enable_prefix_cache=not args.no_prefix_cache,
            attention_backend=args.attention_backend,
        )
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Measure end-to-end TTFT, inter-token latency, and TPOT."
    )
    parser.add_argument("--model", required=True, help="HF repo id or local checkpoint")
    parser.add_argument("--prompt", default=_DEFAULT_PROMPT)
    parser.add_argument("--max-tokens", type=int, default=32)
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--warmup", type=int, default=0)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument(
        "--dtype",
        default=None,
        choices=["float16", "bfloat16", "float32"],
    )
    parser.add_argument("--num-blocks", type=int, default=512)
    parser.add_argument("--max-num-seqs", type=int, default=8)
    parser.add_argument("--max-num-batched-tokens", type=int, default=2048)
    parser.add_argument("--max-prefill-chunk", type=int, default=1024)
    parser.add_argument(
        "--attention-backend",
        default="reference",
        choices=available_attention_backends(),
        help="attention backend selected at load time (default: reference)",
    )
    parser.add_argument(
        "--no-prefix-cache",
        action="store_true",
        help="measure cold prefill instead of reusing cached prompt blocks",
    )
    parser.add_argument(
        "--completion",
        action="store_true",
        help="send the prompt as raw text instead of a chat message",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="print only the JSON rows and summary",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    engine = build_engine(args)
    rows = run_benchmark(
        engine,
        prompt=args.prompt,
        max_tokens=args.max_tokens,
        runs=args.runs,
        warmup=args.warmup,
        temperature=args.temperature,
        use_chat_template=not args.completion,
    )
    if args.json:
        print(json.dumps({"rows": [row.to_dict() for row in rows], "summary": summarize(rows)}))
    else:
        print(format_report(rows))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "BenchmarkRow",
    "build_engine",
    "build_parser",
    "format_report",
    "main",
    "run_benchmark",
    "summarize",
]
