# Nano-vLLM

Nano-vLLM is a from-scratch LLM inference engine implemented in
`src/inference_engine/`.

## Components

| Component | Files |
|---|---|
| Paged KV cache | `kv_manager/block.py`, `kv_manager/block_manager.py` |
| Radix prefix cache | `kv_manager/prefix_cache.py` |
| Request frontend | `frontend.py` |
| TTFT-SLO admission control | `admission_control.py` |
| Continuous-batching scheduler | `core/sequence.py`, `scheduler/scheduler.py` |
| Reference Llama model and HF loader | `model_executor/model.py`, `model_executor/model_loader.py` |
| Attention backends and model executor | `model_executor/attention/`, `model_executor/executor.py` |
| Sampler and structured output | `model_executor/sampler.py`, `structured_output.py` |
| Latency and step metrics | `observability/metric.py` |
| Engine orchestrator and configuration | `config.py`, `engine.py` |
| Benchmark CLI | `benchmark.py` |
| FastAPI serving layer | `api.py` |
| Terminal chat client | `cli/main.py` |

All components live under `src/inference_engine/` and share `config.py`
(`ModelConfig`, `SamplingParams`) and `engine.py` (`EngineConfig`, `LLMEngine`).
The reference path runs with PyTorch; FlashInfer is an optional CUDA backend.

## Paged KV cache

`kv_manager/block.py` defines the block primitives:

- `Block`: a refcounted physical KV block with a hash, an LRU timestamp, and an
  optional tensor payload.
- `BlockTable`: a hash → physical-block-id map used for prefix reuse.

`kv_manager/block_manager.py` owns the preallocated pool:

- `allocate` / `free` with explicit free-list tracking and refcounts.
- `fork` for sharing a block table between sequences.
- `write` for copy-on-write when a shared block must be mutated.
- Prefix helpers such as `cache_full_blocks`, `try_get_prefix_blocks`, and
  `match_prefix`.
- `swap_in_out`, `evict_unreferenced`, and `validate_invariants`.

Blocks return to the free list only after their last live reference is gone;
cached blocks keep their own reference so they can be evicted independently.

## Radix prefix cache

`kv_manager/prefix_cache.py` implements `RadixPrefixCache` on top of the block
manager:

- Chained block hashes: `hash(parent_hash, block_token_ids)`, so identical token
  content at a different prefix position is not confused.
- Full-block matches plus exact terminal-partial matches; a partial tail never
  matches an extended or changed tail.
- `match_prefix`, `insert`, and leaf-first LRU `evict`.
- Hit-rate and token-hit-rate counters in `PrefixCacheStats`.

## Request frontend

`frontend.py` provides the request-normalization layer:

- `Request`, the normalized request passed into the engine core.
- `Frontend`, which loads a Hugging Face tokenizer and handles chat templates,
  tokenization, detokenization, prompt-token caching, and request validation.
- `prepare_request` for building a validated request from text, messages, or
  pre-tokenized ids.

Sampling parameters are defined by `SamplingParams` in `config.py`.

## TTFT-SLO admission control

`admission_control.py` is a dependency-free admission layer that sits between
the frontend and the scheduler:

- `ThroughputTracker`: rolling exponential moving average of prefill and decode
  throughput, keyed by sequence-length bucket.
- `WaitEstimator`: estimates queued work ahead of a request in milliseconds.
- `AdmissionPolicy`: admits a request only if its estimated wait fits its TTFT
  SLO and the KV pool has enough free blocks.
- `AdmissionControl.submit` and `SchedulerSnapshotMixin` connect the policy to a
  scheduler snapshot.

It defines its own `Request` type (`req_id`, `prompt_token_count`), separate
from the frontend request.

## Continuous-batching scheduler

`core/sequence.py` contains the scheduling state:

- `Sequence` with prompt/output tokens, block table, lifecycle status, and
  preemption reset.
- `SequenceGroup` for grouping sequences.
- `SchedulerOutputs`, the per-step work plan (`prefill_seqs`, `decode_seqs`,
  `chunked_prefill_seqs`, preempted/swapped sets, and `num_scheduled_tokens`).

`scheduler/scheduler.py` implements `Scheduler`:

- Decode-first continuous batching.
- Bounded chunked prefill, including continuation of running prefills.
- Priority scheduling where lower numbers are more important, with FIFO
  tie-breaking.
- Preemption and swap accounting.
- Block allocation/freeing when a `BlockManager` is attached.
- Prefix-cache admission, full-block insertion, terminal-partial insertion on
  finish, and leaf-first eviction when blocks run short.

```python
from inference_engine.core.sequence import Sequence
from inference_engine.kv_manager.block_manager import BlockManager
from inference_engine.kv_manager.prefix_cache import RadixPrefixCache
from inference_engine.scheduler.scheduler import Scheduler

manager = BlockManager(num_blocks=64, block_size=16)
scheduler = Scheduler(
    block_manager=manager,
    prefix_cache=RadixPrefixCache(manager),
)

seq = Sequence(seq_id=0, prompt_token_ids=[1, 2, 3, 4])
scheduler.seq_group(seq)
plan = scheduler.schedule()
print(plan.num_scheduled_tokens)  # {0: 4}
```

## Reference Llama model and HF loader

`model_executor/model.py` defines a Llama-shaped `ReferenceModel`:

- RMSNorm, rotary embeddings, grouped-query attention, and a SwiGLU MLP.
- Attention is injected per layer as a callback, so prefill and decode share the
  same transformer graph.
- Tied word embeddings are supported.

`model_executor/model_loader.py` provides:

- `load_model` for native or Hugging Face Llama state dicts.
- `load_pretrained_model` for a local directory or Hugging Face repo id.
- `model_config_from_hf` to translate a HF `config.json`.
- Single-file and sharded safetensors/`.bin` loading, HF key translation, tied
  embeddings, and fail-fast missing/shape-mismatched tensor checks.

The loader and model both use `ModelConfig` from `config.py`.

## Attention backends and model executor

`model_executor/attention/backend.py` defines the attention seam:

- `AttentionBackend` protocol: `prefill`, `decode`, and `supports`.
- A backend registry with `register_attention_backend`,
  `get_attention_backend`, and `available_attention_backends`.
- `ReferenceAttentionBackend`, a pure-PyTorch implementation using SDPA for
  prefill and a paged gather for decode.
- `FlashInferAttentionBackend`, an optional CUDA backend that reads the
  executor-owned paged KV cache in HND layout, with workspace management,
  capability checks, and plan caching.

`model_executor/attention/flash_attn.py` and `paged_attn.py` contain the
PyTorch reference attention helpers and the paged KV store/lookup primitives.

`model_executor/executor.py` implements `ModelExecutor`:

- Paged prefill over variable-length chunks and one-token paged decode.
- Per-layer KV caches in `[blocks, kv_heads, block_size, head_dim]` layout.
- Block-table and slot-mapping construction from sequence state.
- Copy-on-write of shared partial blocks before writing new KV.
- `execute(SchedulerOutputs)` returning logits keyed by sequence id.

This layer uses `ModelConfig` from `config.py`.

## Sampler and structured output

`model_executor/sampler.py` contains the reference sampler:

- `sample_token` and `Sampler` with temperature, top-k, top-p, and min-p
  filtering.
- One counter-based RNG per request, so seeded draws do not depend on batch
  composition.
- `sample_batch` for per-row sampling.
- Grammar masks applied before the sampling filters.

`structured_output.py` provides the grammar seam:

- `Grammar` protocol with `start`, `allowed_tokens`, `advance`, and `is_final`.
- `TokenSequenceGrammar`, a small reference grammar of explicit allowed token
  sets per step.
- `compile_grammar("1,2|3")` to build a three-step grammar.
- `GrammarCache` for compiled grammars and cached masks.

```python
from inference_engine.structured_output import compile_grammar

grammar = compile_grammar("1,2|3")
state = grammar.start()
mask = grammar.allowed_tokens(state, vocab_size=10)
print(mask.nonzero().flatten().tolist())  # [1, 2]
```

## Latency and step metrics

`observability/metric.py` provides dependency-free metrics:

- `RequestMetrics`: TTFT, ITL, TPOT, end-to-end latency, output-token counts,
  finish reason, and preemptions.
- `LatencySummary`: count, mean, p50, p95, p99, min, and max.
- `MemoryMetrics`, `ComputationMetrics`, `UtilizationMetrics`, and `StepMetrics`
  for KV memory, prefill/decode work, batch/token/KV utilization, prefix-cache
  hit rate, and draft acceptance.
- `MetricsCollector`: request lifecycle recording, JSON snapshots, JSONL step
  traces, and Prometheus text.
- `PrometheusExporter` and `StepTraceWriter` for serving and streaming metrics.

```python
from inference_engine.observability.metric import MetricsCollector

collector = MetricsCollector()
collector.start_request("req-1", prompt_tokens=128)
collector.record_token("req-1")
collector.record_token("req-1")
collector.finish_request("req-1", reason="stop")
print(collector.snapshot()["summary"]["ttft_ms"])
```

## Engine orchestrator and configuration

`config.py` defines the shared configuration types:

- `ModelConfig`: transformer geometry and dtype (`num_heads`, grouped-query
  `num_kv_heads`, `head_dim`, `intermediate_size`, RoPE settings, tied
  embeddings), with derived defaults and validation.
- `SamplingParams`: temperature, top-k, top-p, min-p, seed, stop-token ids,
  grammar, and `max_tokens`.

`engine.py` connects the components into an inference loop:

- `EngineConfig`: model/tokenizer ids, device and dtype, block and batching
  limits, chunked prefill, prefix-cache and attention-backend selection.
- `LLMEngine.from_pretrained`: loads the model, tokenizer, and frontend; builds
  the `BlockManager`, `Scheduler`, and `ModelExecutor`; and resolves EOS token
  ids.
- `LLMEngine.step`: one synchronous continuous-batching step, ordered
  `schedule` → `execute` → sample only when a sequence's computed context is
  complete → append/finish → `post_process`.
- `LLMEngine.add_request`, `abort`, and `generate`: request lifecycle helpers.
  `generate(..., on_token=...)` streams text deltas for one request.
- `StepOutput`, `GenerationResult`, and automatic `MetricsCollector` updates
  (TTFT, TPOT, ITL, end-to-end latency, finish reason, and token counts).

```python
from inference_engine.config import SamplingParams
from inference_engine.engine import EngineConfig, LLMEngine

engine = LLMEngine.from_pretrained(
    EngineConfig(model_id="HuggingFaceTB/SmolLM2-135M-Instruct")
)
request = engine.frontend.prepare_request(
    prompt="Hello",
    sampling_params=SamplingParams(max_tokens=16, temperature=0.0),
)
result = engine.generate(request)
print(result.text)
```

## Benchmark CLI

`benchmark.py` measures sequential single-request latency around real generation
calls:

- Per-run TTFT, TPOT, ITL, and end-to-end latency.
- Mean/p50/p95 summaries via `LatencySummary`.
- Warmup runs, configurable prompt/max tokens/runs, and prefix-cache on/off.
- Human-readable output or JSON via `--json`.

CLI entry point:

```bash
PYTHONPATH=src python -m inference_engine.benchmark \
  --model HuggingFaceTB/SmolLM2-135M-Instruct \
  --max-tokens 32 --runs 3 --warmup 1
```

The CLI uses `SamplingParams` from `config.py` and `EngineConfig`/`LLMEngine`
from `engine.py`.

## FastAPI serving layer

`api.py` exposes an OpenAI-compatible HTTP API over the engine:

- `create_app(engine=None, settings=None)` builds the FastAPI application;
  `app` is the default ASGI app and the `inference-serve` console script runs
  uvicorn.
- `EngineService` owns the engine loop on a dedicated `nano-vllm-engine`
  thread. HTTP handlers submit requests and consume per-request queues without
  blocking the event loop; an engine lock serializes access to the synchronous
  engine.
- Endpoints:
  - `GET /health`
  - `GET /v1/models`
  - `POST /v1/completions`
  - `POST /v1/chat/completions`
- Requests support `max_tokens`/`max_completion_tokens`, temperature, top-k,
  top-p, min-p, seed, stop strings and stop token ids, and streaming. Streaming
  responses use SSE (`text/event-stream`) in OpenAI chunk format and end with
  `data: [DONE]`; non-streaming responses return OpenAI-style JSON with usage.
- `Settings.from_env()` reads `NANO_VLLM_*` environment variables
  (`NANO_VLLM_MODEL` is required; tokenizer, device, dtype, batching, KV cache,
  prefix cache, attention backend, and host/port settings are configurable). If
  `NANO_VLLM_API_KEY` is set, `/v1/*` requires
  `Authorization: Bearer <key>`; `/health` remains public.

```bash
export NANO_VLLM_MODEL=HuggingFaceTB/SmolLM2-135M-Instruct
PYTHONPATH=src .venv/bin/python -c "from inference_engine.api import main; main()"
# or, with the package installed: inference-serve
```

## Terminal chat client

`cli/main.py` is a stdlib-only terminal client for the HTTP server:

- `ChatClient`: `complete()` and `stream()` over `/v1/chat/completions`, with an
  SSE parser, optional bearer token, and configurable URL, model, and timeout.
- Interactive REPL with conversation history and a system prompt; commands are
  `/help`, `/reset`, `/system <text>`, and `/exit` (or `/quit`).
- One-shot mode with `-p/--prompt`; streaming is on by default and can be
  disabled with `--no-stream`. Options include `--max-tokens`,
  `--temperature`, `--top-p`, `--url`, `--model`, and `--api-key`.
- Defaults come from `NANO_VLLM_URL` (`http://127.0.0.1:8000`),
  `NANO_VLLM_MODEL_NAME` (`nano-vllm`), and `NANO_VLLM_API_KEY`. The
  `inference-engine` console script launches the same client.

```bash
PYTHONPATH=src .venv/bin/python -m inference_engine.cli.main \
  --url http://127.0.0.1:8000

PYTHONPATH=src .venv/bin/python -m inference_engine.cli.main \
  -p "Explain paged attention in one sentence" --no-stream
```

## Repository layout

```text
src/inference_engine/
├── config.py
├── frontend.py
├── admission_control.py
├── structured_output.py
├── engine.py
├── api.py
├── benchmark.py
├── cli/
│   └── main.py
├── core/
│   └── sequence.py
├── kv_manager/
│   ├── block.py
│   ├── block_manager.py
│   └── prefix_cache.py
├── scheduler/
│   └── scheduler.py
├── model_executor/
│   ├── model.py
│   ├── model_loader.py
│   ├── executor.py
│   ├── sampler.py
│   └── attention/
│       ├── backend.py
│       ├── flash_attn.py
│       ├── paged_attn.py
│       └── flashinfer_backend.py
└── observability/
    └── metric.py
```

## Development

Python 3.11+ and PyTorch are required for the reference engine; the HTTP
server also needs `fastapi` and `uvicorn`, and Hugging Face model loading needs
`transformers`, `safetensors`, and `tokenizers`. The package is not installed
into the environment, so run from the repo root with `PYTHONPATH=src`.

```bash
python -m venv .venv
.venv/bin/pip install torch numpy
PYTHONPATH=src .venv/bin/python -c "import inference_engine.scheduler.scheduler"
```