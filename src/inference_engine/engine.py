"""Synchronous end-to-end generation loop.

The engine owns the frontend, admission control, scheduler, paged model executor,
and sampler. One:meth:`LLMEngine.step` is one scheduler step: plan, execute,
sample, update, emit. The HTTP service and terminal client are thin layers
over this loop.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from inference_engine.config import ModelConfig, SamplingParams
from inference_engine.core.sequence import Sequence, SequenceStatus
from inference_engine.frontend import Frontend, Request
from inference_engine.model_executor.sampler import Sampler
from inference_engine.kv_manager.block_manager import BlockManager
from inference_engine.model_executor.executor import ModelExecutor
from inference_engine.model_executor.model_loader import load_pretrained_model
from inference_engine.observability.metric import MetricsCollector
from inference_engine.scheduler.scheduler import Scheduler

if TYPE_CHECKING:
    from collections.abc import Callable

_DTYPE_MAP = {
    "float32": torch.float32,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
}

_FINISH_REASONS = {
    SequenceStatus.FINISHED_STOPPED: "stop",
    SequenceStatus.FINISHED_LENGTH_CAPPED: "length",
    SequenceStatus.FINISHED_ABORTED: "aborted",
    SequenceStatus.FINISHED_IGNORED: "ignored",
}


@dataclass
class EngineConfig:
    """Everything needed to build an engine from a HuggingFace checkpoint."""

    # model loading config
    model_id: str | None = None
    tokenizer_id: str | None = None
    device: str = "auto"
    dtype: str | None = None

    # memory and batching config
    block_size: int = 16
    num_blocks: int = 1024
    max_num_batched_tokens: int = 4096
    max_num_seqs: int = 32

    # prefill config
    max_prefill_chunk: int = 2048
    enable_chunked_prefill: bool = True

    # prefix caching
    enable_prefix_cache: bool = True

    attention_backend: str = "reference"
    served_model_name: str | None = None
    eos_token_ids: tuple[int, ...] = ()
    trust_remote_code: bool = True
    revision: str | None = None
    hf_token: str | None = None
    max_context_length: int | None = None

    def resolve_device(self) -> str:
        if self.device != "auto":
            return self.device
        return "cuda" if torch.cuda.is_available() else "cpu"

    def resolve_dtype(self) -> str:
        if self.dtype is not None:
            return self.dtype
        return "float16" if self.resolve_device().startswith("cuda") else "float32"


@dataclass(frozen=True)
class StepOutput:
    """Tokens and lifecycle changes produced by one engine step."""

    request_id: str
    seq_id: int
    token_ids: tuple[int, ...] = ()
    output_token_ids: tuple[int, ...] = ()
    finished: bool = False
    finish_reason: str | None = None


@dataclass(frozen=True)
class GenerationResult:
    """Final output for one request."""

    request_id: str
    text: str
    token_ids: tuple[int, ...]
    finish_reason: str
    prompt_tokens: int
    completion_tokens: int
    ttft_ms: float | None = None
    tpot_ms: float = 0.0
    itl_ms: tuple[float, ...] = ()
    e2e_latency_ms: float | None = None


class LLMEngine:
    """Continuous-batching generation engine over the paged reference executor."""

    def __init__(
        self,
        frontend: Frontend,
        scheduler: Scheduler,
        executor: ModelExecutor,
        *,
        eos_token_ids: tuple[int, ...] | set[int] | list[int] = (),
        served_model_name: str = "nano-vllm",
        metrics: MetricsCollector | None = None,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.frontend = frontend
        self.scheduler = scheduler
        self.executor = executor
        self.sampler = Sampler(device=executor.device)
        self.eos_token_ids = {int(token_id) for token_id in eos_token_ids}
        self.served_model_name = served_model_name
        self.model_config: ModelConfig = executor.config
        self._clock = clock
        self.metrics = metrics if metrics is not None else MetricsCollector(clock=clock)

        self._next_seq_id = 1
        self._requests: dict[str, Sequence] = {}
        self._seq_to_request: dict[int, str] = {}
        # maintained two mapping becuase different part of the inference engine use different identifiers

    # ------------------------------------------------------------------
    # Initializing the Construction
    # ------------------------------------------------------------------
    @classmethod
    def from_pretrained(cls, config: EngineConfig) -> LLMEngine:
        """Build a frontend, model executor, block manager, and scheduler."""

        if not config.model_id:
            raise ValueError("EngineConfig.model_id is required")

        device = config.resolve_device()
        dtype_name = config.resolve_dtype()
        if dtype_name not in _DTYPE_MAP:
            raise ValueError(f"unsupported dtype {dtype_name!r}")
        dtype = _DTYPE_MAP[dtype_name]

        model_config, model = load_pretrained_model(
            config.model_id,
            device=device,
            dtype=dtype,
            revision=config.revision,
            token=config.hf_token,
        )

        # load the tokenizer
        frontend = Frontend.from_pretrained(
            config.tokenizer_id or config.model_id,
            revision=config.revision,
            token=config.hf_token,
            trust_remote_code=config.trust_remote_code,
            max_context_length=config.max_context_length or model_config.max_position_embeddings,
        )
        frontend.model_id = config.model_id

        # initialize the blockmanager
        block_manager = BlockManager(
            num_blocks=config.num_blocks,
            block_size=config.block_size,
        )
        # initialize the scheduler
        scheduler = Scheduler(
            block_size=config.block_size,
            max_num_batched_tokens=config.max_num_batched_tokens,
            max_num_seqs=config.max_num_seqs,
            max_prefill_chunk=config.max_prefill_chunk,
            enable_chunked_prefill=config.enable_chunked_prefill,
            block_manager=block_manager,
            enable_prefix_cache=config.enable_prefix_cache,
        )
        # initialize the model executor
        executor = ModelExecutor(
            model_config,
            block_manager,
            attention_backend=config.attention_backend,
            model=model,
            device=device,
            dtype=dtype,
        )

        eos_token_ids = set(config.eos_token_ids)
        if not eos_token_ids:
            eos_token_id = getattr(frontend.tokenizer, "eos_token_id", None)
            if eos_token_id is not None:
                eos_token_ids.add(int(eos_token_id))

        served_model_name = config.served_model_name or config.model_id
        return cls(
            frontend,
            scheduler,
            executor,
            eos_token_ids=eos_token_ids,
            served_model_name=served_model_name,
        )

    # ------------------------------------------------------------------
    # Request lifecycle
    # ------------------------------------------------------------------
    def add_request(self, request: Request) -> str:
        """Register a normalized, tokenized, and validated request with the scheduler."""

        # validating the request
        if not isinstance(request, Request):
            raise TypeError("add_request expects a frontend.Request")
        if request.request_id in self._requests:
            raise ValueError(f"duplicate request id {request.request_id!r}")
        if not request.prompt_ids:
            raise ValueError("request must contain at least one prompt token")

        # preparing the sampling parameters
        params = request.sampling_params
        if not isinstance(params, SamplingParams):
            params = SamplingParams(max_tokens=request.max_new_tokens)
        else:
            params = SamplingParams(
                temperature=params.temperature,
                top_p=params.top_p,
                top_k=params.top_k,
                min_p=params.min_p,
                seed=params.seed,
                stop_ids=set(params.stop_ids),
                grammar=params.grammar,
                max_tokens=params.max_tokens,
            )
        if params.max_tokens is None:
            params.max_tokens = request.max_new_tokens
        if self.eos_token_ids:
            params.stop_ids.update(self.eos_token_ids)

        # create sequences
        seq = Sequence(
            seq_id=self._next_seq_id,
            prompt=request.prompt,
            prompt_token_ids=request.prompt_ids,
            sampling_params=params,
            priority=request.priority,
            arrival_time=request.arrival_ts,
        )
        self._next_seq_id += 1  # incrementing
        self._requests[request.request_id] = (
            seq  # mapping our request dataclass created to sequence
        )
        self._seq_to_request[seq.seq_id] = request.request_id

        # A completed request id may be reused; start a fresh metric record.
        self.metrics.discard_request(request.request_id)
        self.metrics.start_request(
            request.request_id,
            prompt_tokens=len(request.prompt_ids),
            arrival_ts=request.arrival_ts,
        )

        # register the request with the scheduler
        self.scheduler.seq_group(seq)
        return request.request_id

    def abort(self, request_id: str) -> bool:
        """Abort a live request and release its block references.
        return True if abort succesful and False if abort is not successful"""

        seq = self._requests.pop(request_id, None)
        if seq is None:
            return False
        self.scheduler.abort(seq)
        self._seq_to_request.pop(seq.seq_id, None)
        self.sampler.reset(request_id)
        self._record_finish(request_id, "aborted")
        return True

    def has_unfinished_sequence(self) -> bool:
        return self.scheduler.has_unfinished_sequence()

    # ------------------------------------------------------------------
    # Execution
    # ------------------------------------------------------------------
    def step(self) -> list[StepOutput]:
        """Run one scheduler step and return token/finish events."""

        # scheduling the requests/sequences
        outputs = self.scheduler.schedule()
        scheduled = [
            *outputs.prefill_seqs,
            *outputs.chunked_prefill_seqs,
            *outputs.decode_seqs,
            *outputs.swapped_in_seqs,
        ]
        if not scheduled:
            if outputs.preempted_seqs or outputs.swapped_out_seqs:
                return []
            if self.scheduler.has_unfinished_sequence():
                raise RuntimeError("scheduler made no progress; KV cache may be exhausted")
            return []

        # execute the request
        logits = self.executor.execute(outputs)
        events: list[StepOutput] = []

        for seq in scheduled:
            request_id = self._seq_to_request.get(seq.seq_id)
            if request_id is None:
                continue
            row = logits.get(seq.seq_id)
            if row is None:
                continue

            scheduled_tokens = int(outputs.num_scheduled_tokens.get(seq.seq_id, 0))
            if scheduled_tokens <= 0:
                continue
            completes_context = seq.num_computed_tokens + scheduled_tokens >= seq.total_len
            if not completes_context:
                continue

            if seq.check_finished():
                event = self._event(seq, request_id, token_ids=())
                if event.finished:
                    self._record_finish(request_id, event.finish_reason)
                events.append(event)
                continue

            # sampling the tokens
            token = self.sampler.sample(
                row,
                seq.sampling_params,
                request_id=request_id,
            )
            self.metrics.record_token(request_id, timestamp=self._clock())
            seq.append_token(token)
            seq.check_finished()
            event = self._event(seq, request_id, token_ids=(token,))
            if event.finished:
                self._record_finish(request_id, event.finish_reason)
            events.append(event)

        self.scheduler.post_process(outputs)

        for event in events:
            if not event.finished:
                continue
            seq = self._requests.pop(event.request_id, None)
            if seq is not None:
                self._seq_to_request.pop(seq.seq_id, None)
            self.sampler.reset(event.request_id)

        return events

    def generate(
        self,
        request: Request,
        *,
        on_token: Callable[[str, str], None] | None = None,
    ) -> GenerationResult:
        """Run one request to completion, optionally streaming text deltas."""

        request_id = self.add_request(request)
        token_ids: list[int] = []
        previous_text = ""

        while True:
            events = self.step()
            for event in events:
                if event.request_id != request_id:
                    continue
                token_ids.extend(event.token_ids)
                text = self.frontend.detokenize(token_ids)
                if on_token is not None:
                    on_token(text[len(previous_text) :], text)
                previous_text = text
                if event.finished:
                    metrics = self._request_metrics(request_id)
                    return GenerationResult(
                        request_id=request_id,
                        text=text,
                        token_ids=tuple(token_ids),
                        finish_reason=event.finish_reason or "stop",
                        prompt_tokens=len(request.prompt_ids),
                        completion_tokens=len(token_ids),
                        ttft_ms=metrics.ttft_ms if metrics is not None else None,
                        tpot_ms=metrics.tpot_ms if metrics is not None else 0.0,
                        itl_ms=metrics.itl_ms if metrics is not None else (),
                        e2e_latency_ms=(metrics.e2e_latency_ms if metrics is not None else None),
                    )

            if not self.has_unfinished_sequence():
                raise RuntimeError(
                    f"request {request_id!r} stopped without producing a finish event"
                )

    # ------------------------------------------------------------------
    # Helper functions
    # ------------------------------------------------------------------
    def _request_metrics(self, request_id: str):
        try:
            return self.metrics.request(request_id)
        except KeyError:
            return None

    def _record_finish(self, request_id: str, reason: str | None) -> None:
        metrics = self._request_metrics(request_id)
        if metrics is None or metrics.is_finished:
            return
        self.metrics.finish_request(request_id, timestamp=self._clock(), reason=reason)

    def _event(
        self,
        seq: Sequence,
        request_id: str,
        *,
        token_ids: tuple[int, ...],
    ) -> StepOutput:
        finished = seq.is_finished
        return StepOutput(
            request_id=request_id,
            seq_id=seq.seq_id,
            token_ids=token_ids,
            output_token_ids=tuple(seq.output_token_ids),
            finished=finished,
            finish_reason=_FINISH_REASONS.get(seq.status) if finished else None,
        )


def build_demo_engine(
    model_id: str,
    *,
    device: str = "auto",
    dtype: str | None = None,
    num_blocks: int = 512,
    **kwargs,
) -> LLMEngine:
    """Small convenience wrapper used by the Modal smoke test and docs."""

    return LLMEngine.from_pretrained(
        EngineConfig(
            model_id=model_id,
            device=device,
            dtype=dtype,
            num_blocks=num_blocks,
            **kwargs,
        )
    )


__all__ = [
    "EngineConfig",
    "GenerationResult",
    "LLMEngine",
    "StepOutput",
    "build_demo_engine",
]
