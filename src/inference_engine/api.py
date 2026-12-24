"""OpenAI-compatible HTTP surface for the reference engine.

The engine step loop is synchronous and owns all mutable scheduling state, so
it runs on one dedicated thread. HTTP handlers submit requests and consume
per-request event queues; streaming handlers adapt those events to SSE.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import queue
import threading
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Annotated, Any

from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi import Request as FastAPIRequest
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, ConfigDict, Field

from inference_engine.config import SamplingParams
from inference_engine.engine import EngineConfig, GenerationResult, LLMEngine, StepOutput
from inference_engine.frontend import FrontendValidationError, Request

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Iterable


# ----------------------------------------------------------------------
# Settings
# ----------------------------------------------------------------------
def _env_bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


@dataclass
class Settings:
    """Server configuration, populated from ``NANO_VLLM_*`` environment variables."""

    model: str = ""
    tokenizer: str | None = None
    served_model_name: str | None = None
    device: str = "auto"
    dtype: str | None = None
    block_size: int = 16
    num_blocks: int = 1024
    max_num_batched_tokens: int = 4096
    max_num_seqs: int = 32
    max_prefill_chunk: int = 2048
    enable_chunked_prefill: bool = True
    enable_prefix_cache: bool = True
    attention_backend: str = "reference"
    max_context_length: int | None = None
    revision: str | None = None
    hf_token: str | None = None
    api_key: str | None = None
    host: str = "0.0.0.0"
    port: int = 8000

    @classmethod
    def from_env(cls) -> Settings:
        return cls(
            model=os.getenv("NANO_VLLM_MODEL", ""),
            tokenizer=os.getenv("NANO_VLLM_TOKENIZER") or None,
            served_model_name=os.getenv("NANO_VLLM_SERVED_MODEL_NAME") or None,
            device=os.getenv("NANO_VLLM_DEVICE", "auto"),
            dtype=os.getenv("NANO_VLLM_DTYPE") or None,
            block_size=int(os.getenv("NANO_VLLM_BLOCK_SIZE", "16")),
            num_blocks=int(os.getenv("NANO_VLLM_NUM_BLOCKS", "1024")),
            max_num_batched_tokens=int(os.getenv("NANO_VLLM_MAX_BATCHED_TOKENS", "4096")),
            max_num_seqs=int(os.getenv("NANO_VLLM_MAX_NUM_SEQS", "32")),
            max_prefill_chunk=int(os.getenv("NANO_VLLM_MAX_PREFILL_CHUNK", "2048")),
            enable_chunked_prefill=_env_bool("NANO_VLLM_CHUNKED_PREFILL", True),
            enable_prefix_cache=_env_bool("NANO_VLLM_PREFIX_CACHE", True),
            attention_backend=os.getenv("NANO_VLLM_ATTENTION_BACKEND", "reference"),
            max_context_length=(
                int(os.environ["NANO_VLLM_MAX_CONTEXT_LENGTH"])
                if os.getenv("NANO_VLLM_MAX_CONTEXT_LENGTH")
                else None
            ),
            revision=os.getenv("NANO_VLLM_REVISION") or None,
            hf_token=os.getenv("HF_TOKEN") or os.getenv("HUGGING_FACE_HUB_TOKEN") or None,
            api_key=os.getenv("NANO_VLLM_API_KEY") or None,
            host=os.getenv("NANO_VLLM_HOST", "0.0.0.0"),
            port=int(os.getenv("NANO_VLLM_PORT", "8000")),
        )

    def engine_config(self) -> EngineConfig:
        if not self.model:
            raise ValueError("NANO_VLLM_MODEL must name a HuggingFace model or local checkpoint")
        return EngineConfig(
            model_id=self.model,
            tokenizer_id=self.tokenizer,
            device=self.device,
            dtype=self.dtype,
            block_size=self.block_size,
            num_blocks=self.num_blocks,
            max_num_batched_tokens=self.max_num_batched_tokens,
            max_num_seqs=self.max_num_seqs,
            max_prefill_chunk=self.max_prefill_chunk,
            enable_chunked_prefill=self.enable_chunked_prefill,
            enable_prefix_cache=self.enable_prefix_cache,
            attention_backend=self.attention_backend,
            served_model_name=self.served_model_name,
            revision=self.revision,
            hf_token=self.hf_token,
            max_context_length=self.max_context_length,
        )


# ----------------------------------------------------------------------
# Request/response schemas
# ----------------------------------------------------------------------
class SamplingFields(BaseModel):
    model_config = ConfigDict(extra="ignore")

    model: str | None = None
    max_tokens: int | None = Field(default=None, ge=0)
    max_completion_tokens: int | None = Field(default=None, ge=0)
    temperature: float = Field(default=1.0, ge=0.0)
    top_p: float = Field(default=1.0, ge=0.0, le=1.0)
    top_k: int = Field(default=-1, ge=-1)
    min_p: float = Field(default=0.0, ge=0.0, le=1.0)
    seed: int | None = None
    stop: str | list[str] | None = None
    stop_token_ids: list[int] | None = None
    stream: bool = False


class CompletionRequest(SamplingFields):
    prompt: str | list[int] | list[str] | None = None
    echo: bool = False
    n: int = Field(default=1, ge=1, le=1)


class ChatMessage(BaseModel):
    model_config = ConfigDict(extra="ignore")
    role: str
    content: str | None = None


class ChatCompletionRequest(SamplingFields):
    messages: list[ChatMessage] = Field(min_length=1)
    n: int = Field(default=1, ge=1, le=1)


# ----------------------------------------------------------------------
# Engine service
# ----------------------------------------------------------------------
@dataclass(frozen=True)
class _EngineError:
    message: str


@dataclass
class _RequestState:
    request: Request
    stop_strings: tuple[str, ...]
    queue: queue.Queue[StepOutput | _EngineError] = field(default_factory=queue.Queue)
    output_token_ids: list[int] = field(default_factory=list)
    text: str = ""
    finished: bool = False
    finish_reason: str | None = None
    created: float = field(default_factory=time.time)


@dataclass(frozen=True)
class StreamChunk:
    delta: str
    text: str
    finished: bool
    finish_reason: str | None


class EngineService:
    """One engine thread plus per-request event queues."""

    def __init__(self, engine: LLMEngine, *, poll_interval: float = 0.05) -> None:
        self.engine = engine
        self.poll_interval = float(poll_interval)
        self._states: dict[str, _RequestState] = {}
        self._state_lock = threading.Lock() #protects access to the request-state dict
        self._engine_lock = threading.Lock() #coordinates access to the engine
        self._wake = threading.Event()  #signals that work may be available
        self._stop = threading.Event()  #signals engine thread to terminate
        self._thread: threading.Thread | None = None    #hels the dedicated engine thread

    # -- lifecycle -----------------------------------------------------
    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._run,
            name="nano-vllm-engine",
            daemon=True,
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._wake.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
            self._thread = None

    # -- requests ------------------------------------------------------
    def submit(self, request: Request, *, stop_strings: Iterable[str] = ()) -> str:
        state = _RequestState(
            request=request,
            stop_strings=tuple(value for value in stop_strings if value),
        )
        #register state
        with self._state_lock:
            self._states[request.request_id] = state
        #submit to engine
        try:
            with self._engine_lock:
                self.engine.add_request(request)
        except Exception:
            with self._state_lock:
                self._states.pop(request.request_id, None)
            raise
        self._wake.set()
        return request.request_id

    def abort(self, request_id: str) -> None:
        with self._engine_lock:
            self.engine.abort(request_id)
        with self._state_lock:
            state = self._states.get(request_id)
        if state is not None and not state.finished:
            state.finished = True
            state.finish_reason = "aborted"
            state.queue.put(
                StepOutput(
                    request_id=request_id,
                    seq_id=-1,
                    output_token_ids=tuple(state.output_token_ids),
                    finished=True,
                    finish_reason="aborted",
                )
            )

    def wait(self, request_id: str) -> GenerationResult:
        state = self._get_state(request_id)
        try:
            while True:
                item = state.queue.get()
                if isinstance(item, _EngineError):
                    raise RuntimeError(item.message)  # noqa: TRY004
                self._apply_event(state, item)
                if state.finished:
                    return self._result(state)
        finally:
            self._drop_state(request_id)

    async def stream(self, request_id: str) -> AsyncIterator[StreamChunk]:
        state = self._get_state(request_id)
        try:
            while True:
                item = await asyncio.to_thread(state.queue.get)
                if isinstance(item, _EngineError):
                    raise RuntimeError(item.message)  # noqa: TRY004
                delta = self._apply_event(state, item)
                if state.finished:
                    yield StreamChunk(
                        delta=delta,
                        text=state.text,
                        finished=True,
                        finish_reason=state.finish_reason or "stop",
                    )
                    return
                if delta:
                    yield StreamChunk(
                        delta=delta,
                        text=state.text,
                        finished=False,
                        finish_reason=None,
                    )
        finally:
            if not state.finished:
                self.abort(request_id)
            self._drop_state(request_id)

    # -- internals -----------------------------------------------------
    def _get_state(self, request_id: str) -> _RequestState:
        with self._state_lock:
            state = self._states.get(request_id)
        if state is None:
            raise ValueError(f"unknown request id {request_id!r}")
        return state

    def _drop_state(self, request_id: str) -> None:
        with self._state_lock:
            self._states.pop(request_id, None)

    def _apply_event(self, state: _RequestState, event: StepOutput) -> str:
        previous = state.text
        state.output_token_ids.extend(event.token_ids)
        full_text = self.engine.frontend.detokenize(state.output_token_ids)

        stop_index = -1
        for stop in state.stop_strings:
            index = full_text.find(stop)
            if index >= 0 and (stop_index < 0 or index < stop_index):
                stop_index = index

        if stop_index >= 0:
            state.text = full_text[:stop_index]
            state.finished = True
            state.finish_reason = "stop"
            self.abort(state.request.request_id)
        else:
            state.text = full_text

        if event.finished:
            state.finished = True
            state.finish_reason = event.finish_reason or "stop"

        if len(state.text) <= len(previous):
            return ""
        return state.text[len(previous) :]

    def _result(self, state: _RequestState) -> GenerationResult:
        return GenerationResult(
            request_id=state.request.request_id,
            text=state.text,
            token_ids=tuple(state.output_token_ids),
            finish_reason=state.finish_reason or "stop",
            prompt_tokens=len(state.request.prompt_ids),
            completion_tokens=len(state.output_token_ids),
        )

    def _run(self) -> None:
        while not self._stop.is_set():
            self._wake.clear()
            if not self.engine.has_unfinished_sequence():
                self._wake.wait(self.poll_interval)
                continue

            try:
                with self._engine_lock:
                    events = self.engine.step()
            except Exception as exc:  # pragma: no cover - failure path
                logger.exception("engine step failed")
                self._fail_all(exc)
                return

            for event in events:
                with self._state_lock:
                    state = self._states.get(event.request_id)
                if state is not None:
                    state.queue.put(event)

    def _fail_all(self, exc: Exception) -> None:
        with self._state_lock:
            states = list(self._states.values())
        for state in states:
            if not state.finished:
                state.finished = True
                state.finish_reason = "error"
                state.queue.put(_EngineError(str(exc)))


# ----------------------------------------------------------------------
# FastAPI application
# ----------------------------------------------------------------------
def get_engine(request: FastAPIRequest) -> LLMEngine:
    """Resolve the engine from app state (set by the lifespan handler)."""

    return request.app.state.engine


def get_service(request: FastAPIRequest) -> EngineService:
    """Resolve the engine service from app state."""

    return request.app.state.service


EngineDep = Annotated[LLMEngine, Depends(get_engine)]
ServiceDep = Annotated[EngineService, Depends(get_service)]


def _resolve_max_tokens(payload: SamplingFields) -> int:
    value = payload.max_completion_tokens
    if value is None:
        value = payload.max_tokens
    return 128 if value is None else int(value)


def _sampling_params(payload: SamplingFields) -> SamplingParams:
    return SamplingParams(
        temperature=payload.temperature,
        top_p=payload.top_p,
        top_k=payload.top_k,
        min_p=payload.min_p,
        seed=payload.seed,
        stop_ids=set(payload.stop_token_ids or ()),
        max_tokens=_resolve_max_tokens(payload),
    )


def _stop_strings(payload: SamplingFields) -> tuple[str, ...]:
    if payload.stop is None:
        return ()
    if isinstance(payload.stop, str):
        return (payload.stop,) if payload.stop else ()
    return tuple(value for value in payload.stop if value)


def _sse(data: dict[str, Any] | str) -> str:
    if isinstance(data, str):
        return f"data: {data}\n\n"
    return f"data: {json.dumps(data, separators=(',', ':'))}\n\n"


def _usage(prompt_tokens: int, completion_tokens: int) -> dict[str, int]:
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
    }


def create_app(*, engine: LLMEngine | None = None, settings: Settings | None = None) -> FastAPI:
    """Build the FastAPI app. Tests inject a prebuilt engine."""

    settings = settings or Settings.from_env()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        active_engine = engine or LLMEngine.from_pretrained(settings.engine_config())
        service = EngineService(active_engine)
        service.start()
        app.state.engine = active_engine
        app.state.service = service
        app.state.settings = settings
        try:
            yield
        finally:
            service.stop()

    app = FastAPI(title="Nano-vLLM", version="0.1.0", lifespan=lifespan)

    def require_api_key(authorization: str | None = Header(default=None)) -> None:
        if settings.api_key is None:
            return
        if authorization != f"Bearer {settings.api_key}":
            raise HTTPException(status_code=401, detail="invalid API key")

    @app.get("/health")
    async def health(current: EngineDep) -> dict[str, Any]:
        return {
            "status": "ok",
            "model": current.served_model_name,
            "device": str(current.executor.device),
            "dtype": str(current.executor.dtype),
            "unfinished": current.has_unfinished_sequence(),
        }

    @app.get("/v1/models", dependencies=[Depends(require_api_key)])
    async def list_models(current: EngineDep) -> dict[str, Any]:
        return {
            "object": "list",
            "data": [
                {
                    "id": current.served_model_name,
                    "object": "model",
                    "created": int(time.time()),
                    "owned_by": "nano-vllm",
                }
            ],
        }

    @app.post("/v1/completions", dependencies=[Depends(require_api_key)])
    async def create_completion(
        payload: CompletionRequest,
        current: EngineDep,
        service: ServiceDep,
    ):
        if payload.prompt is None:
            raise HTTPException(status_code=400, detail="prompt is required")
        if isinstance(payload.prompt, list):
            if not payload.prompt:
                raise HTTPException(status_code=400, detail="prompt must not be empty")
            if isinstance(payload.prompt[0], str):
                raise HTTPException(status_code=400, detail="batch prompts are not supported")
            prompt_ids = payload.prompt
            prompt_text = ""
        else:
            prompt_ids = None
            prompt_text = payload.prompt

        try:
            request = await asyncio.to_thread(
                current.frontend.prepare_request,
                prompt=prompt_text if prompt_ids is None else None,
                prompt_ids=prompt_ids,
                sampling_params=_sampling_params(payload),
                request_id=f"req-{uuid.uuid4().hex}",
            )
            request_id = await asyncio.to_thread(
                service.submit,
                request,
                stop_strings=_stop_strings(payload),
            )
        except FrontendValidationError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        model_name = payload.model or current.served_model_name
        if payload.stream:
            return StreamingResponse(
                _completion_stream(
                    service,
                    request_id,
                    model_name=model_name,
                    prompt_text=request.prompt if payload.echo else "",
                ),
                media_type="text/event-stream",
                headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
            )

        try:
            result = await asyncio.to_thread(service.wait, request_id)
        except (RuntimeError, ValueError) as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

        text = result.text
        if payload.echo:
            text = request.prompt + text
        return {
            "id": f"cmpl-{uuid.uuid4().hex}",
            "object": "text_completion",
            "created": int(time.time()),
            "model": model_name,
            "choices": [
                {
                    "text": text,
                    "index": 0,
                    "logprobs": None,
                    "finish_reason": result.finish_reason,
                }
            ],
            "usage": _usage(result.prompt_tokens, result.completion_tokens),
        }

    @app.post("/v1/chat/completions", dependencies=[Depends(require_api_key)])
    async def create_chat_completion(
        payload: ChatCompletionRequest,
        current: EngineDep,
        service: ServiceDep,
    ):
        messages = [
            {"role": message.role, "content": message.content or ""} for message in payload.messages
        ]
        try:
            request = await asyncio.to_thread(
                current.frontend.prepare_request,
                messages=messages,
                sampling_params=_sampling_params(payload),
                request_id=f"req-{uuid.uuid4().hex}",
            )
            request_id = await asyncio.to_thread(
                service.submit,
                request,
                stop_strings=_stop_strings(payload),
            )
        except FrontendValidationError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        model_name = payload.model or current.served_model_name
        if payload.stream:
            return StreamingResponse(
                _chat_stream(service, request_id, model_name=model_name),
                media_type="text/event-stream",
                headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
            )

        try:
            result = await asyncio.to_thread(service.wait, request_id)
        except (RuntimeError, ValueError) as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

        return {
            "id": f"chatcmpl-{uuid.uuid4().hex}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": model_name,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": result.text},
                    "logprobs": None,
                    "finish_reason": result.finish_reason,
                }
            ],
            "usage": _usage(result.prompt_tokens, result.completion_tokens),
        }

    return app


async def _completion_stream(
    service: EngineService,
    request_id: str,
    *,
    model_name: str,
    prompt_text: str,
) -> AsyncIterator[str]:
    response_id = f"cmpl-{uuid.uuid4().hex}"
    created = int(time.time())

    def chunk(text: str, finish_reason: str | None) -> dict[str, Any]:
        return {
            "id": response_id,
            "object": "text_completion",
            "created": created,
            "model": model_name,
            "choices": [{"text": text, "index": 0, "finish_reason": finish_reason}],
        }

    try:
        if prompt_text:
            yield _sse(chunk(prompt_text, None))
        async for event in service.stream(request_id):
            if event.finished:
                yield _sse(chunk(event.delta, event.finish_reason))
            elif event.delta:
                yield _sse(chunk(event.delta, None))
    except (RuntimeError, ValueError) as exc:
        yield _sse({"error": {"message": str(exc), "type": "engine_error"}})
    yield _sse("[DONE]")


async def _chat_stream(
    service: EngineService,
    request_id: str,
    *,
    model_name: str,
) -> AsyncIterator[str]:
    response_id = f"chatcmpl-{uuid.uuid4().hex}"
    created = int(time.time())

    def chunk(delta: dict[str, Any], finish_reason: str | None) -> dict[str, Any]:
        return {
            "id": response_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model_name,
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
        }

    try:
        yield _sse(chunk({"role": "assistant", "content": ""}, None))
        async for event in service.stream(request_id):
            if event.finished:
                yield _sse(
                    chunk({"content": event.delta} if event.delta else {}, event.finish_reason)
                )
            elif event.delta:
                yield _sse(chunk({"content": event.delta}, None))
    except (RuntimeError, ValueError) as exc:
        yield _sse({"error": {"message": str(exc), "type": "engine_error"}})
    yield _sse("[DONE]")


app = create_app()


def main() -> None:
    """Console entry point for ``inference-serve``."""

    import uvicorn

    settings = Settings.from_env()
    uvicorn.run(
        create_app(settings=settings),
        host=settings.host,
        port=settings.port,
        log_level="info",
    )


__all__ = [
    "ChatCompletionRequest",
    "CompletionRequest",
    "EngineService",
    "Settings",
    "StreamChunk",
    "app",
    "create_app",
    "main",
]
