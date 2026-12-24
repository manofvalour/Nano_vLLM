"""Tiny CPU engine fixtures shared by the engine and API tests."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F

from inference_engine.config import ModelConfig, SamplingParams
from inference_engine.engine import LLMEngine
from inference_engine.frontend import Frontend, Request
from inference_engine.kv_manager.block_manager import BlockManager
from inference_engine.model_executor.executor import ModelExecutor
from inference_engine.model_executor.model import ReferenceModel
from inference_engine.scheduler.scheduler import Scheduler

if TYPE_CHECKING:
    from collections.abc import Iterable


class CharTokenizer:
    """ASCII tokenizer: one character per token, so detokenization is stable."""

    eos_token_id = 0

    def encode(self, text: str) -> list[int]:
        return [ord(char) for char in text]

    def decode(self, token_ids: Iterable[int], skip_special_tokens: bool = True) -> str:
        return "".join(
            chr(int(token_id))
            for token_id in token_ids
            if not (skip_special_tokens and int(token_id) == 0)
        )


def tiny_config() -> ModelConfig:
    return ModelConfig(
        vocab_size=128,
        hidden_size=8,
        num_layers=2,
        num_heads=2,
        num_kv_heads=1,
        head_dim=4,
        intermediate_size=16,
        max_position_embeddings=64,
        dtype="float32",
    )


def build_tiny_engine(
    *,
    seed: int = 0,
    block_size: int = 4,
    num_blocks: int = 64,
    enable_prefix_cache: bool = True,
    eos_token_ids: Iterable[int] = (0,),
) -> tuple[LLMEngine, ReferenceModel, ModelConfig, BlockManager]:
    config = tiny_config()
    torch.manual_seed(seed)
    model = ReferenceModel(config).eval()
    manager = BlockManager(num_blocks=num_blocks, block_size=block_size)
    scheduler = Scheduler(
        block_size=block_size,
        max_num_batched_tokens=64,
        max_num_seqs=8,
        max_prefill_chunk=4,
        block_manager=manager,
        enable_prefix_cache=enable_prefix_cache,
    )
    executor = ModelExecutor(config, manager, model=model)
    frontend = Frontend(
        tokenizer=CharTokenizer(),
        max_context_length=config.max_position_embeddings,
        default_max_new_tokens=8,
    )
    engine = LLMEngine(
        frontend,
        scheduler,
        executor,
        eos_token_ids=eos_token_ids,
        served_model_name="tiny",
    )
    return engine, model, config, manager


def make_request(
    engine: LLMEngine,
    prompt: str | None = None,
    *,
    messages: list[dict[str, str]] | None = None,
    max_tokens: int = 8,
    temperature: float = 0.0,
    stop_ids: Iterable[int] | None = None,
    request_id: str | None = None,
) -> Request:
    params = SamplingParams(
        temperature=temperature,
        max_tokens=max_tokens,
        stop_ids=set(stop_ids or ()),
    )
    return engine.frontend.prepare_request(
        prompt=prompt,
        messages=messages,
        sampling_params=params,
        request_id=request_id,
    )


def dense_logits(
    model: ReferenceModel,
    config: ModelConfig,
    token_ids: list[int],
) -> torch.Tensor:
    input_ids = torch.tensor(token_ids, dtype=torch.long)
    positions = torch.arange(len(token_ids))
    seq_len = len(token_ids)
    group_size = config.num_heads // config.num_kv_heads
    mask = torch.tril(torch.ones(seq_len, seq_len, dtype=torch.bool))

    def attention_fn(layer_idx, q, k, v):
        del layer_idx
        query = q.transpose(0, 1).unsqueeze(0)
        key = k.repeat_interleave(group_size, dim=1).transpose(0, 1).unsqueeze(0)
        value = v.repeat_interleave(group_size, dim=1).transpose(0, 1).unsqueeze(0)
        attended = F.scaled_dot_product_attention(
            query,
            key,
            value,
            attn_mask=mask,
            scale=config.head_dim**-0.5,
        )
        return attended.squeeze(0).transpose(0, 1)

    return model(input_ids, positions, attention_fn)


def greedy_tokens(
    model: ReferenceModel,
    config: ModelConfig,
    prompt_ids: list[int],
    max_tokens: int,
    *,
    stop_on_eos: bool = True,
) -> list[int]:
    history = list(prompt_ids)
    output: list[int] = []
    for _ in range(max_tokens):
        token = int(dense_logits(model, config, history)[-1].argmax())
        output.append(token)
        history.append(token)
        if stop_on_eos and token == 0:
            break
    return output
