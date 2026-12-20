"""Reference transformer graph used by the model executor.

The graph is deliberately small and dependency-free: Llama-style pre-norm
blocks, RMSNorm, rotary embeddings, grouped-query attention, and a SwiGLU MLP.
Attention itself is injected as a callback so the same MLP/GEMM path serves
both the varlen prefill and paged decode executor paths.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F
from torch import nn

if TYPE_CHECKING:
    from inference_engine.config import ModelConfig

AttentionFn = Callable[[int, torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]


class RMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = float(eps)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        dtype = hidden.dtype
        hidden = hidden.float()
        variance = hidden.pow(2).mean(dim=-1, keepdim=True)
        normalized = hidden * torch.rsqrt(variance + self.eps)
        return (normalized * self.weight.float()).to(dtype)


class RotaryEmbedding(nn.Module):
    def __init__(self, head_dim: int, theta: float, max_position_embeddings: int) -> None:
        super().__init__()
        self.head_dim = int(head_dim)
        self.max_position_embeddings = int(max_position_embeddings)
        inv_freq = 1.0 / (
            float(theta) ** (torch.arange(0, self.head_dim, 2, dtype=torch.float32) / self.head_dim)
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, positions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if positions.numel() > 0 and int(positions.max()) >= self.max_position_embeddings:
            raise ValueError("position exceeds max_position_embeddings")

        frequencies = torch.outer(
            positions.float(),
            self.inv_freq.to(device=positions.device, dtype=torch.float32),
        )
        embeddings = torch.cat((frequencies, frequencies), dim=-1)
        return embeddings.cos(), embeddings.sin()


def apply_rotary_pos_emb(
    tensor: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    """Apply rotary embeddings to ``[tokens, heads, head_dim]`` tensors."""

    if tensor.shape[-1] % 2 != 0:
        raise ValueError("rotary embeddings require an even head_dim")
    if cos.shape != sin.shape or cos.shape[-1] != tensor.shape[-1]:
        raise ValueError("cos/sin must have shape [tokens, head_dim]")

    cos = cos.to(dtype=tensor.dtype).unsqueeze(1)
    sin = sin.to(dtype=tensor.dtype).unsqueeze(1)
    half = tensor.shape[-1] // 2
    rotated = torch.cat((-tensor[..., half:], tensor[..., :half]), dim=-1)
    return tensor * cos + rotated * sin


class Attention(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.q_proj = nn.Linear(config.hidden_size, config.num_heads * config.head_dim, bias=False)
        self.k_proj = nn.Linear(
            config.hidden_size, config.num_kv_heads * config.head_dim, bias=False
        )
        self.v_proj = nn.Linear(
            config.hidden_size, config.num_kv_heads * config.head_dim, bias=False
        )
        self.o_proj = nn.Linear(config.num_heads * config.head_dim, config.hidden_size, bias=False)

    def forward(
        self,
        hidden: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attention_fn: AttentionFn,
        layer_idx: int,
    ) -> torch.Tensor:
        num_tokens = hidden.shape[0]
        query = self.q_proj(hidden).view(num_tokens, self.config.num_heads, self.config.head_dim)
        key = self.k_proj(hidden).view(num_tokens, self.config.num_kv_heads, self.config.head_dim)
        value = self.v_proj(hidden).view(num_tokens, self.config.num_kv_heads, self.config.head_dim)

        query = apply_rotary_pos_emb(query, cos, sin)
        key = apply_rotary_pos_emb(key, cos, sin)

        attended = attention_fn(layer_idx, query, key, value)
        return self.o_proj(attended.reshape(num_tokens, -1))


class MLP(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(hidden)) * self.up_proj(hidden))


class TransformerBlock(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.input_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.self_attn = Attention(config)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.mlp = MLP(config)

    def forward(
        self,
        hidden: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attention_fn: AttentionFn,
        layer_idx: int,
    ) -> torch.Tensor:
        hidden = hidden + self.self_attn(
            self.input_layernorm(hidden),
            cos,
            sin,
            attention_fn,
            layer_idx,
        )
        return hidden + self.mlp(self.post_attention_layernorm(hidden))


class ReferenceModel(nn.Module):
    """A Llama-shaped transformer with attention injected per layer."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList([TransformerBlock(config) for _ in range(config.num_layers)])
        self.norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.rotary_emb = RotaryEmbedding(
            config.head_dim,
            config.rope_theta,
            config.max_position_embeddings,
        )

        if config.tie_word_embeddings:
            self.lm_head.weight = self.embed_tokens.weight

        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        attention_fn: AttentionFn,
    ) -> torch.Tensor:
        if input_ids.dim() != 1:
            raise ValueError("input_ids must have shape [tokens]")
        if positions.shape != input_ids.shape:
            raise ValueError("positions and input_ids must have the same length")

        hidden = self.embed_tokens(input_ids)
        cos, sin = self.rotary_emb(positions)
        for layer_idx, layer in enumerate(self.layers):
            hidden = layer(hidden, cos, sin, attention_fn, layer_idx)
        hidden = self.norm(hidden)
        return self.lm_head(hidden)


__all__ = [
    "MLP",
    "Attention",
    "RMSNorm",
    "ReferenceModel",
    "RotaryEmbedding",
    "TransformerBlock",
    "apply_rotary_pos_emb",
]
