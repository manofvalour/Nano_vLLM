"""Attention backend seam and the PyTorch reference implementation.

The executor talks to attention only through :class:`AttentionBackend`. The
reference backend implements the design's prefill/decode signatures with the
paged KV cache as the single source of truth, so it exercises the same block
table lookup path a fused backend will use on GPU.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from itertools import pairwise
from typing import Protocol, runtime_checkable

import torch

from inference_engine.config import ModelConfig

from .flash_attn import flash_attn_paged_decode, flash_attn_prefill
from .flashinfer_backend import FlashInferAttentionBackend


@runtime_checkable
class AttentionBackend(Protocol):
    """The only attention surface the model executor is allowed to call."""

    def __init__(self, cfg: ModelConfig, num_blocks: int) -> None: ...

    def prefill(
        self,
        q: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        cu_seqlens_q: torch.Tensor,
        cu_seqlens_k: torch.Tensor,
        block_tables: torch.Tensor,
    ) -> torch.Tensor: ...

    def decode(
        self,
        q: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        block_tables: torch.Tensor,
        seq_lens: torch.Tensor,
    ) -> torch.Tensor: ...

    def supports(self, cfg: ModelConfig) -> bool: ...


def _as_int_list(values, name: str) -> list[int]:
    tensor = values if isinstance(values, torch.Tensor) else torch.as_tensor(values)
    if tensor.dim() != 1:
        raise ValueError(f"{name} must be one-dimensional")
    if tensor.is_floating_point() or tensor.is_complex():
        raise ValueError(f"{name} must contain integers")
    return [int(value) for value in tensor.tolist()]


def _validate_cu_seqlens(offsets: list[int], total: int, name: str) -> None:
    if len(offsets) < 2:
        raise ValueError(f"{name} must contain at least two offsets")
    if offsets[0] != 0:
        raise ValueError(f"{name} must start at 0")
    if any(later < earlier for earlier, later in pairwise(offsets)):
        raise ValueError(f"{name} must be non-decreasing")
    if offsets[-1] != total:
        raise ValueError(f"{name}[-1] must equal the number of tokens")


class ReferenceAttentionBackend:
    """Pure-PyTorch paged attention used on CPU and as the numerical oracle."""

    def __init__(self, cfg: ModelConfig, num_blocks: int) -> None:
        if num_blocks <= 0:
            raise ValueError("num_blocks must be > 0")
        self.cfg = cfg
        self.num_blocks = int(num_blocks)
        self.softmax_scale = cfg.head_dim**-0.5

    def supports(self, cfg: ModelConfig) -> bool:
        return (
            cfg.num_heads > 0
            and cfg.num_kv_heads > 0
            and cfg.num_heads % cfg.num_kv_heads == 0
            and cfg.head_dim > 0
        )

    def _validate_q(self, q: torch.Tensor) -> None:
        if not isinstance(q, torch.Tensor):
            raise TypeError("q must be a torch.Tensor")
        if q.dim() != 3:
            raise ValueError("q must have shape [tokens, num_heads, head_dim]")
        if q.shape[1] != self.cfg.num_heads or q.shape[2] != self.cfg.head_dim:
            raise ValueError("q heads/head_dim do not match the model config")
        if not q.is_floating_point():
            raise ValueError("q must be a floating-point tensor")

    def _validate_caches(
        self,
        q: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
    ) -> None:
        if k_cache.dim() != 4 or v_cache.dim() != 4:
            raise ValueError("caches must have shape [blocks, kv_heads, block_size, head_dim]")
        if k_cache.shape != v_cache.shape:
            raise ValueError("k_cache and v_cache must have the same shape")
        if k_cache.shape[0] > self.num_blocks:
            raise ValueError("cache has more blocks than the backend was constructed with")
        if k_cache.shape[1] != self.cfg.num_kv_heads:
            raise ValueError("cache kv_heads do not match the model config")
        if k_cache.shape[3] != self.cfg.head_dim:
            raise ValueError("cache head_dim does not match the model config")
        if q.dtype != k_cache.dtype or q.dtype != v_cache.dtype:
            raise ValueError("q and caches must share a dtype")
        if q.device != k_cache.device or q.device != v_cache.device:
            raise ValueError("q and caches must be on the same device")

    def prefill(
        self,
        q: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        cu_seqlens_q: torch.Tensor,
        cu_seqlens_k: torch.Tensor,
        block_tables: torch.Tensor,
    ) -> torch.Tensor:
        self._validate_q(q)
        self._validate_caches(q, k_cache, v_cache)

        q_offsets = _as_int_list(cu_seqlens_q, "cu_seqlens_q")
        k_offsets = _as_int_list(cu_seqlens_k, "cu_seqlens_k")
        _validate_cu_seqlens(q_offsets, q.shape[0], "cu_seqlens_q")
        if len(q_offsets) != len(k_offsets):
            raise ValueError("cu_seqlens_q and cu_seqlens_k must describe the same batch")
        if k_offsets[0] != 0 or any(later < earlier for earlier, later in pairwise(k_offsets)):
            raise ValueError("cu_seqlens_k must start at 0 and be non-decreasing")

        block_tables = (
            block_tables
            if isinstance(block_tables, torch.Tensor)
            else torch.as_tensor(block_tables, dtype=torch.long)
        )
        if block_tables.dim() != 2:
            raise ValueError("block_tables must be two-dimensional")
        if block_tables.is_floating_point() or block_tables.is_complex():
            raise ValueError("block_tables must contain integers")

        batch_size = len(q_offsets) - 1
        if block_tables.shape[0] != batch_size:
            raise ValueError("block_tables must have one row per sequence")

        block_size = k_cache.shape[2]
        num_blocks = k_cache.shape[0]
        key_parts: list[torch.Tensor] = []
        value_parts: list[torch.Tensor] = []

        for index in range(batch_size):
            q_len = q_offsets[index + 1] - q_offsets[index]
            k_len = k_offsets[index + 1] - k_offsets[index]
            if q_len <= 0:
                raise ValueError("prefill chunks must contain at least one query token")
            if k_len < q_len:
                raise ValueError("each prefill chunk needs at least as many keys as queries")

            needed_blocks = math.ceil(k_len / block_size)
            if needed_blocks > block_tables.shape[1]:
                raise ValueError("context length exceeds the block table capacity")

            block_ids = [int(block_id) for block_id in block_tables[index, :needed_blocks]]
            if any(block_id < 0 or block_id >= num_blocks for block_id in block_ids):
                raise ValueError("block table contains an out-of-range block id")

            keys = torch.cat([k_cache[block_id] for block_id in block_ids], dim=1)
            values = torch.cat([v_cache[block_id] for block_id in block_ids], dim=1)
            key_parts.append(keys[:, :k_len, :].transpose(0, 1))
            value_parts.append(values[:, :k_len, :].transpose(0, 1))

        packed_keys = torch.cat(key_parts, dim=0)
        packed_values = torch.cat(value_parts, dim=0)
        return flash_attn_prefill(
            q,
            packed_keys,
            packed_values,
            q_offsets,
            k_offsets,
            causal=True,
            softmax_scale=self.softmax_scale,
        )

    def decode(
        self,
        q: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        block_tables: torch.Tensor,
        seq_lens: torch.Tensor,
    ) -> torch.Tensor:
        self._validate_q(q)
        self._validate_caches(q, k_cache, v_cache)
        if q.shape[0] == 0:
            return q.new_zeros(q.shape)
        return flash_attn_paged_decode(
            q,
            k_cache,
            v_cache,
            block_tables,
            seq_lens,
            softmax_scale=self.softmax_scale,
        )


AttentionBackendFactory = Callable[[ModelConfig, int], AttentionBackend]

_REGISTRY: dict[str, AttentionBackendFactory] = {}


def register_attention_backend(
    name: str,
    factory: AttentionBackendFactory,
    *,
    overwrite: bool = False,
) -> None:
    """Register a backend factory, failing fast on accidental shadowing."""

    if not isinstance(name, str) or not name:
        raise ValueError("backend name must be a non-empty string")
    if not callable(factory):
        raise TypeError("backend factory must be callable")
    if name in _REGISTRY and not overwrite:
        raise ValueError(f"attention backend {name!r} is already registered")
    _REGISTRY[name] = factory


def get_attention_backend(
    name: str,
    cfg: ModelConfig,
    num_blocks: int,
) -> AttentionBackend:
    """Instantiate a backend at load time and reject unsupported configs."""

    if name not in _REGISTRY:
        available = ", ".join(available_attention_backends())
        raise ValueError(f"unknown attention backend {name!r}; available: {available}")

    backend = _REGISTRY[name](cfg, num_blocks)
    if not backend.supports(cfg):
        raise ValueError(f"attention backend {name!r} does not support this model config")
    return backend


def available_attention_backends() -> tuple[str, ...]:
    return tuple(sorted(_REGISTRY))


register_attention_backend("reference", ReferenceAttentionBackend)
register_attention_backend("flashinfer", FlashInferAttentionBackend)

__all__ = [
    "AttentionBackend",
    "AttentionBackendFactory",
    "FlashInferAttentionBackend",
    "ReferenceAttentionBackend",
    "available_attention_backends",
    "get_attention_backend",
    "register_attention_backend",
]
