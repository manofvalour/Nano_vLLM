"""Model executor: one transformer graph, two execution paths.

Prefill packs variable-length query chunks and reads the full context from the
paged KV cache; decode runs one token per sequence with paged attention. Both
paths share the same model weights, RMSNorm/RoPE/SwiGLU code, and attention
backend seam. The executor owns the KV cache tensors and the copy-on-write
needed when a shared prefix block is extended.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from typing import TYPE_CHECKING

import torch

from inference_engine.model_executor.attention.backend import (
    AttentionBackend,
    get_attention_backend,
)
from inference_engine.model_executor.attention.paged_attn import store_kvcache
from inference_engine.model_executor.model import ReferenceModel
from inference_engine.model_executor.model_loader import load_model

if TYPE_CHECKING:
    from pathlib import Path

    from inference_engine.config import ModelConfig
    from inference_engine.core.sequence import SchedulerOutputs, Sequence
    from inference_engine.kv_manager.block_manager import BlockManager

TokenCounts = Mapping[int, int] | int | None


class ModelExecutor:
    """Execute scheduler plans against a paged KV cache."""

    def __init__(
        self,
        config: ModelConfig,
        block_manager: BlockManager | None = None,
        *,
        block_size: int | None = None,
        num_blocks: int | None = None,
        attention_backend: str | AttentionBackend = "reference",
        model: ReferenceModel | None = None,
        device: str | torch.device = "cpu",
        dtype: torch.dtype | None = None,
        state_dict: Mapping[str, torch.Tensor] | None = None,
        weights_path: str | Path | None = None,
    ) -> None:
        if block_manager is not None:
            if block_size is not None and int(block_size) != block_manager.block_size:
                raise ValueError("block_size must match block_manager.block_size")
            if num_blocks is not None and int(num_blocks) != block_manager.num_blocks:
                raise ValueError("num_blocks must match block_manager.num_blocks")
            block_size = block_manager.block_size
            num_blocks = block_manager.num_blocks

        if block_size is None or num_blocks is None:
            raise ValueError("provide block_manager or both block_size and num_blocks")
        if int(block_size) <= 0:
            raise ValueError("block_size must be > 0")
        if int(num_blocks) <= 0:
            raise ValueError("num_blocks must be > 0")
        if model is not None and (state_dict is not None or weights_path is not None):
            raise ValueError("pass either model or weights, not both")

        self.config = config
        self.block_manager = block_manager
        self.block_size = int(block_size)
        self.num_blocks = int(num_blocks)
        self.device = torch.device(device)
        self.dtype = dtype if dtype is not None else config.torch_dtype
        if self.dtype not in (torch.float32, torch.float16, torch.bfloat16):
            raise ValueError(f"unsupported executor dtype {self.dtype}")

        if isinstance(attention_backend, str):
            self.attention_backend = get_attention_backend(
                attention_backend, config, self.num_blocks
            )
        else:
            if not attention_backend.supports(config):
                raise ValueError("attention backend does not support this model config")
            self.attention_backend = attention_backend

        if model is not None:
            self.model = model
        elif state_dict is not None or weights_path is not None:
            self.model = load_model(
                config,
                state_dict=state_dict,
                path=weights_path,
                device=self.device,
                dtype=self.dtype,
            )
        else:
            self.model = ReferenceModel(config)

        self.model.to(device=self.device, dtype=self.dtype)
        self.model.eval()
        self.model.requires_grad_(False)

        cache_shape = (
            self.num_blocks,
            config.num_kv_heads,
            self.block_size,
            config.head_dim,
        )
        self.k_caches = [
            torch.zeros(cache_shape, dtype=self.dtype, device=self.device)
            for _ in range(config.num_layers)
        ]
        self.v_caches = [
            torch.zeros(cache_shape, dtype=self.dtype, device=self.device)
            for _ in range(config.num_layers)
        ]

    # ------------------------------------------------------------------
    # Weights and cache lifecycle
    # ------------------------------------------------------------------
    def load_weights(
        self,
        *,
        state_dict: Mapping[str, torch.Tensor] | None = None,
        path: str | Path | None = None,
        strict: bool = True,
    ) -> None:
        """Replace the model weights without touching the KV cache layout."""

        self.model = load_model(
            self.config,
            state_dict=state_dict,
            path=path,
            device=self.device,
            dtype=self.dtype,
            strict=strict,
        )

    def reset_kv_cache(self) -> None:
        for cache in [*self.k_caches, *self.v_caches]:
            cache.zero_()

    # ------------------------------------------------------------------
    # Execution
    # ------------------------------------------------------------------
    @torch.inference_mode()
    def prefill(
        self,
        seqs: Iterable[Sequence],
        num_scheduled_tokens: TokenCounts = None,
    ) -> dict[int, torch.Tensor]:
        """Run packed variable-length prefill and return last-token logits."""

        plans: list[tuple[Sequence, int, int]] = []
        for seq in seqs:
            start = int(seq.num_computed_tokens)
            remaining = seq.total_len - start
            if remaining <= 0:
                continue

            if isinstance(num_scheduled_tokens, Mapping):
                count = int(num_scheduled_tokens.get(seq.seq_id, remaining))
            elif num_scheduled_tokens is None:
                count = remaining
            else:
                count = int(num_scheduled_tokens)

            count = min(count, remaining)
            if count <= 0:
                continue
            plans.append((seq, start, start + count))

        if not plans:
            return {}

        for seq, start, end in plans:
            self._ensure_writable_range(seq, start, end)

        input_ids: list[int] = []
        positions: list[int] = []
        cu_seqlens_q = [0]
        cu_seqlens_k = [0]
        context_lens: list[int] = []
        slot_mappings: list[torch.Tensor] = []

        for seq, start, end in plans:
            history = self._token_history(seq)
            if end > len(history):
                raise ValueError(f"sequence {seq.seq_id} has no token at position {end - 1}")
            tokens = history[start:end]
            input_ids.extend(tokens)
            positions.extend(range(start, end))
            cu_seqlens_q.append(cu_seqlens_q[-1] + len(tokens))
            cu_seqlens_k.append(cu_seqlens_k[-1] + end)
            context_lens.append(end)
            slot_mappings.append(self._slot_mapping(seq, start, end))

        block_tables = self._block_tables(
            [seq for seq, _, _ in plans],
            context_lens,
        )
        slot_mapping = torch.cat(slot_mappings, dim=0)
        input_ids_tensor = torch.tensor(input_ids, dtype=torch.long, device=self.device)
        positions_tensor = torch.tensor(positions, dtype=torch.long, device=self.device)
        cu_q = torch.tensor(cu_seqlens_q, dtype=torch.long, device=self.device)
        cu_k = torch.tensor(cu_seqlens_k, dtype=torch.long, device=self.device)

        def attention_fn(layer_idx: int, q, k, v):
            self._store_kv(layer_idx, k, v, slot_mapping)
            return self.attention_backend.prefill(
                q,
                self.k_caches[layer_idx],
                self.v_caches[layer_idx],
                cu_q,
                cu_k,
                block_tables,
            )

        logits = self.model(input_ids_tensor, positions_tensor, attention_fn)
        return {
            seq.seq_id: logits[cu_seqlens_q[index + 1] - 1]
            for index, (seq, _, _) in enumerate(plans)
        }

    @torch.inference_mode()
    def decode(self, seqs: Iterable[Sequence]) -> dict[int, torch.Tensor]:
        """Run one paged-attention token per sequence and return next logits."""

        plans = list(seqs)
        if not plans:
            return {}

        for seq in plans:
            if seq.total_len <= 0:
                raise ValueError(f"sequence {seq.seq_id} has no tokens to decode")
            position = seq.total_len - 1
            if position >= self.config.max_position_embeddings:
                raise ValueError("position exceeds max_position_embeddings")
            if position >= len(seq.block_table) * self.block_size:
                raise ValueError(
                    f"block table for sequence {seq.seq_id} does not cover position {position}"
                )
            self._ensure_writable_range(seq, position, position + 1)

        input_ids = [self._token_history(seq)[-1] for seq in plans]
        positions = [seq.total_len - 1 for seq in plans]
        seq_lens = [seq.total_len for seq in plans]
        block_tables = self._block_tables(plans, seq_lens)
        slot_mapping = torch.cat(
            [self._slot_mapping(seq, seq.total_len - 1, seq.total_len) for seq in plans],
            dim=0,
        )
        input_ids_tensor = torch.tensor(input_ids, dtype=torch.long, device=self.device)
        positions_tensor = torch.tensor(positions, dtype=torch.long, device=self.device)
        seq_lens_tensor = torch.tensor(seq_lens, dtype=torch.long, device=self.device)

        def attention_fn(layer_idx: int, q, k, v):
            self._store_kv(layer_idx, k, v, slot_mapping)
            return self.attention_backend.decode(
                q,
                self.k_caches[layer_idx],
                self.v_caches[layer_idx],
                block_tables,
                seq_lens_tensor,
            )

        logits = self.model(input_ids_tensor, positions_tensor, attention_fn)
        return {seq.seq_id: logits[index] for index, seq in enumerate(plans)}

    def execute(self, outputs: SchedulerOutputs) -> dict[int, torch.Tensor]:
        """Execute a scheduler plan and return logits keyed by sequence id."""

        result: dict[int, torch.Tensor] = {}
        prefill_seqs = [*outputs.prefill_seqs, *outputs.chunked_prefill_seqs]
        if prefill_seqs:
            result.update(self.prefill(prefill_seqs, outputs.num_scheduled_tokens))

        decode_seqs = [*outputs.decode_seqs, *outputs.swapped_in_seqs]
        if decode_seqs:
            result.update(self.decode(decode_seqs))
        return result

    # ------------------------------------------------------------------
    # Paged-cache helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _token_history(seq: Sequence) -> list[int]:
        return [*seq.prompt_token_ids, *seq.output_token_ids]

    def _block_tables(
        self,
        seqs: list[Sequence],
        lengths: list[int],
    ) -> torch.Tensor:
        max_blocks = max(math.ceil(length / self.block_size) for length in lengths)
        rows: list[list[int]] = []
        for seq, length in zip(seqs, lengths, strict=True):
            needed = math.ceil(length / self.block_size)
            if needed > len(seq.block_table):
                raise ValueError(
                    f"block table for sequence {seq.seq_id} does not cover {length} tokens"
                )
            row = [int(block_id) for block_id in seq.block_table[:needed]]
            row.extend([0] * (max_blocks - needed))
            rows.append(row)
        return torch.tensor(rows, dtype=torch.long, device=self.device)

    def _slot_mapping(self, seq: Sequence, start: int, end: int) -> torch.Tensor:
        slots: list[int] = []
        for position in range(start, end):
            logical_index = position // self.block_size
            if logical_index >= len(seq.block_table):
                raise ValueError(
                    f"block table for sequence {seq.seq_id} does not cover position {position}"
                )
            block_id = int(seq.block_table[logical_index])
            slots.append(block_id * self.block_size + position % self.block_size)
        return torch.tensor(slots, dtype=torch.long, device=self.device)

    def _store_kv(
        self,
        layer_idx: int,
        keys: torch.Tensor,
        values: torch.Tensor,
        slot_mapping: torch.Tensor,
    ) -> None:
        store_kvcache(
            keys,
            values,
            self.k_caches[layer_idx],
            self.v_caches[layer_idx],
            slot_mapping,
            keys.shape[0],
            self.config.num_kv_heads,
            self.config.head_dim,
            self.block_size,
        )

    def _ensure_writable_range(self, seq: Sequence, start: int, end: int) -> None:
        """Copy a shared block before writing new tokens into it."""

        if self.block_manager is None or start >= end:
            return

        first_block = start // self.block_size
        last_block = (end - 1) // self.block_size
        for logical_index in range(first_block, last_block + 1):
            if logical_index >= len(seq.block_table):
                raise ValueError(
                    f"block table for sequence {seq.seq_id} does not cover logical block "
                    f"{logical_index}"
                )

            block_id = int(seq.block_table[logical_index])
            if not 0 <= block_id < self.num_blocks:
                raise ValueError(f"block id {block_id} is out of range")
            if self.block_manager.blocks[block_id].ref_count() <= 1:
                continue

            new_block_id = int(self.block_manager.allocate(1)[0])
            for key_cache, value_cache in zip(self.k_caches, self.v_caches, strict=True):
                key_cache[new_block_id].copy_(key_cache[block_id])
                value_cache[new_block_id].copy_(value_cache[block_id])
            seq.block_table[logical_index] = new_block_id
            self.block_manager.free([block_id])


__all__ = ["ModelExecutor", "TokenCounts"]
