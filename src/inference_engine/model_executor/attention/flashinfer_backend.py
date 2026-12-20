"""FlashInfer paged-attention backend (CUDA only).

The executor owns the paged KV cache in
``[num_blocks, num_kv_heads, block_size, head_dim]`` layout, which is
FlashInfer's ``HND`` page layout, and writes K/V before calling attention.
FlashInfer therefore reads the executor's cache in place with no extra copy or
append step.

FlashInfer's plan metadata (page indptr, page indices, last-page length) is
built from the scheduler's block tables and sequence lengths. The plan is
cached per prefill/decode batch: every layer of one model forward pass receives
the same metadata tensor objects, so only the first layer calls ``plan``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch

if TYPE_CHECKING:
    from inference_engine.config import ModelConfig

# FlashInfer recommends a 128 MiB workspace for the split-K attention kernels.
WORKSPACE_BYTES = 128 * 1024 * 1024
KV_LAYOUT = "HND"
_MIN_COMPUTE_CAPABILITY = (7, 5)
_TENSOR_CORE_COMPUTE_CAPABILITY = (8, 0)
_HEAD_DIMS = (64, 128, 256)
_SUPPORTED_DTYPES = (torch.float16, torch.bfloat16)
# FA2 CUDA-core decode kernels are instantiated for these GQA group sizes.
_CUDA_CORE_GROUP_SIZES = (1, 2, 3, 4, 8)


def _import_flashinfer() -> Any:
    try:
        import flashinfer
    except ImportError as exc:
        raise RuntimeError(
            "attention backend 'flashinfer' requires the 'flashinfer-python' package "
            "on a CUDA host (pip install flashinfer-python)"
        ) from exc
    return flashinfer


def _as_int_tensor(values: Any, name: str, *, device: torch.device | None = None) -> torch.Tensor:
    tensor = (
        values
        if isinstance(values, torch.Tensor)
        else torch.as_tensor(values, dtype=torch.long, device=device)
    )
    if tensor.dim() != 1:
        raise ValueError(f"{name} must be one-dimensional")
    if tensor.is_floating_point() or tensor.is_complex() or tensor.dtype == torch.bool:
        raise ValueError(f"{name} must contain integers")
    if device is not None and tensor.device != device:
        raise ValueError(f"{name} must be on {device}, got {tensor.device}")
    return tensor


def _as_block_tables(block_tables: Any, device: torch.device) -> torch.Tensor:
    tensor = (
        block_tables
        if isinstance(block_tables, torch.Tensor)
        else torch.as_tensor(block_tables, dtype=torch.long, device=device)
    )
    if tensor.dim() != 2:
        raise ValueError("block_tables must be two-dimensional")
    if tensor.is_floating_point() or tensor.is_complex() or tensor.dtype == torch.bool:
        raise ValueError("block_tables must contain integers")
    if tensor.device != device:
        raise ValueError(f"block_tables must be on {device}, got {tensor.device}")
    return tensor


def _paged_kv_metadata(
    lengths: torch.Tensor,
    block_tables: torch.Tensor,
    page_size: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Convert per-sequence token lengths and block tables to FlashInfer metadata.

    Returns ``(paged_kv_indptr, paged_kv_indices, paged_kv_last_page_len)`` as
    ``int32`` tensors on the inputs' device. Padded block-table entries past a
    sequence's page count are left out of the flat page indices.
    """

    if page_size <= 0:
        raise ValueError("page_size must be > 0")
    pages = (lengths + page_size - 1) // page_size
    indptr = torch.cat(
        [
            torch.zeros(1, dtype=torch.int32, device=lengths.device),
            torch.cumsum(pages, dim=0).to(torch.int32),
        ]
    )
    page_slots = torch.arange(block_tables.shape[1], device=block_tables.device).unsqueeze(0)
    mask = page_slots < pages.unsqueeze(1)
    indices = block_tables[mask].to(torch.int32)
    last_page_len = (lengths - (pages - 1) * page_size).to(torch.int32)
    return indptr, indices, last_page_len


def _build_prefill_plan(
    q_offsets: torch.Tensor,
    k_offsets: torch.Tensor,
    block_tables: torch.Tensor,
    page_size: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if q_offsets.shape != k_offsets.shape:
        raise ValueError("cu_seqlens_q and cu_seqlens_k must have the same length")
    if q_offsets.shape[0] < 2:
        raise ValueError("cu_seqlens_q must contain at least two offsets")
    if block_tables.shape[0] != q_offsets.shape[0] - 1:
        raise ValueError("block_tables must have one row per sequence")
    lengths = k_offsets[1:] - k_offsets[:-1]
    indptr, indices, last_page_len = _paged_kv_metadata(lengths, block_tables, page_size)
    return q_offsets.to(torch.int32), indptr, indices, last_page_len


def build_prefill_plan(
    cu_seqlens_q: Any,
    cu_seqlens_k: Any,
    block_tables: Any,
    page_size: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Validate inputs and return FlashInfer prefill plan metadata."""

    q_offsets = _as_int_tensor(cu_seqlens_q, "cu_seqlens_q")
    k_offsets = _as_int_tensor(cu_seqlens_k, "cu_seqlens_k", device=q_offsets.device)
    tables = _as_block_tables(block_tables, q_offsets.device)
    return _build_prefill_plan(q_offsets, k_offsets, tables, page_size)


def _build_decode_plan(
    lengths: torch.Tensor,
    block_tables: torch.Tensor,
    page_size: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if block_tables.shape[0] != lengths.shape[0]:
        raise ValueError("block_tables and seq_lens must have the same batch size")
    return _paged_kv_metadata(lengths, block_tables, page_size)


def build_decode_plan(
    seq_lens: Any,
    block_tables: Any,
    page_size: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Validate inputs and return FlashInfer decode plan metadata."""

    lengths = _as_int_tensor(seq_lens, "seq_lens")
    tables = _as_block_tables(block_tables, lengths.device)
    return _build_decode_plan(lengths, tables, page_size)


def _use_tensor_cores(capability: tuple[int, int], group_size: int) -> bool:
    return group_size > 1 and capability >= _TENSOR_CORE_COMPUTE_CAPABILITY


_PlanKey = tuple[tuple[torch.Tensor, ...], tuple[int, ...], tuple[Any, ...]]


def _plan_key(tensors: tuple[torch.Tensor, ...], rest: tuple[Any, ...]) -> _PlanKey:
    # ``_version`` changes on every in-place mutation, so a cached plan is
    # reused across layers (same tensor objects, unchanged values) but never
    # across a caller that mutates a metadata tensor in place. Inference
    # tensors (created inside ``torch.inference_mode()``) do not track a
    # version counter, so their plan key relies on tensor identity only.
    versions = tuple(0 if tensor.is_inference() else tensor._version for tensor in tensors)
    return tensors, versions, rest


def _same_plan_key(cached: _PlanKey | None, key: _PlanKey) -> bool:
    if cached is None:
        return False
    cached_tensors, cached_versions, cached_rest = cached
    tensors, versions, rest = key
    return (
        cached_rest == rest
        and cached_versions == versions
        and all(first is second for first, second in zip(cached_tensors, tensors, strict=True))
    )


def _allocate_workspace(device: torch.device) -> torch.Tensor:
    return torch.zeros(WORKSPACE_BYTES, dtype=torch.uint8, device=device)


class _FlashInferRuntime:
    """Workspace and prefill/decode wrappers bound to one CUDA device."""

    def __init__(
        self,
        flashinfer: Any,
        workspace: torch.Tensor,
        capability: tuple[int, int],
        group_size: int,
    ) -> None:
        self.workspace = workspace
        self.prefill = flashinfer.BatchPrefillWithPagedKVCacheWrapper(workspace, KV_LAYOUT)
        self.decode = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
            workspace,
            KV_LAYOUT,
            use_tensor_cores=_use_tensor_cores(capability, group_size),
        )


class FlashInferAttentionBackend:
    """Paged prefill/decode attention on CUDA through FlashInfer."""

    def __init__(self, cfg: ModelConfig, num_blocks: int) -> None:
        if num_blocks <= 0:
            raise ValueError("num_blocks must be > 0")
        self.cfg = cfg
        self.num_blocks = int(num_blocks)
        self.softmax_scale = cfg.head_dim**-0.5
        self._group_size = cfg.num_heads // cfg.num_kv_heads if cfg.num_kv_heads > 0 else 1
        self._flashinfer = _import_flashinfer()
        if not torch.cuda.is_available():
            raise RuntimeError(
                "attention backend 'flashinfer' requires a CUDA device; "
                "use attention_backend='reference' on CPU"
            )
        capability = torch.cuda.get_device_capability()
        if capability < _MIN_COMPUTE_CAPABILITY:
            raise RuntimeError(
                "attention backend 'flashinfer' requires compute capability "
                f"{_MIN_COMPUTE_CAPABILITY[0]}.{_MIN_COMPUTE_CAPABILITY[1]} or newer, "
                f"got {capability[0]}.{capability[1]}"
            )
        self._runtimes: dict[torch.device, _FlashInferRuntime] = {}
        current = torch.device("cuda", torch.cuda.current_device())
        self._runtimes[current] = self._new_runtime(current, capability)
        self._prefill_plan_key: _PlanKey | None = None
        self._decode_plan_key: _PlanKey | None = None

    def supports(self, cfg: ModelConfig) -> bool:
        if cfg.num_heads <= 0 or cfg.num_kv_heads <= 0:
            return False
        if cfg.num_heads % cfg.num_kv_heads != 0:
            return False
        if cfg.head_dim not in _HEAD_DIMS:
            return False
        if not torch.cuda.is_available():
            return False
        capability = torch.cuda.get_device_capability()
        if capability < _MIN_COMPUTE_CAPABILITY:
            return False
        if capability >= _TENSOR_CORE_COMPUTE_CAPABILITY:
            return True
        return cfg.num_heads // cfg.num_kv_heads in _CUDA_CORE_GROUP_SIZES

    def _new_runtime(self, device: torch.device, capability: tuple[int, int]) -> _FlashInferRuntime:
        return _FlashInferRuntime(
            self._flashinfer,
            _allocate_workspace(device),
            capability,
            self._group_size,
        )

    def _runtime(self, device: torch.device) -> _FlashInferRuntime:
        runtime = self._runtimes.get(device)
        if runtime is None:
            capability = torch.cuda.get_device_capability(device)
            runtime = self._new_runtime(device, capability)
            self._runtimes[device] = runtime
        return runtime

    def _validate_q(self, q: torch.Tensor) -> None:
        if not isinstance(q, torch.Tensor):
            raise TypeError("q must be a torch.Tensor")
        if q.dim() != 3:
            raise ValueError("q must have shape [tokens, num_heads, head_dim]")
        if q.shape[1] != self.cfg.num_heads or q.shape[2] != self.cfg.head_dim:
            raise ValueError("q heads/head_dim do not match the model config")
        if q.dtype not in _SUPPORTED_DTYPES:
            raise ValueError(
                f"attention backend 'flashinfer' requires float16 or bfloat16, got {q.dtype}"
            )
        if q.device.type != "cuda":
            raise ValueError(
                f"attention backend 'flashinfer' requires CUDA tensors, got {q.device}"
            )

    def _validate_qkv_cache(
        self,
        q: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
    ) -> None:
        self._validate_q(q)
        if k_cache.dim() != 4 or v_cache.dim() != 4:
            raise ValueError("caches must have shape [blocks, kv_heads, block_size, head_dim]")
        if k_cache.shape != v_cache.shape:
            raise ValueError("k_cache and v_cache must have the same shape")
        if k_cache.shape[0] > self.num_blocks:
            raise ValueError("cache has more blocks than the backend was constructed with")
        if k_cache.shape[2] <= 0:
            raise ValueError("cache block_size must be > 0")
        if k_cache.shape[1] != self.cfg.num_kv_heads:
            raise ValueError("cache kv_heads do not match the model config")
        if k_cache.shape[3] != self.cfg.head_dim:
            raise ValueError("cache head_dim does not match the model config")
        if k_cache.dtype != q.dtype or v_cache.dtype != q.dtype:
            raise ValueError("q and caches must share a dtype")
        if k_cache.device != q.device or v_cache.device != q.device:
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
        self._validate_qkv_cache(q, k_cache, v_cache)
        if q.shape[0] == 0:
            raise ValueError("prefill requires at least one query token")
        q_offsets = _as_int_tensor(cu_seqlens_q, "cu_seqlens_q", device=q.device)
        k_offsets = _as_int_tensor(cu_seqlens_k, "cu_seqlens_k", device=q.device)
        tables = _as_block_tables(block_tables, q.device)
        page_size = int(k_cache.shape[2])
        qo_indptr, kv_indptr, kv_indices, last_page_len = _build_prefill_plan(
            q_offsets, k_offsets, tables, page_size
        )
        runtime = self._runtime(q.device)
        key = _plan_key(
            (q_offsets, k_offsets, tables),
            (tuple(q.shape), q.dtype, q.device, page_size),
        )
        if not _same_plan_key(self._prefill_plan_key, key):
            runtime.prefill.plan(
                qo_indptr,
                kv_indptr,
                kv_indices,
                last_page_len,
                self.cfg.num_heads,
                self.cfg.num_kv_heads,
                self.cfg.head_dim,
                page_size,
                causal=True,
                sm_scale=self.softmax_scale,
                q_data_type=q.dtype,
                kv_data_type=q.dtype,
            )
            self._prefill_plan_key = key
        return runtime.prefill.run(q, (k_cache, v_cache))

    def decode(
        self,
        q: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        block_tables: torch.Tensor,
        seq_lens: torch.Tensor,
    ) -> torch.Tensor:
        self._validate_qkv_cache(q, k_cache, v_cache)
        if q.shape[0] == 0:
            return q.new_zeros(q.shape)
        tables = _as_block_tables(block_tables, q.device)
        lengths = _as_int_tensor(seq_lens, "seq_lens", device=q.device)
        if q.shape[0] != lengths.shape[0]:
            raise ValueError("q batch size must match seq_lens")
        page_size = int(k_cache.shape[2])
        kv_indptr, kv_indices, last_page_len = _build_decode_plan(lengths, tables, page_size)
        runtime = self._runtime(q.device)
        key = _plan_key(
            (tables, lengths),
            (tuple(q.shape), q.dtype, q.device, page_size),
        )
        if not _same_plan_key(self._decode_plan_key, key):
            runtime.decode.plan(
                kv_indptr,
                kv_indices,
                last_page_len,
                self.cfg.num_heads,
                self.cfg.num_kv_heads,
                self.cfg.head_dim,
                page_size,
                sm_scale=self.softmax_scale,
                q_data_type=q.dtype,
                kv_data_type=q.dtype,
            )
            self._decode_plan_key = key
        return runtime.decode.run(q, (k_cache, v_cache))


__all__ = [
    "KV_LAYOUT",
    "WORKSPACE_BYTES",
    "FlashInferAttentionBackend",
    "build_decode_plan",
    "build_prefill_plan",
]
