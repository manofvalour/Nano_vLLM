"""Engine configuration types shared by the frontend, scheduler, and sampler.

``SamplingParams`` adds ``min_p`` plus ``max_tokens`` for compatibility
with the current frontend/sequence code.

``ModelConfig`` describes the reference transformer used by the model executor.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterable

    import torch

_TORCH_DTYPES = ("float32", "float16", "bfloat16")


@dataclass
class ModelConfig:
    """Architecture and dtype for the reference transformer model.

    ``num_kv_heads`` defaults to ``num_heads`` (MHA), ``head_dim`` defaults to
    ``hidden_size // num_heads``, and ``intermediate_size`` defaults to
    ``4 * hidden_size``. ``dtype`` is a string so configs stay serializable;
    use :attr:`torch_dtype` to obtain the corresponding ``torch.dtype``.
    """

    vocab_size: int = 32000
    hidden_size: int = 4096
    num_layers: int = 32
    num_heads: int = 32
    num_kv_heads: int | None = None
    intermediate_size: int | None = None
    head_dim: int | None = None
    max_position_embeddings: int = 4096
    rms_norm_eps: float = 1e-6
    rope_theta: float = 10000.0
    tie_word_embeddings: bool = False
    dtype: str = "float32"

    def __post_init__(self) -> None:
        self.vocab_size = int(self.vocab_size)
        self.hidden_size = int(self.hidden_size)
        self.num_layers = int(self.num_layers)
        self.num_heads = int(self.num_heads)
        self.max_position_embeddings = int(self.max_position_embeddings)
        self.rms_norm_eps = float(self.rms_norm_eps)
        self.rope_theta = float(self.rope_theta)
        self.tie_word_embeddings = bool(self.tie_word_embeddings)
        self.dtype = str(self.dtype).lower()

        if self.vocab_size <= 0:
            raise ValueError("vocab_size must be > 0")
        if self.hidden_size <= 0:
            raise ValueError("hidden_size must be > 0")
        if self.num_layers <= 0:
            raise ValueError("num_layers must be > 0")
        if self.num_heads <= 0:
            raise ValueError("num_heads must be > 0")
        if self.max_position_embeddings <= 0:
            raise ValueError("max_position_embeddings must be > 0")
        if self.rms_norm_eps <= 0:
            raise ValueError("rms_norm_eps must be > 0")
        if self.rope_theta <= 0:
            raise ValueError("rope_theta must be > 0")

        # computing kv heads
        if self.num_kv_heads is None:
            self.num_kv_heads = self.num_heads
        else:
            self.num_kv_heads = int(self.num_kv_heads)
        if self.num_kv_heads <= 0:
            raise ValueError("num_kv_heads must be > 0")
        if self.num_heads % self.num_kv_heads != 0:
            raise ValueError("num_heads must be divisible by num_kv_heads")

        # computing head dim
        if self.head_dim is None:
            if self.hidden_size % self.num_heads != 0:
                raise ValueError("hidden_size must be divisible by num_heads")
            self.head_dim = self.hidden_size // self.num_heads
            if self.head_dim % 2 != 0:
                raise ValueError("head_dim must be even for rotary embeddings")
        else:
            self.head_dim = int(self.head_dim)
            if self.head_dim <= 0:
                raise ValueError("head_dim must be > 0")
            if self.head_dim % 2 != 0:
                raise ValueError("head_dim must be even for rotary embeddings")
            if self.hidden_size != self.num_heads * self.head_dim:
                raise ValueError("head_dim must satisfy hidden_size == num_heads * head_dim")

        # validating the intermediate size
        if self.intermediate_size is None:
            self.intermediate_size = 4 * self.hidden_size
        else:
            self.intermediate_size = int(self.intermediate_size)
        if self.intermediate_size <= 0:
            raise ValueError("intermediate_size must be > 0")

        if self.dtype not in _TORCH_DTYPES:
            raise ValueError(f"unsupported dtype {self.dtype!r}; expected one of {_TORCH_DTYPES}")

    @property
    def torch_dtype(self) -> torch.dtype:
        """Return the ``torch.dtype`` for :attr:`dtype`."""

        import torch

        return {
            "float32": torch.float32,
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
        }[self.dtype]


def _normalize_stop_ids(value: Iterable[int] | int | None) -> set[int]:
    if value is None:
        return set()
    if isinstance(value, str):
        raise TypeError("stop ids must be integers, not strings")
    token_ids = {value} if isinstance(value, int) else {int(token_id) for token_id in value}
    if any(token_id < 0 for token_id in token_ids):
        raise ValueError("stop ids must be >= 0")
    return token_ids


@dataclass(init=False)
class SamplingParams:
    """Per-request sampling configuration.

    ``top_k <= 0`` disables the top-k filter and ``temperature == 0`` selects
    the most likely token (greedy decoding). ``stop_ids`` is the design name;
    ``stop_token_ids`` and ``stop`` are accepted as constructor aliases and
    exposed as read-only properties for the current sequence code.
    """

    temperature: float = 1.0
    top_p: float = 1.0
    top_k: int = -1
    min_p: float = 0.0
    seed: int | None = None
    stop_ids: set[int] = field(default_factory=set)
    grammar: str | None = None
    max_tokens: int | None = None

    def __init__(
        self,
        temperature: float = 1.0,
        top_p: float = 1.0,
        top_k: int = -1,
        min_p: float = 0.0,
        seed: int | None = None,
        stop_ids: Iterable[int] | int | None = None,
        grammar: str | None = None,
        max_tokens: int | None = None,
        *,
        stop_token_ids: Iterable[int] | int | None = None,
        stop: Iterable[int] | int | None = None,
    ) -> None:
        provided_stop_values = [
            value for value in (stop_ids, stop_token_ids, stop) if value is not None
        ]
        if len(provided_stop_values) > 1:
            raise ValueError("pass only one of stop_ids, stop_token_ids, or stop")
        stop_value = provided_stop_values[0] if provided_stop_values else None

        self.temperature = float(temperature)
        if self.temperature < 0.0:
            raise ValueError("temperature must be >= 0")

        self.top_p = float(top_p)
        if not 0.0 <= self.top_p <= 1.0:
            raise ValueError("top_p must be between 0 and 1")

        self.top_k = int(top_k)
        if self.top_k < -1:
            raise ValueError("top_k must be >= -1")

        self.min_p = float(min_p)
        if not 0.0 <= self.min_p <= 1.0:
            raise ValueError("min_p must be between 0 and 1")

        self.seed = None if seed is None else int(seed)
        self.stop_ids = _normalize_stop_ids(stop_value)

        if grammar is not None and (not isinstance(grammar, str) or not grammar.strip()):
            raise ValueError("grammar must be a non-empty string")
        self.grammar = grammar

        self.max_tokens = None if max_tokens is None else int(max_tokens)
        if self.max_tokens is not None and self.max_tokens < 0:
            raise ValueError("max_tokens must be >= 0")

    @property
    def stop_token_ids(self) -> set[int]:
        """Alias used by the current ``Sequence`` implementation."""

        return self.stop_ids

    @property
    def stop(self) -> set[int]:
        """Short alias for ``stop_ids``."""

        return self.stop_ids
