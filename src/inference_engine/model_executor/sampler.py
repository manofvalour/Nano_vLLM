"""Reference PyTorch sampler for design section 9.

This is the CPU/GPU-eager reference used by tests and by the PyTorch executor
until the fused Triton ``top_k_top_p_sample`` kernel lands. Seeded sampling uses
a per-request counter-based RNG so a request's tokens do not depend on batch
composition.
"""

from __future__ import annotations

import secrets
from typing import TYPE_CHECKING, Any

import torch

from inference_engine.structured_output import GrammarCache

if TYPE_CHECKING:
    from inference_engine.config import SamplingParams

_MASK64 = (1 << 64) - 1


def _mix_seed(seed: int, counter: int) -> int:
    """SplitMix64 mix of a request seed and its token counter."""

    value = (int(seed) + (int(counter) + 1) * 0x9E3779B97F4A7C15) & _MASK64
    value = ((value ^ (value >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
    value = ((value ^ (value >> 27)) * 0x94D049BB133111EB) & _MASK64
    value ^= value >> 31
    return value & ((1 << 63) - 1)


class CounterRNG:
    """Per-request counter-based RNG.

    Each token draw gets a fresh ``torch.Generator`` seeded from
    ``(seed, counter)``. The counter depends only on the request's own sampling
    history, never on which other requests share the batch.
    """

    def __init__(self, seed: int) -> None:
        self.seed = int(seed)
        self.counter = 0

    def next_generator(self, *, device: torch.device | str = "cpu") -> torch.Generator:
        generator = torch.Generator(device=device)
        generator.manual_seed(_mix_seed(self.seed, self.counter))
        self.counter += 1
        return generator


def apply_token_mask(
    logits: torch.Tensor,
    allowed_tokens: torch.Tensor | None,
) -> torch.Tensor:
    """Mask disallowed tokens with ``-inf`` before any sampling filter runs."""

    if allowed_tokens is None:
        return logits

    mask = allowed_tokens.to(device=logits.device, dtype=torch.bool)
    if mask.shape != logits.shape:
        raise ValueError(
            f"allowed_tokens shape {tuple(mask.shape)} does not match logits shape "
            f"{tuple(logits.shape)}"
        )
    if not bool(mask.any()):
        raise ValueError("allowed_tokens mask allows no tokens")

    return logits.masked_fill(~mask, float("-inf"))


def _filtered_probs(logits: torch.Tensor, params: SamplingParams) -> torch.Tensor:
    values = logits.to(torch.float32) / params.temperature

    if 0 < params.top_k < values.numel():
        kth_value = torch.topk(values, params.top_k).values[-1]
        values = values.masked_fill(values < kth_value, float("-inf"))

    probs = torch.softmax(values, dim=-1)

    if params.top_p < 1.0:
        sorted_probs, sorted_indices = torch.sort(probs, descending=True, stable=True)
        cumulative = torch.cumsum(sorted_probs, dim=-1)
        keep = (cumulative - sorted_probs) < params.top_p
        keep[0] = True
        filtered = torch.zeros_like(probs).scatter_(0, sorted_indices, keep.to(probs.dtype))
        probs = probs * filtered

    if params.min_p > 0.0:
        threshold = params.min_p * probs.max()
        probs = probs.masked_fill(probs < threshold, 0.0)

    total = probs.sum()
    if float(total) <= 0.0:
        raise ValueError("sampling filters removed every token")
    return probs / total


def sample_token(
    logits: torch.Tensor,
    params: SamplingParams,
    *,
    generator: torch.Generator | None = None,
    allowed_tokens: torch.Tensor | None = None,
) -> int:
    """Sample one token from a 1-D logits vector."""

    if logits.dim() != 1:
        raise ValueError("logits must be a 1-D tensor")
    if logits.numel() == 0:
        raise ValueError("logits must not be empty")
    if bool(torch.isnan(logits).any()):
        raise ValueError("logits contain NaN")

    masked = apply_token_mask(logits, allowed_tokens)
    if not bool(torch.isfinite(masked).any()):
        raise ValueError("logits contain no finite values")

    if params.temperature <= 0.0:
        return int(torch.argmax(masked).item()) #greedy decoding

    probs = _filtered_probs(masked, params)
    if generator is None:
        generator = torch.Generator(device=masked.device)
        generator.manual_seed(secrets.randbits(63))
    return int(torch.multinomial(probs, num_samples=1, generator=generator).item())


class Sampler:
    """Stateful sampler that owns one counter RNG per request.

    When ``SamplingParams.grammar`` is set, the sampler compiles/caches the
    grammar and tracks the grammar state per request, applying its token mask
    before every draw.
    """

    def __init__(
        self,
        *,
        device: torch.device | str = "cpu",
        grammar_cache: GrammarCache | None = None,
    ) -> None:
        self._device = device
        self._grammar_cache = grammar_cache if grammar_cache is not None else GrammarCache()
        self._rngs: dict[str, tuple[int | None, CounterRNG]] = {}
        self._grammar_states: dict[str, tuple[str, Any]] = {}

    def reset(self, request_id: str) -> None:
        """Forget a request's RNG and grammar state, restarting both at zero."""

        self._rngs.pop(request_id, None)
        self._grammar_states.pop(request_id, None)

    def _generator(
        self,
        request_id: str,
        params: SamplingParams,
        device: torch.device | str,
    ) -> torch.Generator:
        entry = self._rngs.get(request_id)
        if entry is None or entry[0] != params.seed:
            rng_seed = int(params.seed) if params.seed is not None else secrets.randbits(63)
            entry = (params.seed, CounterRNG(rng_seed))
            self._rngs[request_id] = entry
        return entry[1].next_generator(device=device)

    def sample(
        self,
        logits: torch.Tensor,
        params: SamplingParams,
        *,
        request_id: str,
        allowed_tokens: torch.Tensor | None = None,
    ) -> int:
        grammar = None
        grammar_state = None
        if params.grammar is not None:
            if allowed_tokens is not None:
                raise ValueError("pass allowed_tokens or SamplingParams.grammar, not both")
            grammar = self._grammar_cache.compile(params.grammar)
            cached_state = self._grammar_states.get(request_id)
            if cached_state is None or cached_state[0] != params.grammar:
                grammar_state = grammar.start()
            else:
                grammar_state = cached_state[1]
            allowed_tokens = grammar.allowed_tokens(grammar_state, logits.shape[-1])

        generator = self._generator(request_id, params, logits.device)
        token = sample_token(
            logits,
            params,
            generator=generator,
            allowed_tokens=allowed_tokens,
        )

        if grammar is not None and grammar_state is not None:
            if not grammar.is_final(grammar_state):
                self._grammar_states[request_id] = (
                    params.grammar,
                    grammar.advance(grammar_state, token),
                )
            else:
                self._grammar_states[request_id] = (params.grammar, grammar_state)
        return token

    def sample_batch(
        self,
        logits: torch.Tensor,
        params: list[SamplingParams] | tuple[SamplingParams, ...],
        *,
        request_ids: list[str] | tuple[str, ...],
        allowed_tokens: torch.Tensor | None = None,
    ) -> list[int]:
        if logits.dim() != 2:
            raise ValueError("batched logits must be a 2-D tensor")
        if len(params) != logits.shape[0]:
            raise ValueError("params length must match the logits batch size")
        if len(request_ids) != logits.shape[0]:
            raise ValueError("request_ids length must match the logits batch size")
        if allowed_tokens is not None and allowed_tokens.shape != logits.shape:
            raise ValueError("allowed_tokens must have the same shape as batched logits")

        tokens: list[int] = []
        for row in range(logits.shape[0]):
            row_mask = None if allowed_tokens is None else allowed_tokens[row]
            tokens.append(
                self.sample(
                    logits[row],
                    params[row],
                    request_id=request_ids[row],
                    allowed_tokens=row_mask,
                )
            )
        return tokens


__all__ = [
    "CounterRNG",
    "Sampler",
    "apply_token_mask",
    "sample_token",
]
