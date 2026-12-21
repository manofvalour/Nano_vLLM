"""Token-level structured-output constraints for design section 9.

A grammar compiles to token masks; the masks are applied to logits before any
sampling filter runs. This module ships a small reference grammar (explicit
allowed token sets per step) so the sampler/grammar seam is testable without a
tokenizer. Production grammar compilers (for example xgrammar) implement the
same ``Grammar`` protocol.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Protocol

import torch

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Sequence


class Grammar(Protocol):
    """Interface consumed by the sampler for constrained decoding."""

    def start(self) -> Any: ...

    def allowed_tokens(self, state: Any, vocab_size: int) -> torch.Tensor: ...

    def advance(self, state: Any, token_id: int) -> Any: ...

    def is_final(self, state: Any) -> bool: ...


@dataclass
class TokenSequenceGrammar:
    """Reference grammar: one explicit set of allowed token ids per step.

    After the last step the grammar is final and only ``eos_token_id`` is
    allowed. If no EOS id is configured the final mask is empty, which the
    sampler rejects because there is nothing valid left to generate.
    """

    steps: Sequence[Iterable[int]]
    eos_token_id: int | None = None
    _mask_cache: dict[tuple[int, int], torch.Tensor] = field(
        default_factory=dict,
        init=False,
        repr=False,
        compare=False,
    )

    def __post_init__(self) -> None:
        steps = tuple(frozenset(int(token_id) for token_id in step) for step in self.steps)
        if any(token_id < 0 for step in steps for token_id in step):
            raise ValueError("grammar token ids must be >= 0")
        object.__setattr__(self, "steps", steps)

        if self.eos_token_id is not None:
            self.eos_token_id = int(self.eos_token_id)
            if self.eos_token_id < 0:
                raise ValueError("eos_token_id must be >= 0")

    def start(self) -> int:
        return 0

    def _allowed_ids(self, state: int) -> frozenset[int]:
        state = int(state)
        if state < 0:
            raise ValueError("grammar state must be >= 0")
        if state < len(self.steps):
            return self.steps[state]
        if self.eos_token_id is not None:
            return frozenset({self.eos_token_id})
        return frozenset()

    def allowed_tokens(self, state: int, vocab_size: int) -> torch.Tensor:
        vocab_size = int(vocab_size)
        if vocab_size <= 0:
            raise ValueError("vocab_size must be > 0")

        cache_key = (int(state), vocab_size)
        cached = self._mask_cache.get(cache_key)
        if cached is not None:
            return cached

        allowed = self._allowed_ids(state)
        if any(token_id >= vocab_size for token_id in allowed):
            raise ValueError("grammar allows a token id outside the vocabulary")

        mask = torch.zeros(vocab_size, dtype=torch.bool)
        if allowed:
            mask[list(allowed)] = True
        self._mask_cache[cache_key] = mask
        return mask

    def advance(self, state: int, token_id: int) -> int:
        state = int(state)
        if state < 0:
            raise ValueError("grammar state must be >= 0")
        if state >= len(self.steps):
            raise ValueError("grammar is already in its final state")

        token_id = int(token_id)
        if token_id not in self.steps[state]:
            raise ValueError(f"token {token_id} is not allowed in grammar state {state}")
        return state + 1

    def is_final(self, state: int) -> bool:
        state = int(state)
        if state < 0:
            raise ValueError("grammar state must be >= 0")
        return state >= len(self.steps)


def compile_grammar(spec: str) -> TokenSequenceGrammar:
    """Compile ``"1,2|3|4"`` into a three-step token-set grammar.

    ``|`` separates grammar steps and ``,`` separates allowed token ids within a
    step. Empty steps and non-integer ids are rejected.
    """

    if not isinstance(spec, str) or not spec.strip():
        raise ValueError("grammar spec must be a non-empty string")

    steps: list[set[int]] = []
    for raw_step in spec.split("|"):
        raw_step = raw_step.strip()
        if not raw_step:
            raise ValueError("grammar steps must not be empty")

        token_ids: set[int] = set()
        for raw_token in raw_step.split(","):
            raw_token = raw_token.strip()
            if not raw_token:
                raise ValueError("grammar token ids must not be empty")
            try:
                token_id = int(raw_token)
            except ValueError as exc:
                raise ValueError(f"invalid grammar token id {raw_token!r}") from exc
            if token_id < 0:
                raise ValueError("grammar token ids must be >= 0")
            token_ids.add(token_id)
        steps.append(token_ids)

    return TokenSequenceGrammar(steps)


class GrammarCache:
    """Cache compiled grammars by spec; masks are cached inside each grammar."""

    def __init__(self, compiler: Callable[[str], Grammar] = compile_grammar) -> None:
        self._compiler = compiler
        self._compiled: dict[str, Grammar] = {}

    def compile(self, spec: str) -> Grammar:
        try:
            return self._compiled[spec]
        except KeyError:
            grammar = self._compiler(spec)
            self._compiled[spec] = grammar
            return grammar

    def clear(self) -> None:
        self._compiled.clear()

    def __len__(self) -> int:
        return len(self._compiled)


__all__ = [
    "Grammar",
    "GrammarCache",
    "TokenSequenceGrammar",
    "compile_grammar",
]
