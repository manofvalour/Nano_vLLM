"""Radix prefix cache for the paged KV block manager.

The cache is a tree of block-sized nodes. Each node stores the chained hash
``hash(parent_hash, block_token_ids)`` so a block with the same token content at
a different position cannot be mistaken for a prefix. Nodes hold one reference
on their physical block; live sequence references are tracked by the block
manager, which lets eviction distinguish cache-only blocks from blocks still in
use.

Only full blocks are cached by default. A terminal partial block (the final
block of a finished request) may be cached, but it is keyed by its exact token
content: extending or changing the tail never matches it. This is the guard
from the design against ambiguously reusable partial blocks.
"""

from __future__ import annotations

import hashlib
import struct
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence
    from inference_engine.kv_manager.block_manager import BlockManager


def chained_block_hash(parent_hash: int, token_ids: Iterable[int]) -> int:
    """Return a deterministic hash chained to the parent block's hash.

    Including the parent hash means the same block tokens at a different prefix
    position produce a different key, which is what makes the radix lookup
    position-aware.
    """

    hasher = hashlib.blake2b(digest_size=8) #output is 64bits
    hasher.update(struct.pack("<Q", int(parent_hash))) #unsigned 64bit byte repr
    for token_id in token_ids:
        hasher.update(struct.pack("<q", int(token_id))) #signed 64bit byte repr
    return int.from_bytes(hasher.digest(), "little")


@dataclass(frozen=True)
class PrefixMatch:
    """Result of walking the cache for a token prefix."""

    block_ids: tuple[int, ...] = ()
    num_full_blocks: int = 0
    num_matched_tokens: int = 0
    partial_tokens: int = 0
    partial_block_id: int | None = None

    @property
    def is_hit(self) -> bool:
        return self.num_matched_tokens > 0


@dataclass
class PrefixCacheStats:
    """Counters used to decide whether prefix caching earns its keep."""

    lookups: int = 0
    hits: int = 0
    lookup_tokens: int = 0
    hit_tokens: int = 0
    insertions: int = 0
    evictions: int = 0

    @property
    def hit_rate(self) -> float:
        return self.hits / self.lookups if self.lookups else 0.0

    @property
    def token_hit_rate(self) -> float:
        return self.hit_tokens / self.lookup_tokens if self.lookup_tokens else 0.0


@dataclass(eq=False)
class _RadixNode:
    block_id: int
    tokens: tuple[int, ...]
    block_hash: int
    parent_hash: int
    parent: _RadixNode | None
    is_partial: bool
    last_access_step: int
    cache_refs: int = 1
    children: dict[int, _RadixNode] = field(default_factory=dict)


class RadixPrefixCache:
    """Block-granular radix cache over a :class:`BlockManager` pool.

    ``insert`` takes the token ids and the already-allocated physical blocks
    that hold their KV. ``match_prefix`` returns the contiguous cached blocks
    plus an exact terminal-partial match, if one exists. ``evict`` removes
    cache-only leaves in LRU order.
    """

    def __init__(self, block_manager: BlockManager) -> None:
        if block_manager.block_size <= 0:
            raise ValueError("block_manager.block_size must be > 0")

        self.manager = block_manager
        self.stats = PrefixCacheStats()

        self._root = _RadixNode(
            block_id=-1,
            tokens=(),
            block_hash=0,
            parent_hash=0,
            parent=None,
            is_partial=False,
            last_access_step=0,
        )
        self._full_nodes: dict[int, _RadixNode] = {}
        self._partial_nodes: dict[tuple[int, tuple[int, ...]], _RadixNode] = {}
        self._nodes_by_block: dict[int, _RadixNode] = {}
        self._all_nodes: set[_RadixNode] = set()
        self._clock = 0

    # ------------------------------------------------------------------
    # Lookup
    # ------------------------------------------------------------------
    def match_prefix(self, token_ids: Sequence[int], *, step: int | None = None) -> PrefixMatch:
        """Return the longest cached prefix of ``token_ids``.

        Full blocks must match contiguously. The final query block may match a
        terminal partial entry only when its token content is exactly equal.
        """

        tokens = self._as_token_ids(token_ids)
        if not tokens:
            return PrefixMatch()

        self.stats.lookups += 1
        self.stats.lookup_tokens += len(tokens)
        tick = self._tick(step)

        block_size = self.manager.block_size
        num_full_blocks = len(tokens) // block_size
        matched_block_ids: list[int] = []
        matched_tokens = 0
        parent_hash = 0

        for block_index in range(num_full_blocks):
            start = block_index * block_size
            block_tokens = tuple(tokens[start : start + block_size])
            block_hash = chained_block_hash(parent_hash, block_tokens)
            node = self._full_nodes.get(block_hash)
            if node is None:
                break

            matched_block_ids.append(node.block_id)
            matched_tokens += block_size
            parent_hash = block_hash
            node.last_access_step = tick
        else:
            remainder = tuple(tokens[num_full_blocks * block_size :])
            if remainder:
                partial = self._partial_nodes.get((parent_hash, remainder))
                if partial is not None:
                    matched_tokens += len(remainder)
                    partial.last_access_step = tick
                    self._record_hit(matched_tokens)
                    return PrefixMatch(
                        block_ids=tuple(matched_block_ids),
                        num_full_blocks=num_full_blocks,
                        num_matched_tokens=matched_tokens,
                        partial_tokens=len(remainder),
                        partial_block_id=partial.block_id,
                    )

        self._record_hit(matched_tokens)
        return PrefixMatch(
            block_ids=tuple(matched_block_ids),
            num_full_blocks=len(matched_block_ids),
            num_matched_tokens=matched_tokens,
        )

    # ------------------------------------------------------------------
    # Insertion
    # ------------------------------------------------------------------
    def insert(
        self,
        token_ids: Sequence[int],
        block_ids: Sequence[int],
        *,
        terminal: bool = False,
        step: int | None = None,
    ) -> int:
        """Cache the blocks holding ``token_ids`` and return the new entry count.

        ``block_ids`` must cover every block in the token sequence, including
        the final partial block. Only full blocks are cached unless ``terminal``
        is true, in which case the final partial block of a finished request is
        also cached under its exact content. A still-extendable request must
        leave ``terminal`` false so its ambiguous tail is never cached.
        """

        tokens = self._as_token_ids(token_ids)
        blocks = [int(block_id) for block_id in block_ids]

        if not tokens:
            if blocks:
                raise ValueError("block ids were provided without any tokens")
            return 0

        block_size = self.manager.block_size
        num_full_blocks = len(tokens) // block_size
        has_partial = len(tokens) % block_size != 0
        cache_partial = terminal and has_partial

        required_blocks = num_full_blocks + int(has_partial)
        if len(blocks) != required_blocks:
            raise ValueError("block_ids must cover every block in the token sequence")

        used_block_ids = blocks[: num_full_blocks + int(cache_partial)]
        if len(set(used_block_ids)) != len(used_block_ids): #checking duplicates
            raise ValueError("block ids must be unique")
        for block_id in used_block_ids:
            self._validate_allocated_block(block_id)

        tick = self._tick(step)
        inserted = 0
        parent = self._root
        parent_hash = 0

        for block_index in range(num_full_blocks):
            start = block_index * block_size
            block_tokens = tuple(tokens[start : start + block_size])
            block_hash = chained_block_hash(parent_hash, block_tokens)
            node = self._full_nodes.get(block_hash)

            if node is not None:
                node.last_access_step = tick
                parent = node
                parent_hash = block_hash
                continue

            block_id = blocks[block_index]
            self._register_block(block_id, block_hash)
            node = _RadixNode(
                block_id=block_id,
                tokens=block_tokens,
                block_hash=block_hash,
                parent_hash=parent_hash,
                parent=parent,
                is_partial=False,
                last_access_step=tick,
            )
            parent.children[block_hash] = node
            self._full_nodes[block_hash] = node
            self._all_nodes.add(node)
            self._nodes_by_block[block_id] = node
            inserted += 1
            parent = node
            parent_hash = block_hash

        if cache_partial:
            partial_tokens = tuple(tokens[num_full_blocks * block_size :])
            key = (parent_hash, partial_tokens)
            partial = self._partial_nodes.get(key)

            if partial is not None:
                partial.last_access_step = tick
            else:
                block_id = blocks[num_full_blocks]
                block_hash = chained_block_hash(parent_hash, partial_tokens)
                self._register_block(block_id, block_hash)
                partial = _RadixNode(
                    block_id=block_id,
                    tokens=partial_tokens,
                    block_hash=block_hash,
                    parent_hash=parent_hash,
                    parent=parent,
                    is_partial=True,
                    last_access_step=tick,
                )
                parent.children[block_hash] = partial
                self._partial_nodes[key] = partial
                self._all_nodes.add(partial)
                self._nodes_by_block[block_id] = partial
                inserted += 1

        self.stats.insertions += inserted
        return inserted

    # ------------------------------------------------------------------
    # Eviction
    # ------------------------------------------------------------------
    def evict(self, n: int) -> list[int]:
        """Evict up to ``n`` cache-only leaves, least recently used first."""

        if n < 0:
            raise ValueError("n must be >= 0")
        if n == 0:
            return []

        self._tick()
        evicted: list[int] = []
        while len(evicted) < n:
            candidates = [
                node
                for node in self._all_nodes
                if not node.children
                and self.manager.blocks[node.block_id].ref_count() == node.cache_refs
            ]
            if not candidates:
                break

            node = min(
                candidates, key=lambda candidate: (candidate.last_access_step, candidate.block_id)
            )
            self._remove_node(node)
            evicted.append(node.block_id)

        self.stats.evictions += len(evicted)
        return evicted

    # ------------------------------------------------------------------
    # Introspection
    # ------------------------------------------------------------------
    @property
    def num_cached_blocks(self) -> int:
        return len(self._all_nodes)

    @property
    def hit_rate(self) -> float:
        return self.stats.hit_rate

    @property
    def token_hit_rate(self) -> float:
        return self.stats.token_hit_rate

    def __len__(self) -> int:
        return len(self._all_nodes)

    # ------------------------------------------------------------------
    # Internal methods
    # ------------------------------------------------------------------
    @staticmethod
    def _as_token_ids(token_ids: Sequence[int]) -> list[int]:
        tokens = [int(token_id) for token_id in token_ids]
        if any(token_id < 0 for token_id in tokens):
            raise ValueError("token ids must be >= 0")
        return tokens

    def _tick(self, step: int | None = None) -> int:
        if step is not None:
            step = int(step)
            if step < 0:
                raise ValueError("step must be >= 0")
            self._clock = max(self._clock, step)
        else:
            self._clock += 1
        return self._clock


    def _validate_allocated_block(self, block_id: int) -> None:
        if not 0 <= block_id < self.manager.num_blocks:
            raise ValueError(f"block id {block_id} is outside the pool")
        if block_id in self.manager.free_block:
            raise ValueError(f"block id {block_id} is free and cannot be cached")
        if self.manager.blocks[block_id].ref_count() <= 0:
            raise ValueError(f"block id {block_id} has no allocation reference")

    def _register_block(self, block_id: int, block_hash: int) -> None:
        if block_id in self._nodes_by_block:
            raise ValueError(f"block id {block_id} is already cached under another prefix")

        block = self.manager.blocks[block_id]
        existing_hash = block.block_hash()
        if existing_hash is not None and existing_hash != block_hash:
            raise ValueError(f"block id {block_id} already carries a different cache hash")

        # Preserve any KV payload while recording the chained hash.
        block.update_block(block.data(), block_hash=block_hash)
        block.inc_ref()
        self.manager.block_table.add(block_hash, block_id)

    def _record_hit(self, matched_tokens: int) -> None:
        if matched_tokens > 0:
            self.stats.hits += 1
            self.stats.hit_tokens += matched_tokens

    def _remove_node(self, node: _RadixNode) -> None:
        parent = node.parent
        if parent is not None:
            parent.children.pop(node.block_hash, None)

        self._all_nodes.discard(node)
        self._nodes_by_block.pop(node.block_id, None)
        if node.is_partial:
            self._partial_nodes.pop((node.parent_hash, node.tokens), None)
        else:
            self._full_nodes.pop(node.block_hash, None)

        if self.manager.block_table.get(node.block_hash) == node.block_id:
            self.manager.block_table.remove(node.block_hash)

        # Releasing the cache reference lets the block manager reclaim and
        # clear the block once no live sequence still points at it.
        self.manager.free([node.block_id])


__all__ = [
    "PrefixCacheStats",
    "PrefixMatch",
    "RadixPrefixCache",
    "chained_block_hash",
]
