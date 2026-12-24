import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from inference_engine.kv_manager.block_manager import BlockManager
from inference_engine.kv_manager.prefix_cache import (
    PrefixMatch,
    RadixPrefixCache,
    chained_block_hash,
)


def make_cache(num_blocks: int = 16, block_size: int = 4) -> tuple[BlockManager, RadixPrefixCache]:
    manager = BlockManager(num_blocks=num_blocks, block_size=block_size)
    return manager, RadixPrefixCache(manager)


def test_chained_hash_depends_on_parent_and_content():
    first = chained_block_hash(0, [1, 2, 3, 4])

    assert first == chained_block_hash(0, [1, 2, 3, 4])
    assert first != chained_block_hash(0, [5, 6, 7, 8])
    assert first != chained_block_hash(123, [1, 2, 3, 4])


def test_insert_and_match_full_blocks():
    manager, cache = make_cache()
    block_ids = manager.allocate(2).tolist()
    tokens = [1, 2, 3, 4, 5, 6, 7, 8]

    inserted = cache.insert(tokens, block_ids)

    assert inserted == 2
    assert len(cache) == 2
    assert cache.num_cached_blocks == 2
    for block_id in block_ids:
        assert manager.blocks[block_id].ref_count() == 2

    match = cache.match_prefix(tokens)

    assert isinstance(match, PrefixMatch)
    assert match.block_ids == tuple(block_ids)
    assert match.num_full_blocks == 2
    assert match.num_matched_tokens == 8
    assert match.partial_tokens == 0
    assert match.partial_block_id is None
    assert manager.validate_invariants() is True


def test_match_prefix_stops_at_the_first_missing_block():
    manager, cache = make_cache()
    first_block = manager.allocate(1).tolist()
    cache.insert([1, 2, 3, 4], first_block)

    match = cache.match_prefix([1, 2, 3, 4, 5, 6, 7, 8])

    assert match.block_ids == tuple(first_block)
    assert match.num_full_blocks == 1
    assert match.num_matched_tokens == 4
    assert cache.match_prefix([9, 10, 11, 12]).num_matched_tokens == 0


def test_terminal_partial_block_is_cached_and_matched_exactly():
    manager, cache = make_cache()
    block_ids = manager.allocate(2).tolist()
    tokens = [1, 2, 3, 4, 5, 6]

    assert cache.insert(tokens, block_ids, terminal=True) == 2
    match = cache.match_prefix(tokens)

    assert match.block_ids == (block_ids[0],)
    assert match.num_full_blocks == 1
    assert match.num_matched_tokens == 6
    assert match.partial_tokens == 2
    assert match.partial_block_id == block_ids[1]

    different_tail = cache.match_prefix([1, 2, 3, 4, 5, 7])
    assert different_tail.num_matched_tokens == 4
    assert different_tail.partial_tokens == 0

    extended = cache.match_prefix([1, 2, 3, 4, 5, 6, 7, 8])
    assert extended.num_full_blocks == 1
    assert extended.num_matched_tokens == 4
    assert extended.partial_tokens == 0


def test_non_terminal_partial_blocks_are_not_cached():
    manager, cache = make_cache()
    block_ids = manager.allocate(2).tolist()

    assert cache.insert([1, 2, 3, 4, 5, 6], block_ids, terminal=False) == 1
    assert len(cache) == 1

    match = cache.match_prefix([1, 2, 3, 4, 5, 6])
    assert match.num_full_blocks == 1
    assert match.num_matched_tokens == 4
    assert match.partial_tokens == 0


def test_partial_block_is_not_cached_by_default():
    manager, cache = make_cache()
    block_ids = manager.allocate(2).tolist()

    assert cache.insert([1, 2, 3, 4, 5, 6], block_ids) == 1
    assert cache.match_prefix([1, 2, 3, 4, 5, 6]).partial_tokens == 0


def test_chained_hash_does_not_match_a_suffix_block_as_a_prefix():
    manager, cache = make_cache()
    block_ids = manager.allocate(3).tolist()
    cache.insert([5, 6, 7, 8, 1, 2, 3, 4], block_ids[:2])

    assert cache.match_prefix([1, 2, 3, 4]).num_matched_tokens == 0

    cache.insert([1, 2, 3, 4], block_ids[2:])

    assert cache.match_prefix([1, 2, 3, 4]).num_matched_tokens == 4


def test_insert_reuses_an_existing_prefix_path():
    manager, cache = make_cache()
    block_ids = manager.allocate(2).tolist()

    assert cache.insert([1, 2, 3, 4], block_ids[:1]) == 1
    assert cache.insert([1, 2, 3, 4, 5, 6, 7, 8], block_ids) == 1

    assert len(cache) == 2
    assert manager.blocks[block_ids[0]].ref_count() == 2
    assert manager.blocks[block_ids[1]].ref_count() == 2
    assert cache.match_prefix([1, 2, 3, 4, 5, 6, 7, 8]).num_full_blocks == 2


def test_cache_deduplicates_the_same_insertion():
    manager, cache = make_cache()
    block_ids = manager.allocate(1).tolist()

    assert cache.insert([1, 2, 3, 4], block_ids) == 1
    assert cache.insert([1, 2, 3, 4], block_ids) == 0

    assert len(cache) == 1
    assert manager.blocks[block_ids[0]].ref_count() == 2


def test_eviction_removes_leaves_before_internal_nodes_and_uses_lru():
    manager, cache = make_cache(num_blocks=8)
    block_ids = manager.allocate(3).tolist()

    cache.insert([1, 2, 3, 4, 5, 6, 7, 8], block_ids[:2], step=1)
    cache.insert([9, 10, 11, 12], block_ids[2:], step=2)
    manager.free(block_ids)

    assert cache.evict(1) == [block_ids[1]]
    assert cache.evict(1) == [block_ids[0]]
    assert cache.evict(1) == [block_ids[2]]
    assert cache.evict(1) == []

    assert len(cache) == 0
    assert manager.num_free() == 8
    assert manager.validate_invariants() is True


def test_pinned_cache_blocks_are_not_evicted():
    manager, cache = make_cache(num_blocks=4)
    block_ids = manager.allocate(1).tolist()
    cache.insert([1, 2, 3, 4], block_ids)

    assert cache.evict(1) == []

    manager.free(block_ids)
    assert cache.evict(1) == block_ids

    assert manager.blocks[block_ids[0]].ref_count() == 0
    assert manager.blocks[block_ids[0]].block_hash() is None
    assert manager.blocks[block_ids[0]].data() is None
    assert manager.num_free() == 4
    assert manager.validate_invariants() is True


def test_live_sequence_refs_keep_a_cache_block_alive_until_eviction():
    manager, cache = make_cache(num_blocks=4)
    block_ids = manager.allocate(1).tolist()
    cache.insert([1, 2, 3, 4], block_ids)

    manager.free(block_ids)
    assert manager.blocks[block_ids[0]].ref_count() == 1
    assert cache.match_prefix([1, 2, 3, 4]).num_matched_tokens == 4

    cache.evict(1)
    assert cache.match_prefix([1, 2, 3, 4]).num_matched_tokens == 0


def test_stats_track_hits_misses_and_hit_rates():
    manager, cache = make_cache()
    block_ids = manager.allocate(1).tolist()

    miss = cache.match_prefix([1, 2, 3, 4])
    assert miss.num_matched_tokens == 0
    assert cache.stats.lookups == 1
    assert cache.stats.hits == 0
    assert cache.stats.hit_rate == 0.0
    assert cache.stats.token_hit_rate == 0.0

    cache.insert([1, 2, 3, 4], block_ids)
    hit = cache.match_prefix([1, 2, 3, 4])

    assert hit.num_matched_tokens == 4
    assert cache.stats.lookups == 2
    assert cache.stats.hits == 1
    assert cache.stats.hit_rate == pytest.approx(0.5)
    assert cache.stats.token_hit_rate == pytest.approx(0.5)
    assert cache.stats.insertions == 1


def test_empty_inputs_and_validation():
    manager, cache = make_cache()
    assert cache.insert([], []) == 0
    assert cache.match_prefix([]).num_matched_tokens == 0

    with pytest.raises(ValueError):
        cache.evict(-1)

    with pytest.raises(ValueError):
        cache.insert([1, 2, 3, 4], [])

    with pytest.raises(ValueError):
        cache.insert([1, 2, 3, 4], [999])

    with pytest.raises(ValueError):
        cache.insert([1, 2, 3, 4, 5, 6], manager.allocate(1).tolist())


def test_insert_requires_allocated_blocks():
    manager, cache = make_cache()
    manager.allocate(1)
    free_block = manager.free_block[0]

    with pytest.raises(ValueError):
        cache.insert([1, 2, 3, 4], [free_block])
