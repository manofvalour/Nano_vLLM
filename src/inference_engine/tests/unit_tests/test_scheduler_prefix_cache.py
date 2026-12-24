import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from inference_engine.core.sequence import SchedulerOutputs, Sequence, SequenceStatus
from inference_engine.kv_manager.block_manager import BlockManager
from inference_engine.kv_manager.prefix_cache import RadixPrefixCache
from inference_engine.scheduler.scheduler import Scheduler


def make_scheduler(
    *,
    num_blocks: int = 16,
    block_size: int = 4,
    max_num_batched_tokens: int = 32,
    max_prefill_chunk: int = 4,
    enable_prefix_cache: bool = True,
) -> tuple[BlockManager, Scheduler]:
    manager = BlockManager(num_blocks=num_blocks, block_size=block_size)
    scheduler = Scheduler(
        block_size=block_size,
        max_num_batched_tokens=max_num_batched_tokens,
        max_num_seqs=8,
        max_prefill_chunk=max_prefill_chunk,
        enable_chunked_prefill=True,
        block_manager=manager,
        enable_prefix_cache=enable_prefix_cache,
    )
    return manager, scheduler


def run_prefill(scheduler: Scheduler, seq: Sequence, max_steps: int = 16) -> None:
    for _ in range(max_steps):
        outputs = scheduler.schedule()
        if seq not in outputs.prefill_seqs and seq not in outputs.chunked_prefill_seqs:
            raise AssertionError(f"sequence was not scheduled for prefill: {outputs}")
        scheduler.post_process(outputs)
        if seq.num_computed_tokens >= seq.total_len:
            return
    raise AssertionError("prefill did not finish")


def finish_sequence(scheduler: Scheduler, seq: Sequence, token_id: int = 99) -> None:
    outputs = scheduler.schedule()
    assert seq in outputs.decode_seqs
    seq.append_token(token_id)
    seq.status = SequenceStatus.FINISHED_LENGTH_CAPPED
    scheduler.post_process(outputs)


def test_scheduler_creates_and_validates_prefix_cache():
    manager, scheduler = make_scheduler(enable_prefix_cache=True)
    assert scheduler.prefix_cache is not None
    assert scheduler.prefix_cache.manager is manager

    _, disabled = make_scheduler(enable_prefix_cache=False)
    assert disabled.prefix_cache is None

    with pytest.raises(ValueError):
        Scheduler(block_size=8, block_manager=manager)

    other_manager = BlockManager(num_blocks=8, block_size=4)
    other_cache = RadixPrefixCache(other_manager)
    with pytest.raises(ValueError):
        Scheduler(block_size=4, block_manager=manager, prefix_cache=other_cache)

    scheduler_with_explicit_cache = Scheduler(
        block_size=4,
        block_manager=manager,
        prefix_cache=RadixPrefixCache(manager),
    )
    assert scheduler_with_explicit_cache.prefix_cache is not None


def test_scheduler_reuses_full_blocks_across_finished_requests():
    manager, scheduler = make_scheduler(num_blocks=16, block_size=4)
    prompt = [1, 2, 3, 4, 5, 6, 7, 8]

    first = Sequence(seq_id=1, prompt_token_ids=prompt)
    scheduler.seq_group(first)
    run_prefill(scheduler, first)

    assert first.num_computed_tokens == 8
    assert len(first.block_table) == 2
    first_block_ids = list(first.block_table)

    finish_sequence(scheduler, first)

    assert first.block_table == []
    assert len(scheduler.prefix_cache) == 3
    assert manager.num_free() == 13
    for block_id in first_block_ids:
        assert manager.blocks[block_id].ref_count() == 1
    assert manager.validate_invariants() is True

    second = Sequence(seq_id=2, prompt_token_ids=prompt)
    scheduler.seq_group(second)
    outputs = scheduler.schedule()

    assert second in outputs.decode_seqs
    assert second.num_cached_tokens == 8
    assert second.num_computed_tokens == 8
    assert second.block_table[:2] == first_block_ids
    assert len(second.block_table) == 3
    assert manager.blocks[first_block_ids[0]].ref_count() == 2
    assert manager.blocks[first_block_ids[1]].ref_count() == 2
    assert scheduler.prefix_cache.stats.lookups == 2
    assert scheduler.prefix_cache.stats.hits == 1
    assert manager.validate_invariants() is True


def test_scheduler_reuses_exact_terminal_partial_block():
    manager, scheduler = make_scheduler(num_blocks=8, block_size=4)
    prompt = [1, 2, 3, 4, 5, 6]

    first = Sequence(seq_id=1, prompt_token_ids=prompt)
    scheduler.seq_group(first)
    run_prefill(scheduler, first)

    assert first.num_computed_tokens == 6
    assert len(first.block_table) == 2
    first_block_ids = list(first.block_table)

    first.status = SequenceStatus.FINISHED_LENGTH_CAPPED
    scheduler.post_process()

    assert first.block_table == []
    assert len(scheduler.prefix_cache) == 2
    assert manager.num_free() == 6

    match = scheduler.prefix_cache.match_prefix(prompt)
    assert match.num_matched_tokens == 6
    assert match.partial_tokens == 2
    assert match.partial_block_id == first_block_ids[1]

    second = Sequence(seq_id=2, prompt_token_ids=prompt)
    scheduler.seq_group(second)
    outputs = scheduler.schedule()

    assert second in outputs.decode_seqs
    assert second.num_cached_tokens == 6
    assert second.num_computed_tokens == 6
    assert second.block_table == first_block_ids
    assert manager.blocks[first_block_ids[0]].ref_count() == 2
    assert manager.blocks[first_block_ids[1]].ref_count() == 2
    assert manager.validate_invariants() is True


def test_scheduler_without_prefix_cache_recomputes_prompt():
    manager, scheduler = make_scheduler(num_blocks=16, block_size=4, enable_prefix_cache=False)
    prompt = [1, 2, 3, 4, 5, 6, 7, 8]

    first = Sequence(seq_id=1, prompt_token_ids=prompt)
    scheduler.seq_group(first)
    run_prefill(scheduler, first)
    finish_sequence(scheduler, first)

    assert scheduler.prefix_cache is None
    assert manager.num_free() == 16

    second = Sequence(seq_id=2, prompt_token_ids=prompt)
    scheduler.seq_group(second)
    outputs = scheduler.schedule()

    assert second in outputs.chunked_prefill_seqs
    assert second.num_cached_tokens == 0
    assert second.num_computed_tokens == 0
    assert len(second.block_table) == 1


def test_scheduler_allocates_blocks_for_total_computed_tokens_across_chunks():
    manager, scheduler = make_scheduler(
        num_blocks=8,
        block_size=4,
        max_num_batched_tokens=8,
        max_prefill_chunk=4,
    )
    seq = Sequence(seq_id=1, prompt_token_ids=list(range(1, 11)))
    scheduler.seq_group(seq)

    outputs = scheduler.schedule()
    assert seq in outputs.chunked_prefill_seqs
    assert outputs.num_scheduled_tokens[seq.seq_id] == 4
    assert len(seq.block_table) == 1
    scheduler.post_process(outputs)
    assert seq.num_computed_tokens == 4

    outputs = scheduler.schedule()
    assert outputs.num_scheduled_tokens[seq.seq_id] == 4
    assert len(seq.block_table) == 2
    scheduler.post_process(outputs)
    assert seq.num_computed_tokens == 8

    outputs = scheduler.schedule()
    assert seq in outputs.prefill_seqs
    assert outputs.num_scheduled_tokens[seq.seq_id] == 2
    assert len(seq.block_table) == 3
    scheduler.post_process(outputs)
    assert seq.num_computed_tokens == 10

    assert len(scheduler.prefix_cache) == 2
    assert manager.validate_invariants() is True


def test_scheduler_preemption_releases_live_refs_but_keeps_cache():
    manager, scheduler = make_scheduler(
        num_blocks=16,
        block_size=4,
        max_num_batched_tokens=32,
        max_prefill_chunk=16,
    )
    prompt = [1, 2, 3, 4, 5, 6, 7, 8]

    first = Sequence(seq_id=1, prompt_token_ids=prompt)
    scheduler.seq_group(first)
    run_prefill(scheduler, first)
    finish_sequence(scheduler, first)

    second = Sequence(seq_id=2, prompt_token_ids=prompt)
    scheduler.seq_group(second)
    outputs = scheduler.schedule()
    assert second in outputs.decode_seqs
    second_block_ids = list(second.block_table)
    assert manager.blocks[second_block_ids[0]].ref_count() == 2

    urgent = Sequence(seq_id=3, prompt_token_ids=[20, 21, 22, 23], priority=-10)
    scheduler.seq_group(urgent)

    preemption_outputs = SchedulerOutputs()
    scheduler._handle_preemption(preemption_outputs)

    assert second in preemption_outputs.preempted_seqs
    assert second.status == SequenceStatus.WAITING
    assert second.block_table == []
    assert second.num_computed_tokens == 0
    assert second.num_cached_tokens == 0
    assert scheduler.prefix_cache.match_prefix(prompt).num_matched_tokens == 8
    assert manager.blocks[second_block_ids[0]].ref_count() == 1
    assert manager.validate_invariants() is True

    outputs = scheduler.schedule()
    assert second in outputs.decode_seqs
    assert second.num_cached_tokens == 8
    assert second.block_table[:2] == second_block_ids[:2]
    assert scheduler.prefix_cache.stats.hits >= 2
    assert manager.validate_invariants() is True


def test_scheduler_evicts_cache_when_allocation_needs_blocks():
    manager, scheduler = make_scheduler(
        num_blocks=4,
        block_size=4,
        max_num_batched_tokens=32,
        max_prefill_chunk=16,
    )

    first = Sequence(seq_id=1, prompt_token_ids=[1, 2, 3, 4, 5, 6, 7, 8])
    scheduler.seq_group(first)
    run_prefill(scheduler, first)
    first.status = SequenceStatus.FINISHED_LENGTH_CAPPED
    scheduler.post_process()

    assert len(scheduler.prefix_cache) == 2
    assert manager.num_free() == 2

    second = Sequence(seq_id=2, prompt_token_ids=list(range(10, 22)))
    scheduler.seq_group(second)
    outputs = scheduler.schedule()

    assert second in outputs.prefill_seqs
    assert len(second.block_table) == 3
    assert scheduler.prefix_cache.stats.evictions == 1
    assert len(scheduler.prefix_cache) == 1
    assert manager.num_free() == 0
    assert manager.validate_invariants() is True


def test_scheduler_does_not_reuse_cache_for_a_different_prompt():
    manager, scheduler = make_scheduler(num_blocks=8, block_size=4, max_prefill_chunk=16)

    first = Sequence(seq_id=1, prompt_token_ids=[1, 2, 3, 4])
    scheduler.seq_group(first)
    run_prefill(scheduler, first)
    first.status = SequenceStatus.FINISHED_LENGTH_CAPPED
    scheduler.post_process()

    second = Sequence(seq_id=2, prompt_token_ids=[9, 10, 11, 12])
    scheduler.seq_group(second)
    outputs = scheduler.schedule()

    assert second in outputs.prefill_seqs
    assert second.num_cached_tokens == 0
    assert second.num_computed_tokens == 0
    assert scheduler.prefix_cache.stats.hits == 0
    assert manager.validate_invariants() is True
