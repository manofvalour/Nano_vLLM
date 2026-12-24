import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from inference_engine.core.sequence import Sequence, SequenceStatus
from inference_engine.kv_manager.block_manager import BlockManager
from inference_engine.scheduler.scheduler import Scheduler


def make_scheduler(*, with_block_manager: bool = False, **kwargs) -> Scheduler:
    options = {
        "block_size": 4,
        "max_num_batched_tokens": 32,
        "max_num_seqs": 8,
        "max_prefill_chunk": 4,
        "enable_chunked_prefill": True,
    }
    options.update(kwargs)
    if with_block_manager:
        options["block_manager"] = BlockManager(num_blocks=8, block_size=options["block_size"])
    return Scheduler(**options)


def finish_prompt(scheduler: Scheduler, seq: Sequence) -> None:
    for _ in range(8):
        outputs = scheduler.schedule()
        scheduler.post_process(outputs)
        if seq.num_computed_tokens >= seq.prompt_len:
            return
    raise AssertionError("prompt did not finish prefill")


def test_generated_token_is_scheduled_as_decode():
    scheduler = make_scheduler()
    seq = Sequence(seq_id=1, prompt_token_ids=[1, 2, 3, 4])
    scheduler.seq_group(seq)
    finish_prompt(scheduler, seq)

    seq.append_token(9)
    assert seq.total_len == 5
    assert seq.num_computed_tokens == 4

    outputs = scheduler.schedule()
    assert seq in outputs.decode_seqs
    assert seq not in outputs.prefill_seqs
    assert seq not in outputs.chunked_prefill_seqs
    assert outputs.num_scheduled_tokens[seq.seq_id] == 1

    scheduler.post_process(outputs)
    assert seq.num_computed_tokens == 5

    seq.append_token(10)
    outputs = scheduler.schedule()
    assert seq in outputs.decode_seqs
    assert outputs.num_scheduled_tokens[seq.seq_id] == 1


def test_last_prompt_token_stays_on_the_prefill_path():
    scheduler = make_scheduler()
    seq = Sequence(seq_id=1, prompt_token_ids=[1, 2, 3, 4, 5])
    scheduler.seq_group(seq)

    outputs = scheduler.schedule()
    assert seq in outputs.chunked_prefill_seqs
    assert outputs.num_scheduled_tokens[seq.seq_id] == 4
    scheduler.post_process(outputs)

    outputs = scheduler.schedule()
    assert seq in outputs.prefill_seqs
    assert seq not in outputs.decode_seqs
    assert outputs.num_scheduled_tokens[seq.seq_id] == 1


def test_fully_cached_prompt_is_scheduled_as_decode():
    scheduler = make_scheduler(with_block_manager=True)
    seq = Sequence(seq_id=1, prompt_token_ids=[1, 2, 3, 4])
    scheduler.seq_group(seq)
    finish_prompt(scheduler, seq)
    seq.status = SequenceStatus.FINISHED_LENGTH_CAPPED
    scheduler.post_process()

    second = Sequence(seq_id=2, prompt_token_ids=[1, 2, 3, 4])
    scheduler.seq_group(second)
    outputs = scheduler.schedule()

    assert second in outputs.decode_seqs
    assert second.num_computed_tokens == second.prompt_len
    assert outputs.num_scheduled_tokens[second.seq_id] == 1


def test_abort_releases_blocks_and_finishes_sequence():
    manager = BlockManager(num_blocks=8, block_size=4)
    scheduler = make_scheduler(block_manager=manager, enable_prefix_cache=False)
    seq = Sequence(seq_id=1, prompt_token_ids=[1, 2, 3, 4])
    scheduler.seq_group(seq)
    finish_prompt(scheduler, seq)

    assert seq.block_table
    assert manager.num_free() == 7

    scheduler.abort(seq)

    assert seq.is_finished
    assert seq.status == SequenceStatus.FINISHED_ABORTED
    assert seq.finish_reason == "aborted"
    assert seq.block_table == []
    assert manager.num_free() == 8
    assert scheduler.has_unfinished_sequence() is False
    assert manager.validate_invariants() is True
