import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from inference_engine.core.sequence import Sequence, SequenceStatus
from inference_engine.scheduler.scheduler import Scheduler


def make_scheduler(**kwargs) -> Scheduler:
    options = {
        "block_size": 4,
        "max_num_batched_tokens": 4,
        "max_num_seqs": 8,
        "max_prefill_chunk": 4,
        "enable_chunked_prefill": True,
    }
    options.update(kwargs)
    return Scheduler(**options)


def make_seq(
    seq_id: int,
    *,
    priority: int,
    arrival_time: float,
    prompt_len: int = 4,
    status: SequenceStatus = SequenceStatus.WAITING,
) -> Sequence:
    return Sequence(
        seq_id=seq_id,
        prompt_token_ids=list(range(seq_id * 100, seq_id * 100 + prompt_len)),
        priority=priority,
        arrival_time=arrival_time,
        status=status,
    )


def test_schedule_waiting_prefers_lower_priority_number():
    scheduler = make_scheduler()
    normal = make_seq(1, priority=0, arrival_time=1.0)
    urgent = make_seq(2, priority=-1, arrival_time=2.0)
    scheduler.seq_group(normal)
    scheduler.seq_group(urgent)

    outputs = scheduler.schedule()

    assert urgent in outputs.prefill_seqs
    assert normal not in outputs.prefill_seqs
    assert outputs.num_scheduled_tokens == {urgent.seq_id: 4}


def test_schedule_waiting_breaks_priority_ties_fifo():
    scheduler = make_scheduler()
    older = make_seq(1, priority=3, arrival_time=1.0)
    newer = make_seq(2, priority=3, arrival_time=2.0)
    scheduler.seq_group(newer)
    scheduler.seq_group(older)

    outputs = scheduler.schedule()

    assert older in outputs.prefill_seqs
    assert newer not in outputs.prefill_seqs


def test_preemption_treats_lower_priority_number_as_more_important():
    scheduler = make_scheduler()
    running = make_seq(1, priority=0, arrival_time=1.0, status=SequenceStatus.RUNNING)
    urgent = make_seq(2, priority=-10, arrival_time=2.0)
    scheduler.seq_group(running)
    scheduler.seq_group(urgent)

    outputs = scheduler.schedule()

    assert running in outputs.preempted_seqs
    assert running.status == SequenceStatus.WAITING
    assert running in scheduler.waiting
    assert urgent in outputs.prefill_seqs


def test_preemption_ignores_waiting_requests_with_larger_priority_number():
    scheduler = make_scheduler()
    running = make_seq(1, priority=0, arrival_time=1.0, status=SequenceStatus.RUNNING)
    background = make_seq(2, priority=10, arrival_time=2.0)
    scheduler.seq_group(running)
    scheduler.seq_group(background)

    outputs = scheduler.schedule()

    assert outputs.preempted_seqs == []
    assert running.status == SequenceStatus.RUNNING
    assert running not in scheduler.waiting


def test_preemption_does_not_preempt_equal_or_higher_priority_running_work():
    scheduler = make_scheduler()
    same = make_seq(1, priority=-1, arrival_time=1.0, status=SequenceStatus.RUNNING)
    more_important = make_seq(2, priority=-2, arrival_time=2.0, status=SequenceStatus.RUNNING)
    waiting = make_seq(3, priority=-1, arrival_time=3.0)
    scheduler.seq_group(same)
    scheduler.seq_group(more_important)
    scheduler.seq_group(waiting)

    outputs = scheduler.schedule()

    assert outputs.preempted_seqs == []
    assert same.status == SequenceStatus.RUNNING
    assert more_important.status == SequenceStatus.RUNNING


def test_preemption_order_preempts_least_important_first():
    scheduler = make_scheduler()
    important = make_seq(1, priority=0, arrival_time=1.0, status=SequenceStatus.RUNNING)
    background = make_seq(2, priority=5, arrival_time=2.0, status=SequenceStatus.RUNNING)
    urgent = make_seq(3, priority=-1, arrival_time=3.0)
    scheduler.seq_group(important)
    scheduler.seq_group(background)
    scheduler.seq_group(urgent)

    outputs = scheduler.schedule()

    assert outputs.preempted_seqs == [background, important]
    assert scheduler.waiting[-1] is important
