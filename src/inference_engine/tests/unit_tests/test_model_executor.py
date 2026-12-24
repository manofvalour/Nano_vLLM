import math
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from inference_engine.config import ModelConfig, SamplingParams
from inference_engine.core.sequence import Sequence
from inference_engine.kv_manager.block_manager import BlockManager
from inference_engine.model_executor.executor import ModelExecutor
from inference_engine.model_executor.model import ReferenceModel
from inference_engine.model_executor.sampler import sample_token
from inference_engine.scheduler.scheduler import Scheduler


def make_config(**overrides) -> ModelConfig:
    values = {
        "vocab_size": 29,
        "hidden_size": 8,
        "num_layers": 2,
        "num_heads": 2,
        "num_kv_heads": 1,
        "head_dim": 4,
        "intermediate_size": 16,
        "max_position_embeddings": 32,
    }
    values.update(overrides)
    return ModelConfig(**values)


def dense_attention(config: ModelConfig, seq_len: int):
    group_size = config.num_heads // config.num_kv_heads
    mask = torch.tril(torch.ones(seq_len, seq_len, dtype=torch.bool))

    def attention_fn(layer_idx, q, k, v):
        del layer_idx
        query = q.transpose(0, 1).unsqueeze(0)
        key = k.repeat_interleave(group_size, dim=1).transpose(0, 1).unsqueeze(0)
        value = v.repeat_interleave(group_size, dim=1).transpose(0, 1).unsqueeze(0)
        attended = F.scaled_dot_product_attention(
            query,
            key,
            value,
            attn_mask=mask,
            scale=config.head_dim**-0.5,
        )
        return attended.squeeze(0).transpose(0, 1)

    return attention_fn


def dense_logits(model: ReferenceModel, config: ModelConfig, token_ids: list[int]):
    input_ids = torch.tensor(token_ids)
    positions = torch.arange(len(token_ids))
    return model(input_ids, positions, dense_attention(config, len(token_ids)))


def make_executor(
    *,
    seed: int = 0,
    block_size: int = 4,
    num_blocks: int = 32,
    config: ModelConfig | None = None,
):
    config = config or make_config()
    manager = BlockManager(num_blocks=num_blocks, block_size=block_size)
    torch.manual_seed(seed)
    model = ReferenceModel(config).eval()
    executor = ModelExecutor(config, manager, model=model)
    return manager, executor, model, config


def allocate_for(manager: BlockManager, seq: Sequence, num_tokens: int) -> None:
    needed = math.ceil(num_tokens / manager.block_size)
    seq.block_table = [int(block_id) for block_id in manager.allocate(needed)]


def test_prefill_matches_dense_reference():
    manager, executor, model, config = make_executor()
    prompt = [1, 2, 3, 4, 5, 6]
    seq = Sequence(seq_id=1, prompt_token_ids=prompt)
    allocate_for(manager, seq, len(prompt))

    logits = executor.prefill([seq], {seq.seq_id: len(prompt)})

    expected = dense_logits(model, config, prompt)[-1]
    torch.testing.assert_close(logits[seq.seq_id], expected)


def test_chunked_prefill_matches_full_prefill():
    manager, executor, model, config = make_executor()
    prompt = [1, 2, 3, 4, 5, 6, 7]
    seq = Sequence(seq_id=1, prompt_token_ids=prompt)
    allocate_for(manager, seq, len(prompt))

    first = executor.prefill([seq], {seq.seq_id: 4})[seq.seq_id]
    expected = dense_logits(model, config, prompt)
    torch.testing.assert_close(first, expected[3])

    seq.num_computed_tokens = 4
    second = executor.prefill([seq], {seq.seq_id: 3})[seq.seq_id]
    torch.testing.assert_close(second, expected[-1])


def test_decode_matches_dense_reference_step_by_step():
    manager, executor, model, config = make_executor()
    prompt = [1, 2, 3, 4, 5]
    seq = Sequence(seq_id=1, prompt_token_ids=prompt)
    allocate_for(manager, seq, len(prompt) + 3)

    executor.prefill([seq], {seq.seq_id: len(prompt)})
    seq.num_computed_tokens = len(prompt)
    history = list(prompt)

    for _ in range(3):
        expected = dense_logits(model, config, history)[-1]
        logits = executor.decode([seq])[seq.seq_id]
        torch.testing.assert_close(logits, expected)

        next_token = int(expected.argmax())
        seq.output_token_ids.append(next_token)
        seq.num_computed_tokens += 1
        history.append(next_token)


def test_batched_prefill_and_decode_are_independent():
    manager, executor, model, config = make_executor()
    prompts = [[1, 2, 3], [4, 5, 6, 7, 8]]
    seqs = [
        Sequence(seq_id=index + 1, prompt_token_ids=prompt) for index, prompt in enumerate(prompts)
    ]
    for seq in seqs:
        allocate_for(manager, seq, seq.prompt_len + 1)

    prefill_logits = executor.prefill(seqs, {seq.seq_id: seq.prompt_len for seq in seqs})
    for seq, prompt in zip(seqs, prompts, strict=True):
        torch.testing.assert_close(
            prefill_logits[seq.seq_id],
            dense_logits(model, config, prompt)[-1],
        )
        seq.output_token_ids.append(int(prefill_logits[seq.seq_id].argmax()))
        seq.num_computed_tokens = seq.prompt_len

    decode_logits = executor.decode(seqs)
    for seq, prompt in zip(seqs, prompts, strict=True):
        history = [*prompt, *seq.output_token_ids]
        torch.testing.assert_close(
            decode_logits[seq.seq_id],
            dense_logits(model, config, history)[-1],
        )


def test_execute_drives_scheduler_prefill_and_decode():
    manager, executor, model, config = make_executor(block_size=4, num_blocks=32)
    scheduler = Scheduler(
        block_size=4,
        max_num_batched_tokens=32,
        max_num_seqs=4,
        max_prefill_chunk=4,
        block_manager=manager,
    )
    prompt = [1, 2, 3, 4, 5, 6]
    seq = Sequence(seq_id=1, prompt_token_ids=prompt)
    scheduler.seq_group(seq)

    logits = {}
    for _ in range(4):
        outputs = scheduler.schedule()
        logits = executor.execute(outputs)
        scheduler.post_process(outputs)
        if seq.num_computed_tokens >= seq.prompt_len:
            break

    assert seq.num_computed_tokens == seq.prompt_len
    torch.testing.assert_close(logits[seq.seq_id], dense_logits(model, config, prompt)[-1])

    outputs = scheduler.schedule()
    assert seq in outputs.decode_seqs
    decode_logits = executor.execute(outputs)[seq.seq_id]
    torch.testing.assert_close(decode_logits, dense_logits(model, config, prompt)[-1])

    token = sample_token(decode_logits, SamplingParams(temperature=0.0))
    seq.append_token(token)
    scheduler.post_process(outputs)

    outputs = scheduler.schedule()
    next_logits = executor.execute(outputs)[seq.seq_id]
    history = [*prompt, token]
    torch.testing.assert_close(next_logits, dense_logits(model, config, history)[-1])


def test_copy_on_write_preserves_shared_partial_block():
    manager, executor, model, config = make_executor()
    prefix = [1, 2]
    first = Sequence(seq_id=1, prompt_token_ids=prefix)
    allocate_for(manager, first, len(prefix))
    executor.prefill([first], {first.seq_id: len(prefix)})

    shared_block = first.block_table[0]
    before = executor.k_caches[0][shared_block].clone()

    second = Sequence(seq_id=2, prompt_token_ids=[1, 2, 3, 4])
    second.block_table = manager.fork([shared_block])
    second.num_computed_tokens = 2
    second.num_cached_tokens = 2
    second.num_prefilled = 2

    logits = executor.prefill([second], {second.seq_id: 2})[second.seq_id]

    assert second.block_table[0] != shared_block
    assert manager.blocks[shared_block].ref_count() == 1
    assert manager.blocks[second.block_table[0]].ref_count() == 1
    torch.testing.assert_close(executor.k_caches[0][shared_block], before)
    torch.testing.assert_close(
        logits,
        dense_logits(model, config, [1, 2, 3, 4])[-1],
    )


def test_missing_block_table_capacity_raises():
    manager, executor, _, _ = make_executor()
    seq = Sequence(seq_id=1, prompt_token_ids=[1, 2, 3, 4, 5])
    allocate_for(manager, seq, 4)

    with pytest.raises(ValueError, match="block table"):
        executor.prefill([seq], {seq.seq_id: 5})


def test_executor_reuses_terminal_partial_through_scheduler():
    manager, executor, model, config = make_executor(block_size=4, num_blocks=16)
    scheduler = Scheduler(
        block_size=4,
        max_num_batched_tokens=32,
        max_num_seqs=4,
        max_prefill_chunk=4,
        block_manager=manager,
    )
    prompt = [1, 2, 3, 4, 5, 6]

    first = Sequence(seq_id=1, prompt_token_ids=prompt)
    scheduler.seq_group(first)
    for _ in range(4):
        outputs = scheduler.schedule()
        executor.execute(outputs)
        scheduler.post_process(outputs)
        if first.num_computed_tokens >= first.prompt_len:
            break

    first.status = first.status.FINISHED_LENGTH_CAPPED
    scheduler.post_process()
    assert scheduler.prefix_cache is not None
    assert scheduler.prefix_cache.match_prefix(prompt).num_matched_tokens == 6

    second = Sequence(seq_id=2, prompt_token_ids=prompt)
    scheduler.seq_group(second)
    outputs = scheduler.schedule()

    assert second in outputs.decode_seqs
    assert second.num_cached_tokens == 6
    logits = executor.execute(outputs)[second.seq_id]
    torch.testing.assert_close(logits, dense_logits(model, config, prompt)[-1])
    assert manager.validate_invariants() is True


def test_load_weights_replaces_the_executor_model():
    manager, executor, _, config = make_executor(seed=0)
    torch.manual_seed(9)
    replacement = ReferenceModel(config).eval()
    executor.load_weights(state_dict=replacement.state_dict())

    prompt = [3, 4, 5, 6]
    seq = Sequence(seq_id=1, prompt_token_ids=prompt)
    allocate_for(manager, seq, len(prompt))
    logits = executor.prefill([seq], {seq.seq_id: len(prompt)})[seq.seq_id]

    torch.testing.assert_close(
        logits,
        dense_logits(replacement, config, prompt)[-1],
    )


def test_constructor_validates_block_geometry_and_backend():
    config = make_config()
    manager = BlockManager(num_blocks=8, block_size=4)

    with pytest.raises(ValueError, match="block_size"):
        ModelExecutor(config, manager, block_size=8)
    with pytest.raises(ValueError, match="num_blocks"):
        ModelExecutor(config, manager, num_blocks=4)
    with pytest.raises(ValueError, match="block_size"):
        ModelExecutor(config)
    with pytest.raises(ValueError, match="unknown attention backend"):
        ModelExecutor(config, manager, attention_backend="missing")
