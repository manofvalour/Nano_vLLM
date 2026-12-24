import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from inference_engine.core.sequence import Sequence
from inference_engine.kv_manager.block_manager import BlockManager
from inference_engine.observability import (
    BlockWrite,
    DecodeRead,
    InvariantChecker,
    InvariantContext,
    InvariantError,
    PrefixCacheEntry,
    assert_invariants,
    check_all_invariants,
    check_i1_live_block_refs,
    check_i2_shared_block_writes,
    check_i3_prefix_cache_hashes,
    check_i4_computed_tokens,
    check_i5_free_list_disjoint,
    check_i6_block_accounting,
    check_i7_rejected_draft_blocks,
    check_i8_decode_kv_reads,
    hash_block_tokens,
)


def test_i1_live_blocks_must_be_referenced():
    manager = BlockManager(num_blocks=8, block_size=4)
    live_blocks = manager.allocate(2).tolist()

    assert check_i1_live_block_refs(manager, [live_blocks]) == []

    free_block = manager.free_block[0]
    violations = check_i1_live_block_refs(manager, [[free_block]])
    assert [violation.invariant for violation in violations] == ["I1"]

    missing = check_i1_live_block_refs(manager, [[99]])
    assert [violation.invariant for violation in missing] == ["I1"]


def test_i2_shared_full_blocks_must_be_copied_before_write():
    assert check_i2_shared_block_writes([BlockWrite(1, 2, copied=False)]) != []
    assert check_i2_shared_block_writes([BlockWrite(1, 2, copied=True)]) == []
    assert check_i2_shared_block_writes([BlockWrite(1, 1, copied=False)]) == []
    assert check_i2_shared_block_writes([BlockWrite(1, 2, copied=False, full=False)]) == []


def test_i3_prefix_cache_hash_audit():
    tokens = (1, 2, 3, 4)
    block_hash = hash_block_tokens(tokens)

    assert check_i3_prefix_cache_hashes([PrefixCacheEntry(block_hash, tokens)]) == []

    bad_hash = check_i3_prefix_cache_hashes([PrefixCacheEntry(block_hash + 1, tokens)])
    assert [violation.invariant for violation in bad_hash] == ["I3"]

    manager = BlockManager(num_blocks=8, block_size=4)
    block_id = manager.cache_full_blocks(tokens)
    entry = PrefixCacheEntry(block_hash, tokens, block_id=block_id)
    assert check_i3_prefix_cache_hashes([entry], manager) == []


def test_i4_computed_tokens_must_fit_sequence():
    sequence = Sequence(seq_id=1, prompt_token_ids=[1, 2, 3])
    sequence.num_computed_tokens = 3
    assert check_i4_computed_tokens([sequence]) == []

    sequence.num_computed_tokens = 4
    violations = check_i4_computed_tokens([sequence])
    assert [violation.invariant for violation in violations] == ["I4"]


def test_i5_free_blocks_must_not_be_referenced():
    manager = BlockManager(num_blocks=4, block_size=4)
    assert check_i5_free_list_disjoint(manager) == []

    allocated = manager.allocate(1).tolist()[0]
    manager.free_block.append(allocated)

    violations = check_i5_free_list_disjoint(manager)
    assert [violation.invariant for violation in violations] == ["I5"]


def test_i6_block_accounting():
    manager = BlockManager(num_blocks=4, block_size=4)
    assert check_i6_block_accounting(manager) == []

    manager.allocate(2)
    assert check_i6_block_accounting(manager) == []

    manager.free_block.pop()
    violations = check_i6_block_accounting(manager)
    assert [violation.invariant for violation in violations] == ["I6"]


def test_i7_rejected_draft_blocks_must_be_released():
    manager = BlockManager(num_blocks=4, block_size=4)
    block_id = manager.allocate(1).tolist()[0]

    assert check_i7_rejected_draft_blocks([block_id], [[block_id]], manager) != []
    assert check_i7_rejected_draft_blocks([block_id], [], manager) != []

    free_block = manager.free_block[0]
    assert check_i7_rejected_draft_blocks([free_block], [], manager) == []


def test_i8_decode_reads_must_not_exceed_sequence_length():
    assert check_i8_decode_kv_reads([DecodeRead("seq-1", 10, 10)]) == []
    assert check_i8_decode_kv_reads([DecodeRead("seq-1", 10, 11)]) != []
    assert check_i8_decode_kv_reads([DecodeRead("seq-1", -1, 0)]) != []


def test_invariant_checker_runs_all_checks():
    manager = BlockManager(num_blocks=8, block_size=4)
    block_table = manager.allocate(1).tolist()
    sequence = Sequence(seq_id=1, prompt_token_ids=[1, 2, 3], block_table=block_table)
    sequence.num_computed_tokens = 3

    context = InvariantContext(
        block_manager=manager,
        live_sequences=[sequence],
        live_block_tables=[block_table],
        decode_reads=[DecodeRead(1, 3, 3)],
    )

    assert check_all_invariants(context) == []
    assert InvariantChecker(context).check("I4") == []

    sequence.num_computed_tokens = 4
    violations = check_all_invariants(context)
    assert any(violation.invariant == "I4" for violation in violations)

    with pytest.raises(InvariantError):
        assert_invariants(context)


def test_invariant_checker_validates_inputs():
    checker = InvariantChecker(live_sequences=[])

    with pytest.raises(ValueError):
        checker.check("I5")
    with pytest.raises(ValueError):
        checker.check(["I9"])

    with pytest.raises(ValueError):
        InvariantChecker(InvariantContext(), block_manager=object())
