import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from inference_engine.kv_manager.block import Block, BlockTable


def test_block_basic_lifecycle():
    block = Block(5)

    assert block.block_id() == 5
    assert block.ref_count() == 0
    assert block.block_hash() is None
    assert block.data() is None
    assert isinstance(block.last_accessed(), float)

    block.inc_ref()
    assert block.ref_count() == 1
    block.inc_ref()
    assert block.ref_count() == 2
    block.dec_ref()
    assert block.ref_count() == 1

    data = torch.randn(2, 3)
    block.update_block(data, block_hash=42)

    assert block.block_hash() == 42
    assert torch.equal(block.data(), data)

    block.reset()

    assert block.ref_count() == 0
    assert block.block_hash() is None
    assert block.data() is None


def test_block_dec_ref_never_goes_negative():
    block = Block(0)

    block.dec_ref()
    assert block.ref_count() == 0

    block.inc_ref()
    block.dec_ref()
    block.dec_ref()
    assert block.ref_count() == 0


def test_block_touch_updates_last_accessed():
    block = Block(0)
    block._last_accessed = 0.0

    block.touch()

    assert block.last_accessed() > 0.0


def test_block_update_block_preserves_hash_when_not_provided():
    block = Block(0)
    block.update_block(torch.zeros(1), block_hash=7)

    block.update_block(torch.ones(2))

    assert block.block_hash() == 7
    assert torch.equal(block.data(), torch.ones(2))


def test_block_reset_keeps_id_and_updates_timestamp():
    block = Block(3)
    block.inc_ref()
    block.update_block(torch.zeros(1), block_hash=1)
    block._last_accessed = 0.0

    block.reset()

    assert block.block_id() == 3
    assert block.last_accessed() > 0.0


def test_blocks_track_independent_state():
    first = Block(0)
    second = Block(1)

    first.inc_ref()
    first.update_block(torch.ones(1), block_hash=1)

    assert first.ref_count() == 1
    assert second.ref_count() == 0
    assert second.data() is None
    assert second.block_hash() is None


def test_block_table_add_get_contains_and_remove():
    table = BlockTable()

    assert table.get(1) is None
    assert table.contains(1) is False

    table.add(1, 10)

    assert table.contains(1) is True
    assert table.get(1) == 10

    table.remove(1)

    assert table.get(1) is None
    assert table.contains(1) is False


def test_block_table_remove_missing_hash_is_noop():
    table = BlockTable()
    table.add(1, 10)

    table.remove(999)

    assert table.get(1) == 10


def test_block_table_overwrites_existing_hash():
    table = BlockTable()
    table.add(1, 10)
    table.add(1, 11)

    assert table.get(1) == 11


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
