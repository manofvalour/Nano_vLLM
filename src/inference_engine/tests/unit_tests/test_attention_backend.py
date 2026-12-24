import sys
import types
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from inference_engine.config import ModelConfig
from inference_engine.model_executor.attention import flashinfer_backend
from inference_engine.model_executor.attention.backend import (
    AttentionBackend,
    FlashInferAttentionBackend,
    ReferenceAttentionBackend,
    available_attention_backends,
    get_attention_backend,
    register_attention_backend,
)
from inference_engine.model_executor.attention.flash_attn import (
    flash_attn_paged_decode,
    flash_attn_prefill,
)
from inference_engine.model_executor.attention.flashinfer_backend import (
    build_decode_plan,
    build_prefill_plan,
)
from inference_engine.model_executor.attention.paged_attn import store_kvcache


def make_config(**overrides) -> ModelConfig:
    values = {
        "vocab_size": 32,
        "hidden_size": 16,
        "num_layers": 2,
        "num_heads": 4,
        "num_kv_heads": 2,
        "intermediate_size": 32,
        "head_dim": 4,
        "max_position_embeddings": 64,
    }
    values.update(overrides)
    return ModelConfig(**values)


def write_cache(keys, values, block_ids, block_size, k_cache, v_cache):
    for position in range(keys.shape[0]):
        block_id = block_ids[position // block_size]
        offset = position % block_size
        k_cache[block_id, :, offset, :] = keys[position]
        v_cache[block_id, :, offset, :] = values[position]


def test_model_config_derives_and_validates():
    config = make_config(num_kv_heads=None, head_dim=None, intermediate_size=None)
    assert config.num_kv_heads == config.num_heads
    assert config.head_dim == config.hidden_size // config.num_heads
    assert config.intermediate_size == 4 * config.hidden_size
    assert config.torch_dtype == torch.float32

    with pytest.raises(ValueError, match="num_heads"):
        make_config(num_heads=0)
    with pytest.raises(ValueError, match="divisible"):
        make_config(num_heads=4, num_kv_heads=3)
    with pytest.raises(ValueError, match="head_dim"):
        make_config(head_dim=5)
    with pytest.raises(ValueError, match="dtype"):
        make_config(dtype="int8")


def test_reference_backend_is_registered_and_supports_config():
    config = make_config()
    assert "reference" in available_attention_backends()

    backend = get_attention_backend("reference", config, num_blocks=8)
    assert isinstance(backend, ReferenceAttentionBackend)
    assert backend.supports(config) is True

    with pytest.raises(ValueError, match="unknown attention backend"):
        get_attention_backend("missing", config, num_blocks=8)


def test_registry_rejects_duplicates_and_unsupported_backends():
    config = make_config()

    class Unsupported:
        def __init__(self, cfg, num_blocks):
            self.cfg = cfg

        def supports(self, cfg):
            return False

    register_attention_backend("unsupported-test", Unsupported)
    with pytest.raises(ValueError, match="does not support"):
        get_attention_backend("unsupported-test", config, num_blocks=4)

    register_attention_backend("reference", ReferenceAttentionBackend, overwrite=True)
    with pytest.raises(ValueError, match="already registered"):
        register_attention_backend("reference", ReferenceAttentionBackend)


def test_prefill_gathers_from_paged_cache_and_matches_packed_reference():
    config = make_config()
    backend = get_attention_backend("reference", config, num_blocks=8)
    block_size = 4
    num_blocks = 8
    k_cache = torch.zeros(num_blocks, config.num_kv_heads, block_size, config.head_dim)
    v_cache = torch.zeros_like(k_cache)

    generator = torch.Generator().manual_seed(7)
    q = torch.randn(5, config.num_heads, config.head_dim, generator=generator)
    k = torch.randn(7, config.num_kv_heads, config.head_dim, generator=generator)
    v = torch.randn(7, config.num_kv_heads, config.head_dim, generator=generator)

    # Sequence 0: 4 cached tokens, 2 query tokens (chunked prefill).
    # Sequence 1: 3 cached tokens, 3 query tokens.
    write_cache(k[:4], v[:4], [5, 1], block_size, k_cache, v_cache)
    write_cache(k[4:], v[4:], [3], block_size, k_cache, v_cache)

    block_tables = torch.tensor([[5, 1], [3, 0]], dtype=torch.long)
    actual = backend.prefill(
        q,
        k_cache,
        v_cache,
        cu_seqlens_q=torch.tensor([0, 2, 5]),
        cu_seqlens_k=torch.tensor([0, 4, 7]),
        block_tables=block_tables,
    )
    expected = flash_attn_prefill(
        q,
        k,
        v,
        cu_seqlens_q=[0, 2, 5],
        cu_seqlens_k=[0, 4, 7],
        causal=True,
    )

    assert actual.shape == q.shape
    torch.testing.assert_close(actual, expected)


def test_decode_gathers_from_paged_cache_and_matches_reference():
    config = make_config()
    backend = get_attention_backend("reference", config, num_blocks=8)
    block_size = 4
    k_cache = torch.zeros(8, config.num_kv_heads, block_size, config.head_dim)
    v_cache = torch.zeros_like(k_cache)

    generator = torch.Generator().manual_seed(11)
    q = torch.randn(2, config.num_heads, config.head_dim, generator=generator)
    keys = torch.randn(7, config.num_kv_heads, config.head_dim, generator=generator)
    values = torch.randn(7, config.num_kv_heads, config.head_dim, generator=generator)

    write_cache(keys[:5], values[:5], [6, 2], block_size, k_cache, v_cache)
    write_cache(keys[5:], values[5:], [0], block_size, k_cache, v_cache)

    block_tables = torch.tensor([[6, 2], [0, 1]], dtype=torch.long)
    seq_lens = torch.tensor([5, 2], dtype=torch.long)
    actual = backend.decode(q, k_cache, v_cache, block_tables, seq_lens)
    expected = flash_attn_paged_decode(q, k_cache, v_cache, block_tables, seq_lens)

    assert actual.shape == q.shape
    torch.testing.assert_close(actual, expected)


def test_protocol_is_runtime_checkable():
    backend = ReferenceAttentionBackend(make_config(), num_blocks=4)
    assert isinstance(backend, AttentionBackend)


def make_flashinfer_config(**overrides) -> ModelConfig:
    values = {
        "vocab_size": 32,
        "hidden_size": 256,
        "num_layers": 2,
        "num_heads": 4,
        "num_kv_heads": 2,
        "intermediate_size": 512,
        "head_dim": 64,
        "max_position_embeddings": 64,
    }
    values.update(overrides)
    return ModelConfig(**values)


def install_fake_flashinfer(monkeypatch, *, capability=(8, 0)):
    """Install a fake flashinfer package and CUDA predicates for CPU-only tests."""

    records = {"prefill": [], "decode": [], "allocations": []}

    class FakePrefillWrapper:
        def __init__(self, workspace, kv_layout):
            self.workspace = workspace
            self.kv_layout = kv_layout
            self.plan_calls = []
            self.run_calls = []
            records["prefill"].append(self)

        def plan(self, *args, **kwargs):
            self.plan_calls.append((args, kwargs))

        def run(self, q, paged_kv_cache):
            self.run_calls.append((q, paged_kv_cache))
            return q + 1

    class FakeDecodeWrapper:
        def __init__(self, workspace, kv_layout, use_tensor_cores=False):
            self.workspace = workspace
            self.kv_layout = kv_layout
            self.use_tensor_cores = use_tensor_cores
            self.plan_calls = []
            self.run_calls = []
            records["decode"].append(self)

        def plan(self, *args, **kwargs):
            self.plan_calls.append((args, kwargs))

        def run(self, q, paged_kv_cache):
            self.run_calls.append((q, paged_kv_cache))
            return q * 2

    fake = types.ModuleType("flashinfer")
    fake.BatchPrefillWithPagedKVCacheWrapper = FakePrefillWrapper
    fake.BatchDecodeWithPagedKVCacheWrapper = FakeDecodeWrapper
    monkeypatch.setitem(sys.modules, "flashinfer", fake)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: capability)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)

    def fake_allocate_workspace(device):
        records["allocations"].append(device)
        return torch.zeros(8, dtype=torch.uint8)

    monkeypatch.setattr(flashinfer_backend, "_allocate_workspace", fake_allocate_workspace)
    return records


def test_flashinfer_backend_checks_environment_and_config(monkeypatch):
    config = make_flashinfer_config()
    assert "flashinfer" in available_attention_backends()

    monkeypatch.setitem(sys.modules, "flashinfer", None)
    with pytest.raises(RuntimeError, match="flashinfer-python"):
        get_attention_backend("flashinfer", config, num_blocks=8)

    fake = types.ModuleType("flashinfer")
    monkeypatch.setitem(sys.modules, "flashinfer", fake)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="requires a CUDA device"):
        get_attention_backend("flashinfer", config, num_blocks=8)

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: (7, 0))
    with pytest.raises(RuntimeError, match="compute capability"):
        get_attention_backend("flashinfer", config, num_blocks=8)

    records = install_fake_flashinfer(monkeypatch, capability=(8, 0))
    with pytest.raises(ValueError, match="does not support this model config"):
        get_attention_backend("flashinfer", make_config(), num_blocks=8)
    assert records["allocations"][0] == torch.device("cuda", 0)
    assert records["prefill"][0].workspace is records["decode"][0].workspace
    assert records["prefill"][0].kv_layout == "HND"
    assert records["decode"][0].kv_layout == "HND"
    assert records["decode"][0].use_tensor_cores is True


def test_flashinfer_backend_tensor_core_flag_and_supported_gqa(monkeypatch):
    records = install_fake_flashinfer(monkeypatch, capability=(7, 5))
    config = make_flashinfer_config()
    backend = get_attention_backend("flashinfer", config, num_blocks=8)
    assert isinstance(backend, FlashInferAttentionBackend)
    assert backend.supports(config) is True
    assert records["decode"][0].use_tensor_cores is False

    group_size_one = make_flashinfer_config(num_heads=4, num_kv_heads=4)
    get_attention_backend("flashinfer", group_size_one, num_blocks=8)
    assert records["decode"][1].use_tensor_cores is False

    unsupported_gqa = make_flashinfer_config(
        hidden_size=640, num_heads=10, num_kv_heads=2, head_dim=64
    )
    with pytest.raises(ValueError, match="does not support this model config"):
        get_attention_backend("flashinfer", unsupported_gqa, num_blocks=8)

    records = install_fake_flashinfer(monkeypatch, capability=(8, 0))
    get_attention_backend("flashinfer", config, num_blocks=8)
    assert records["decode"][0].use_tensor_cores is True


def test_flashinfer_backend_rejects_unsupported_runtime_tensors(monkeypatch):
    install_fake_flashinfer(monkeypatch, capability=(8, 0))
    config = make_flashinfer_config()
    backend = get_attention_backend("flashinfer", config, num_blocks=8)
    caches = torch.zeros(8, 2, 4, 64, dtype=torch.float32)
    q = torch.zeros(2, 4, 64, dtype=torch.float32)
    with pytest.raises(ValueError, match="float16 or bfloat16"):
        backend.prefill(
            q,
            caches,
            caches.clone(),
            torch.tensor([0, 2]),
            torch.tensor([0, 2]),
            torch.tensor([[0]]),
        )

    half = caches.half()
    with pytest.raises(ValueError, match="requires CUDA tensors"):
        backend.prefill(
            half.new_zeros(2, 4, 64),
            half,
            half.clone(),
            torch.tensor([0, 2]),
            torch.tensor([0, 2]),
            torch.tensor([[0]]),
        )


def test_flashinfer_plan_metadata_is_vectorized_and_padded_tables_trimmed():
    block_tables = torch.tensor([[6, 2, 9], [0, 0, 0], [3, 0, 0], [5, 1, 4]], dtype=torch.long)
    seq_lens = torch.tensor([5, 2, 4, 7], dtype=torch.long)
    indptr, indices, last_page_len = build_decode_plan(seq_lens, block_tables, 4)
    assert indptr.dtype == torch.int32
    assert indices.dtype == torch.int32
    assert last_page_len.dtype == torch.int32
    assert indptr.tolist() == [0, 2, 3, 4, 6]
    assert indices.tolist() == [6, 2, 0, 3, 5, 1]
    assert last_page_len.tolist() == [1, 2, 4, 3]

    cu_q = torch.tensor([0, 2, 5], dtype=torch.long)
    cu_k = torch.tensor([0, 4, 7], dtype=torch.long)
    tables = torch.tensor([[5, 1, 0], [3, 2, 0]], dtype=torch.long)
    qo_indptr, kv_indptr, kv_indices, kv_last_page_len = build_prefill_plan(cu_q, cu_k, tables, 4)
    assert qo_indptr.dtype == torch.int32
    assert qo_indptr.tolist() == [0, 2, 5]
    assert kv_indptr.tolist() == [0, 1, 2]
    assert kv_indices.tolist() == [5, 3]
    assert kv_last_page_len.tolist() == [4, 3]


def test_flashinfer_plan_metadata_validates_inputs():
    with pytest.raises(ValueError, match="page_size"):
        build_decode_plan(torch.tensor([1]), torch.tensor([[0]]), 0)
    with pytest.raises(ValueError, match="same batch size"):
        build_decode_plan(torch.tensor([1, 2]), torch.tensor([[0]]), 4)
    with pytest.raises(ValueError, match="integers"):
        build_decode_plan(torch.tensor([1.0]), torch.tensor([[0]]), 4)
    with pytest.raises(ValueError, match="same length"):
        build_prefill_plan(torch.tensor([0, 1]), torch.tensor([0, 1, 2]), torch.tensor([[0]]), 4)
    with pytest.raises(ValueError, match="one row per sequence"):
        build_prefill_plan(torch.tensor([0, 1, 2]), torch.tensor([0, 1, 2]), torch.tensor([[0]]), 4)


def test_flashinfer_backend_prefill_wiring_plans_once_and_reuses_tensors(monkeypatch):
    records = install_fake_flashinfer(monkeypatch, capability=(8, 0))
    config = make_flashinfer_config()
    backend = get_attention_backend("flashinfer", config, num_blocks=8)
    monkeypatch.setattr(backend, "_validate_q", lambda q: None)

    q = torch.ones(3, 4, 64, dtype=torch.float16)
    k_cache = torch.zeros(8, 2, 4, 64, dtype=torch.float16)
    v_cache = torch.zeros_like(k_cache)
    cu_q = torch.tensor([0, 1, 3], dtype=torch.long)
    cu_k = torch.tensor([0, 5, 12], dtype=torch.long)
    block_tables = torch.tensor([[2, 3], [4, 1]], dtype=torch.long)

    output = backend.prefill(q, k_cache, v_cache, cu_q, cu_k, block_tables)
    torch.testing.assert_close(output, q + 1)
    wrapper = records["prefill"][-1]
    assert len(wrapper.plan_calls) == 1
    plan_args, plan_kwargs = wrapper.plan_calls[0]
    assert len(plan_args) == 8
    assert plan_args[0].tolist() == [0, 1, 3]
    assert plan_args[1].tolist() == [0, 2, 4]
    assert plan_args[2].tolist() == [2, 3, 4, 1]
    assert plan_args[3].tolist() == [1, 3]
    assert plan_args[4:8] == (4, 2, 64, 4)
    assert plan_kwargs == {
        "causal": True,
        "sm_scale": 64**-0.5,
        "q_data_type": torch.float16,
        "kv_data_type": torch.float16,
    }
    assert len(wrapper.run_calls) == 1
    run_q, (run_k, run_v) = wrapper.run_calls[0]
    assert run_q is q and run_k is k_cache and run_v is v_cache

    backend.prefill(q, k_cache, v_cache, cu_q, cu_k, block_tables)
    assert len(wrapper.plan_calls) == 1
    assert len(wrapper.run_calls) == 2

    block_tables[0, 0] = 6
    backend.prefill(q, k_cache, v_cache, cu_q, cu_k, block_tables)
    assert len(wrapper.plan_calls) == 2
    assert wrapper.plan_calls[1][0][2].tolist() == [6, 3, 4, 1]


def test_flashinfer_plan_cache_handles_inference_mode_tensors(monkeypatch):
    records = install_fake_flashinfer(monkeypatch, capability=(8, 0))
    config = make_flashinfer_config()
    backend = get_attention_backend("flashinfer", config, num_blocks=8)
    monkeypatch.setattr(backend, "_validate_q", lambda q: None)

    with torch.inference_mode():
        q = torch.ones(3, 4, 64, dtype=torch.float16)
        k_cache = torch.zeros(8, 2, 4, 64, dtype=torch.float16)
        v_cache = torch.zeros_like(k_cache)
        cu_q = torch.tensor([0, 1, 3], dtype=torch.long)
        cu_k = torch.tensor([0, 5, 12], dtype=torch.long)
        block_tables = torch.tensor([[2, 3], [4, 1]], dtype=torch.long)
        assert cu_q.is_inference() and block_tables.is_inference()

        backend.prefill(q, k_cache, v_cache, cu_q, cu_k, block_tables)
        backend.prefill(q, k_cache, v_cache, cu_q, cu_k, block_tables)
        wrapper = records["prefill"][-1]
        assert len(wrapper.plan_calls) == 1

        next_block_tables = torch.tensor([[2, 3], [4, 1]], dtype=torch.long)
        backend.prefill(q, k_cache, v_cache, cu_q, cu_k, next_block_tables)
        assert len(wrapper.plan_calls) == 2


def test_flashinfer_backend_decode_wiring_plans_once_and_reuses_tensors(monkeypatch):
    records = install_fake_flashinfer(monkeypatch, capability=(8, 0))
    config = make_flashinfer_config()
    backend = get_attention_backend("flashinfer", config, num_blocks=8)
    monkeypatch.setattr(backend, "_validate_q", lambda q: None)

    q = torch.ones(2, 4, 64, dtype=torch.float16)
    k_cache = torch.zeros(8, 2, 4, 64, dtype=torch.float16)
    v_cache = torch.zeros_like(k_cache)
    block_tables = torch.tensor([[2, 3], [4, 0]], dtype=torch.long)
    seq_lens = torch.tensor([5, 2], dtype=torch.long)

    output = backend.decode(q, k_cache, v_cache, block_tables, seq_lens)
    torch.testing.assert_close(output, q * 2)
    wrapper = records["decode"][-1]
    assert len(wrapper.plan_calls) == 1
    plan_args, plan_kwargs = wrapper.plan_calls[0]
    assert len(plan_args) == 7
    assert plan_args[0].tolist() == [0, 2, 3]
    assert plan_args[1].tolist() == [2, 3, 4]
    assert plan_args[2].tolist() == [1, 2]
    assert plan_args[3:7] == (4, 2, 64, 4)
    assert plan_kwargs == {
        "sm_scale": 64**-0.5,
        "q_data_type": torch.float16,
        "kv_data_type": torch.float16,
    }
    run_q, (run_k, run_v) = wrapper.run_calls[0]
    assert run_q is q and run_k is k_cache and run_v is v_cache

    backend.decode(q, k_cache, v_cache, block_tables, seq_lens)
    assert len(wrapper.plan_calls) == 1
    assert len(wrapper.run_calls) == 2

    seq_lens[1] = 3
    backend.decode(q, k_cache, v_cache, block_tables, seq_lens)
    assert len(wrapper.plan_calls) == 2
    assert wrapper.plan_calls[1][0][0].tolist() == [0, 2, 3]

    with pytest.raises(ValueError, match="batch size"):
        backend.decode(
            torch.ones(3, 4, 64, dtype=torch.float16),
            k_cache,
            v_cache,
            block_tables,
            seq_lens,
        )

    empty = torch.empty(0, 4, 64, dtype=torch.float16)
    result = backend.decode(empty, k_cache, v_cache, block_tables[:0], seq_lens[:0])
    assert result.shape == empty.shape


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a CUDA device")
def test_flashinfer_backend_matches_reference_on_cuda():
    try:
        import flashinfer
    except ImportError:
        pytest.skip("flashinfer-python is not installed")
    if torch.cuda.get_device_capability() < (7, 5):
        pytest.skip("requires compute capability 7.5 or newer")

    torch.manual_seed(13)
    config = make_flashinfer_config(num_layers=1)
    device = torch.device("cuda")
    reference = get_attention_backend("reference", config, num_blocks=8)
    flashinfer = get_attention_backend("flashinfer", config, num_blocks=8)
    if not flashinfer.supports(config):
        pytest.skip("GPU does not support this FlashInfer configuration")

    block_size = 4
    k_cache = torch.zeros(8, 2, block_size, 64, dtype=torch.float16, device=device)
    v_cache = torch.zeros_like(k_cache)
    # Sequence 0: 6 tokens in blocks [5, 1]; sequence 1: 3 tokens in block [3].
    slots = torch.tensor([20, 21, 22, 23, 4, 5, 12, 13, 14], dtype=torch.long)
    keys = torch.randn(9, 2, 64, dtype=torch.float16, device=device)
    values = torch.randn(9, 2, 64, dtype=torch.float16, device=device)
    store_kvcache(keys, values, k_cache, v_cache, slots, 9, 2, 64, block_size)

    # Chunked prefill: 2 and 3 query tokens against 6 and 3 cached tokens.
    q = torch.randn(5, 4, 64, dtype=torch.float16, device=device)
    cu_q = torch.tensor([0, 2, 5], dtype=torch.long, device=device)
    cu_k = torch.tensor([0, 6, 9], dtype=torch.long, device=device)
    block_tables = torch.tensor([[5, 1], [3, 0]], dtype=torch.long, device=device)
    actual_prefill = flashinfer.prefill(q, k_cache, v_cache, cu_q, cu_k, block_tables)
    expected_prefill = reference.prefill(q, k_cache, v_cache, cu_q, cu_k, block_tables)
    torch.testing.assert_close(actual_prefill, expected_prefill, atol=1e-2, rtol=1e-2)

    # Decode one token per sequence after appending at slots 6 and 15.
    new_slots = torch.tensor([6, 15], dtype=torch.long, device=device)
    new_keys = torch.randn(2, 2, 64, dtype=torch.float16, device=device)
    new_values = torch.randn(2, 2, 64, dtype=torch.float16, device=device)
    store_kvcache(new_keys, new_values, k_cache, v_cache, new_slots, 2, 2, 64, block_size)
    q_decode = torch.randn(2, 4, 64, dtype=torch.float16, device=device)
    seq_lens = torch.tensor([7, 4], dtype=torch.long, device=device)
    actual_decode = flashinfer.decode(q_decode, k_cache, v_cache, block_tables, seq_lens)
    expected_decode = reference.decode(q_decode, k_cache, v_cache, block_tables, seq_lens)
    torch.testing.assert_close(actual_decode, expected_decode, atol=1e-2, rtol=1e-2)
