import json
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from inference_engine.config import ModelConfig
from inference_engine.model_executor.model import ReferenceModel
from inference_engine.model_executor.model_loader import (
    ModelLoadError,
    load_model,
    load_pretrained_model,
    model_config_from_hf,
)


def make_config(**overrides) -> ModelConfig:
    values = {
        "vocab_size": 23,
        "hidden_size": 8,
        "num_layers": 2,
        "num_heads": 2,
        "num_kv_heads": 1,
        "head_dim": 4,
        "intermediate_size": 16,
        "max_position_embeddings": 16,
    }
    values.update(overrides)
    return ModelConfig(**values)


def make_model(config: ModelConfig, seed: int = 0) -> ReferenceModel:
    torch.manual_seed(seed)
    return ReferenceModel(config).eval()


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


def to_hf_state_dict(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    translated = {}
    for key, value in state_dict.items():
        if key.startswith("lm_head."):
            translated[key] = value.clone()
        else:
            translated[f"model.{key}"] = value.clone()
    translated["model.layers.0.self_attn.rotary_emb.inv_freq"] = torch.zeros(2)
    return translated


def hf_config(config: ModelConfig) -> dict:
    return {
        "model_type": "llama",
        "architectures": ["LlamaForCausalLM"],
        "vocab_size": config.vocab_size,
        "hidden_size": config.hidden_size,
        "num_hidden_layers": config.num_layers,
        "num_attention_heads": config.num_heads,
        "num_key_value_heads": config.num_kv_heads,
        "intermediate_size": config.intermediate_size,
        "max_position_embeddings": config.max_position_embeddings,
        "rms_norm_eps": config.rms_norm_eps,
        "rope_theta": config.rope_theta,
        "tie_word_embeddings": config.tie_word_embeddings,
        "torch_dtype": config.dtype,
        "attention_bias": False,
        "mlp_bias": False,
        "hidden_act": "silu",
    }


def test_native_state_dict_roundtrip():
    config = make_config()
    source = make_model(config)
    tokens = [1, 2, 3, 4, 5]

    target = load_model(config, state_dict=source.state_dict())

    torch.testing.assert_close(
        dense_logits(target, config, tokens),
        dense_logits(source, config, tokens),
    )


def test_hf_style_state_dict_is_translated():
    config = make_config()
    source = make_model(config, seed=3)
    tokens = [4, 5, 6]

    target = load_model(config, state_dict=to_hf_state_dict(source.state_dict()))

    torch.testing.assert_close(
        dense_logits(target, config, tokens),
        dense_logits(source, config, tokens),
    )


def test_safetensors_path_is_supported(tmp_path):
    config = make_config()
    source = make_model(config, seed=5)
    tokens = [7, 8, 9, 10]
    path = tmp_path / "model.safetensors"

    from safetensors.torch import save_file

    save_file(to_hf_state_dict(source.state_dict()), str(path))
    target = load_model(config, path=path)

    torch.testing.assert_close(
        dense_logits(target, config, tokens),
        dense_logits(source, config, tokens),
    )


def test_missing_and_unexpected_keys_raise():
    config = make_config()
    state = make_model(config).state_dict()

    missing = dict(state)
    missing.pop("layers.0.mlp.down_proj.weight")
    with pytest.raises(ModelLoadError, match="layers.0.mlp.down_proj.weight"):
        load_model(config, state_dict=missing)

    unexpected = dict(state)
    unexpected["bogus.weight"] = torch.zeros(1)
    with pytest.raises(ModelLoadError, match="bogus.weight"):
        load_model(config, state_dict=unexpected)


def test_shape_mismatch_raises():
    config = make_config()
    state = make_model(config).state_dict()
    state["layers.0.self_attn.q_proj.weight"] = torch.zeros(1, 1)

    with pytest.raises(ModelLoadError, match="shape"):
        load_model(config, state_dict=state)


def test_tied_embeddings_can_omit_lm_head():
    config = make_config(tie_word_embeddings=True)
    source = make_model(config, seed=7)
    state = to_hf_state_dict(source.state_dict())
    state.pop("lm_head.weight")
    tokens = [2, 3, 4]

    target = load_model(config, state_dict=state)

    assert target.lm_head.weight is target.embed_tokens.weight
    torch.testing.assert_close(
        dense_logits(target, config, tokens),
        dense_logits(source, config, tokens),
    )


def test_requires_exactly_one_weight_source():
    config = make_config()
    state = make_model(config).state_dict()

    with pytest.raises(ValueError, match="exactly one"):
        load_model(config, state_dict=state, path="model.safetensors")
    with pytest.raises(ValueError, match="exactly one"):
        load_model(config)


def test_forward_validates_positions():
    config = make_config()
    model = make_model(config)

    with pytest.raises(ValueError, match="same length"):
        model(
            torch.tensor([1, 2, 3]),
            torch.arange(2),
            dense_attention(config, 3),
        )

    with pytest.raises(ValueError, match="max_position_embeddings"):
        model(
            torch.tensor([1, 2]),
            torch.tensor([0, config.max_position_embeddings]),
            dense_attention(config, 2),
        )


def test_hf_config_is_translated():
    config = make_config(tie_word_embeddings=True, dtype="float16")

    translated = model_config_from_hf(hf_config(config))

    assert translated.vocab_size == config.vocab_size
    assert translated.hidden_size == config.hidden_size
    assert translated.num_layers == config.num_layers
    assert translated.num_heads == config.num_heads
    assert translated.num_kv_heads == config.num_kv_heads
    assert translated.head_dim == config.head_dim
    assert translated.intermediate_size == config.intermediate_size
    assert translated.tie_word_embeddings is True
    assert translated.dtype == "float16"


def test_hf_config_rejects_unsupported_architecture_and_biases():
    with pytest.raises(ModelLoadError, match="architecture"):
        model_config_from_hf({"model_type": "qwen2"})
    with pytest.raises(ModelLoadError, match="attention bias"):
        model_config_from_hf({"model_type": "llama", "attention_bias": True})
    with pytest.raises(ModelLoadError, match="MLP bias"):
        model_config_from_hf({"model_type": "llama", "mlp_bias": True})


def test_load_pretrained_model_from_directory(tmp_path):
    config = make_config(tie_word_embeddings=True)
    source = make_model(config, seed=13)
    (tmp_path / "config.json").write_text(json.dumps(hf_config(config)))

    from safetensors.torch import save_file

    save_file(to_hf_state_dict(source.state_dict()), str(tmp_path / "model.safetensors"))

    loaded_config, target = load_pretrained_model(tmp_path, dtype=torch.float32)
    tokens = [2, 3, 4, 5]

    assert loaded_config.vocab_size == config.vocab_size
    torch.testing.assert_close(
        dense_logits(target, config, tokens),
        dense_logits(source, config, tokens),
    )


def test_load_pretrained_model_from_sharded_checkpoint(tmp_path):
    config = make_config(tie_word_embeddings=True)
    source = make_model(config, seed=17)
    (tmp_path / "config.json").write_text(json.dumps(hf_config(config)))

    from safetensors.torch import save_file

    state = to_hf_state_dict(source.state_dict())
    keys = sorted(state)
    midpoint = len(keys) // 2
    shards = [
        {key: state[key] for key in keys[:midpoint]},
        {key: state[key] for key in keys[midpoint:]},
    ]
    weight_map = {}
    for index, shard in enumerate(shards, start=1):
        name = f"model-{index:05d}-of-00002.safetensors"
        save_file(shard, str(tmp_path / name))
        for key in shard:
            weight_map[key] = name
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": weight_map})
    )

    loaded_config, target = load_pretrained_model(tmp_path, dtype=torch.float32)
    tokens = [6, 7, 8]

    assert loaded_config.num_layers == config.num_layers
    torch.testing.assert_close(
        dense_logits(target, config, tokens),
        dense_logits(source, config, tokens),
    )
