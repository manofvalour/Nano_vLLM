"""Weight loading for the reference transformer.

Checkpoints are accepted either as a native ``ReferenceModel`` state dict or in
the HuggingFace Llama layout (``model.layers.N...`` / ``lm_head...``). Loading is
strict by default: missing, unexpected, or shape-mismatched tensors fail at
startup rather than at request time.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch

from inference_engine.config import ModelConfig

from .model import ReferenceModel


class ModelLoadError(ValueError):
    """Raised when a checkpoint cannot be mapped onto the reference model."""


_IGNORED_SUFFIXES = (
    "rotary_emb.inv_freq",
    "rotary_emb.cos_cached",
    "rotary_emb.sin_cached",
)


def _unwrap_state_dict(state: object) -> dict[str, torch.Tensor]:
    if not isinstance(state, Mapping):
        raise ModelLoadError("state_dict must be a mapping of names to tensors")

    nested = state.get("state_dict")
    if isinstance(nested, Mapping):
        state = nested
    return dict(state)


def _translate_key(key: str) -> str:
    # HF Llama stores the transformer under ``model.`` and keeps ``lm_head``
    # top-level. Native reference-model keys already have no prefix.
    if key.startswith("model."):
        return key[len("model.") :]
    return key


def _load_file(path: str | Path) -> dict[str, torch.Tensor]:
    path = Path(path)
    if not path.exists():
        raise ModelLoadError(f"checkpoint not found: {path}")

    if path.suffix == ".safetensors":
        try:
            from safetensors.torch import load_file
        except ImportError as exc:  # pragma: no cover - dependency is optional
            raise ModelLoadError("safetensors is required to load .safetensors") from exc
        return load_file(str(path))

    try:
        loaded = torch.load(str(path), map_location="cpu")
    except Exception as exc:
        raise ModelLoadError(f"failed to load checkpoint {path}: {exc}") from exc
    return _unwrap_state_dict(loaded)


def _prepare_state_dict(
    state: Mapping[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    prepared: dict[str, torch.Tensor] = {}
    for raw_key, value in state.items():
        key = _translate_key(str(raw_key))
        if any(key.endswith(suffix) for suffix in _IGNORED_SUFFIXES):
            continue
        if not isinstance(value, torch.Tensor):
            raise ModelLoadError(f"weight {raw_key!r} is not a tensor")
        prepared[key] = value
    return prepared


def load_model(
    config: ModelConfig,
    *,
    state_dict: Mapping[str, torch.Tensor] | None = None,
    path: str | Path | None = None,
    device: str | torch.device = "cpu",
    dtype: torch.dtype | None = None,
    strict: bool = True,
) -> ReferenceModel:
    """Instantiate the reference model and load weights once at startup."""

    if (state_dict is None) == (path is None):
        raise ValueError("pass exactly one of state_dict or path")

    raw_state = _unwrap_state_dict(state_dict) if state_dict is not None else _load_file(path)
    translated = _prepare_state_dict(raw_state)

    model = ReferenceModel(config)
    target = model.state_dict()
    expected = set(target)
    allowed_missing = {"lm_head.weight"} if config.tie_word_embeddings else set()

    if strict:
        missing = sorted(expected - translated.keys() - allowed_missing)
        unexpected = sorted(translated.keys() - expected)
        if missing or unexpected:
            details = []
            if missing:
                details.append(f"missing keys: {missing}")
            if unexpected:
                details.append(f"unexpected keys: {unexpected}")
            raise ModelLoadError("; ".join(details))

    for key, value in translated.items():
        if key not in target:
            continue
        if tuple(value.shape) != tuple(target[key].shape):
            raise ModelLoadError(
                f"shape mismatch for {key!r}: checkpoint {tuple(value.shape)} "
                f"vs model {tuple(target[key].shape)}"
            )

    try:
        model.load_state_dict(translated, strict=False)
    except RuntimeError as exc:
        raise ModelLoadError(str(exc)) from exc

    model.to(device=device, dtype=dtype if dtype is not None else config.torch_dtype)
    model.eval()
    model.requires_grad_(False)
    return model


def model_config_from_hf(config: Mapping[str, Any]) -> ModelConfig:
    """Translate a HuggingFace Llama-style ``config.json`` into ``ModelConfig``."""

    model_type = str(config.get("model_type", "llama")).lower()
    architectures = tuple(str(value) for value in (config.get("architectures") or ()))
    if model_type != "llama" and not any("Llama" in name for name in architectures):
        raise ModelLoadError(
            f"unsupported model architecture {model_type!r}; expected a Llama-style checkpoint"
        )
    if config.get("attention_bias"):
        raise ModelLoadError("attention bias is not supported by the reference model")
    if config.get("mlp_bias"):
        raise ModelLoadError("MLP bias is not supported by the reference model")
    hidden_act = config.get("hidden_act")
    if hidden_act not in (None, "silu"):
        raise ModelLoadError(f"unsupported activation {hidden_act!r}; expected silu")
    if float(config.get("partial_rotary_factor", 1.0)) != 1.0:
        raise ModelLoadError("partial rotary embeddings are not supported")

    dtype = config.get("torch_dtype", "float32")
    if not isinstance(dtype, str):
        dtype = str(dtype).rsplit(".", 1)[-1]
    if dtype not in {"float32", "float16", "bfloat16"}:
        dtype = "float32"

    for key in ("vocab_size", "hidden_size", "num_hidden_layers", "num_attention_heads"):
        if config.get(key) is None:
            raise ModelLoadError(f"config.json is missing {key!r}")

    return ModelConfig(
        vocab_size=int(config["vocab_size"]),
        hidden_size=int(config["hidden_size"]),
        num_layers=int(config["num_hidden_layers"]),
        num_heads=int(config["num_attention_heads"]),
        num_kv_heads=config.get("num_key_value_heads"),
        intermediate_size=config.get("intermediate_size"),
        head_dim=config.get("head_dim"),
        max_position_embeddings=int(config.get("max_position_embeddings", 4096)),
        rms_norm_eps=float(config.get("rms_norm_eps", 1e-6)),
        rope_theta=float(config.get("rope_theta", 10000.0)),
        tie_word_embeddings=bool(config.get("tie_word_embeddings", False)),
        dtype=dtype,
    )


def _resolve_model_path(
    model_id_or_path: str | Path,
    *,
    revision: str | None,
    token: str | None,
) -> Path:
    path = Path(model_id_or_path)
    if path.exists():
        return path

    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:  # pragma: no cover - optional dependency path
        raise ModelLoadError("huggingface_hub is required to download a model by id") from exc

    try:
        downloaded = snapshot_download(
            repo_id=str(model_id_or_path),
            revision=revision,
            token=token,
            allow_patterns=["*.json", "*.safetensors", "*.bin", "*.model", "*.txt"],
        )
    except Exception as exc:
        raise ModelLoadError(f"failed to download {model_id_or_path}: {exc}") from exc
    return Path(downloaded)


def _load_state_dict_from_dir(path: Path) -> dict[str, torch.Tensor]:
    index_path = path / "model.safetensors.index.json"
    if index_path.exists():
        try:
            index = json.loads(index_path.read_text())
            files = sorted(set(index["weight_map"].values()))
        except (KeyError, TypeError, json.JSONDecodeError) as exc:
            raise ModelLoadError(f"invalid shard index {index_path}: {exc}") from exc
    else:
        files = [file.name for file in sorted(path.glob("*.safetensors"))]
        if not files:
            files = [file.name for file in sorted(path.glob("pytorch_model*.bin"))]
    if not files:
        raise ModelLoadError(f"no safetensors or PyTorch weights found in {path}")

    merged: dict[str, torch.Tensor] = {}
    for file_name in files:
        merged.update(_load_file(path / file_name))
    return merged


def load_pretrained_model(
    model_id_or_path: str | Path,
    *,
    device: str | torch.device = "cpu",
    dtype: torch.dtype | None = None,
    revision: str | None = None,
    token: str | None = None,
) -> tuple[ModelConfig, ReferenceModel]:
    """Load a HuggingFace Llama-style checkpoint directory or repository id."""

    path = _resolve_model_path(model_id_or_path, revision=revision, token=token)
    config_path = path / "config.json"
    if not config_path.exists():
        raise ModelLoadError(f"config.json not found in {path}")

    try:
        raw_config = json.loads(config_path.read_text())
    except json.JSONDecodeError as exc:
        raise ModelLoadError(f"invalid config.json in {path}: {exc}") from exc

    config = model_config_from_hf(raw_config)
    state_dict = _load_state_dict_from_dir(path)
    model = load_model(
        config,
        state_dict=state_dict,
        device=device,
        dtype=dtype,
    )
    return config, model


__all__ = [
    "ModelLoadError",
    "load_model",
    "load_pretrained_model",
    "model_config_from_hf",
]
