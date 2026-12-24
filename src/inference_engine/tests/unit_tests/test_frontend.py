import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from helpers import CharTokenizer

from inference_engine.config import SamplingParams
from inference_engine.frontend import Frontend, FrontendValidationError


def make_frontend() -> Frontend:
    return Frontend(tokenizer=CharTokenizer(), max_context_length=64)


def test_validate_request_accepts_a_mapping_with_sampling_params():
    frontend = make_frontend()

    request = frontend.validate_request(
        {
            "request_id": "mapping-1",
            "prompt": "abc",
            "sampling_params": SamplingParams(max_tokens=3, temperature=0.0),
        }
    )

    assert request.request_id == "mapping-1"
    assert request.prompt_ids == [97, 98, 99]
    assert request.max_new_tokens == 3


def test_validate_request_mapping_uses_max_new_tokens_defaults():
    frontend = make_frontend()

    request = frontend.validate_request({"prompt": "hi", "max_new_tokens": 5})

    assert request.max_new_tokens == 5
    assert isinstance(request.sampling_params, SamplingParams)
    assert request.sampling_params.max_tokens == 5


def test_prepare_request_rejects_empty_and_oversized_prompts():
    frontend = make_frontend()

    with pytest.raises(FrontendValidationError, match="empty prompt"):
        frontend.prepare_request(prompt="")
    with pytest.raises(FrontendValidationError, match="max_context_length"):
        frontend.prepare_request(prompt="a" * 65)
    with pytest.raises(FrontendValidationError, match="context limit"):
        frontend.prepare_request(prompt="abc", max_new_tokens=62)


def test_prepare_request_supports_zero_max_tokens():
    frontend = make_frontend()

    request = frontend.prepare_request(
        prompt="zero",
        sampling_params=SamplingParams(max_tokens=0),
    )

    assert request.max_new_tokens == 0
    assert request.sampling_params.max_tokens == 0
