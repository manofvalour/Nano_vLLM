import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from inference_engine.config import SamplingParams


def test_sampling_params_defaults_match_design():
    params = SamplingParams()

    assert params.temperature == 1.0
    assert params.top_p == 1.0
    assert params.top_k == -1
    assert params.min_p == 0.0
    assert params.seed is None
    assert params.stop_ids == set()
    assert params.grammar is None
    assert params.max_tokens is None


def test_sampling_params_accept_stop_aliases_and_normalize_ids():
    assert SamplingParams(stop_ids={7, "8"}).stop_ids == {7, 8}
    assert SamplingParams(stop_token_ids=[2, 3]).stop_token_ids == {2, 3}
    assert SamplingParams(stop=4).stop_ids == {4}

    params = SamplingParams(stop_token_ids=(1, 2, 1))
    assert params.stop_ids == {1, 2}
    assert params.stop_token_ids == {1, 2}


def test_sampling_params_accepts_max_tokens_and_grammar():
    params = SamplingParams(max_tokens=32, grammar="1|2")

    assert params.max_tokens == 32
    assert params.grammar == "1|2"


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("temperature", -0.1),
        ("top_p", -0.1),
        ("top_p", 1.1),
        ("top_k", -2),
        ("min_p", -0.1),
        ("min_p", 1.1),
        ("max_tokens", -1),
    ],
)
def test_sampling_params_rejects_invalid_values(field, value):
    with pytest.raises(ValueError):
        SamplingParams(**{field: value})


def test_sampling_params_rejects_negative_stop_ids():
    with pytest.raises(ValueError):
        SamplingParams(stop_ids=[-1])


def test_sampling_params_rejects_conflicting_stop_aliases():
    with pytest.raises(ValueError):
        SamplingParams(stop_ids=[1], stop_token_ids=[2])

    with pytest.raises(ValueError):
        SamplingParams(stop_ids=[1], stop=[2])


def test_sampling_params_rejects_empty_grammar():
    with pytest.raises(ValueError):
        SamplingParams(grammar="")


def test_sampling_params_drive_sequence_finish_conditions():
    from inference_engine.core.sequence import Sequence, SequenceStatus

    stop_params = SamplingParams(stop_token_ids=[9], max_tokens=4)
    stop_sequence = Sequence(seq_id=1, prompt_token_ids=[1], sampling_params=stop_params)
    stop_sequence.append_token(9)

    assert stop_sequence.check_finished() is True
    assert stop_sequence.status == SequenceStatus.FINISHED_STOPPED
    assert stop_sequence.finish_reason == "stop_token"

    length_params = SamplingParams(max_tokens=1)
    length_sequence = Sequence(seq_id=2, prompt_token_ids=[1], sampling_params=length_params)
    length_sequence.append_token(4)

    assert length_sequence.check_finished() is True
    assert length_sequence.status == SequenceStatus.FINISHED_LENGTH_CAPPED
    assert length_sequence.finish_reason == "max_length"
