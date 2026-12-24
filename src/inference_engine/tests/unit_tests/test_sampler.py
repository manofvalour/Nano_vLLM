import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from inference_engine.config import SamplingParams
from inference_engine.model_executor.sampler import (
    CounterRNG,
    Sampler,
    apply_token_mask,
    sample_token,
)


def test_temperature_zero_is_greedy_and_ignores_seed():
    logits = torch.tensor([0.1, 3.0, 0.2])

    assert sample_token(logits, SamplingParams(temperature=0.0, seed=1)) == 1
    assert sample_token(logits, SamplingParams(temperature=0.0, seed=999)) == 1


def test_top_k_one_is_greedy():
    logits = torch.tensor([1.0, 5.0, 3.0])

    for _ in range(10):
        assert sample_token(logits, SamplingParams(top_k=1, seed=42)) == 1


def test_top_p_zero_keeps_the_most_likely_token():
    logits = torch.tensor([1.0, 5.0, 3.0])

    for _ in range(10):
        assert sample_token(logits, SamplingParams(top_p=0.0, seed=42)) == 1


def test_min_p_masks_low_probability_tokens():
    logits = torch.tensor([0.0, 10.0, 0.0])

    for _ in range(10):
        assert sample_token(logits, SamplingParams(min_p=0.5, seed=42)) == 1


def test_apply_token_mask_rejects_empty_and_mismatched_masks():
    logits = torch.tensor([1.0, 2.0, 3.0])

    with pytest.raises(ValueError):
        apply_token_mask(logits, torch.zeros(3, dtype=torch.bool))

    with pytest.raises(ValueError):
        apply_token_mask(logits, torch.ones(2, dtype=torch.bool))

    mask = torch.tensor([False, False, True])
    masked = apply_token_mask(logits, mask)
    assert masked.tolist() == [float("-inf"), float("-inf"), 3.0]


def test_grammar_mask_is_applied_before_sampling():
    logits = torch.tensor([10.0, 9.0, 8.0])
    mask = torch.tensor([False, False, True])

    assert sample_token(logits, SamplingParams(temperature=0.0), allowed_tokens=mask) == 2
    for _ in range(10):
        token = sample_token(
            logits,
            SamplingParams(temperature=1.0, seed=7),
            allowed_tokens=mask,
        )
        assert token == 2


def test_counter_rng_is_reproducible_and_advances():
    first = CounterRNG(seed=123)
    second = CounterRNG(seed=123)

    generator_a = first.next_generator()
    generator_b = second.next_generator()
    assert (
        torch.rand(1, generator=generator_a).item() == torch.rand(1, generator=generator_b).item()
    )
    assert first.counter == 1
    assert second.counter == 1

    generator_c = first.next_generator()
    generator_d = second.next_generator()
    assert (
        torch.rand(1, generator=generator_c).item() == torch.rand(1, generator=generator_d).item()
    )
    assert first.counter == 2


def test_seeded_sampling_is_reproducible_across_samplers():
    logits = torch.tensor([0.2, 1.0, 0.5, -1.0])
    params = SamplingParams(temperature=1.0, seed=1234)

    sampler_a = Sampler()
    sampler_b = Sampler()
    tokens_a = [sampler_a.sample(logits, params, request_id="req-1") for _ in range(8)]
    tokens_b = [sampler_b.sample(logits, params, request_id="req-1") for _ in range(8)]

    assert tokens_a == tokens_b


def test_seeded_sampling_is_independent_of_batch_composition():
    logits = torch.tensor(
        [
            [0.2, 1.0, 0.5, -1.0],
            [2.0, 0.1, 0.3, 0.0],
            [0.0, 0.0, 0.0, 4.0],
        ]
    )
    params = SamplingParams(temperature=1.0, seed=99)
    request_ids = ["a", "b", "c"]

    batched = Sampler().sample_batch(logits, [params, params, params], request_ids=request_ids)
    alone = [Sampler().sample(logits[row], params, request_id=request_ids[row]) for row in range(3)]

    assert batched == alone


def test_sampler_uses_a_fresh_counter_per_request():
    logits = torch.tensor([0.2, 1.0, 0.5, -1.0])
    params = SamplingParams(seed=5)

    sampler = Sampler()
    first = sampler.sample(logits, params, request_id="a")
    second = sampler.sample(logits, params, request_id="b")

    assert first == Sampler().sample(logits, params, request_id="a")
    assert second == Sampler().sample(logits, params, request_id="b")


def test_sampler_reset_restarts_the_request_counter():
    logits = torch.tensor([0.2, 1.0, 0.5, -1.0])
    params = SamplingParams(seed=5)

    sampler = Sampler()
    first = sampler.sample(logits, params, request_id="a")
    sampler.sample(logits, params, request_id="a")
    sampler.reset("a")

    assert sampler.sample(logits, params, request_id="a") == first


def test_sampler_seed_change_resets_the_request_counter():
    logits = torch.tensor([0.2, 1.0, 0.5, -1.0])

    sampler = Sampler()
    sampler.sample(logits, SamplingParams(seed=1), request_id="a")

    assert sampler.sample(logits, SamplingParams(seed=2), request_id="a") == Sampler().sample(
        logits, SamplingParams(seed=2), request_id="a"
    )


def test_sampler_batch_validation():
    sampler = Sampler()
    logits = torch.zeros(2, 4)

    with pytest.raises(ValueError):
        sampler.sample(logits, SamplingParams(), request_id="a")

    with pytest.raises(ValueError):
        sampler.sample_batch(logits, [SamplingParams()], request_ids=["a", "b"])

    with pytest.raises(ValueError):
        sampler.sample_batch(logits, [SamplingParams(), SamplingParams()], request_ids=["a"])

    with pytest.raises(ValueError):
        sampler.sample_batch(
            logits,
            [SamplingParams(), SamplingParams()],
            request_ids=["a", "b"],
            allowed_tokens=torch.ones(2, 3, dtype=torch.bool),
        )


def test_sample_token_rejects_invalid_logits():
    with pytest.raises(ValueError):
        sample_token(torch.tensor([]), SamplingParams())

    with pytest.raises(ValueError):
        sample_token(torch.tensor([float("nan"), 1.0]), SamplingParams())

    with pytest.raises(ValueError):
        sample_token(torch.tensor([float("-inf"), float("-inf")]), SamplingParams())


def test_sampler_honors_sampling_params_grammar():
    sampler = Sampler()
    params = SamplingParams(grammar="2|3", temperature=0.0)
    logits = torch.tensor([10.0, 9.0, 8.0, 7.0])

    assert sampler.sample(logits, params, request_id="req-1") == 2
    assert sampler.sample(logits, params, request_id="req-1") == 3


def test_sampler_grammar_state_is_per_request_and_resettable():
    sampler = Sampler()
    params = SamplingParams(grammar="2|3", temperature=0.0)
    logits = torch.tensor([10.0, 9.0, 8.0, 7.0])

    assert sampler.sample(logits, params, request_id="a") == 2
    assert sampler.sample(logits, params, request_id="b") == 2
    sampler.reset("a")
    assert sampler.sample(logits, params, request_id="a") == 2


def test_sampler_rejects_explicit_mask_together_with_grammar():
    sampler = Sampler()
    params = SamplingParams(grammar="2")

    with pytest.raises(ValueError):
        sampler.sample(
            torch.tensor([1.0, 2.0, 3.0]),
            params,
            request_id="req-1",
            allowed_tokens=torch.tensor([False, False, True]),
        )


def test_sampler_shares_a_grammar_cache():
    from inference_engine.structured_output import GrammarCache

    cache = GrammarCache()
    sampler = Sampler(grammar_cache=cache)
    params = SamplingParams(grammar="1", temperature=0.0)

    sampler.sample(torch.tensor([0.0, 5.0, 1.0]), params, request_id="a")
    sampler.sample(torch.tensor([0.0, 5.0, 1.0]), params, request_id="b")

    assert len(cache) == 1
