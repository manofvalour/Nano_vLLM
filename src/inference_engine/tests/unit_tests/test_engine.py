import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from helpers import build_tiny_engine, greedy_tokens, make_request

from inference_engine.config import SamplingParams


def test_generate_matches_dense_greedy():
    engine, model, config, _ = build_tiny_engine()
    request = make_request(engine, "Hello world", max_tokens=6)

    result = engine.generate(request)
    expected = greedy_tokens(model, config, request.prompt_ids, 6)

    assert list(result.token_ids) == expected
    assert result.completion_tokens == len(expected)
    assert result.prompt_tokens == len(request.prompt_ids)
    assert result.finish_reason in {"stop", "length"}
    assert result.text == "".join(chr(token) for token in expected if token != 0)


def test_generate_streams_text_deltas():
    engine, model, config, _ = build_tiny_engine()
    request = make_request(engine, "stream me", max_tokens=5)
    deltas: list[str] = []

    result = engine.generate(
        request,
        on_token=lambda delta, full: deltas.append(delta),
    )

    assert "".join(deltas) == result.text
    assert result.text == "".join(
        chr(token) for token in greedy_tokens(model, config, request.prompt_ids, 5) if token != 0
    )


def test_max_tokens_finishes_with_length_reason():
    engine, model, config, _ = build_tiny_engine(eos_token_ids=())
    request = make_request(engine, "abc", max_tokens=5)

    result = engine.generate(request)

    assert result.finish_reason == "length"
    assert len(result.token_ids) == 5
    assert list(result.token_ids) == greedy_tokens(
        model,
        config,
        request.prompt_ids,
        5,
        stop_on_eos=False,
    )


def test_eos_stops_generation():
    engine, model, config, _ = build_tiny_engine(eos_token_ids=())
    prompt = "stop me"
    request = make_request(engine, prompt, max_tokens=1, temperature=0.0)
    first_token = greedy_tokens(model, config, request.prompt_ids, 1, stop_on_eos=False)[0]
    request = make_request(engine, prompt, max_tokens=5, stop_ids={first_token})

    result = engine.generate(request)

    assert list(result.token_ids) == [first_token]
    assert result.finish_reason == "stop"


def test_batched_requests_are_independent():
    engine, model, config, _ = build_tiny_engine()
    prompts = ["ab", "hello there"]
    requests = [
        make_request(engine, prompt, max_tokens=4, request_id=f"req-{index}")
        for index, prompt in enumerate(prompts)
    ]
    tokens = {request.request_id: [] for request in requests}

    for request in requests:
        engine.add_request(request)

    finished: dict[str, object] = {}
    while len(finished) < len(requests):
        for event in engine.step():
            tokens[event.request_id].extend(event.token_ids)
            if event.finished:
                finished[event.request_id] = event

    for request in requests:
        assert tokens[request.request_id] == greedy_tokens(
            model,
            config,
            request.prompt_ids,
            4,
        )


def test_prefix_cache_reuse_through_engine():
    engine, _, _, manager = build_tiny_engine()
    first = engine.generate(make_request(engine, "cache me", max_tokens=3, request_id="first"))
    hits_before = engine.scheduler.prefix_cache.stats.hits

    second = engine.generate(make_request(engine, "cache me", max_tokens=3, request_id="second"))

    assert engine.scheduler.prefix_cache.stats.hits > hits_before
    assert first.token_ids == second.token_ids
    assert manager.validate_invariants() is True


def test_abort_releases_live_state():
    engine, _, _, manager = build_tiny_engine()
    request = make_request(engine, "abcdefgh", max_tokens=8, request_id="abort-me")
    engine.add_request(request)

    assert engine.step() == []
    assert engine.has_unfinished_sequence() is True

    assert engine.abort(request.request_id) is True
    assert engine.abort(request.request_id) is False
    assert engine.has_unfinished_sequence() is False
    assert manager.validate_invariants() is True


def test_zero_max_tokens_finishes_without_sampling():
    engine, _, _, _ = build_tiny_engine()
    request = engine.frontend.prepare_request(
        prompt="zero",
        sampling_params=SamplingParams(max_tokens=0),
    )

    assert request.max_new_tokens == 0
    result = engine.generate(request)

    assert result.token_ids == ()
    assert result.text == ""
    assert result.completion_tokens == 0
    assert result.finish_reason == "length"


def test_generate_records_ttft_tpot_and_itl_metrics():
    engine, _, _, _ = build_tiny_engine()
    request = make_request(engine, "measure me", max_tokens=4, request_id="latency")

    result = engine.generate(request)
    metrics = engine.metrics.request("latency")

    assert metrics.is_finished
    assert metrics.finish_reason in {"stop", "length"}
    assert metrics.output_tokens == len(result.token_ids) > 0
    assert metrics.ttft_ms is not None
    assert metrics.ttft_ms >= 0.0
    assert len(metrics.itl_ms) == len(result.token_ids) - 1
    assert metrics.tpot_ms == pytest.approx(metrics.mean_itl_ms)
    assert result.ttft_ms == metrics.ttft_ms
    assert result.itl_ms == metrics.itl_ms
    assert result.tpot_ms == pytest.approx(metrics.tpot_ms)
    assert result.e2e_latency_ms == metrics.e2e_latency_ms

    snapshot = engine.metrics.snapshot()
    assert snapshot["summary"]["finished_request_count"] == 1
    assert snapshot["summary"]["output_tokens"] == len(result.token_ids)
    assert snapshot["summary"]["ttft_ms"]["count"] == 1


def test_abort_records_finished_metrics():
    engine, _, _, _ = build_tiny_engine()
    request = make_request(engine, "abort metrics", max_tokens=8, request_id="abort-metrics")
    engine.add_request(request)

    assert engine.abort(request.request_id) is True
    metrics = engine.metrics.request(request.request_id)
    assert metrics.is_finished
    assert metrics.finish_reason == "aborted"
    assert metrics.e2e_latency_ms is not None


def test_request_id_can_be_reused_after_finishing():
    engine, _, _, _ = build_tiny_engine()
    first = engine.generate(make_request(engine, "reuse", max_tokens=2, request_id="reused"))
    second = engine.generate(make_request(engine, "reuse", max_tokens=3, request_id="reused"))

    assert second.request_id == "reused"
    assert second.completion_tokens > 0
    metrics = engine.metrics.request("reused")
    assert metrics.is_finished
    assert metrics.output_tokens == second.completion_tokens
    assert first.request_id == second.request_id


def test_duplicate_request_id_is_rejected():
    engine, _, _, _ = build_tiny_engine()
    request = make_request(engine, "duplicate", max_tokens=1, request_id="same")
    engine.add_request(request)

    with pytest.raises(ValueError, match="duplicate request id"):
        engine.add_request(request)

    engine.abort(request.request_id)


def test_engine_reports_exhausted_kv_cache():
    engine, _, _, _ = build_tiny_engine(num_blocks=1, block_size=4)
    request = make_request(engine, "abcdefgh", max_tokens=2, request_id="too-big")
    engine.add_request(request)
    engine.step()

    with pytest.raises(RuntimeError, match="no progress"):
        engine.step()
