import json
import sys
from pathlib import Path

from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from helpers import build_tiny_engine, greedy_tokens

from inference_engine.api import Settings, create_app


def sse_data(lines):
    events = []
    for line in lines:
        if not line:
            continue
        text = line.decode() if isinstance(line, bytes) else line
        if not text.startswith("data:"):
            continue
        payload = text[5:].strip()
        if payload == "[DONE]":
            events.append(None)
            continue
        events.append(json.loads(payload))
    return events


def expected_text(engine, model, config, prompt_ids, max_tokens):
    tokens = greedy_tokens(model, config, prompt_ids, max_tokens)
    return "".join(chr(token) for token in tokens if token != 0)


def test_health_and_models():
    engine, _, _, _ = build_tiny_engine()
    app = create_app(engine=engine, settings=Settings(served_model_name="tiny"))

    with TestClient(app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["status"] == "ok"
        assert health.json()["model"] == "tiny"

        models = client.get("/v1/models")
        assert models.status_code == 200
        assert models.json()["data"][0]["id"] == "tiny"


def test_completion_non_streaming_and_streaming_match():
    engine, model, config, _ = build_tiny_engine()
    app = create_app(engine=engine, settings=Settings(served_model_name="tiny"))
    payload = {"prompt": "Hello", "max_tokens": 4, "temperature": 0.0}
    prompt_ids = engine.frontend.tokenize("Hello")
    expected = expected_text(engine, model, config, prompt_ids, 4)

    with TestClient(app) as client:
        response = client.post("/v1/completions", json=payload)
        assert response.status_code == 200
        data = response.json()
        assert data["choices"][0]["text"] == expected
        assert data["choices"][0]["finish_reason"] in {"stop", "length"}
        assert data["usage"]["prompt_tokens"] == len(prompt_ids)
        assert data["usage"]["completion_tokens"] > 0

        with client.stream(
            "POST",
            "/v1/completions",
            json={**payload, "stream": True},
        ) as stream:
            assert stream.status_code == 200
            events = sse_data(stream.iter_lines())

    assert events[-1] is None
    chunks = [event for event in events[:-1] if event is not None]
    streamed = "".join(chunk["choices"][0]["text"] for chunk in chunks)
    assert streamed == expected
    assert any(chunk["choices"][0]["finish_reason"] for chunk in chunks)


def test_chat_completion_non_streaming_and_streaming_match():
    engine, model, config, _ = build_tiny_engine()
    app = create_app(engine=engine, settings=Settings(served_model_name="tiny"))
    messages = [{"role": "user", "content": "Hi"}]
    request = engine.frontend.prepare_request(messages=messages)
    expected = expected_text(engine, model, config, request.prompt_ids, 4)

    with TestClient(app) as client:
        response = client.post(
            "/v1/chat/completions",
            json={"messages": messages, "max_tokens": 4, "temperature": 0.0},
        )
        assert response.status_code == 200
        data = response.json()
        assert data["choices"][0]["message"]["role"] == "assistant"
        assert data["choices"][0]["message"]["content"] == expected
        assert data["object"] == "chat.completion"

        with client.stream(
            "POST",
            "/v1/chat/completions",
            json={"messages": messages, "max_tokens": 4, "temperature": 0.0, "stream": True},
        ) as stream:
            assert stream.status_code == 200
            events = sse_data(stream.iter_lines())

    assert events[-1] is None
    chunks = [event for event in events[:-1] if event is not None]
    assert chunks[0]["choices"][0]["delta"]["role"] == "assistant"
    streamed = "".join(chunk["choices"][0]["delta"].get("content", "") for chunk in chunks)
    assert streamed == expected
    assert any(chunk["choices"][0]["finish_reason"] for chunk in chunks)


def test_stop_string_truncates_output():
    engine, model, config, _ = build_tiny_engine()
    app = create_app(engine=engine, settings=Settings(served_model_name="tiny"))
    prompt = "Stop"
    prompt_ids = engine.frontend.tokenize(prompt)

    first_token = 0
    for candidate in ["Stop", "stop", "abc", "12345"]:
        candidate_ids = engine.frontend.tokenize(candidate)
        first_token = greedy_tokens(model, config, candidate_ids, 1)[0]
        if first_token != 0:
            prompt = candidate
            prompt_ids = candidate_ids
            break
    if first_token == 0:
        return

    stop = chr(first_token)
    with TestClient(app) as client:
        response = client.post(
            "/v1/completions",
            json={"prompt": prompt, "max_tokens": 5, "temperature": 0.0, "stop": [stop]},
        )

    assert response.status_code == 200
    assert response.json()["choices"][0]["text"] == ""
    assert response.json()["choices"][0]["finish_reason"] == "stop"
    assert prompt_ids


def test_validation_errors_and_api_key():
    engine, _, _, _ = build_tiny_engine()
    app = create_app(
        engine=engine,
        settings=Settings(served_model_name="tiny", api_key="secret"),
    )

    with TestClient(app) as client:
        assert client.get("/v1/models").status_code == 401
        assert (
            client.get("/v1/models", headers={"Authorization": "Bearer secret"}).status_code == 200
        )
        assert (
            client.post(
                "/v1/completions",
                json={"prompt": "", "max_tokens": 1},
                headers={"Authorization": "Bearer secret"},
            ).status_code
            == 400
        )
        assert (
            client.post(
                "/v1/completions",
                json={"prompt": "x", "n": 2},
                headers={"Authorization": "Bearer secret"},
            ).status_code
            == 422
        )
        assert (
            client.post(
                "/v1/chat/completions",
                json={"messages": []},
                headers={"Authorization": "Bearer secret"},
            ).status_code
            == 422
        )
