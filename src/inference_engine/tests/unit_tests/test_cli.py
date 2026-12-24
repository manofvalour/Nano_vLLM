import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import inference_engine.cli.main as cli_main
from inference_engine.cli.main import CLIError, build_messages, iter_sse_data


def test_iter_sse_data_handles_chunks_and_done():
    lines = [
        b": comment\n",
        b"\n",
        b'data: {"choices":[{"delta":{"content":"he"}}]}\n',
        b'data: {"choices":[{"delta":{"content":"llo"}}]}\n',
        b"data: [DONE]\n",
        b'data: {"ignored":true}\n',
    ]

    assert list(iter_sse_data(lines)) == [
        '{"choices":[{"delta":{"content":"he"}}]}',
        '{"choices":[{"delta":{"content":"llo"}}]}',
    ]


def test_build_messages_includes_system_and_history():
    messages = build_messages(
        "be brief",
        [{"role": "user", "content": "first"}, {"role": "assistant", "content": "ok"}],
        "second",
    )

    assert messages == [
        {"role": "system", "content": "be brief"},
        {"role": "user", "content": "first"},
        {"role": "assistant", "content": "ok"},
        {"role": "user", "content": "second"},
    ]


class FakeClient:
    def __init__(self, base_url, *, model, api_key, timeout):
        self.base_url = base_url
        self.model = model
        self.api_key = api_key
        self.timeout = timeout

    def stream(self, messages, *, max_tokens, temperature, top_p):
        assert messages[-1]["content"] == "hello"
        yield "hi"
        yield " there"

    def complete(self, messages, *, max_tokens, temperature, top_p):
        return "hi there"


def test_main_one_shot_stream(monkeypatch, capsys):
    monkeypatch.setattr(cli_main, "ChatClient", FakeClient)

    assert cli_main.main(["--url", "http://test", "--prompt", "hello"]) == 0
    assert capsys.readouterr().out == "hi there\n"


def test_main_one_shot_no_stream(monkeypatch, capsys):
    monkeypatch.setattr(cli_main, "ChatClient", FakeClient)

    assert cli_main.main(["--url", "http://test", "--prompt", "hello", "--no-stream"]) == 0
    assert capsys.readouterr().out == "hi there\n"


def test_main_reports_client_errors(monkeypatch, capsys):
    class BrokenClient(FakeClient):
        def stream(self, messages, *, max_tokens, temperature, top_p):
            raise CLIError("server down")
            yield "never"

    monkeypatch.setattr(cli_main, "ChatClient", BrokenClient)

    assert cli_main.main(["--url", "http://test", "--prompt", "hello"]) == 1
    assert "server down" in capsys.readouterr().err
