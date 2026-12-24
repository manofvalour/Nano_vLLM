"""Terminal chat client for the Nano-vLLM HTTP server."""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import TYPE_CHECKING, Any
from urllib.error import HTTPError, URLError
from urllib.request import Request as URLRequest
from urllib.request import urlopen

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator


class CLIError(RuntimeError):
    """A request to the inference server failed."""


def iter_sse_data(lines: Iterable[str | bytes]) -> Iterator[str]:
    """Yield ``data:`` payloads from an SSE byte/line stream."""

    for raw_line in lines:
        line = (
            raw_line.decode("utf-8", errors="replace") if isinstance(raw_line, bytes) else raw_line
        )
        line = line.rstrip("\r\n")
        if not line or line.startswith(":"):
            continue
        if not line.startswith("data:"):
            continue
        payload = line[5:].lstrip()
        if payload == "[DONE]":
            return
        if payload:
            yield payload


class ChatClient:
    """Small OpenAI-compatible client with no third-party HTTP dependency."""

    def __init__(
        self,
        base_url: str,
        *,
        model: str = "nano-vllm",
        api_key: str | None = None,
        timeout: float = 300.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.timeout = float(timeout)

    def _request(self, path: str, payload: dict[str, Any], *, stream: bool) -> Any:
        body = json.dumps(payload).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Accept": "text/event-stream" if stream else "application/json",
        }
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        request = URLRequest(
            f"{self.base_url}{path}",
            data=body,
            headers=headers,
            method="POST",
        )
        try:
            return urlopen(request, timeout=self.timeout)
        except HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace").strip()
            raise CLIError(f"server returned HTTP {exc.code}: {detail}") from exc
        except URLError as exc:
            raise CLIError(
                f"could not reach {self.base_url}: {exc.reason}. "
                "Start the server or pass --url with the Modal endpoint."
            ) from exc

    def complete(
        self,
        messages: list[dict[str, str]],
        *,
        max_tokens: int,
        temperature: float,
        top_p: float,
    ) -> str:
        payload = {
            "model": self.model,
            "messages": messages,
            "max_tokens": int(max_tokens),
            "temperature": float(temperature),
            "top_p": float(top_p),
            "stream": False,
        }
        with self._request("/v1/chat/completions", payload, stream=False) as response:
            data = json.loads(response.read().decode("utf-8"))
        if "error" in data:
            raise CLIError(str(data["error"]))
        return str(data["choices"][0]["message"]["content"])

    def stream(
        self,
        messages: list[dict[str, str]],
        *,
        max_tokens: int,
        temperature: float,
        top_p: float,
    ) -> Iterator[str]:
        payload = {
            "model": self.model,
            "messages": messages,
            "max_tokens": int(max_tokens),
            "temperature": float(temperature),
            "top_p": float(top_p),
            "stream": True,
        }
        with self._request("/v1/chat/completions", payload, stream=True) as response:
            for data in iter_sse_data(response):
                event = json.loads(data)
                if "error" in event:
                    raise CLIError(str(event["error"]))
                for choice in event.get("choices", []):
                    content = choice.get("delta", {}).get("content")
                    if content:
                        yield str(content)


def build_messages(
    system: str | None,
    history: list[dict[str, str]],
    user: str,
) -> list[dict[str, str]]:
    messages: list[dict[str, str]] = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.extend(history)
    messages.append({"role": "user", "content": user})
    return messages


HELP = """commands:
  /help            show this help
  /reset           clear the conversation
  /system <text>   replace the system prompt
  /exit, /quit     leave the terminal
"""


def _print_stream(chunks: Iterable[str]) -> str:
    pieces: list[str] = []
    for chunk in chunks:
        pieces.append(chunk)
        print(chunk, end="", flush=True)
    print()
    return "".join(pieces)


def _repl(client: ChatClient, args: argparse.Namespace) -> int: #read eval print loop
    print(f"Nano-vLLM terminal  server={client.base_url}  model={client.model}")
    print("Type /help for commands, /exit to quit.")
    system = args.system
    history: list[dict[str, str]] = []

    while True:
        try:
            line = input("you> ")
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        line = line.strip()
        if not line:
            continue

        if line in {"/exit", "/quit"}:
            return 0
        if line == "/help":
            print(HELP, end="")
            continue
        if line == "/reset":
            history.clear()
            print("history cleared")
            continue
        if line.startswith("/system "):
            system = line[len("/system ") :].strip() or None
            print("system prompt updated")
            continue
        if line.startswith("/"):
            print(f"unknown command: {line}. Type /help.")
            continue

        messages = build_messages(system, history, line)
        print("assistant> ", end="", flush=True)
        try:
            if args.stream:
                answer = _print_stream(
                    client.stream(
                        messages,
                        max_tokens=args.max_tokens,
                        temperature=args.temperature,
                        top_p=args.top_p,
                    )
                )
            else:
                answer = client.complete(
                    messages,
                    max_tokens=args.max_tokens,
                    temperature=args.temperature,
                    top_p=args.top_p,
                )
                print(answer)
        except CLIError as exc:
            print(f"\nerror: {exc}", file=sys.stderr)
            continue
        history.extend(
            [
                {"role": "user", "content": line},
                {"role": "assistant", "content": answer},
            ]
        )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="inference-engine",
        description="Chat with a Nano-vLLM server from the terminal.",
    )
    parser.add_argument(
        "--url",
        default=os.getenv("NANO_VLLM_URL", "http://127.0.0.1:8000"),
        help="server base URL (default: %(default)s)",
    )
    parser.add_argument(
        "--model",
        default=os.getenv("NANO_VLLM_MODEL_NAME", "nano-vllm"),
        help="model name sent to the server",
    )
    parser.add_argument(
        "--api-key",
        default=os.getenv("NANO_VLLM_API_KEY"),
        help="bearer token if the server sets NANO_VLLM_API_KEY",
    )
    parser.add_argument("--system", default=None, help="system prompt")
    parser.add_argument("-p", "--prompt", default=None, help="run one prompt and exit")
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--timeout", type=float, default=300.0)
    parser.add_argument(
        "--stream",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="stream tokens as they are generated",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    client = ChatClient(
        args.url,
        model=args.model,
        api_key=args.api_key,
        timeout=args.timeout,
    )

    if args.prompt is not None:
        messages = build_messages(args.system, [], args.prompt)
        try:
            if args.stream:
                _print_stream(
                    client.stream(
                        messages,
                        max_tokens=args.max_tokens,
                        temperature=args.temperature,
                        top_p=args.top_p,
                    )
                )
            else:
                print(
                    client.complete(
                        messages,
                        max_tokens=args.max_tokens,
                        temperature=args.temperature,
                        top_p=args.top_p,
                    )
                )
        except CLIError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
        return 0

    return _repl(client, args)


if __name__ == "__main__":
    raise SystemExit(main())
