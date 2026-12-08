"""The chat request asks for JSON by schema, with reasoning and the server's prompt cache off,
and only a finished reply that is valid JSON is used. A stand-in server plays llama-server."""

import json
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import pytest

from drawing_reader import llm

SCHEMA = {"type": "object", "properties": {"role": {"type": "string"}}, "required": ["role"]}


def test_the_payload_asks_for_the_schema_with_reasoning_and_prompt_cache_off() -> None:
    payload = llm.chat_payload("system", "user", SCHEMA, 0.0, 7, 64)
    assert payload["response_format"]["json_schema"]["schema"] == SCHEMA
    assert payload["chat_template_kwargs"] == {"enable_thinking": False}
    assert payload["cache_prompt"] is False
    assert (payload["temperature"], payload["seed"]) == (0.0, 7)


@contextmanager
def stand_in(content: str, finish: str, reasoning: str = "") -> Iterator[str]:
    """A server answering every chat request with `content`, `finish_reason` and, if given,
    reasoning returned apart from the content (as llama-server does)."""

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802 (the standard library's name)
            self.rfile.read(int(self.headers["Content-Length"]))
            message = {"content": content}
            if reasoning:
                message["reasoning_content"] = reasoning
            reply: dict[str, Any] = {"choices": [{"finish_reason": finish, "message": message}]}
            body = json.dumps(reply).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args: Any) -> None:
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}"
    finally:
        server.shutdown()
        server.server_close()


def test_a_finished_json_reply_is_used() -> None:
    with stand_in('{"role": "requirement"}', "stop") as url:
        assert llm.chat(url, "system", "user", SCHEMA) == {"role": "requirement"}


def test_a_reply_cut_off_at_its_token_limit_is_refused() -> None:
    with stand_in('{"role": "requirement"}', "length") as url:
        with pytest.raises(llm.ModelServerError, match="did not finish"):
            llm.chat(url, "system", "user", SCHEMA)


def test_a_reply_that_is_not_json_is_refused() -> None:
    with stand_in("requirement", "stop") as url:
        with pytest.raises(llm.ModelServerError, match="not valid JSON"):
            llm.chat(url, "system", "user", SCHEMA)


def test_a_reply_that_reasoned_although_reasoning_is_off_is_refused() -> None:
    with stand_in('{"role": "requirement"}', "stop", reasoning="Thinking Process: ...") as url:
        with pytest.raises(llm.ModelServerError, match="reasoned"):
            llm.chat(url, "system", "user", SCHEMA)


def test_reasoning_mode_omits_server_grammar_and_parses_validated_json() -> None:
    payload = llm.chat_payload("system", "user", SCHEMA, 1.0, 7, 2560, reasoning=True)
    assert "response_format" not in payload
    assert payload["chat_template_kwargs"] == {"enable_thinking": True}
    assert json.dumps(SCHEMA) in payload["messages"][0]["content"]
    with stand_in('```json\n{"role": "requirement"}\n```', "stop", reasoning="step 1") as url:
        assert llm.chat(url, "system", "user", SCHEMA, reasoning=True) == {"role": "requirement"}
    with stand_in('{"role": "requirement"}', "length", reasoning="cut off") as url:
        with pytest.raises(llm.ModelServerError, match="did not finish"):
            llm.chat(url, "system", "user", SCHEMA, reasoning=True)
    with stand_in("not json", "stop", reasoning="step 1") as url:
        with pytest.raises(llm.ModelServerError, match="not valid JSON"):
            llm.chat(url, "system", "user", SCHEMA, reasoning=True)


def test_image_text_supports_optional_reasoning_mode() -> None:
    payload = llm.image_payload(b"png", "Read symbol", 7, 1024, reasoning=True)
    assert payload["chat_template_kwargs"] == {"enable_thinking": True}
    assert payload["temperature"] == 1.0
    with stand_in("⌀", "stop", reasoning="circle with diagonal") as url:
        assert llm.image_text(url, b"png", "Read symbol", reasoning=True) == "⌀"
        with pytest.raises(llm.ModelServerError, match="reasoned"):
            llm.image_text(url, b"png", "Read symbol", reasoning=False)
