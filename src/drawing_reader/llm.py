"""A small client for llama-server's OpenAI-compatible chat API, standard library only.

Copied from the author's care-inspection-reader (github.com/Nduka99/care-inspection-reader,
`llm.py`, MIT), adapted there from the author's PetroKnowledge
(github.com/Nduka99/nnpc_ai_assistant, `llm.py`). The request names no model: the server answers
with the GGUF it has loaded, which `models.served` checked by SHA-256. Changed from the copy: every
request turns off the server's prompt cache (`cache_prompt: false`). Reusing a cached prompt can
change a reply at temperature 0; with the cache off, PetroKnowledge measured 49 of 49 replies
byte-identical across runs. Also changed: a reply that carries reasoning is refused. Gemma 4 E4B was
measured reasoning on some requests although the chat template's switch turned it off; the server's
`--reasoning-budget 0` (in models.json) stops it, and this check makes sure.
"""

import base64
import json
import urllib.error
import urllib.request
from typing import Any

TIMEOUT_SECONDS = 900


class ModelServerError(RuntimeError):
    """The model server could not be reached or returned an unusable reply."""


def chat_payload(
    system: str,
    user: str,
    schema: dict[str, Any],
    temperature: float,
    seed: int,
    max_tokens: int,
    reasoning: bool = False,
) -> dict[str, Any]:
    if reasoning:
        schema_note = (
            "\n\nReturn ONLY a single valid JSON object matching this schema, with no extra keys:\n"
            + json.dumps(schema, ensure_ascii=False)
        )
        return {
            "messages": [
                {"role": "system", "content": system + schema_note},
                {"role": "user", "content": user},
            ],
            "temperature": temperature,
            "seed": seed,
            "max_tokens": max_tokens,
            # Thinking models corrupt outputs when server-side GBNF grammar is active;
            # validate the JSON object strictly in Python instead.
            "chat_template_kwargs": {"enable_thinking": True},
            "cache_prompt": False,
        }
    return {
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "temperature": temperature,
        "seed": seed,
        "max_tokens": max_tokens,
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "answer", "schema": schema},
        },
        # Reasoning would be thrown away, so it is switched off at the chat template.
        "chat_template_kwargs": {"enable_thinking": False},
        "cache_prompt": False,
    }


def parse_json(content: str) -> Any:
    """Parse a JSON reply, allowing a single fenced JSON block when reasoning is enabled."""
    text = content.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if len(lines) >= 3 and lines[-1].strip() == "```":
            text = "\n".join(lines[1:-1]).strip()
    return json.loads(text)


def post(url: str, body: dict[str, Any], allow_reasoning: bool = False) -> tuple[str, str]:
    """One request to the chat API: the reply's text and why it finished. Unless
    `allow_reasoning` is True, a reply that carries reasoning is refused."""
    request = urllib.request.Request(
        url + "/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=TIMEOUT_SECONDS) as response:
            reply = json.loads(response.read())
        choice = reply["choices"][0]
        finish = choice["finish_reason"]
        content = choice["message"]["content"]
        reasoning = choice["message"].get("reasoning_content")
    except urllib.error.HTTPError as error:
        detail = error.read().decode("utf-8", errors="replace")[:500]
        raise ModelServerError(f"model server at {url} refused the request: {detail}") from error
    except (urllib.error.URLError, OSError, ValueError, KeyError, IndexError, TypeError) as error:
        raise ModelServerError(f"model server at {url} failed: {error}") from error
    # Reasoning is switched off by default, so a reply that reasoned anyway was made under other
    # conditions than the ones recorded, and its reasoning can use up the token limit unseen.
    if reasoning and not allow_reasoning:
        raise ModelServerError("the model reasoned although reasoning is off")
    return content, finish


def chat(
    url: str,
    system: str,
    user: str,
    schema: dict[str, Any],
    temperature: float = 0.0,
    seed: int = 7,
    max_tokens: int = 1024,
    reasoning: bool = False,
) -> Any:
    """One chat request whose reply must follow `schema`; the reply's JSON."""
    payload = chat_payload(system, user, schema, temperature, seed, max_tokens, reasoning=reasoning)
    content, finish = post(url, payload, allow_reasoning=reasoning)
    # A reply cut off at max_tokens can still be valid JSON, so only a finished reply is used.
    if finish != "stop":
        raise ModelServerError(f"the model's reply did not finish ({finish})")
    try:
        return parse_json(content) if reasoning else json.loads(content)
    except (json.JSONDecodeError, TypeError) as error:
        raise ModelServerError("the model's reply is not valid JSON") from error


# GLM-OCR's published sampling for text recognition (as in the author's Lime Green assistant,
# github.com/Nduka99/lime_green_ai_assistant, `images.read_text`): greedy, with a light repeat
# penalty.
IMAGE_SAMPLING = {"temperature": 0, "top_k": 1, "top_p": 0.00001, "repeat_penalty": 1.1}
IMAGE_REASONING_SAMPLING = {"temperature": 1.0, "top_p": 0.95}


def image_payload(
    png: bytes, prompt: str, seed: int, max_tokens: int, reasoning: bool = False
) -> dict[str, Any]:
    picture = "data:image/png;base64," + base64.b64encode(png).decode("ascii")
    content = [
        {"type": "image_url", "image_url": {"url": picture}},
        {"type": "text", "text": prompt},
    ]
    sampling = IMAGE_REASONING_SAMPLING if reasoning else IMAGE_SAMPLING
    body: dict[str, Any] = {
        "messages": [{"role": "user", "content": content}],
        "seed": seed,
        "max_tokens": max_tokens,
        "cache_prompt": False,
        **sampling,
    }
    if reasoning:
        body["chat_template_kwargs"] = {"enable_thinking": True}
    return body


def image_text(
    url: str,
    png: bytes,
    prompt: str = "Text Recognition:",
    seed: int = 7,
    max_tokens: int = 256,
    reasoning: bool = False,
) -> str | None:
    """The text a vision model reads in one image, or None when its reply did not finish."""
    payload = image_payload(png, prompt, seed, max_tokens, reasoning=reasoning)
    content, finish = post(url, payload, allow_reasoning=reasoning)
    return content if finish == "stop" else None
