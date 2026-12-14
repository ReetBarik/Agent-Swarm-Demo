"""Talking to the language model. Agents do not use this directly: they call ``ctx.ask()``.

Two clients:

``OpenAICompatClient``  an HTTP endpoint that speaks the OpenAI chat format, which is what
                        vLLM serves. It never uses a proxy: the model server is inside the
                        cluster, and a site proxy set for downloads must not intercept it.
``FunctionClient``      wraps a plain Python function ``f(messages, max_tokens, temperature)
                        -> str``. For dry runs and tests with no GPU.

There are no retries here. What to do when a call fails is the scientist's decision, so the
error (``ModelError``) is raised to the agent's code.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Callable, Sequence

Messages = Sequence[dict]


class ModelError(RuntimeError):
    """A model call failed (server unreachable, error status, or an unreadable reply)."""


@dataclass
class Completion:
    text: str
    tokens_in: int
    tokens_out: int


def estimate_tokens(text: str) -> int:
    """Rough token count (about 4 characters each) for when a server reports none."""
    return max(1, len(text) // 4) if text else 0


def as_messages(prompt: str | Messages, system: str | None = None) -> list[dict]:
    """A string becomes one user message; a list of messages is used as given."""
    msgs = [{"role": "user", "content": prompt}] if isinstance(prompt, str) else [dict(m) for m in prompt]
    if system:
        msgs.insert(0, {"role": "system", "content": system})
    return msgs


class ModelClient:
    def generate(self, messages: Messages, max_tokens: int, temperature: float) -> Completion:
        raise NotImplementedError


class FunctionClient(ModelClient):
    def __init__(self, fn: Callable[[list[dict], int, float], str]):
        self.fn = fn

    def generate(self, messages: Messages, max_tokens: int, temperature: float) -> Completion:
        text = self.fn([dict(m) for m in messages], max_tokens, temperature)
        if not isinstance(text, str):
            raise ModelError(f"the stand-in model returned {type(text).__name__}, expected text")
        return Completion(text, sum(estimate_tokens(str(m.get("content", ""))) for m in messages), estimate_tokens(text))


class OpenAICompatClient(ModelClient):
    def __init__(self, base_url: str, model: str, timeout: float = 300.0, api_key: str | None = None):
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.model = model
        self.timeout = timeout
        self.api_key = api_key
        # an opener with an empty proxy table: environment proxy settings are ignored on purpose
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def generate(self, messages: Messages, max_tokens: int, temperature: float) -> Completion:
        body = {"model": self.model, "messages": [dict(m) for m in messages],
                "max_tokens": max_tokens, "temperature": temperature}
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        request = urllib.request.Request(self.url, data=json.dumps(body).encode(), headers=headers, method="POST")
        try:
            with self._opener.open(request, timeout=self.timeout) as resp:
                data = json.load(resp)
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", "replace")[:300]
            raise ModelError(f"model server answered {exc.code}: {detail}") from exc
        except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
            raise ModelError(f"could not get a reply from {self.url}: {exc}") from exc
        try:
            text = data["choices"][0]["message"]["content"] or ""
        except (KeyError, IndexError, TypeError) as exc:
            raise ModelError(f"unexpected reply from {self.url}: {str(data)[:200]}") from exc
        usage = data.get("usage") or {}
        tokens_in = usage.get("prompt_tokens") or sum(estimate_tokens(str(m.get("content", ""))) for m in messages)
        tokens_out = usage.get("completion_tokens") or estimate_tokens(text)
        return Completion(text, int(tokens_in), int(tokens_out))
