"""Model backends for agentkit.

Two backends ship with the toolkit:

* ``ScriptedLLM`` - replays a fixed list of replies. Deterministic, offline,
  and used by the examples and the test suite.
* ``ChatCompletionsLLM`` - talks to any OpenAI-compatible
  ``/chat/completions`` endpoint over plain HTTP (OpenAI, Azure proxies,
  Groq, Together, Ollama, vLLM, LM Studio, ...).

Both satisfy the same tiny interface, so every pattern in the toolkit runs
unchanged against either one.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional


class LLMError(RuntimeError):
    """Raised when a model backend cannot produce a reply."""


@dataclass
class LLMResponse:
    """One reply from a model.

    ``text`` is the assistant message content. ``tool_calls`` carries native
    function calls when the backend supports them. ``raw`` keeps the
    provider payload for debugging.
    """

    text: str = ""
    tool_calls: List[Dict[str, Any]] = field(default_factory=list)
    raw: Dict[str, Any] = field(default_factory=dict)

    def as_json(self) -> Optional[Dict[str, Any]]:
        """Parse the reply as a JSON object, tolerating fenced code blocks."""
        return extract_json(self.text)


def extract_json(text: str) -> Optional[Dict[str, Any]]:
    """Return the first JSON object found in ``text``, or ``None``.

    Models wrap JSON in prose or ```json fences often enough that every
    pattern needs this. Only objects are accepted: the patterns all speak
    in JSON objects.
    """
    if not text:
        return None
    candidates: List[str] = []

    stripped = text.strip()
    if stripped.startswith("```"):
        body = stripped.split("```")
        # ["", "json\n{...}", ""] or ["", "{...}", ""]
        for chunk in body:
            chunk = chunk.strip()
            if chunk.startswith("json"):
                chunk = chunk[4:].strip()
            if chunk.startswith("{"):
                candidates.append(chunk)
    candidates.append(stripped)

    start = stripped.find("{")
    end = stripped.rfind("}")
    if start != -1 and end > start:
        candidates.append(stripped[start : end + 1])

    for candidate in candidates:
        try:
            value = json.loads(candidate)
        except (ValueError, TypeError):
            continue
        if isinstance(value, dict):
            return value
    return None


class LLM:
    """Interface every backend implements."""

    name = "llm"

    def complete(
        self,
        messages: Iterable[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]] = None,
    ) -> LLMResponse:  # pragma: no cover - interface only
        raise NotImplementedError


class ScriptedLLM(LLM):
    """Replay a fixed list of replies, in order.

    The examples and tests use this so the whole toolkit runs offline with no
    API key and no network. ``calls`` records every prompt the agents built,
    which is handy when you want to assert on what an agent actually asked.
    """

    name = "scripted"

    def __init__(self, replies: Iterable[Any]):
        self._replies = list(replies)
        self.calls: List[Dict[str, Any]] = []

    def complete(
        self,
        messages: Iterable[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]] = None,
    ) -> LLMResponse:
        self.calls.append({"messages": list(messages), "tools": tools})
        if not self._replies:
            raise LLMError("ScriptedLLM ran out of replies; add more to the script")
        reply = self._replies.pop(0)
        if isinstance(reply, LLMResponse):
            return reply
        return LLMResponse(text=str(reply))

    @property
    def remaining(self) -> int:
        return len(self._replies)


class ChatCompletionsLLM(LLM):
    """OpenAI-compatible chat completions over plain HTTP.

    Configure with arguments or environment variables:

    ``OPENAI_API_KEY``    bearer token (required unless the endpoint is open)
    ``AGENTKIT_MODEL``    model name, default ``gpt-4o-mini``
    ``AGENTKIT_BASE_URL`` default ``https://api.openai.com/v1``
    """

    name = "chat-completions"

    def __init__(
        self,
        model: Optional[str] = None,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        temperature: float = 0.0,
        timeout: int = 90,
    ):
        self.model = model or os.environ.get("AGENTKIT_MODEL", "gpt-4o-mini")
        self.api_key = api_key if api_key is not None else os.environ.get("OPENAI_API_KEY", "")
        self.base_url = (base_url or os.environ.get("AGENTKIT_BASE_URL") or "https://api.openai.com/v1").rstrip("/")
        self.temperature = temperature
        self.timeout = timeout

    def complete(
        self,
        messages: Iterable[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]] = None,
    ) -> LLMResponse:
        payload: Dict[str, Any] = {
            "model": self.model,
            "messages": list(messages),
            "temperature": self.temperature,
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"

        headers = {"Content-Type": "application/json", "User-Agent": "agentkit/1.0"}
        if self.api_key:
            headers["Authorization"] = "Bearer " + self.api_key

        request = urllib.request.Request(
            self.base_url + "/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                body = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", "replace")[:400]
            raise LLMError(f"model endpoint returned {exc.code}: {detail}") from exc
        except urllib.error.URLError as exc:
            raise LLMError(f"could not reach model endpoint: {exc.reason}") from exc

        try:
            message = body["choices"][0]["message"]
        except (KeyError, IndexError) as exc:
            raise LLMError(f"unexpected model response: {body}") from exc

        return LLMResponse(
            text=message.get("content") or "",
            tool_calls=message.get("tool_calls") or [],
            raw=message,
        )
