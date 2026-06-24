"""Provider-agnostic LLM adapter layer, per design doc sections 4-2/4-3.

Two real adapters cover Anthropic and "OpenAI-compatible" (OpenAI / vLLM /
Groq / Google-compat / ...). A FakeAdapter is provided for tests and offline
development so nothing here needs a live API key to be exercised.
"""
from __future__ import annotations

import json
import os
from typing import Any, AsyncIterator, Protocol, runtime_checkable

from brainstorm.llm.config import LLMConfig

Message = dict[str, str]

# httpx/anthropic-sdk default timeouts (5s connect / read) are too short for
# brainstorm-length completions against real models -- local vLLM endpoints in
# particular can take well over a minute per turn. Generous default, override
# per-adapter via LLMConfig["timeout"] (seconds).
DEFAULT_TIMEOUT_SECONDS = 300.0

# The Anthropic Messages API REQUIRES max_tokens; without a default, an operator
# who omits it from LLMConfig["params"] hits an opaque 400 (audit L-13).
DEFAULT_ANTHROPIC_MAX_TOKENS = 1024


@runtime_checkable
class LLMAdapter(Protocol):
    async def complete(self, messages: list[Message], **params: Any) -> str: ...

    async def stream(self, messages: list[Message], **params: Any) -> AsyncIterator[str]: ...


class AnthropicAdapter:
    """Adapter for the Anthropic Messages API."""

    def __init__(self, config: LLMConfig) -> None:
        self._config = config

    @property
    def _api_key(self) -> str:
        env_var = self._config.get("api_key_env") or "ANTHROPIC_API_KEY"
        api_key = os.environ.get(env_var)
        if not api_key:
            raise RuntimeError(f"Environment variable {env_var!r} is not set")
        return api_key

    def _client(self):
        try:
            import anthropic
        except ImportError as exc:  # optional dependency (pyproject extra)
            raise RuntimeError(
                "The 'anthropic' package is required for the Anthropic provider. "
                "Install it with: pip install agentstorm[anthropic]"
            ) from exc

        return anthropic.AsyncAnthropic(
            api_key=self._api_key,
            base_url=self._config.get("base_url"),
            timeout=self._config.get("timeout", DEFAULT_TIMEOUT_SECONDS),
        )

    async def complete(self, messages: list[Message], **params: Any) -> str:
        client = self._client()
        merged = {**self._config.get("params", {}), **params}
        merged.setdefault("max_tokens", DEFAULT_ANTHROPIC_MAX_TOKENS)
        response = await client.messages.create(model=self._config["model"], messages=messages, **merged)
        return "".join(block.text for block in response.content if getattr(block, "type", None) == "text")

    async def stream(self, messages: list[Message], **params: Any) -> AsyncIterator[str]:
        client = self._client()
        merged = {**self._config.get("params", {}), **params}
        merged.setdefault("max_tokens", DEFAULT_ANTHROPIC_MAX_TOKENS)
        async with client.messages.stream(model=self._config["model"], messages=messages, **merged) as stream:
            async for text in stream.text_stream:
                yield text


class OpenAICompatAdapter:
    """Adapter for OpenAI-compatible chat-completions endpoints (OpenAI / vLLM / Groq / ...)."""

    def __init__(self, config: LLMConfig) -> None:
        self._config = config

    @property
    def _api_key(self) -> str | None:
        env_var = self._config.get("api_key_env")
        return os.environ.get(env_var) if env_var else None

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        return headers

    async def complete(self, messages: list[Message], **params: Any) -> str:
        import httpx

        merged = {**self._config.get("params", {}), **params}
        base_url = self._config.get("base_url") or "https://api.openai.com/v1"
        async with httpx.AsyncClient(
            base_url=base_url,
            headers=self._headers(),
            timeout=self._config.get("timeout", DEFAULT_TIMEOUT_SECONDS),
        ) as client:
            response = await client.post(
                "/chat/completions", json={"model": self._config["model"], "messages": messages, **merged}
            )
            response.raise_for_status()
            data = response.json()
            content = data["choices"][0]["message"]["content"]
            # Some models return content=null (e.g. when they emit a tool_call
            # instead of a text turn).  Treat it as an empty string so callers
            # receive a str and can decide how to handle an empty response.
            return content if content is not None else ""

    async def stream(self, messages: list[Message], **params: Any) -> AsyncIterator[str]:
        import httpx

        merged = {**self._config.get("params", {}), **params}
        base_url = self._config.get("base_url") or "https://api.openai.com/v1"
        async with httpx.AsyncClient(
            base_url=base_url,
            headers=self._headers(),
            timeout=self._config.get("timeout", DEFAULT_TIMEOUT_SECONDS),
        ) as client:
            async with client.stream(
                "POST",
                "/chat/completions",
                json={"model": self._config["model"], "messages": messages, "stream": True, **merged},
            ) as response:
                response.raise_for_status()
                async for line in response.aiter_lines():
                    if not line.startswith("data: "):
                        continue
                    payload = line.removeprefix("data: ").strip()
                    if payload == "[DONE]":
                        return
                    chunk = json.loads(payload)
                    delta = chunk["choices"][0]["delta"].get("content")
                    if delta:
                        yield delta


class FakeAdapter:
    """Deterministic, network-free adapter for tests and offline development.

    `complete` always returns `canned_text`. `stream` yields exactly the
    chunks in `canned_chunks` (defaulting to a single chunk equal to
    `canned_text`) -- the joined chunks always equal `canned_text`, so callers
    can assert on either representation without ambiguity.
    """

    def __init__(
        self,
        canned_text: str = "(fake response)",
        canned_chunks: list[str] | None = None,
        responses: list[str] | None = None,
    ) -> None:
        self.canned_text = canned_text
        self.canned_chunks = canned_chunks if canned_chunks is not None else [canned_text]
        if "".join(self.canned_chunks) != self.canned_text:
            raise ValueError("canned_chunks must join to equal canned_text")
        # Optional sequential-response queue: when set, each `complete()` call
        # returns the next entry (in order) instead of the fixed `canned_text`.
        # Lets a single agent be scripted to return *different* text on
        # successive calls -- e.g. a bid-JSON string, then an utterance string
        # -- which a fixed canned_text cannot express. `stream` is unaffected
        # (always yields canned_chunks); responses only govern `complete`.
        if responses is not None and not responses:
            raise ValueError("responses must not be empty when provided")
        self.responses = responses
        self._response_index = 0
        self.calls: list[list[Message]] = []

    async def complete(self, messages: list[Message], **params: Any) -> str:
        self.calls.append(messages)
        if self.responses is not None:
            text = self.responses[self._response_index]
            self._response_index += 1
            return text
        return self.canned_text

    async def stream(self, messages: list[Message], **params: Any) -> AsyncIterator[str]:
        self.calls.append(messages)
        for chunk in self.canned_chunks:
            yield chunk


def build_adapter(config: LLMConfig) -> LLMAdapter:
    if config.get("provider") == "anthropic":
        return AnthropicAdapter(config)
    return OpenAICompatAdapter(config)  # vllm / openai / google-compat / ...
