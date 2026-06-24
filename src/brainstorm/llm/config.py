"""LLM / agent configuration structures, per design doc section 4-1."""
from __future__ import annotations

from typing import Any, TypedDict

from brainstorm.personas.models import PersonaDefinition


class LLMConfig(TypedDict, total=False):
    provider: str  # 'anthropic' | 'openai' | 'google' | 'vllm'
    model: str
    base_url: str | None
    api_key_env: str
    params: dict[str, Any]
    timeout: float  # seconds; applied to the underlying HTTP client (default: see adapters.DEFAULT_TIMEOUT_SECONDS)


class AgentConfig(TypedDict):
    agent_id: str
    persona: PersonaDefinition
    llm: LLMConfig | None  # None -> use the session default
