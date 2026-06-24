import pytest

from brainstorm.llm import (
    AnthropicAdapter,
    FakeAdapter,
    LLMAdapter,
    OpenAICompatAdapter,
    build_adapter,
)


def test_build_adapter_selects_anthropic_for_anthropic_provider():
    adapter = build_adapter({"provider": "anthropic", "model": "claude-test", "api_key_env": "X"})

    assert isinstance(adapter, AnthropicAdapter)
    assert isinstance(adapter, LLMAdapter)


@pytest.mark.parametrize("provider", ["openai", "vllm", "google", "groq", "anything-else"])
def test_build_adapter_selects_openai_compat_for_non_anthropic_providers(provider):
    adapter = build_adapter({"provider": provider, "model": "some-model"})

    assert isinstance(adapter, OpenAICompatAdapter)
    assert isinstance(adapter, LLMAdapter)


def test_build_adapter_defaults_to_openai_compat_when_provider_missing():
    adapter = build_adapter({"model": "some-model"})

    assert isinstance(adapter, OpenAICompatAdapter)


async def test_fake_adapter_complete_returns_canned_text():
    adapter = FakeAdapter(canned_text="hello world")

    result = await adapter.complete([{"role": "user", "content": "hi"}])

    assert result == "hello world"
    assert adapter.calls == [[{"role": "user", "content": "hi"}]]


async def test_fake_adapter_stream_yields_exact_ordered_chunk_sequence():
    adapter = FakeAdapter(canned_text="hello world", canned_chunks=["hel", "lo ", "world"])

    chunks = [chunk async for chunk in adapter.stream([{"role": "user", "content": "hi"}])]

    assert chunks == ["hel", "lo ", "world"]
    assert "".join(chunks) == adapter.canned_text


async def test_fake_adapter_stream_defaults_to_single_chunk_matching_canned_text():
    adapter = FakeAdapter(canned_text="just one chunk")

    chunks = [chunk async for chunk in adapter.stream([])]

    assert chunks == ["just one chunk"]


def test_fake_adapter_rejects_chunks_that_do_not_join_to_canned_text():
    with pytest.raises(ValueError):
        FakeAdapter(canned_text="abc", canned_chunks=["a", "b"])


def test_fake_adapter_satisfies_llm_adapter_protocol():
    adapter = FakeAdapter()

    assert isinstance(adapter, LLMAdapter)
