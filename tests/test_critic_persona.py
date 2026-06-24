"""F14 — Critic persona tests."""
import json
import random

import pytest

from brainstorm.llm.adapters import FakeAdapter
from brainstorm.personas import load_presets
from brainstorm.personas.models import (
    BasicAttributes,
    PersonaDefinition,
    PresenceAttributes,
    SpeechStyle,
    ValueJudgment,
)
from brainstorm.session.bidding import build_bid_messages
from brainstorm.session.orchestrator import BrainstormSession, SessionAgent, default_bid_factory


# ---------------------------------------------------------------------------
# Preset data tests
# ---------------------------------------------------------------------------

def test_critic_presets_exist():
    presets = {p.id: p for p in load_presets()}
    for pid in ("P-17", "P-18", "P-19"):
        assert pid in presets, f"{pid} not found in presets"
        assert presets[pid].critic_mode is True, f"{pid} should have critic_mode=True"


def test_non_critic_presets_have_critic_mode_false():
    presets = load_presets()
    for p in presets:
        if p.id not in ("P-17", "P-18", "P-19"):
            assert p.critic_mode is False, f"{p.id} should have critic_mode=False"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_persona(critic_mode: bool = False) -> PersonaDefinition:
    return PersonaDefinition(
        id="P-01",
        name="テスト太郎",
        summary="テスト",
        value_tags=["テスト"],
        basic=BasicAttributes(
            age="30", gender="male", location="東京", occupation="エンジニア",
            family="独身", info_sources="Twitter",
        ),
        judgment=ValueJudgment(priority="効率", risk_stance="medium", change_attitude="積極的"),
        presence=PresenceAttributes(
            hobby="読書", hometown_trace="地方出身", motto="挑戦",
            biggest_failure="失敗例", influence="先輩", contrasting_person="保守派",
            analogy_genre="スポーツ", weak_point_word="ルール", income_feel="普通",
            talk_style="結論から話す",
        ),
        speech=SpeechStyle(tone="論理的", biases="効率重視", never_says="無理"),
        critic_mode=critic_mode,
    )


def _make_agent(critic_mode: bool = False, responses: list[str] | None = None) -> SessionAgent:
    persona = _make_persona(critic_mode=critic_mode)
    adapter = FakeAdapter(responses=responses) if responses else FakeAdapter("発言内容")
    return SessionAgent(agent_id="agent-test", persona=persona, adapter=adapter)


# ---------------------------------------------------------------------------
# Bid prompt: critic_mode flag triggers special instruction
# ---------------------------------------------------------------------------

def test_build_bid_messages_critic_mode_contains_instructions():
    agent = _make_agent(critic_mode=True)
    msgs = build_bid_messages(agent, "テーマ", [])
    full = " ".join(m["content"] for m in msgs)
    assert "批評モード" in full
    assert "disagree" in full or "question" in full


def test_build_bid_messages_non_critic_no_critic_instructions():
    agent = _make_agent(critic_mode=False)
    msgs = build_bid_messages(agent, "テーマ", [])
    full = " ".join(m["content"] for m in msgs)
    assert "批評モード" not in full


# ---------------------------------------------------------------------------
# Orchestrator: critic_mode adds note to system prompt
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_critic_agent_system_prompt_contains_critic_note():
    """The system message sent to a critic persona should mention 批評モード."""
    bid_json = json.dumps({
        "summary": "批評する",
        "want_to_speak": 1.0,
        "want_to_pivot": 0.0,
        "stance": "disagree",
    })
    agent = _make_agent(critic_mode=True, responses=[bid_json, "批評発言"])
    session = BrainstormSession(
        agents=[agent],
        turn_limit=1,
        theme="テスト",
        rng=random.Random(1),
        enable_termination_scoring=False,
    )
    await session.run()
    # The second call (index 1) is the utterance prompt; first is bid.
    utterance_msgs = agent.adapter.calls[1]
    system_content = next(m["content"] for m in utterance_msgs if m["role"] == "system")
    assert "批評モード" in system_content


@pytest.mark.asyncio
async def test_non_critic_agent_system_prompt_no_critic_note():
    bid_json = json.dumps({
        "summary": "普通の発言",
        "want_to_speak": 0.8,
        "want_to_pivot": 0.1,
        "stance": "extend",
    })
    agent = _make_agent(critic_mode=False, responses=[bid_json, "普通発言"])
    session = BrainstormSession(
        agents=[agent],
        turn_limit=1,
        theme="テスト",
        rng=random.Random(1),
        enable_termination_scoring=False,
    )
    await session.run()
    utterance_msgs = agent.adapter.calls[1]
    system_content = next(m["content"] for m in utterance_msgs if m["role"] == "system")
    assert "批評モード" not in system_content
