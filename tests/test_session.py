import random

import pytest

from brainstorm.llm import FakeAdapter
from brainstorm.personas import load_presets
from brainstorm.session import BrainstormSession, SessionAgent, Turn, default_bid_factory, estimate_tokens

VALID_TERMINATION_REASONS = {
    "user_stop", "turn_limit", "idea_exhaustion", "natural_closure", "energy_decay", "goal_achieved",
}

# These orchestration tests pass `bid_factory=default_bid_factory` explicitly:
# the session's real default is now `llm_bid_factory` (F12), which calls each
# agent's adapter a SECOND time (for bid self-reporting) with JSON it must
# parse -- but FakeAdapter here returns plain persona-speech text, not JSON.
# Injecting the deterministic seeded placeholder keeps these tests focused on
# turn-loop wiring (the thing F4 owns), not bid-generation/parsing (F12 owns
# that, see tests/test_bidding.py).


def _agents_from_presets(n, canned_text_fn=None):
    presets = load_presets()[:n]
    agents = []
    for preset in presets:
        text = canned_text_fn(preset) if canned_text_fn else f"{preset.name}としての発言です。"
        agents.append(SessionAgent(agent_id=f"agent-{preset.id}", persona=preset, adapter=FakeAdapter(canned_text=text)))
    return agents


def test_challenge_and_go_wild_directives_inject_section_5_5_instructions():
    """M-1: directive=challenge/go_wild must change the agent-body prompt (§5-5)."""
    from brainstorm.facilitator import Bid, FacilitatorDecision

    agents = _agents_from_presets(2)
    session = BrainstormSession(agents=agents, turn_limit=4, theme="T", rng=random.Random(0),
                                bid_factory=default_bid_factory, enable_termination_scoring=False)
    speaker = agents[0]
    turns = [Turn(turn_id=1, agent_id=agents[1].agent_id, original_text="先の発言", token_count_original=5)]
    bid = Bid(agent_id=speaker.agent_id, summary="s", want_to_speak=0.5, want_to_pivot=0.1, stance="agree")

    def user_for(directive):
        dec = FacilitatorDecision(next_speaker=speaker.agent_id, directive=directive, reason="r")
        msgs = session._build_messages(speaker, dec, bid, turns)
        return next(m["content"] for m in msgs if m["role"] == "user")

    assert "正面から異議" in user_for("challenge")   # rebut the prior speaker
    assert "突飛な切り口" in user_for("go_wild")      # start from a novel angle
    free = user_for("free")
    assert "正面から異議" not in free and "突飛な切り口" not in free


def test_system_prompt_surfaces_presence_attributes_and_behavior_rules():
    """L-1/L-2: presence flavor + biases/never_says + the §2-2/§5-5 phrasing rules."""
    from brainstorm.facilitator import Bid, FacilitatorDecision

    agents = _agents_from_presets(2)
    session = BrainstormSession(agents=agents, turn_limit=4, theme="T", rng=random.Random(0),
                                bid_factory=default_bid_factory, enable_termination_scoring=False)
    speaker = agents[0]
    dec = FacilitatorDecision(next_speaker=speaker.agent_id, directive="free", reason="r")
    bid = Bid(agent_id=speaker.agent_id, summary="s", want_to_speak=0.5, want_to_pivot=0.1, stance="agree")
    system = next(m["content"] for m in session._build_messages(speaker, dec, bid, []) if m["role"] == "system")

    assert any(lbl in system for lbl in ("趣味", "座右の銘", "出身地", "影響を受けた", "たとえ話", "違うタイプ"))
    assert speaker.persona.speech.never_says in system   # L-1: never_says constraint surfaced
    assert speaker.persona.speech.biases in system       # L-1: thinking bias surfaced
    assert "と思います" in system and "整理すると" in system  # L-2: §2-2/§5-5 phrasing rules


async def test_session_result_exposes_current_phase():
    """L-14: SessionResult.current_phase returns the final turn's phase (F13)."""
    from brainstorm.session import SessionResult

    agents = _agents_from_presets(2)
    session = BrainstormSession(agents=agents, turn_limit=4, theme="T", rng=random.Random(0),
                                bid_factory=default_bid_factory, enable_termination_scoring=False)
    result = await session.run()
    assert result.current_phase == result.phases[-1]
    assert SessionResult(turns=[], termination_reason="turn_limit").current_phase is None


async def test_session_runs_for_turn_limit_turns_and_produces_valid_raw_turns():
    agents = _agents_from_presets(4)
    session = BrainstormSession(agents=agents, turn_limit=6, theme="新しい働き方のアイデア", rng=random.Random(42), bid_factory=default_bid_factory, enable_termination_scoring=False)

    result = await session.run()

    assert len(result.turns) == 6
    assert result.termination_reason in VALID_TERMINATION_REASONS
    assert result.termination_reason == "turn_limit"

    known_agent_ids = {agent.agent_id for agent in agents}
    for index, turn in enumerate(result.turns, start=1):
        assert isinstance(turn, Turn)
        assert turn.turn_id == index
        assert turn.agent_id in known_agent_ids
        assert turn.original_text.strip()
        assert turn.compression_state == "raw"
        assert turn.compressed_text is None
        assert turn.token_count_original == estimate_tokens(turn.original_text)  # M-4: tokens, not chars
        assert turn.token_count_compressed is None


async def test_session_utterance_text_comes_from_the_speaking_agents_own_adapter():
    adapter_a = FakeAdapter(canned_text="Aの発言テキスト")
    adapter_b = FakeAdapter(canned_text="Bの発言テキスト")
    presets = load_presets()[:2]
    agents = [
        SessionAgent(agent_id="agent-A", persona=presets[0], adapter=adapter_a),
        SessionAgent(agent_id="agent-B", persona=presets[1], adapter=adapter_b),
    ]
    session = BrainstormSession(agents=agents, turn_limit=5, theme="新しい働き方のアイデア", rng=random.Random(7), bid_factory=default_bid_factory, enable_termination_scoring=False)

    result = await session.run()

    spoken_ids = set()
    for turn in result.turns:
        spoken_ids.add(turn.agent_id)
        expected_text = "Aの発言テキスト" if turn.agent_id == "agent-A" else "Bの発言テキスト"
        assert turn.original_text == expected_text

    if "agent-A" in spoken_ids:
        assert adapter_a.calls, "agent-A spoke but its adapter was never called"
    if "agent-B" in spoken_ids:
        assert adapter_b.calls, "agent-B spoke but its adapter was never called"
    # sanity: with 5 turns and a seeded rng, both agents get to speak at least once
    assert spoken_ids == {"agent-A", "agent-B"}


async def test_session_is_deterministic_given_the_same_seed():
    session_a = BrainstormSession(agents=_agents_from_presets(4), turn_limit=6, theme="新しい働き方のアイデア", rng=random.Random(123), bid_factory=default_bid_factory, enable_termination_scoring=False)
    session_b = BrainstormSession(agents=_agents_from_presets(4), turn_limit=6, theme="新しい働き方のアイデア", rng=random.Random(123), bid_factory=default_bid_factory, enable_termination_scoring=False)

    result_a = await session_a.run()
    result_b = await session_b.run()

    assert [t.agent_id for t in result_a.turns] == [t.agent_id for t in result_b.turns]
    assert result_a.termination_reason == result_b.termination_reason


def test_session_requires_at_least_one_agent():
    with pytest.raises(ValueError):
        BrainstormSession(agents=[], turn_limit=3, theme="テーマ", bid_factory=default_bid_factory)


def test_session_requires_positive_turn_limit():
    with pytest.raises(ValueError):
        BrainstormSession(agents=_agents_from_presets(1), turn_limit=0, theme="テーマ", bid_factory=default_bid_factory)


def test_session_rejects_duplicate_agent_ids():
    presets = load_presets()[:2]
    agents = [
        SessionAgent(agent_id="dup", persona=presets[0], adapter=FakeAdapter()),
        SessionAgent(agent_id="dup", persona=presets[1], adapter=FakeAdapter()),
    ]
    with pytest.raises(ValueError):
        BrainstormSession(agents=agents, turn_limit=3, theme="テーマ", bid_factory=default_bid_factory)
