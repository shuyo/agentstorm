import random

import pytest

from brainstorm.facilitator import Bid
from brainstorm.llm import FakeAdapter
from brainstorm.personas import load_presets
from brainstorm.session import (
    BidNormalizer,
    BidParseError,
    BrainstormSession,
    SessionAgent,
    Turn,
    build_bid_messages,
    llm_bid_factory,
    parse_bid_response,
)

VALID_BID_JSON = '{"summary": "AIで効率化したい", "want_to_speak": 0.8, "want_to_pivot": 0.2, "stance": "extend"}'


def _bids(a_speak, b_speak):
    return [
        Bid(agent_id="A", summary="s", want_to_speak=a_speak, want_to_pivot=0.5, stance="extend"),
        Bid(agent_id="B", summary="s", want_to_speak=b_speak, want_to_pivot=0.5, stance="extend"),
    ]


def test_bid_normalizer_passes_through_first_bid_then_cancels_scale_bias():
    """M-8 / §4-3: re-express bids as deviation from each agent's own EMA baseline."""
    norm = BidNormalizer()
    # First observation has no baseline -> unchanged.
    out1 = norm.normalize(_bids(0.9, 0.4))
    assert out1[0].want_to_speak == 0.9 and out1[1].want_to_speak == 0.4
    # Warm up: each agent sits at its habitual level.
    for _ in range(5):
        norm.normalize(_bids(0.9, 0.4))
    # Habitual levels now normalise toward ~0.5 -> the per-model bias is cancelled.
    steady = norm.normalize(_bids(0.9, 0.4))
    assert abs(steady[0].want_to_speak - 0.5) < 0.05
    assert abs(steady[1].want_to_speak - 0.5) < 0.05
    # A spike ABOVE A's own baseline outranks B's steady habitual bid.
    spike = norm.normalize(_bids(1.0, 0.4))
    assert spike[0].want_to_speak > spike[1].want_to_speak


def test_bid_normalizer_can_be_disabled_on_the_session():
    """normalize_bids=False leaves bids raw (escape hatch for the optional §4-3 cushion)."""
    agents = [
        SessionAgent(agent_id=f"agent-{p.id}", persona=p, adapter=FakeAdapter(canned_text="発言"))
        for p in load_presets()[:2]
    ]
    session = BrainstormSession(agents=agents, turn_limit=2, theme="T", rng=random.Random(0),
                                bid_factory=None, normalize_bids=False, enable_termination_scoring=False)
    assert session._normalize_bids is False


def _agent(agent_id="agent-A", responses=None, canned_text=None):
    preset = load_presets()[0]
    if responses is not None:
        adapter = FakeAdapter(responses=responses)
    else:
        adapter = FakeAdapter(canned_text=canned_text or VALID_BID_JSON)
    return SessionAgent(agent_id=agent_id, persona=preset, adapter=adapter)


# --- build_bid_messages: section 5-2 prompt order -----------------------------

def test_bid_prompt_instructs_summary_first_then_derive_scores_from_it():
    agent = _agent()
    messages = build_bid_messages(agent, theme="新しい働き方", turns=[])

    user_content = next(m["content"] for m in messages if m["role"] == "user")
    summary_pos = user_content.index("summary")
    speak_pos = user_content.index("want_to_speak")
    pivot_pos = user_content.index("want_to_pivot")
    stance_pos = user_content.index("stance")

    # The prescribed order (section 5-2): summary is written FIRST, and the
    # numeric scores / stance are explicitly framed as derived FROM it.
    assert summary_pos < speak_pos < pivot_pos or summary_pos < stance_pos
    assert "踏まえて" in user_content  # "based on / taking into account [the summary]"
    assert "新しい働き方" in user_content


def test_bid_prompt_includes_persona_context_and_recent_history():
    agent = _agent()
    turns = [Turn(turn_id=1, agent_id="agent-X", original_text="先の発言です", token_count_original=6)]
    messages = build_bid_messages(agent, theme="テーマ", turns=turns)

    system_content = next(m["content"] for m in messages if m["role"] == "system")
    user_content = next(m["content"] for m in messages if m["role"] == "user")
    assert agent.persona.name in system_content
    assert "[agent-X] 先の発言です" in user_content


# --- parse_bid_response --------------------------------------------------------

def test_parse_bid_response_accepts_well_formed_json():
    bid = parse_bid_response("agent-A", VALID_BID_JSON)

    assert isinstance(bid, Bid)
    assert bid.agent_id == "agent-A"
    assert bid.summary == "AIで効率化したい"
    assert bid.want_to_speak == 0.8
    assert bid.want_to_pivot == 0.2
    assert bid.stance == "extend"


def test_parse_bid_response_strips_markdown_code_fences():
    fenced = f"```json\n{VALID_BID_JSON}\n```"

    bid = parse_bid_response("agent-A", fenced)

    assert bid.summary == "AIで効率化したい"


@pytest.mark.parametrize(
    "raw_text",
    [
        "not json at all",
        '{"summary": "短い意見"}',  # missing required fields
        '{"summary": "短い意見", "want_to_speak": 1.5, "want_to_pivot": 0.2, "stance": "extend"}',  # out of range
        '{"summary": "短い意見", "want_to_speak": 0.5, "want_to_pivot": 0.2, "stance": "not-a-stance"}',
        "[1, 2, 3]",  # valid JSON but not an object
    ],
)
def test_parse_bid_response_rejects_malformed_or_invalid_payloads(raw_text):
    with pytest.raises(BidParseError):
        parse_bid_response("agent-A", raw_text)


# --- llm_bid_factory: real success + documented fallback ----------------------

async def test_llm_bid_factory_returns_the_llm_self_reported_bid_on_success():
    agent = _agent(canned_text=VALID_BID_JSON)

    bid = await llm_bid_factory(agent, turn_index=1, turns=[], theme="テーマ", rng=random.Random(0))

    assert bid.agent_id == "agent-A"
    assert bid.summary == "AIで効率化したい"
    assert bid.stance == "extend"
    assert len(agent.adapter.calls) == 1  # exactly one bid-generation call was made


async def test_llm_bid_factory_falls_back_to_deterministic_bid_on_malformed_json():
    agent = _agent(canned_text="this is not JSON, the model rambled instead")

    bid = await llm_bid_factory(agent, turn_index=3, turns=[], theme="テーマ", rng=random.Random(42))

    # Falls back to the same deterministic shape as default_bid_factory --
    # session keeps running instead of crashing on a misbehaving model.
    assert isinstance(bid, Bid)
    assert bid.agent_id == "agent-A"
    assert bid.summary == "turn3での所感"


async def test_llm_bid_factory_fallback_is_reproducible_for_the_same_seed():
    agent_a = _agent(canned_text="garbage")
    agent_b = _agent(canned_text="garbage")

    bid_a = await llm_bid_factory(agent_a, turn_index=2, turns=[], theme="テーマ", rng=random.Random(7))
    bid_b = await llm_bid_factory(agent_b, turn_index=2, turns=[], theme="テーマ", rng=random.Random(7))

    assert bid_a.model_dump() == bid_b.model_dump()


# --- End-to-end: BrainstormSession drives its loop on real per-agent bids -----

async def test_session_uses_llm_generated_bids_by_default_to_pick_the_speaker():
    # agent-A bids high want_to_speak, agent-B bids low -- both stance="extend"
    # so neither Step 1 (no convergence with empty history) nor Step 2 (no
    # disagree/wildcard bidders) can fire; Step 3 deterministically picks the
    # higher want_to_speak (recency bonus is identical 1.3 for both with an
    # empty history), independent of the RNG seed. This isolates "did the
    # facilitator actually act on each agent's OWN LLM-reported bid" from any
    # randomness.
    bid_a = '{"summary": "話したい", "want_to_speak": 0.9, "want_to_pivot": 0.1, "stance": "extend"}'
    bid_b = '{"summary": "様子見", "want_to_speak": 0.1, "want_to_pivot": 0.1, "stance": "extend"}'
    utterance_a = "AIエージェントを使えばタスク管理が楽になりますね"

    agent_a = SessionAgent(
        agent_id="agent-A", persona=load_presets()[0], adapter=FakeAdapter(responses=[bid_a, utterance_a])
    )
    agent_b = SessionAgent(agent_id="agent-B", persona=load_presets()[1], adapter=FakeAdapter(responses=[bid_b]))

    session = BrainstormSession(agents=[agent_a, agent_b], turn_limit=1, theme="新しい働き方", rng=random.Random(0))
    result = await session.run()

    assert len(result.turns) == 1
    assert result.turns[0].agent_id == "agent-A"
    assert result.turns[0].original_text == utterance_a

    # agent-A: 1 bid-generation call + 1 utterance call; agent-B: bid only (didn't speak)
    assert len(agent_a.adapter.calls) == 2
    assert len(agent_b.adapter.calls) == 1
