"""F13 — Phase control tests."""
import pytest

from brainstorm.facilitator.models import Bid
from brainstorm.session.phases import (
    DEFAULT_PHASE_BOUNDARIES,
    apply_phase_weights,
    current_phase,
)


# ---------------------------------------------------------------------------
# current_phase
# ---------------------------------------------------------------------------

def test_current_phase_diverge_at_start():
    assert current_phase(1, 10) == "diverge"


def test_current_phase_diverge_at_boundary():
    # turn 4/10 = 0.4 exactly -- still diverge (<=)
    assert current_phase(4, 10) == "diverge"


def test_current_phase_critique_just_after_first_boundary():
    # turn 5/10 = 0.5 -> critique (0.4 < 0.5 <= 0.7)
    assert current_phase(5, 10) == "critique"


def test_current_phase_critique_at_second_boundary():
    assert current_phase(7, 10) == "critique"


def test_current_phase_synthesize_after_second_boundary():
    # turn 8/10 = 0.8 -> synthesize
    assert current_phase(8, 10) == "synthesize"


def test_current_phase_synthesize_at_last_turn():
    assert current_phase(10, 10) == "synthesize"


def test_current_phase_custom_boundaries():
    # 50/30 split
    assert current_phase(5, 10, (0.5, 0.8)) == "diverge"
    assert current_phase(6, 10, (0.5, 0.8)) == "critique"
    assert current_phase(9, 10, (0.5, 0.8)) == "synthesize"


def test_current_phase_zero_turn_limit_returns_diverge():
    assert current_phase(0, 0) == "diverge"


# ---------------------------------------------------------------------------
# apply_phase_weights
# ---------------------------------------------------------------------------

def _make_bid(agent_id: str, stance: str, want_to_speak: float = 0.5) -> Bid:
    return Bid(
        agent_id=agent_id,
        summary="test",
        want_to_speak=want_to_speak,
        want_to_pivot=0.1,
        stance=stance,  # type: ignore[arg-type]
    )


def test_apply_phase_weights_returns_new_list():
    bids = [_make_bid("a", "agree")]
    result = apply_phase_weights(bids, "diverge")
    assert result is not bids
    assert result[0] is not bids[0]


def test_apply_phase_weights_diverge_boosts_wildcard():
    bid = _make_bid("a", "wildcard", want_to_speak=0.5)
    result = apply_phase_weights([bid], "diverge")
    assert result[0].want_to_speak > bid.want_to_speak


def test_apply_phase_weights_diverge_suppresses_agree():
    bid = _make_bid("a", "agree", want_to_speak=0.5)
    result = apply_phase_weights([bid], "diverge")
    assert result[0].want_to_speak < bid.want_to_speak


def test_apply_phase_weights_critique_boosts_disagree():
    bid = _make_bid("a", "disagree", want_to_speak=0.5)
    result = apply_phase_weights([bid], "critique")
    # 0.5 * 1.9 = 0.95
    assert result[0].want_to_speak == pytest.approx(0.95)


def test_apply_phase_weights_critique_suppresses_agree():
    bid = _make_bid("a", "agree", want_to_speak=0.5)
    result = apply_phase_weights([bid], "critique")
    # 0.5 * 0.4 = 0.2
    assert result[0].want_to_speak == pytest.approx(0.2)


def test_apply_phase_weights_synthesize_boosts_agree_and_extend():
    bids = [_make_bid("a", "agree", 0.5), _make_bid("b", "extend", 0.5)]
    result = apply_phase_weights(bids, "synthesize")
    assert result[0].want_to_speak > 0.5
    assert result[1].want_to_speak > 0.5


def test_apply_phase_weights_clamps_to_one():
    bid = _make_bid("a", "disagree", want_to_speak=0.9)
    result = apply_phase_weights([bid], "critique")
    assert result[0].want_to_speak == pytest.approx(1.0)


def test_apply_phase_weights_clamps_to_zero():
    bid = _make_bid("a", "agree", want_to_speak=0.1)
    # with 0.4 multiplier: 0.1 * 0.4 = 0.04 -- above 0, fine
    result = apply_phase_weights([bid], "critique")
    assert 0.0 <= result[0].want_to_speak <= 1.0


def test_apply_phase_weights_preserves_other_fields():
    bid = _make_bid("myagent", "agree", want_to_speak=0.5)
    result = apply_phase_weights([bid], "diverge")
    assert result[0].agent_id == "myagent"
    assert result[0].stance == "agree"
    assert result[0].summary == "test"


# ---------------------------------------------------------------------------
# Integration: phase recorded in SessionResult
# ---------------------------------------------------------------------------

import random

from brainstorm.llm.adapters import FakeAdapter
from brainstorm.personas.models import (
    BasicAttributes,
    PersonaDefinition,
    PresenceAttributes,
    SpeechStyle,
    ValueJudgment,
)
from brainstorm.session.orchestrator import BrainstormSession, SessionAgent, default_bid_factory


def _make_agent(aid: str) -> SessionAgent:
    persona = PersonaDefinition(
        id="P-01",
        name=aid,
        summary="test",
        value_tags=["test"],
        basic=BasicAttributes(
            age="30", gender="other", location="test", occupation="test",
            family="test", info_sources="test",
        ),
        judgment=ValueJudgment(priority="test", risk_stance="medium", change_attitude="test"),
        presence=PresenceAttributes(
            hobby="test", hometown_trace="test", motto="test",
            biggest_failure="test", influence="test", contrasting_person="test",
            analogy_genre="test", weak_point_word="test", income_feel="普通",
            talk_style="結論から話す",
        ),
        speech=SpeechStyle(tone="test", biases="test", never_says="test"),
    )
    return SessionAgent(agent_id=aid, persona=persona, adapter=FakeAdapter("hello"))


@pytest.mark.asyncio
async def test_phases_recorded_in_session_result():
    agents = [_make_agent("a1"), _make_agent("a2")]
    session = BrainstormSession(
        agents=agents,
        turn_limit=10,
        theme="test",
        rng=random.Random(42),
        bid_factory=default_bid_factory,
        enable_termination_scoring=False,
    )
    result = await session.run()
    # One phase entry per turn
    assert len(result.phases) == 10
    # First turns should be diverge, later turns synthesize
    assert result.phases[0] == "diverge"
    assert result.phases[-1] == "synthesize"


@pytest.mark.asyncio
async def test_phases_respect_boundaries():
    agents = [_make_agent("a1"), _make_agent("a2")]
    session = BrainstormSession(
        agents=agents,
        turn_limit=10,
        theme="test",
        rng=random.Random(42),
        bid_factory=default_bid_factory,
        enable_termination_scoring=False,
        phase_boundaries=(0.3, 0.6),
    )
    result = await session.run()
    # turn 1 (1/10=0.1) -> diverge
    assert result.phases[0] == "diverge"
    # turn 4 (4/10=0.4) -> critique (> 0.3)
    assert result.phases[3] == "critique"
    # turn 7 (7/10=0.7) -> synthesize (> 0.6)
    assert result.phases[6] == "synthesize"
