"""F15 — Evaluation rounds (peer voting) tests."""
import json
import random

import pytest

from brainstorm.llm.adapters import FakeAdapter
from brainstorm.personas.models import (
    BasicAttributes,
    PersonaDefinition,
    PresenceAttributes,
    SpeechStyle,
    ValueJudgment,
)
from brainstorm.session.evaluation import _parse_vote, run_evaluation_round
from brainstorm.session.models import EvaluationVote, Turn
from brainstorm.session.orchestrator import BrainstormSession, SessionAgent, default_bid_factory


# ---------------------------------------------------------------------------
# _parse_vote
# ---------------------------------------------------------------------------

def test_parse_vote_valid():
    v = _parse_vote("a1", '{"best_turn_id": 3, "worst_turn_id": 1}')
    assert v.best_turn_id == 3
    assert v.worst_turn_id == 1


def test_parse_vote_nulls():
    v = _parse_vote("a1", '{"best_turn_id": null, "worst_turn_id": null}')
    assert v.best_turn_id is None
    assert v.worst_turn_id is None


def test_parse_vote_empty_string_abstains():
    v = _parse_vote("a1", "")
    assert v.best_turn_id is None
    assert v.worst_turn_id is None


def test_parse_vote_invalid_json_abstains():
    v = _parse_vote("a1", "not json at all")
    assert v.best_turn_id is None
    assert v.worst_turn_id is None


def test_parse_vote_same_best_and_worst_clears_worst():
    v = _parse_vote("a1", '{"best_turn_id": 2, "worst_turn_id": 2}')
    assert v.best_turn_id == 2
    assert v.worst_turn_id is None


def test_parse_vote_with_markdown_fence():
    raw = '```json\n{"best_turn_id": 5, "worst_turn_id": 2}\n```'
    v = _parse_vote("a1", raw)
    assert v.best_turn_id == 5
    assert v.worst_turn_id == 2


# ---------------------------------------------------------------------------
# run_evaluation_round
# ---------------------------------------------------------------------------

def _make_turn(turn_id: int, agent_id: str = "agent-a") -> Turn:
    return Turn(
        turn_id=turn_id,
        agent_id=agent_id,
        original_text=f"発言{turn_id}",
        token_count_original=10,
    )


def _make_persona(pid: str) -> PersonaDefinition:
    return PersonaDefinition(
        id=pid,
        name=f"Agent{pid}",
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


def _make_agent_with_vote(aid: str, pid: str, best: int | None, worst: int | None) -> SessionAgent:
    vote_json = json.dumps({"best_turn_id": best, "worst_turn_id": worst})
    return SessionAgent(
        agent_id=aid,
        persona=_make_persona(pid),
        adapter=FakeAdapter(vote_json),
    )


@pytest.mark.asyncio
async def test_run_evaluation_round_features_turn_with_two_votes():
    turns = [_make_turn(1, "agent-a"), _make_turn(2, "agent-b"), _make_turn(3, "agent-c")]
    # a2 and a3 both vote turn 2 as best (a2 is the speaker so that would be self-nom; use different agents)
    agents = {
        "voter1": _make_agent_with_vote("voter1", "P-01", best=2, worst=1),
        "voter2": _make_agent_with_vote("voter2", "P-02", best=2, worst=1),
        "voter3": _make_agent_with_vote("voter3", "P-03", best=3, worst=1),
    }
    result = await run_evaluation_round(agents, list(agents), turns, "theme", at_turn=3)
    assert 2 in result.featured_turn_ids


@pytest.mark.asyncio
async def test_run_evaluation_round_discards_turn_with_two_worst_votes():
    turns = [_make_turn(1, "agent-a"), _make_turn(2, "agent-b"), _make_turn(3, "agent-c")]
    agents = {
        "voter1": _make_agent_with_vote("voter1", "P-01", best=3, worst=1),
        "voter2": _make_agent_with_vote("voter2", "P-02", best=3, worst=1),
        "voter3": _make_agent_with_vote("voter3", "P-03", best=2, worst=3),
    }
    result = await run_evaluation_round(agents, list(agents), turns, "theme", at_turn=3)
    assert 1 in result.discarded_turn_ids


@pytest.mark.asyncio
async def test_run_evaluation_round_suppresses_self_nomination():
    # voter1 speaks turn 1; if they vote best=1, it should NOT be counted
    turns = [_make_turn(1, "voter1"), _make_turn(2, "voter2")]
    agents = {
        "voter1": _make_agent_with_vote("voter1", "P-01", best=1, worst=2),  # self-nom
        "voter2": _make_agent_with_vote("voter2", "P-02", best=1, worst=2),  # valid
    }
    result = await run_evaluation_round(agents, list(agents), turns, "theme", at_turn=2)
    # Only 1 valid best vote for turn 1 (voter2's), not enough to feature
    assert 1 not in result.featured_turn_ids


@pytest.mark.asyncio
async def test_run_evaluation_round_featured_not_also_discarded():
    turns = [_make_turn(1, "agent-a"), _make_turn(2, "agent-b"), _make_turn(3, "agent-c")]
    # turn 2 gets 2 best AND 2 worst votes (contradictory -- should stay featured, not discarded)
    agents = {
        "v1": _make_agent_with_vote("v1", "P-01", best=2, worst=2),
        "v2": _make_agent_with_vote("v2", "P-02", best=2, worst=2),
    }
    result = await run_evaluation_round(agents, list(agents), turns, "theme", at_turn=2)
    # best=worst clears worst in _parse_vote, so worst=None for both -> 0 worst votes
    # (no discard can happen since worst is cleared when equal to best)
    assert 2 not in result.discarded_turn_ids


# ---------------------------------------------------------------------------
# Integration: eval_interval in BrainstormSession
# ---------------------------------------------------------------------------

def _simple_agent(aid: str, pid: str, bid_response: str = "", utterance: str = "hello") -> SessionAgent:
    """Agent that returns bid_response (blank = use default_bid_factory) then utterance text."""
    persona = _make_persona(pid)
    adapter = FakeAdapter(utterance)
    return SessionAgent(agent_id=aid, persona=persona, adapter=adapter)


@pytest.mark.asyncio
async def test_eval_interval_zero_no_evaluation_rounds():
    agents = [_simple_agent("a1", "P-01"), _simple_agent("a2", "P-02")]
    session = BrainstormSession(
        agents=agents, turn_limit=6, theme="test",
        rng=random.Random(0),
        bid_factory=default_bid_factory,
        enable_termination_scoring=False,
        eval_interval=0,
    )
    result = await session.run()
    assert result.evaluation_rounds == []
    assert result.featured_turn_ids == []
    assert result.discarded_turn_ids == []


@pytest.mark.asyncio
async def test_eval_interval_runs_correct_number_of_rounds():
    """eval_interval=3 with turn_limit=9 should run 3 rounds (at turns 3, 6, 9)."""
    agents = [_simple_agent("a1", "P-01"), _simple_agent("a2", "P-02")]
    # Each agent returns vote JSON on every call via FakeAdapter
    vote_json = json.dumps({"best_turn_id": 1, "worst_turn_id": None})

    class VotingFakeAdapter(FakeAdapter):
        async def complete(self, messages, **kw):
            # utterance calls have 'directive=' in user content; vote calls don't
            user = next((m["content"] for m in messages if m["role"] == "user"), "")
            if "best_turn_id" in user:
                return vote_json
            return "発言"

    agents2 = [
        SessionAgent(agent_id="a1", persona=_make_persona("P-01"), adapter=VotingFakeAdapter("x")),
        SessionAgent(agent_id="a2", persona=_make_persona("P-02"), adapter=VotingFakeAdapter("x")),
    ]
    session = BrainstormSession(
        agents=agents2, turn_limit=9, theme="test",
        rng=random.Random(0),
        bid_factory=default_bid_factory,
        enable_termination_scoring=False,
        eval_interval=3,
    )
    result = await session.run()
    assert len(result.evaluation_rounds) == 3
    assert result.evaluation_rounds[0].at_turn == 3
    assert result.evaluation_rounds[1].at_turn == 6
    assert result.evaluation_rounds[2].at_turn == 9
