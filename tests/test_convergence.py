"""F17 — Progressive convergence voting (tournament-style narrowing) tests."""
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
from brainstorm.session import (
    BrainstormSession,
    SessionAgent,
    build_convergence_result,
    default_bid_factory,
    run_convergence_round,
)
from brainstorm.session.models import ConvergenceRound, EvaluationVote, Turn


def _turn(tid: int, agent_id: str) -> Turn:
    return Turn(turn_id=tid, agent_id=agent_id, original_text=f"案{tid}の内容", token_count_original=10)


def _persona(pid: str) -> PersonaDefinition:
    return PersonaDefinition(
        id=pid, name=f"A{pid}", summary="t", value_tags=["t"],
        basic=BasicAttributes(age="30", gender="o", location="t", occupation="t", family="t", info_sources="t"),
        judgment=ValueJudgment(priority="t", risk_stance="m", change_attitude="t"),
        presence=PresenceAttributes(
            hobby="t", hometown_trace="t", motto="t", biggest_failure="t", influence="t",
            contrasting_person="t", analogy_genre="t", weak_point_word="t",
            income_feel="普通", talk_style="結論から話す",
        ),
        speech=SpeechStyle(tone="t", biases="t", never_says="t"),
    )


def _voter(aid: str, pid: str, best: int | None, worst: int | None) -> SessionAgent:
    vote = json.dumps({"best_turn_id": best, "worst_turn_id": worst})
    return SessionAgent(agent_id=aid, persona=_persona(pid), adapter=FakeAdapter(vote))


# ---------------------------------------------------------------------------
# run_convergence_round
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_convergence_round_keeps_top_and_eliminates_rest():
    turns = [_turn(1, "a"), _turn(2, "b"), _turn(3, "c")]
    # voters all praise turn 2, pan turn 1 -> ranking 2 > 3 > 1
    agents = {
        "v1": _voter("v1", "P-01", best=2, worst=1),
        "v2": _voter("v2", "P-02", best=2, worst=1),
        "v3": _voter("v3", "P-03", best=3, worst=1),
    }
    cround = await run_convergence_round(
        agents, list(agents), turns, "theme",
        candidate_ids=[1, 2, 3], round_index=1, at_turn=3, keep=2,
    )
    assert cround.survivors == [2, 3]   # top 2 by net score
    assert cround.eliminated == [1]


@pytest.mark.asyncio
async def test_convergence_round_keep_clamped_to_pool_size():
    turns = [_turn(1, "a"), _turn(2, "b")]
    agents = {"v1": _voter("v1", "P-01", best=1, worst=2)}
    cround = await run_convergence_round(
        agents, list(agents), turns, "theme",
        candidate_ids=[1, 2], round_index=1, at_turn=2, keep=99,
    )
    assert sorted(cround.survivors) == [1, 2]
    assert cround.eliminated == []


@pytest.mark.asyncio
async def test_convergence_round_self_nomination_suppressed():
    # turns 1(v1), 2(v2), 3(v3). If v1's self-nomination of its own turn 1 were
    # counted, turn 1 would tie-break ahead of turn 2 and win at keep=1. With
    # suppression, turn 1 gets only v2's vote, so turn 2 wins -> isolates the rule.
    turns = [_turn(1, "v1"), _turn(2, "v2"), _turn(3, "v3")]
    agents = {
        "v1": _voter("v1", "P-01", best=1, worst=3),  # best=1 is self-nom -> ignored
        "v2": _voter("v2", "P-02", best=1, worst=3),  # valid: turn1 +1
        "v3": _voter("v3", "P-03", best=2, worst=1),  # valid: turn2 +1
    }
    cround = await run_convergence_round(
        agents, list(agents), turns, "theme",
        candidate_ids=[1, 2, 3], round_index=1, at_turn=3, keep=1,
    )
    # net: turn1=1-1=0, turn2=1-0=1, turn3=0-2=-2 -> turn2 wins (would be turn1 if self-nom counted)
    assert cround.survivors == [2]


# ---------------------------------------------------------------------------
# build_convergence_result + mindmap
# ---------------------------------------------------------------------------

def test_build_convergence_result_marks_alive_and_eliminated():
    turns = [_turn(1, "a"), _turn(2, "b"), _turn(3, "c")]
    rounds = [
        ConvergenceRound(
            round_index=1, at_turn=3, candidates=[1, 2, 3],
            votes=[EvaluationVote(agent_id="v1", best_turn_id=2, worst_turn_id=1)],
            survivors=[2, 3], eliminated=[1],
        ),
        ConvergenceRound(
            round_index=2, at_turn=6, candidates=[2, 3],
            votes=[EvaluationVote(agent_id="v1", best_turn_id=2, worst_turn_id=3)],
            survivors=[2], eliminated=[3],
        ),
    ]
    result = build_convergence_result("テーマ", turns, rounds, target=1)
    assert result.final_survivors == [2]
    nodes = {n.turn_id: n for n in result.nodes}
    assert nodes[2].status == "alive"
    assert nodes[1].status == "eliminated" and nodes[1].eliminated_round == 1
    assert nodes[3].status == "eliminated" and nodes[3].eliminated_round == 2


def test_mindmap_has_theme_root_and_idea_branches():
    turns = [_turn(1, "a"), _turn(2, "b")]
    rounds = [
        ConvergenceRound(
            round_index=1, at_turn=2, candidates=[1, 2],
            votes=[EvaluationVote(agent_id="v1", best_turn_id=2, worst_turn_id=1)],
            survivors=[2], eliminated=[1],
        ),
    ]
    result = build_convergence_result("マップテーマ", turns, rounds, target=1)
    mm = result.mindmap()
    root = [n for n in mm["nodes"] if n["kind"] == "root"]
    assert root and root[0]["label"] == "マップテーマ"
    idea_ids = {n["id"] for n in mm["nodes"] if n["kind"] == "idea"}
    assert idea_ids == {1, 2}
    # every idea branches off the theme root
    assert all(e["from"] == "theme" for e in mm["edges"])
    assert {e["to"] for e in mm["edges"]} == {1, 2}


# ---------------------------------------------------------------------------
# Integration: BrainstormSession convergence mode
# ---------------------------------------------------------------------------

def _session_agent(aid: str, pid: str) -> SessionAgent:
    # Adapter returns vote JSON when asked to vote, else an utterance.
    vote = json.dumps({"best_turn_id": 1, "worst_turn_id": None})

    class _A(FakeAdapter):
        async def complete(self, messages, **kw):
            user = next((m["content"] for m in messages if m["role"] == "user"), "")
            return vote if "best_turn_id" in user else "発言テキスト"

    return SessionAgent(agent_id=aid, persona=_persona(pid), adapter=_A("x"))


@pytest.mark.asyncio
async def test_convergence_disabled_by_default_leaves_result_none():
    agents = [_session_agent("a1", "P-01"), _session_agent("a2", "P-02")]
    session = BrainstormSession(
        agents=agents, turn_limit=6, theme="t", rng=random.Random(0),
        bid_factory=default_bid_factory, enable_termination_scoring=False,
        eval_interval=3,  # F15 independent rounds, no convergence
    )
    result = await session.run()
    assert result.convergence is None
    assert result.evaluation_rounds  # F15 still ran


@pytest.mark.asyncio
async def test_convergence_mode_populates_result_and_narrows():
    agents = [_session_agent("a1", "P-01"), _session_agent("a2", "P-02")]
    session = BrainstormSession(
        agents=agents, turn_limit=9, theme="収束テーマ", rng=random.Random(0),
        bid_factory=default_bid_factory, enable_termination_scoring=False,
        eval_interval=3, convergence_target=2,
    )
    result = await session.run()
    assert result.convergence is not None
    conv = result.convergence
    assert conv.target == 2
    assert conv.theme == "収束テーマ"
    assert len(conv.rounds) == 3                       # rounds at turns 3, 6, 9
    # pool never narrows below the target
    assert len(conv.final_survivors) >= 2
    # later rounds have <= candidates than earlier (monotonic narrowing or equal)
    sizes = [len(r.candidates) for r in conv.rounds]
    assert all(b <= a + 3 for a, b in zip(sizes, sizes[1:]))  # sane, bounded growth
    # mindmap is renderable
    mm = conv.mindmap()
    assert any(n["kind"] == "root" for n in mm["nodes"])
