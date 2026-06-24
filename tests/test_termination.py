"""Tests for F9: termination scoring and closing sequence."""
import random

import pytest

from brainstorm.facilitator import Bid, RecentTurn
from brainstorm.llm import FakeAdapter
from brainstorm.personas import load_presets
from brainstorm.session import (
    BrainstormSession,
    SessionAgent,
    SessionResult,
    TerminationScore,
    Turn,
    compute_termination_score,
    default_bid_factory,
)
from brainstorm.session.termination import (
    ENERGY_DECAY_SCORE,
    GOAL_ACHIEVED_SCORE,
    IDEA_EXHAUSTION_SCORE,
    NATURAL_CLOSURE_SCORE,
    TERMINATION_THRESHOLD,
    WATCH_MAX_TURNS,
    WATCH_THRESHOLD,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _turn(turn_id: int, text: str, agent_id: str = "A") -> Turn:
    return Turn(turn_id=turn_id, agent_id=agent_id, original_text=text, token_count_original=len(text))


def _rt(stance: str, summary: str = "") -> RecentTurn:
    return RecentTurn(agent_id="A", stance=stance, bid_summary=summary)


# ---------------------------------------------------------------------------
# Unit tests: individual sub-scores
# ---------------------------------------------------------------------------

def test_idea_exhaustion_triggers_when_last_3_summaries_match():
    recent = [_rt("extend", "同じ意見"), _rt("extend", "同じ意見"), _rt("extend", "同じ意見")]
    score = compute_termination_score([_turn(i, "x") for i in range(1, 4)], recent, 10, 3)
    assert score.idea_exhaustion == IDEA_EXHAUSTION_SCORE


def test_idea_exhaustion_requires_at_least_2_matching():
    recent = [_rt("extend", "A"), _rt("extend", "B"), _rt("extend", "A")]
    score = compute_termination_score([_turn(i, "x") for i in range(1, 4)], recent, 10, 3)
    assert score.idea_exhaustion == IDEA_EXHAUSTION_SCORE  # "A" appears twice


def test_idea_exhaustion_does_not_trigger_on_all_different_summaries():
    recent = [_rt("extend", "X"), _rt("extend", "Y"), _rt("extend", "Z")]
    score = compute_termination_score([_turn(i, "x") for i in range(1, 4)], recent, 10, 3)
    assert score.idea_exhaustion == 0.0


def test_idea_exhaustion_does_not_trigger_on_empty_summaries():
    # default_bid_factory uses "turnNでの所感" which is always different -- not identical
    recent = [_rt("extend", ""), _rt("extend", ""), _rt("extend", "")]
    score = compute_termination_score([_turn(i, "x") for i in range(1, 4)], recent, 10, 3)
    assert score.idea_exhaustion == 0.0


def test_natural_closure_triggers_on_five_extend_stances_no_wildcard_disagree():
    recent = [_rt("extend")] * 5
    score = compute_termination_score([_turn(i, "x") for i in range(1, 6)], recent, 10, 5)
    assert score.natural_closure == NATURAL_CLOSURE_SCORE


def test_natural_closure_requires_consecutive_extend_run_not_just_count():
    # M-6: extend interleaved with agree (count==3 but longest run==1) must NOT fire.
    recent = [_rt("extend"), _rt("agree"), _rt("extend"), _rt("agree"), _rt("extend")]
    score = compute_termination_score([_turn(i, "x") for i in range(1, 6)], recent, 10, 5)
    assert score.natural_closure == 0.0
    # A consecutive run of 3 extend (with non-divergent agree padding) DOES fire.
    recent2 = [_rt("agree"), _rt("agree"), _rt("extend"), _rt("extend"), _rt("extend")]
    score2 = compute_termination_score([_turn(i, "x") for i in range(1, 6)], recent2, 10, 5)
    assert score2.natural_closure == NATURAL_CLOSURE_SCORE


def test_natural_closure_does_not_trigger_with_agree_and_question_only():
    # agree/question are not wildcard/disagree, but extend < 3
    recent = [_rt("agree"), _rt("question"), _rt("agree"), _rt("question"), _rt("agree")]
    score = compute_termination_score([_turn(i, "x") for i in range(1, 6)], recent, 10, 5)
    assert score.natural_closure == 0.0  # extend count == 0, not >= 3


def test_natural_closure_does_not_trigger_when_wildcard_present():
    recent = [_rt("extend")] * 4 + [_rt("wildcard")]
    score = compute_termination_score([_turn(i, "x") for i in range(1, 6)], recent, 10, 5)
    assert score.natural_closure == 0.0


def test_natural_closure_requires_five_recent_turns():
    recent = [_rt("extend")] * 4  # one short
    score = compute_termination_score([_turn(i, "x") for i in range(1, 5)], recent, 10, 4)
    assert score.natural_closure == 0.0


def test_idea_exhaustion_primary_signal_from_turns_since_new_idea():
    """M-5: when eval/convergence is active, exhaustion = no new idea for a while."""
    recent = [_rt("extend", f"別の意見{i}") for i in range(3)]  # distinct summaries
    turns = [_turn(i, "x") for i in range(1, 4)]
    # A fresh idea appeared recently -> NOT exhausted (even though summaries differ).
    fresh = compute_termination_score(turns, recent, 10, 3, turns_since_new_idea=1)
    assert fresh.idea_exhaustion == 0.0
    # No new idea for >= _IDEA_EXHAUSTION_STALE_TURNS turns -> exhausted.
    stale = compute_termination_score(turns, recent, 10, 8, turns_since_new_idea=5)
    assert stale.idea_exhaustion == IDEA_EXHAUSTION_SCORE


def test_goal_achieved_primary_signal_from_featured_idea_stances():
    """L-10: when featured ideas exist, count IDEAS spanning >=2 stances, not stance labels."""
    recent = [_rt("agree")]
    turns = [_turn(i, "x") for i in range(1, 9)]
    # 3 featured ideas spanning 2 stances, past 70% -> fires.
    hit = compute_termination_score(turns, recent, 10, 8, featured_stances=["extend", "wildcard", "extend"])
    assert hit.goal_achieved == GOAL_ACHIEVED_SCORE
    # Enough ideas but only ONE distinct stance -> no fire.
    one = compute_termination_score(turns, recent, 10, 8, featured_stances=["extend", "extend", "extend"])
    assert one.goal_achieved == 0.0
    # Two stances but too few ideas -> no fire.
    few = compute_termination_score(turns, recent, 10, 8, featured_stances=["extend", "wildcard"])
    assert few.goal_achieved == 0.0


def test_goal_achieved_fallback_counts_ideas_across_two_stances():
    """L-10 fallback (no eval data): >=3 ideas spanning >=2 distinct stances."""
    turns = [_turn(i, "x") for i in range(1, 9)]
    spread = compute_termination_score(turns, [_rt("agree"), _rt("extend"), _rt("agree"), _rt("extend")], 10, 8)
    assert spread.goal_achieved == GOAL_ACHIEVED_SCORE
    single = compute_termination_score(turns, [_rt("agree")] * 4, 10, 8)
    assert single.goal_achieved == 0.0


def test_energy_decay_triggers_when_recent_turns_much_shorter():
    long_text = "あ" * 100
    short_text = "x"
    turns = [_turn(i, long_text) for i in range(1, 5)] + [_turn(i, short_text) for i in range(5, 8)]
    recent = [_rt("extend")] * 7
    score = compute_termination_score(turns, recent, 10, 7)
    assert score.energy_decay == ENERGY_DECAY_SCORE


def test_energy_decay_does_not_trigger_when_uniform_length():
    turns = [_turn(i, "均一な長さです") for i in range(1, 7)]
    recent = [_rt("extend")] * 6
    score = compute_termination_score(turns, recent, 10, 6)
    assert score.energy_decay == 0.0


def test_energy_decay_requires_at_least_3_turns():
    turns = [_turn(1, "x"), _turn(2, "x")]
    recent = [_rt("extend")] * 2
    score = compute_termination_score(turns, recent, 10, 2)
    assert score.energy_decay == 0.0


def test_goal_achieved_triggers_past_70pct_with_diverse_stances():
    # turn_limit=10, turn_index=8 (> 10*0.7=7), 3 distinct stances
    recent = [_rt("agree"), _rt("disagree"), _rt("extend"), _rt("question"), _rt("extend")]
    turns = [_turn(i, "x") for i in range(1, 9)]
    score = compute_termination_score(turns, recent, 10, 8)
    assert score.goal_achieved == GOAL_ACHIEVED_SCORE


def test_goal_achieved_does_not_trigger_before_70pct():
    recent = [_rt("agree"), _rt("disagree"), _rt("extend")]
    turns = [_turn(i, "x") for i in range(1, 7)]
    score = compute_termination_score(turns, recent, 10, 6)  # 6 <= 10*0.7
    assert score.goal_achieved == 0.0


def test_goal_achieved_does_not_trigger_without_enough_distinct_stances():
    recent = [_rt("extend")] * 8  # only 1 distinct stance
    turns = [_turn(i, "x") for i in range(1, 9)]
    score = compute_termination_score(turns, recent, 10, 8)
    assert score.goal_achieved == 0.0


def test_total_score_is_sum_of_all_active_sub_scores():
    # Engineer natural_closure + idea_exhaustion = 0.3 + 0.3 = 0.6
    recent = [_rt("extend", "同じ意見")] * 5
    turns = [_turn(i, "x") for i in range(1, 6)]
    score = compute_termination_score(turns, recent, 10, 5)
    assert score.natural_closure == NATURAL_CLOSURE_SCORE
    assert score.idea_exhaustion == IDEA_EXHAUSTION_SCORE
    assert score.total == pytest.approx(0.6)


def test_dominant_reason_returns_highest_contributing_sub_score():
    score = TerminationScore(idea_exhaustion=0.3, goal_achieved=0.4)
    assert score.dominant_reason == "goal_achieved"

    score2 = TerminationScore(idea_exhaustion=0.3, natural_closure=0.3)
    assert score2.dominant_reason in ("idea_exhaustion", "natural_closure")


def test_zero_score_on_fresh_session():
    score = compute_termination_score([], [], 10, 1)
    assert score.total == 0.0


# ---------------------------------------------------------------------------
# Integration: session terminates by score and runs closing sequence
# ---------------------------------------------------------------------------

async def _extend_bid_factory(agent, turn_index, turns, theme, rng):
    """Always returns 'extend' + a fixed summary -> triggers natural_closure + idea_exhaustion."""
    return Bid(
        agent_id=agent.agent_id,
        summary="話が収束している",   # <=30 chars, same every turn -> idea_exhaustion
        want_to_speak=0.8,
        want_to_pivot=0.1,
        stance="extend",             # all extend -> natural_closure after 5 turns
    )


async def test_session_terminates_by_score_before_turn_limit():
    """With all-extend stances and identical bid summaries, score reaches 0.6 at turn 5
    (natural_closure=0.3 + idea_exhaustion=0.3).  The session should stop before
    turn_limit=20 and populate closing_turns."""
    presets = load_presets()[:2]
    agents = [
        SessionAgent(agent_id=f"agent-{p.id}", persona=p, adapter=FakeAdapter(canned_text=p.name + "の発言です。"))
        for p in presets
    ]
    session = BrainstormSession(
        agents=agents,
        turn_limit=20,
        theme="テスト",
        rng=random.Random(0),
        bid_factory=_extend_bid_factory,
        enable_termination_scoring=True,
    )
    result = await session.run()

    # Should have terminated well before turn 20
    assert len(result.turns) < 20
    # Termination reason is one of the score-based ones
    assert result.termination_reason in ("natural_closure", "idea_exhaustion", "goal_achieved", "energy_decay")
    # Closing sequence ran
    assert result.facilitator_closing is not None
    assert len(result.closing_turns) > 0
    # Step 2a + Step 2b: 2 turns per agent = 4 closing turns (2 agents × 2 steps)
    assert len(result.closing_turns) == 2 * len(agents)
    # Each closing turn has a valid agent_id and text
    agent_ids = {a.agent_id for a in agents}
    for ct in result.closing_turns:
        assert ct.agent_id in agent_ids
        assert ct.original_text


async def test_session_closing_turns_have_sequential_turn_ids():
    """Closing turn IDs continue sequentially after the last main turn."""
    presets = load_presets()[:2]
    agents = [
        SessionAgent(agent_id=f"agent-{p.id}", persona=p, adapter=FakeAdapter(canned_text="発言"))
        for p in presets
    ]
    session = BrainstormSession(
        agents=agents, turn_limit=20, theme="テスト", rng=random.Random(0),
        bid_factory=_extend_bid_factory, enable_termination_scoring=True,
    )
    result = await session.run()

    assert result.closing_turns
    main_count = len(result.turns)
    for i, ct in enumerate(result.closing_turns):
        assert ct.turn_id == main_count + 1 + i


async def test_session_suggested_next_theme_is_populated():
    presets = load_presets()[:2]
    agents = [
        SessionAgent(agent_id=f"agent-{p.id}", persona=p, adapter=FakeAdapter(canned_text="次のテーマ案"))
        for p in presets
    ]
    session = BrainstormSession(
        agents=agents, turn_limit=20, theme="テスト", rng=random.Random(0),
        bid_factory=_extend_bid_factory, enable_termination_scoring=True,
    )
    result = await session.run()

    assert result.suggested_next_theme is not None
    assert len(result.suggested_next_theme) > 0


async def test_session_no_closing_when_turn_limit_reached():
    """turn_limit termination should NOT trigger the closing sequence."""
    presets = load_presets()[:2]
    agents = [
        SessionAgent(agent_id=f"agent-{p.id}", persona=p, adapter=FakeAdapter(canned_text="発言"))
        for p in presets
    ]
    session = BrainstormSession(
        agents=agents, turn_limit=3, theme="テスト", rng=random.Random(0),
        bid_factory=default_bid_factory, enable_termination_scoring=False,
    )
    result = await session.run()

    assert result.termination_reason == "turn_limit"
    assert result.closing_turns == []
    assert result.facilitator_closing is None
    assert result.suggested_next_theme is None


async def test_watch_zone_delays_termination_by_up_to_watch_max_turns():
    """A score just below TERMINATION_THRESHOLD (0.4..0.6) should wait
    WATCH_MAX_TURNS consecutive turns before triggering termination.
    We verify this by checking that the session runs more turns than the point
    where scoring first entered the watch zone."""
    # goal_achieved alone = 0.4 (just in the watch zone).
    # Use diverse stances so goal_achieved fires, but not other sub-scores.
    call_count = {"n": 0}
    # Seed 3+ distinct stances in the first turns (so goal_achieved's distinctness
    # condition is met), then SETTLE to a non-divergent stance ('agree') so the
    # divergence guard doesn't suppress goal_achieved in the late turns. (A session
    # still asking questions/disagreeing has no sense of closure -- by design.)
    seed_stances = ["agree", "disagree", "extend", "question", "wildcard"]

    async def _diverse_bid_factory(agent, turn_index, turns, theme, rng):
        call_count["n"] += 1
        stance = seed_stances[turn_index % len(seed_stances)] if turn_index <= 10 else "agree"
        return Bid(
            agent_id=agent.agent_id,
            summary=f"turn{turn_index}の意見",  # always different -> no idea_exhaustion
            want_to_speak=0.8,
            want_to_pivot=0.1,
            stance=stance,
        )

    presets = load_presets()[:2]
    agents = [
        SessionAgent(agent_id=f"agent-{p.id}", persona=p,
                     adapter=FakeAdapter(canned_text="均一な長さの発言テキスト"))
        for p in presets
    ]
    # turn_limit=20, 70% = 14 turns.  From turn 15, goal_achieved (+0.4) enters
    # watch zone.  Should terminate after watch_max_turns=2 more turns.
    session = BrainstormSession(
        agents=agents, turn_limit=20, theme="テスト", rng=random.Random(0),
        bid_factory=_diverse_bid_factory, enable_termination_scoring=True,
    )
    result = await session.run()

    # Must NOT have terminated at exactly turn 15 (first watch entry);
    # must have waited at least WATCH_MAX_TURNS more.
    first_watch_turn = int(20 * 0.7) + 1  # turn 15
    assert len(result.turns) >= first_watch_turn + WATCH_MAX_TURNS - 1
    assert result.termination_reason == "goal_achieved"
