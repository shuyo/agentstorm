import random

import pytest

from brainstorm.facilitator import Bid, RecentTurn, select_next_speaker


def _bid(agent_id, summary, want_to_speak, want_to_pivot, stance):
    return Bid(agent_id=agent_id, summary=summary, want_to_speak=want_to_speak, want_to_pivot=want_to_pivot, stance=stance)


# --- Step 1: convergence alert ----------------------------------------------

def test_three_consecutive_agree_triggers_pivot_now_for_highest_want_to_pivot():
    bids = [
        _bid("agentA", "もっと深掘りしたい", 0.5, 0.2, "extend"),
        _bid("agentB", "別の切り口がある", 0.4, 0.9, "extend"),
        _bid("agentC", "ちょっと様子見", 0.3, 0.5, "agree"),
        _bid("agentD", "賛成だが補足したい", 0.2, 0.3, "agree"),
    ]
    # Last 3 turns are all stance=agree, by 3 different agents (isolates the
    # "3 consecutive agree" trigger from the "same agent twice" trigger).
    recent_turns = [
        RecentTurn(agent_id="agentX", stance="extend"),
        RecentTurn(agent_id="agentB", stance="agree"),
        RecentTurn(agent_id="agentC", stance="agree"),
        RecentTurn(agent_id="agentD", stance="agree"),
    ]

    decision = select_next_speaker(bids, recent_turns, rng=random.Random(0))

    assert decision.directive == "pivot_now"
    assert decision.next_speaker == "agentB"  # highest want_to_pivot == 0.9
    assert "agree" in decision.reason


def test_no_wildcard_in_last_five_turns_triggers_pivot_now():
    bids = [
        _bid("agentA", "新しい論点を出したい", 0.5, 0.4, "extend"),
        _bid("agentB", "突飛な案を出せそう", 0.3, 0.95, "wildcard"),
    ]
    recent_turns = [
        RecentTurn(agent_id="agentA", stance="extend"),
        RecentTurn(agent_id="agentB", stance="question"),
        RecentTurn(agent_id="agentA", stance="extend"),
        RecentTurn(agent_id="agentB", stance="agree"),
        RecentTurn(agent_id="agentA", stance="extend"),
    ]

    decision = select_next_speaker(bids, recent_turns, rng=random.Random(0))

    assert decision.directive == "pivot_now"
    assert decision.next_speaker == "agentB"
    assert "wildcard" in decision.reason


def test_same_agent_twice_in_a_row_triggers_pivot_now():
    bids = [
        _bid("agentA", "続きを話したい", 0.6, 0.2, "extend"),
        _bid("agentB", "話題を変えたい", 0.4, 0.85, "question"),
    ]
    recent_turns = [
        RecentTurn(agent_id="agentB", stance="question"),
        RecentTurn(agent_id="agentA", stance="extend"),
        RecentTurn(agent_id="agentA", stance="extend"),
    ]

    decision = select_next_speaker(bids, recent_turns, rng=random.Random(0))

    assert decision.directive == "pivot_now"
    assert decision.next_speaker == "agentB"
    assert "consecutive" in decision.reason


def test_convergence_pivot_excludes_the_repeat_offender_even_if_their_want_to_pivot_is_highest():
    # Regression test: agentA is the one who spoke twice in a row (triggering
    # the alert) AND has the highest want_to_pivot. A naive "max by
    # want_to_pivot over all bids" would re-pick agentA -- producing the
    # absurd "agrees/disagrees with themselves" pattern seen in a live run.
    # The facilitator must instead pick the highest want_to_pivot among the
    # OTHER bidders so the conversation actually changes hands.
    bids = [
        _bid("agentA", "もっと話したい", 0.9, 0.95, "extend"),  # repeat offender, highest want_to_pivot
        _bid("agentB", "話題を変えたい", 0.3, 0.40, "question"),
        _bid("agentC", "別の案がある", 0.2, 0.60, "wildcard"),
    ]
    recent_turns = [
        RecentTurn(agent_id="agentB", stance="question"),
        RecentTurn(agent_id="agentA", stance="extend"),
        RecentTurn(agent_id="agentA", stance="extend"),
    ]

    decision = select_next_speaker(bids, recent_turns, rng=random.Random(0))

    assert decision.directive == "pivot_now"
    assert decision.next_speaker == "agentC"  # highest want_to_pivot among non-offenders (0.60 > 0.40)
    assert decision.next_speaker != "agentA"
    assert "consecutive" in decision.reason


def test_convergence_pivot_falls_back_to_full_pool_for_a_single_agent_session():
    # Edge case: only one agent exists, so excluding "the last speaker" would
    # leave no candidates -- must fall back to the full bid list rather than
    # raising or returning an invalid decision.
    bids = [_bid("agentA", "独り言です", 0.5, 0.7, "agree")]
    recent_turns = [
        RecentTurn(agent_id="agentA", stance="agree"),
        RecentTurn(agent_id="agentA", stance="agree"),
        RecentTurn(agent_id="agentA", stance="agree"),
    ]

    decision = select_next_speaker(bids, recent_turns, rng=random.Random(0))

    assert decision.directive == "pivot_now"
    assert decision.next_speaker == "agentA"


# --- Step 0: criticism saturation -------------------------------------------

def test_criticism_saturation_pivots_to_constructive_voice():
    # Last 3 turns are all disagree/question (critics monopolising). The
    # facilitator must pivot to a constructive (extend/agree/wildcard) bidder.
    bids = [
        _bid("critic1", "まだ批判したい", 0.95, 0.2, "disagree"),
        _bid("critic2", "疑問がある", 0.90, 0.2, "question"),
        _bid("builder", "新しい案がある", 0.40, 0.3, "extend"),
    ]
    recent_turns = [
        RecentTurn(agent_id="critic1", stance="disagree"),
        RecentTurn(agent_id="critic2", stance="question"),
        RecentTurn(agent_id="critic1", stance="disagree"),
    ]

    decision = select_next_speaker(bids, recent_turns, rng=random.Random(0))

    assert decision.directive == "pivot_now"
    assert decision.next_speaker == "builder"  # despite lowest want_to_speak
    assert "criticism saturation" in decision.reason


def test_criticism_saturation_picks_highest_want_to_speak_among_builders():
    bids = [
        _bid("critic1", "批判", 0.99, 0.1, "disagree"),
        _bid("builderA", "案A", 0.30, 0.1, "extend"),
        _bid("builderB", "案B", 0.55, 0.1, "agree"),
        _bid("builderC", "突飛な案", 0.45, 0.1, "wildcard"),
    ]
    recent_turns = [
        RecentTurn(agent_id="critic1", stance="question"),
        RecentTurn(agent_id="critic1", stance="disagree"),
        RecentTurn(agent_id="critic1", stance="question"),
    ]

    decision = select_next_speaker(bids, recent_turns, rng=random.Random(0))

    assert decision.next_speaker == "builderB"  # highest want_to_speak (0.55) among builders


def test_criticism_saturation_falls_through_when_no_constructive_bidder():
    # All bidders are critics -> can't pivot to a builder -> fall through to
    # the normal convergence/scoring logic instead of crashing.
    bids = [
        _bid("critic1", "批判", 0.90, 0.2, "disagree"),
        _bid("critic2", "疑問", 0.80, 0.7, "question"),
    ]
    recent_turns = [
        RecentTurn(agent_id="critic1", stance="disagree"),
        RecentTurn(agent_id="critic2", stance="question"),
        RecentTurn(agent_id="critic1", stance="disagree"),
    ]

    decision = select_next_speaker(bids, recent_turns, rng=random.Random(0))

    # Not the criticism-saturation pivot (no builder available)
    assert "criticism saturation" not in decision.reason


def test_criticism_saturation_excludes_last_speaker_from_builders():
    # The constructive pivot must not re-pick whoever just spoke.
    bids = [
        _bid("agentA", "案を続ける", 0.90, 0.1, "extend"),  # spoke last -> excluded
        _bid("agentB", "別の案", 0.40, 0.1, "agree"),
    ]
    recent_turns = [
        RecentTurn(agent_id="agentB", stance="disagree"),
        RecentTurn(agent_id="agentB", stance="question"),
        RecentTurn(agent_id="agentA", stance="disagree"),
    ]

    decision = select_next_speaker(bids, recent_turns, rng=random.Random(0))

    assert decision.next_speaker == "agentB"
    assert "criticism saturation" in decision.reason


# --- Step 3: hard no-back-to-back guard -------------------------------------

def test_normal_scoring_excludes_last_speaker_even_with_highest_score():
    # agentA just spoke and has a saturated want_to_speak (1.0). Even though
    # 1.0 * 1.0 would beat the others' scores, the hard no-back-to-back guard
    # must exclude agentA from the pool so a different voice is chosen.
    bids = [
        _bid("agentA", "もっと話す", 1.0, 0.1, "disagree"),  # spoke last turn
        _bid("agentB", "私の番", 0.50, 0.1, "extend"),
        _bid("agentC", "私も", 0.40, 0.1, "agree"),
    ]
    recent_turns = [
        RecentTurn(agent_id="agentC", stance="extend"),
        RecentTurn(agent_id="agentA", stance="disagree"),
    ]

    decision = select_next_speaker(bids, recent_turns, rng=random.Random(7))

    assert decision.next_speaker != "agentA"
    assert decision.next_speaker == "agentB"  # 0.50*1.3 > 0.40*1.3


# --- Step 2: minority protection (seeded, deterministic) --------------------

def _minority_protection_setup():
    bids = [
        _bid("agentA", "違う視点があります", 0.10, 0.3, "disagree"),
        _bid("agentB", "全く新しい切り口を", 0.10, 0.4, "wildcard"),
        _bid("agentC", "賛成の立場で続けたい", 0.90, 0.2, "agree"),
    ]
    # No Step-1 trigger: <3 turns of agree, <5 turns total, last two agents differ.
    recent_turns = [
        RecentTurn(agent_id="agentC", stance="question"),
        RecentTurn(agent_id="agentA", stance="extend"),
    ]
    return bids, recent_turns


def test_minority_protection_fires_when_random_draw_is_below_threshold():
    bids, recent_turns = _minority_protection_setup()
    # random.Random(1).random() == 0.1343... < 0.20 -> minority protection fires;
    # the subsequent rng.choice(["agentA", "agentB"]) deterministically picks "agentA".
    seeded_rng = random.Random(1)

    decision = select_next_speaker(bids, recent_turns, rng=seeded_rng)

    assert decision.next_speaker == "agentA"
    assert decision.next_speaker != "agentC"  # NOT the highest want_to_speak
    assert "minority protection" in decision.reason


def test_minority_protection_does_not_fire_when_random_draw_is_at_or_above_threshold():
    bids, recent_turns = _minority_protection_setup()
    # random.Random(0).random() == 0.8444... >= 0.20 -> falls through to Step 3,
    # where agentC (want_to_speak=0.90, did not speak last turn -> bonus 1.3) wins.
    seeded_rng = random.Random(0)

    decision = select_next_speaker(bids, recent_turns, rng=seeded_rng)

    assert decision.next_speaker == "agentC"
    assert "minority protection" not in decision.reason
    assert "normal scoring" in decision.reason


# --- Step 3: normal scoring (want_to_speak * recency bonus) -----------------

def test_normal_scoring_picks_highest_want_to_speak_times_recency_bonus():
    bids = [
        _bid("agentA", "まだ続けたい", 0.5, 0.1, "extend"),
        _bid("agentB", "質問があります", 0.6, 0.2, "question"),
        _bid("agentC", "補足したい", 0.4, 0.1, "extend"),
    ]
    # No minority bidders at all -> Step 2 cannot fire regardless of RNG draw.
    # Last speaker was "agentA" -> agentA gets bonus 1.0, others get 1.3.
    # Expected scores: A=0.5*1.0=0.50, B=0.6*1.3=0.78, C=0.4*1.3=0.52 -> winner B
    recent_turns = [
        RecentTurn(agent_id="agentC", stance="question"),
        RecentTurn(agent_id="agentA", stance="extend"),
    ]

    decision = select_next_speaker(bids, recent_turns, rng=random.Random(12345))

    assert decision.directive == "free"
    assert decision.next_speaker == "agentB"
    assert "normal scoring" in decision.reason


def test_normal_scoring_recency_bonus_can_overturn_raw_want_to_speak_ranking():
    bids = [
        _bid("agentA", "もう少し話したい", 0.70, 0.1, "extend"),  # spoke last turn -> *1.0 = 0.70
        _bid("agentB", "私も話したい", 0.60, 0.1, "extend"),       # didn't -> *1.3 = 0.78
    ]
    recent_turns = [RecentTurn(agent_id="agentA", stance="extend")]

    decision = select_next_speaker(bids, recent_turns, rng=random.Random(999))

    assert decision.next_speaker == "agentB"


def test_windowed_recency_damps_agent_who_spoke_two_turns_ago():
    # agentA spoke 2 turns ago (not last) -> windowed 1.1 bonus, not 1.3.
    # 3 agents so the hard no-back-to-back guard (which excludes last speaker B)
    # still leaves a real choice between A (windowed) and C (fresh). Despite a
    # higher raw want_to_speak, A loses to C: A=0.70*1.1=0.77 < C=0.60*1.3=0.78.
    bids = [
        _bid("agentA", "また私が", 0.70, 0.1, "extend"),
        _bid("agentB", "直前に話した", 0.50, 0.1, "extend"),
        _bid("agentC", "私はしばらく話してない", 0.60, 0.1, "extend"),
    ]
    # last turn = agentB (excluded), 2-turns-ago = agentA (windowed)
    recent_turns = [
        RecentTurn(agent_id="agentA", stance="extend"),
        RecentTurn(agent_id="agentB", stance="extend"),
    ]

    decision = select_next_speaker(bids, recent_turns, rng=random.Random(0))

    assert decision.next_speaker == "agentC"  # fresh voice beats the windowed repeat offender


def test_agent_absent_from_last_two_turns_gets_full_bonus():
    # agentC spoke neither of the last 2 turns -> full 1.3 bonus, beating a
    # higher raw want_to_speak from agentA who spoke 2 turns ago (1.1).
    bids = [
        _bid("agentA", "また私", 0.80, 0.1, "extend"),  # 2-turns-ago -> 0.80*1.1 = 0.88
        _bid("agentC", "久しぶり", 0.70, 0.1, "extend"),  # absent -> 0.70*1.3 = 0.91
    ]
    recent_turns = [
        RecentTurn(agent_id="agentA", stance="extend"),
        RecentTurn(agent_id="agentB", stance="extend"),
    ]

    decision = select_next_speaker(bids, recent_turns, rng=random.Random(0))

    assert decision.next_speaker == "agentC"


def test_select_next_speaker_requires_at_least_one_bid():
    with pytest.raises(ValueError):
        select_next_speaker([], [], rng=random.Random(0))
