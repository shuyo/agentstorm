"""Facilitator next-speaker selection, per design doc section 5-3.

Each turn the facilitator evaluates, in strict priority order:

  Step 0 -- criticism saturation (highest priority): if the last 3 turns are
            ALL stance in {'disagree', 'question'}, the discussion has collapsed
            into pure critique (typically a critic persona monopolising the
            critique phase and repeating the same concern). Pivot to a
            constructive bidder (stance in {'extend', 'agree', 'wildcard'}) to
            get ideas flowing again. Set directive=pivot_now.
  Step 1 -- convergence alert: if the recent history shows stagnation,
            force-pick the bidder with the highest want_to_pivot and set
            directive=pivot_now. Triggers (any one is enough):
              * the same stance == 'agree' for the last 3 turns
              * no stance == 'wildcard' in the last 5 turns
              * the same agent spoke for the last 2 turns in a row
  Step 2 -- minority protection: if any bidder has stance in
            {'disagree', 'wildcard'}, there is a 20% chance (via the supplied
            RNG) one of them is picked even if want_to_speak is low.
  Step 3 -- normal scoring: among bidders OTHER than the immediately-previous
            speaker (when alternatives exist -- a hard no-back-to-back guard),
            pick the one maximizing want_to_speak * recency_bonus, where
            recency_bonus is 1.3 for an agent who did not speak in the
            immediately preceding turn, else 1.0 ("直近未発言ボーナス").

All randomness is injected via a `random.Random` so the outcome is
deterministic and reproducible in tests.
"""
from __future__ import annotations

import random

from brainstorm.facilitator.models import FacilitatorDecision, RecentTurn

MINORITY_STANCES = ("disagree", "wildcard")
MINORITY_PROTECTION_PROBABILITY = 0.20
RECENCY_BONUS = 1.3
NO_RECENCY_BONUS = 1.0
# Graduated recency: an agent who spoke 2 turns ago (but not the immediately
# previous turn) gets a reduced bonus. Without this, a high-want_to_speak agent
# can monopolise every *other* turn (the A,B,A,C,A pattern) since the hard
# no-back-to-back guard only blocks A,A. Damping the 2-turns-ago slot spreads
# participation more evenly across the table.
WINDOW_RECENCY_BONUS = 1.1
# Stances that count as "criticism" for the saturation guard, and the
# "constructive" stances we pivot toward when criticism has saturated.
CRITICISM_STANCES = ("disagree", "question")
CONSTRUCTIVE_STANCES = ("extend", "agree", "wildcard")


def _criticism_saturated(recent_turns: list[RecentTurn]) -> bool:
    """True when the last 3 turns are all pure-critique stances."""
    return len(recent_turns) >= 3 and all(
        t.stance in CRITICISM_STANCES for t in recent_turns[-3:]
    )


def _convergence_reason(recent_turns: list[RecentTurn]) -> str | None:
    if len(recent_turns) >= 3 and all(t.stance == "agree" for t in recent_turns[-3:]):
        return "same stance=agree for 3 consecutive turns"
    if len(recent_turns) >= 5 and all(t.stance != "wildcard" for t in recent_turns[-5:]):
        return "no wildcard stance in the last 5 turns"
    if len(recent_turns) >= 2 and recent_turns[-1].agent_id == recent_turns[-2].agent_id:
        return "same agent spoke for 2 consecutive turns"
    return None


def _recency_bonus(agent_id: str, recent_turns: list[RecentTurn]) -> float:
    if recent_turns and recent_turns[-1].agent_id == agent_id:
        return NO_RECENCY_BONUS
    if len(recent_turns) >= 2 and recent_turns[-2].agent_id == agent_id:
        return WINDOW_RECENCY_BONUS  # spoke 2 turns ago -> mild damping
    return RECENCY_BONUS


def select_next_speaker(bids, recent_turns, rng: random.Random | None = None) -> FacilitatorDecision:
    """Select the next speaker following the Step1 -> Step2 -> Step3 priority order.

    `bids`: non-empty list of Bid (or bid-like objects with the same fields).
    `recent_turns`: chronological list of RecentTurn (oldest first); may be empty.
    `rng`: injected random.Random for deterministic, reproducible decisions.
    """
    if not bids:
        raise ValueError("bids must not be empty")
    rng = rng if rng is not None else random.Random()

    # Step 0: criticism saturation (highest priority) -- the last 3 turns are
    # all disagree/question, so the room has collapsed into pure critique
    # (often a critic persona monopolising the critique phase). Pivot to a
    # constructive bidder so ideas start flowing again. Prefer the highest
    # want_to_speak among constructive-stance bidders; if none exist, fall
    # through to the normal convergence logic rather than forcing it.
    if _criticism_saturated(recent_turns):
        last_speaker = recent_turns[-1].agent_id
        builders = [
            b for b in bids
            if b.stance in CONSTRUCTIVE_STANCES and b.agent_id != last_speaker
        ]
        if builders:
            winner = max(builders, key=lambda b: b.want_to_speak)
            return FacilitatorDecision(
                next_speaker=winner.agent_id,
                directive="pivot_now",
                nudge="批判が続いたので前向きな一手を",
                reason="criticism saturation: last 3 turns were all disagree/question -> pivot to a constructive voice",
            )

    # Step 1: convergence alert (highest priority)
    reason = _convergence_reason(recent_turns)
    if reason is not None:
        # Exclude the most recent speaker from the pivot-winner pool: the whole
        # point of pivot_now is to break stagnation by bringing in a different
        # voice/direction -- re-picking whoever just spoke (especially the
        # "same agent twice in a row" offender) would defeat that purpose and
        # produce the absurd "agrees/disagrees with themselves" pattern. Falls
        # back to the full bid list if excluding would leave nothing (e.g. a
        # single-agent session).
        candidates = bids
        if recent_turns:
            last_speaker = recent_turns[-1].agent_id
            others = [b for b in bids if b.agent_id != last_speaker]
            if others:
                candidates = others
        winner = max(candidates, key=lambda b: b.want_to_pivot)
        return FacilitatorDecision(
            next_speaker=winner.agent_id,
            directive="pivot_now",
            nudge="話題を変えてみましょう",
            reason=f"convergence alert: {reason}",
        )

    # Step 2: minority protection
    minority_bidders = [b for b in bids if b.stance in MINORITY_STANCES]
    if minority_bidders and rng.random() < MINORITY_PROTECTION_PROBABILITY:
        chosen = rng.choice(minority_bidders)
        return FacilitatorDecision(
            next_speaker=chosen.agent_id,
            directive="free",
            nudge="気になる視点をぜひ聞かせてください",
            reason=f"minority protection: stance={chosen.stance} bidder protected despite low want_to_speak",
        )

    # Step 3: normal scoring (want_to_speak * recency bonus).
    # Hard no-back-to-back guard: exclude the immediately-previous speaker from
    # the candidate pool when other bidders exist. The recency *bonus* alone was
    # defeasible -- a bidder whose want_to_speak saturated at 1.0 (e.g. a critic
    # persona under critique-phase weighting) could still win two turns in a row
    # despite the 1.0 vs 1.3 penalty. Making it a hard exclusion guarantees a
    # change of voice. Falls back to the full pool for single-agent sessions.
    candidates = bids
    if recent_turns:
        last_speaker = recent_turns[-1].agent_id
        others = [b for b in bids if b.agent_id != last_speaker]
        if others:
            candidates = others
    winner = max(candidates, key=lambda b: b.want_to_speak * _recency_bonus(b.agent_id, recent_turns))
    return FacilitatorDecision(
        next_speaker=winner.agent_id,
        directive="free",
        nudge=None,
        reason="normal scoring: highest want_to_speak * recency-bonus(1.3 if did not speak last turn), excluding last speaker when alternatives exist",
    )
