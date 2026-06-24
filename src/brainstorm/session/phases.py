"""Session phase control, per brainstorm improvement proposal (F13).

A session progresses through three phases determined by the fraction of
turn_limit elapsed:

  diverge   (0 .. phase_boundaries[0]):  spread ideas broadly
  critique  (phase_boundaries[0] .. [1]): stress-test and challenge
  synthesize(phase_boundaries[1] .. 1.0): refine survivors

Per-phase stance multipliers are applied to each agent's want_to_speak BEFORE
the facilitator runs select_next_speaker(), biasing speaker selection without
modifying the facilitator algorithm itself.  want_to_speak is clamped to [0.0, 1.0]
after multiplication.
"""
from __future__ import annotations

from typing import Literal, TYPE_CHECKING

from brainstorm.facilitator.models import Bid

if TYPE_CHECKING:
    pass

SessionPhase = Literal["diverge", "critique", "synthesize"]

DEFAULT_PHASE_BOUNDARIES: tuple[float, float] = (0.4, 0.7)

# Multipliers applied to want_to_speak per stance, per phase.
# Values > 1.0 increase a stance's chance of being selected;
# values < 1.0 suppress it.
_PHASE_STANCE_WEIGHTS: dict[SessionPhase, dict[str, float]] = {
    "diverge": {
        "agree":    0.7,   # don't just affirm -- keep exploring
        "disagree": 0.8,   # some challenge is ok but not the focus
        "extend":   1.3,   # build on ideas
        "question": 1.2,   # probe and deepen
        "wildcard": 1.5,   # actively diverge
    },
    "critique": {
        "agree":    0.4,   # suppress convergence during critique
        "disagree": 1.9,   # attack weak ideas
        "extend":   0.6,   # less building, more stress-testing
        "question": 1.5,   # probe assumptions
        "wildcard": 0.9,   # mostly grounded critique now
    },
    "synthesize": {
        "agree":    1.4,   # consolidate surviving ideas
        "disagree": 0.6,   # major challenges should be done
        "extend":   1.4,   # refine and develop
        "question": 0.8,   # fewer open questions
        "wildcard": 0.5,   # stay focused
    },
}


def current_phase(
    turn_index: int,
    turn_limit: int,
    boundaries: tuple[float, float] = DEFAULT_PHASE_BOUNDARIES,
) -> SessionPhase:
    """Return the phase for a given turn."""
    if turn_limit <= 0:
        return "diverge"
    frac = turn_index / turn_limit
    if frac <= boundaries[0]:
        return "diverge"
    if frac <= boundaries[1]:
        return "critique"
    return "synthesize"


def apply_phase_weights(bids: list[Bid], phase: SessionPhase) -> list[Bid]:
    """Return a new list of Bids with want_to_speak adjusted for the current phase."""
    weights = _PHASE_STANCE_WEIGHTS[phase]
    result: list[Bid] = []
    for bid in bids:
        multiplier = weights.get(bid.stance, 1.0)
        adjusted = min(1.0, max(0.0, bid.want_to_speak * multiplier))
        result.append(bid.model_copy(update={"want_to_speak": adjusted}))
    return result
