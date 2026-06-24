"""Facilitator termination scoring, per design doc sections 6-1/6-2.

Four sub-scores are computed after every turn.  When the total reaches the
TERMINATION_THRESHOLD (>=0.6) the session is declared done; in the
WATCH_THRESHOLD (0.4..0.6) zone the session waits WATCH_MAX_TURNS more turns
before declaring done.  Below WATCH_THRESHOLD the session continues.

All sub-scores are computed deterministically from existing Turn / RecentTurn
data -- NO LLM call is needed here, making them trivially unit-testable.

  idea_exhaustion  +0.3  2+ of last 3 bid_summaries are identical (non-empty)
  natural_closure  +0.3  last 5 stances: zero wildcard/disagree, consecutive extend run >= 3
  energy_decay     +0.2  avg chars of last 3 turns < 60 % of session average
  goal_achieved    +0.4  turn > limit*0.7 AND distinct stances in history >= 3
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from brainstorm.session.models import TerminationReason

if TYPE_CHECKING:
    from brainstorm.facilitator.models import RecentTurn
    from brainstorm.session.models import Turn

# --- scoring constants -------------------------------------------------------

IDEA_EXHAUSTION_SCORE: float = 0.3
NATURAL_CLOSURE_SCORE: float = 0.3
ENERGY_DECAY_SCORE: float = 0.2
GOAL_ACHIEVED_SCORE: float = 0.4

TERMINATION_THRESHOLD: float = 0.6  # declare done
WATCH_THRESHOLD: float = 0.4        # watch for WATCH_MAX_TURNS more turns
WATCH_MAX_TURNS: int = 2

_NATURAL_CLOSURE_WINDOW: int = 5    # stances to look back
_NATURAL_CLOSURE_MIN_EXTEND: int = 3
_IDEA_EXHAUSTION_WINDOW: int = 3    # recent summaries to compare
_ENERGY_DECAY_WINDOW: int = 3       # recent turns for short-term average
_ENERGY_DECAY_RATIO: float = 0.6    # short-term avg must be < this * overall
_GOAL_ACHIEVED_TURNS_FRACTION: float = 0.7
_GOAL_ACHIEVED_MIN_STANCES: int = 3            # fallback: distinct stance types
_GOAL_ACHIEVED_MIN_IDEAS: int = 3              # primary: >= this many ideas...
_GOAL_ACHIEVED_MIN_DISTINCT_STANCES: int = 2   # ...spanning >= this many stances
_IDEA_EXHAUSTION_STALE_TURNS: int = 4          # turns w/o a new featured idea -> exhaustion

# Stances that signal the discussion is still actively diverging. The session
# must NOT declare itself "concluding" (goal_achieved / natural_closure) right
# after one of these -- e.g. a question just posed has no sense of closure.
_DIVERGENT_STANCES: tuple[str, ...] = ("disagree", "question", "wildcard")


# --- result type -------------------------------------------------------------

@dataclass
class TerminationScore:
    """Sub-scores and total for one turn's termination evaluation."""

    idea_exhaustion: float = 0.0
    natural_closure: float = 0.0
    energy_decay: float = 0.0
    goal_achieved: float = 0.0
    # Human-readable per-sub-score reasons (for logging/debugging)
    reasons: list[str] = field(default_factory=list)

    @property
    def total(self) -> float:
        return (
            self.idea_exhaustion
            + self.natural_closure
            + self.energy_decay
            + self.goal_achieved
        )

    @property
    def dominant_reason(self) -> TerminationReason:
        """Return the termination reason whose sub-score contributed most."""
        candidates: list[tuple[TerminationReason, float]] = [
            ("goal_achieved", self.goal_achieved),
            ("idea_exhaustion", self.idea_exhaustion),
            ("natural_closure", self.natural_closure),
            ("energy_decay", self.energy_decay),
        ]
        return max(candidates, key=lambda x: x[1])[0]


# --- sub-score functions (pure / deterministic) ------------------------------

def _score_idea_exhaustion(
    recent_turns: list["RecentTurn"],
    turns_since_new_idea: int | None = None,
) -> float:
    """New ideas have stopped appearing.

    Primary signal (F15/F17 active, audit M-5): no NEW idea has entered the
    featured / convergence set for _IDEA_EXHAUSTION_STALE_TURNS turns -- the peer
    vote has stopped surfacing fresh ideas. This folds exhaustion into the
    existing inter-agent voting instead of guessing from raw text.

    Fallback (no eval cadence): 2+ of the last 3 non-empty bid_summaries are
    identical -- the original exact-match approximation, kept only for sessions
    that run without evaluation rounds.
    """
    if turns_since_new_idea is not None:
        return IDEA_EXHAUSTION_SCORE if turns_since_new_idea >= _IDEA_EXHAUSTION_STALE_TURNS else 0.0
    summaries = [rt.bid_summary for rt in recent_turns[-_IDEA_EXHAUSTION_WINDOW:] if rt.bid_summary]
    if len(summaries) < _IDEA_EXHAUSTION_WINDOW:
        return 0.0
    counts: dict[str, int] = {}
    for s in summaries:
        counts[s] = counts.get(s, 0) + 1
    if max(counts.values()) >= 2:
        return IDEA_EXHAUSTION_SCORE
    return 0.0


def _longest_run(items: list[str], target: str) -> int:
    """Length of the longest consecutive run of `target` in `items`."""
    best = current = 0
    for x in items:
        current = current + 1 if x == target else 0
        best = max(best, current)
    return best


def _score_natural_closure(recent_turns: list["RecentTurn"]) -> float:
    """Last 5 stances: no divergent stance AND a CONSECUTIVE run of >=3 'extend'.

    Spec §6-2 says "extendが3回以上続いている" -- a sustained run, not merely 3
    'extend' occurrences interleaved with 'agree' (audit M-6). We therefore check
    the longest consecutive extend run rather than a total count.
    """
    window = recent_turns[-_NATURAL_CLOSURE_WINDOW:]
    if len(window) < _NATURAL_CLOSURE_WINDOW:
        return 0.0
    stances = [rt.stance for rt in window]
    if any(s in _DIVERGENT_STANCES for s in stances):
        return 0.0
    if _longest_run(stances, "extend") >= _NATURAL_CLOSURE_MIN_EXTEND:
        return NATURAL_CLOSURE_SCORE
    return 0.0


def _score_energy_decay(turns: list["Turn"]) -> float:
    """Avg char-count of last 3 turns < 60 % of whole-session average.

    Excludes F8 'compacted' turns: their token_count_original is the SUM of a
    merged batch, which would inflate the overall average and cause a false
    energy-decay signal once compression kicks in.
    """
    live = [t for t in turns if t.compression_state != "compacted"]
    if len(live) < _ENERGY_DECAY_WINDOW:
        return 0.0
    overall_avg = sum(t.token_count_original for t in live) / len(live)
    if overall_avg == 0:
        return 0.0
    recent_avg = sum(t.token_count_original for t in live[-_ENERGY_DECAY_WINDOW:]) / _ENERGY_DECAY_WINDOW
    if recent_avg < _ENERGY_DECAY_RATIO * overall_avg:
        return ENERGY_DECAY_SCORE
    return 0.0


def _score_goal_achieved(
    turns: list["Turn"],
    recent_turns: list["RecentTurn"],
    turn_index: int,
    turn_limit: int,
    featured_stances: list[str] | None = None,
) -> float:
    """Past the 70% mark AND enough distinct-stance IDEAS have been produced.

    Primary signal (F15/F17 active, audit L-10): the evaluation/convergence
    machinery has already enumerated the surviving ideas; require at least
    _GOAL_ACHIEVED_MIN_IDEAS of them spanning >= _GOAL_ACHIEVED_MIN_DISTINCT_STANCES
    distinct stances -- i.e. the discussion explored from multiple angles.

    Fallback (no eval cadence): count ideas (turns) per stance and require
    >= _GOAL_ACHIEVED_MIN_IDEAS turns spanning >= 2 distinct stances. (The old
    'count distinct stance LABELS' heuristic fired on stance variety alone,
    regardless of idea count.)
    """
    if turn_index <= turn_limit * _GOAL_ACHIEVED_TURNS_FRACTION:
        return 0.0
    if featured_stances is not None:
        if (
            len(featured_stances) >= _GOAL_ACHIEVED_MIN_IDEAS
            and len(set(featured_stances)) >= _GOAL_ACHIEVED_MIN_DISTINCT_STANCES
        ):
            return GOAL_ACHIEVED_SCORE
        return 0.0
    stance_counts: dict[str, int] = {}
    for rt in recent_turns:
        stance_counts[rt.stance] = stance_counts.get(rt.stance, 0) + 1
    if (
        len(stance_counts) >= _GOAL_ACHIEVED_MIN_DISTINCT_STANCES
        and sum(stance_counts.values()) >= _GOAL_ACHIEVED_MIN_IDEAS
    ):
        return GOAL_ACHIEVED_SCORE
    return 0.0


# --- public API --------------------------------------------------------------

def compute_termination_score(
    turns: list["Turn"],
    recent_turns: list["RecentTurn"],
    turn_limit: int,
    turn_index: int,
    *,
    turns_since_new_idea: int | None = None,
    featured_stances: list[str] | None = None,
) -> TerminationScore:
    """Compute the four sub-scores for the current session state.

    `turns_since_new_idea` / `featured_stances` are the F15/F17 voting signals
    (M-5 / L-10); when None (no evaluation cadence), idea_exhaustion and
    goal_achieved fall back to their text/stance heuristics.
    """
    score = TerminationScore()
    reasons: list[str] = []

    score.idea_exhaustion = _score_idea_exhaustion(recent_turns, turns_since_new_idea)
    if score.idea_exhaustion:
        reasons.append("idea_exhaustion: no new idea surfacing / summaries converging")

    score.natural_closure = _score_natural_closure(recent_turns)
    if score.natural_closure:
        reasons.append("natural_closure: all-extend window, no divergence")

    score.energy_decay = _score_energy_decay(turns)
    if score.energy_decay:
        reasons.append("energy_decay: recent turns much shorter than average")

    score.goal_achieved = _score_goal_achieved(
        turns, recent_turns, turn_index, turn_limit, featured_stances
    )
    if score.goal_achieved:
        reasons.append("goal_achieved: past 70% mark with enough distinct-stance ideas")

    # Divergence guard: if the most recent turn is still diverging (a question
    # just asked, a fresh disagreement, a wildcard), the discussion has no sense
    # of closure -- suppress the "we're concluding" signals so we don't terminate
    # mid-divergence. idea_exhaustion/energy_decay alone cap at 0.5 (< threshold).
    if recent_turns and recent_turns[-1].stance in _DIVERGENT_STANCES:
        if score.goal_achieved or score.natural_closure:
            reasons.append(
                f"divergence guard: last stance '{recent_turns[-1].stance}' suppresses closure signals"
            )
        score.goal_achieved = 0.0
        score.natural_closure = 0.0

    score.reasons = reasons
    return score
