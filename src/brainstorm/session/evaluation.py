"""F15 — Peer-evaluation rounds: agents vote on best/worst turns.

After every `eval_interval` turns, each agent is shown all turns so far and
asked to nominate one `best_turn_id` (most insightful) and one `worst_turn_id`
(weakest, redundant, or off-topic).  The votes are tallied:

  - A turn_id with >= 2 "best" votes becomes *featured* (injected as a
    highlighted excerpt in subsequent prompts).
  - A turn_id with >= 2 "worst" votes becomes *discarded* (omitted from
    history in subsequent prompts).

Agents vote concurrently via asyncio.gather.  If an agent's LLM response
cannot be parsed as `{"best_turn_id": N, "worst_turn_id": N}`, that agent
abstains (EvaluationVote with both None) rather than crashing the round.
Votes from the speaker of the evaluated turn are excluded to prevent
self-promotion (not self-penalisation -- speaker's worst vote is still
counted; only self-nomination as best is suppressed).
"""
from __future__ import annotations

import asyncio
import json
from collections import Counter
from typing import TYPE_CHECKING

from brainstorm.session.models import (
    ConvergenceResult,
    ConvergenceRound,
    EvaluationRound,
    EvaluationVote,
    IdeaNode,
)

if TYPE_CHECKING:
    from brainstorm.llm import Message
    from brainstorm.session.models import Turn
    from brainstorm.session.orchestrator import SessionAgent

_MIN_VOTES_FOR_FEATURE = 2
_MIN_VOTES_FOR_DISCARD = 2

_NODE_SUMMARY_LEN = 40


def _build_vote_messages(
    agent: "SessionAgent",
    turns: "list[Turn]",
    theme: str,
) -> "list[Message]":
    system = (
        f"あなたは「{agent.persona.name}」というペルソナです。"
        f"属性: {agent.persona.summary}。"
        f"テーマ「{theme}」についてのブレインストーミングの中間評価を行います。"
    )
    lines = [f"turn_id={t.turn_id} [{t.agent_id}]: {t.original_text}" for t in turns]
    history_text = "\n".join(lines)
    user = (
        "以下のブレインストーミング発言一覧を読み、次の2点を選んでください。\n"
        "  best_turn_id : 最もインサイトが高い・議論を発展させた発言のturn_id（整数）\n"
        "  worst_turn_id: 最も冗長・的外れ・繰り返しの発言のturn_id（整数）\n"
        "同じturn_idを両方に選ばないでください。\n"
        "必ず次のフォーマットのJSONオブジェクト1つだけを出力してください（前置き不要）:\n"
        '{"best_turn_id": 3, "worst_turn_id": 1}\n\n'
        f"発言一覧:\n{history_text}"
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def _parse_vote(agent_id: str, raw: str) -> EvaluationVote:
    """Parse LLM vote response; return abstain (None, None) on any failure."""
    if not raw:
        return EvaluationVote(agent_id=agent_id)
    text = raw.strip()
    if text.startswith("```"):
        text = text.strip("`")
        if text.lower().startswith("json"):
            text = text[4:]
        text = text.strip()
    try:
        data = json.loads(text)
        if not isinstance(data, dict):
            return EvaluationVote(agent_id=agent_id)
        best = data.get("best_turn_id")
        worst = data.get("worst_turn_id")
        # Validate they are ints (or null) and not equal
        if best is not None:
            best = int(best)
        if worst is not None:
            worst = int(worst)
        if best is not None and worst is not None and best == worst:
            worst = None  # don't let agent penalize what it praised
        return EvaluationVote(agent_id=agent_id, best_turn_id=best, worst_turn_id=worst)
    except Exception:
        return EvaluationVote(agent_id=agent_id)


async def _vote_one(agent: "SessionAgent", turns: "list[Turn]", theme: str) -> EvaluationVote:
    messages = _build_vote_messages(agent, turns, theme)
    raw = await agent.adapter.complete(messages)
    return _parse_vote(agent.agent_id, raw)


async def run_evaluation_round(
    agents: "dict[str, SessionAgent]",
    agent_order: "list[str]",
    turns: "list[Turn]",
    theme: str,
    at_turn: int,
) -> EvaluationRound:
    """Run one evaluation round; returns EvaluationRound with featured/discarded tallied."""
    votes: list[EvaluationVote] = await asyncio.gather(
        *(_vote_one(agents[aid], turns, theme) for aid in agent_order)
    )

    # Tally best votes (suppress self-nomination: an agent cannot feature its own turn)
    best_counter: Counter[int] = Counter()
    worst_counter: Counter[int] = Counter()
    # Build a lookup: agent_id -> set of turn_ids they spoke
    agent_turn_ids: dict[str, set[int]] = {}
    for t in turns:
        agent_turn_ids.setdefault(t.agent_id, set()).add(t.turn_id)

    for vote in votes:
        if vote.best_turn_id is not None:
            # Suppress self-nomination
            own_turns = agent_turn_ids.get(vote.agent_id, set())
            if vote.best_turn_id not in own_turns:
                best_counter[vote.best_turn_id] += 1
        if vote.worst_turn_id is not None:
            worst_counter[vote.worst_turn_id] += 1

    valid_turn_ids = {t.turn_id for t in turns}
    featured = sorted(
        tid for tid, cnt in best_counter.items()
        if cnt >= _MIN_VOTES_FOR_FEATURE and tid in valid_turn_ids
    )
    discarded = sorted(
        tid for tid, cnt in worst_counter.items()
        if cnt >= _MIN_VOTES_FOR_DISCARD and tid in valid_turn_ids
        and tid not in featured  # don't discard what was also featured
    )

    return EvaluationRound(
        at_turn=at_turn,
        votes=votes,
        featured_turn_ids=featured,
        discarded_turn_ids=discarded,
    )


# ---------------------------------------------------------------------------
# F17 -- progressive convergence (tournament-style narrowing)
# ---------------------------------------------------------------------------

def _tally_votes(votes: list[EvaluationVote], candidate_ids: set[int],
                 agent_turn_ids: dict[str, set[int]]) -> tuple[Counter[int], Counter[int]]:
    """Tally best/worst votes restricted to candidate_ids (self-nomination suppressed)."""
    best: Counter[int] = Counter()
    worst: Counter[int] = Counter()
    for vote in votes:
        if vote.best_turn_id is not None and vote.best_turn_id in candidate_ids:
            if vote.best_turn_id not in agent_turn_ids.get(vote.agent_id, set()):
                best[vote.best_turn_id] += 1
        if vote.worst_turn_id is not None and vote.worst_turn_id in candidate_ids:
            worst[vote.worst_turn_id] += 1
    return best, worst


async def run_convergence_round(
    agents: "dict[str, SessionAgent]",
    agent_order: "list[str]",
    turns: "list[Turn]",
    theme: str,
    candidate_ids: list[int],
    round_index: int,
    at_turn: int,
    keep: int,
) -> ConvergenceRound:
    """Vote among `candidate_ids` only, then keep the top `keep` and eliminate the rest.

    Ranking key per candidate: (best - worst) net score, tie-broken by best votes,
    then by lower turn_id (stable). This narrows a shrinking pool toward the target.
    """
    candidate_set = set(candidate_ids)
    candidate_turns = [t for t in turns if t.turn_id in candidate_set]
    votes: list[EvaluationVote] = await asyncio.gather(
        *(_vote_one(agents[aid], candidate_turns, theme) for aid in agent_order)
    )

    agent_turn_ids: dict[str, set[int]] = {}
    for t in candidate_turns:
        agent_turn_ids.setdefault(t.agent_id, set()).add(t.turn_id)
    best, worst = _tally_votes(votes, candidate_set, agent_turn_ids)

    def _key(tid: int) -> tuple[int, int, int]:
        return (best[tid] - worst[tid], best[tid], -tid)

    ranked = sorted(candidate_ids, key=_key, reverse=True)
    keep = max(1, min(keep, len(ranked)))
    survivors = sorted(ranked[:keep])
    eliminated = sorted(ranked[keep:])

    return ConvergenceRound(
        round_index=round_index,
        at_turn=at_turn,
        candidates=sorted(candidate_ids),
        votes=list(votes),
        survivors=survivors,
        eliminated=eliminated,
    )


def build_convergence_result(
    theme: str,
    turns: "list[Turn]",
    rounds: list[ConvergenceRound],
    target: int,
) -> ConvergenceResult:
    """Assemble the final ConvergenceResult (rounds + per-idea node standings)."""
    turn_by_id = {t.turn_id: t for t in turns}

    # Cumulative vote tallies + which round each idea was eliminated in.
    best_total: Counter[int] = Counter()
    worst_total: Counter[int] = Counter()
    eliminated_round: dict[int, int] = {}
    all_candidates: set[int] = set()
    for rnd in rounds:
        all_candidates.update(rnd.candidates)
        for v in rnd.votes:
            if v.best_turn_id is not None:
                best_total[v.best_turn_id] += 1
            if v.worst_turn_id is not None:
                worst_total[v.worst_turn_id] += 1
        for tid in rnd.eliminated:
            eliminated_round.setdefault(tid, rnd.round_index)

    final_survivors = sorted(rounds[-1].survivors) if rounds else []

    nodes: list[IdeaNode] = []
    for tid in sorted(all_candidates):
        t = turn_by_id.get(tid)
        if t is None:
            continue
        alive = tid in final_survivors
        nodes.append(
            IdeaNode(
                turn_id=tid,
                agent_id=t.agent_id,
                summary=t.original_text[:_NODE_SUMMARY_LEN],
                status="alive" if alive else "eliminated",
                eliminated_round=None if alive else eliminated_round.get(tid),
                best_votes=best_total[tid],
                worst_votes=worst_total[tid],
            )
        )

    return ConvergenceResult(
        theme=theme,
        target=target,
        rounds=rounds,
        nodes=nodes,
        final_survivors=final_survivors,
    )
