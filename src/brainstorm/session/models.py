"""Turn / session-result data structures, per design doc sections 6-1 / 7-1."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

CompressionState = Literal["raw", "summarizing", "summarized", "compacted"]

TerminationReason = Literal[
    "user_stop",
    "turn_limit",
    "idea_exhaustion",
    "natural_closure",
    "energy_decay",
    "goal_achieved",
]

# F13
SessionPhase = Literal["diverge", "critique", "synthesize"]


# F15
class EvaluationVote(BaseModel):
    agent_id: str
    best_turn_id: int | None = None   # None = agent abstained or couldn't parse
    worst_turn_id: int | None = None


class EvaluationRound(BaseModel):
    at_turn: int                     # turn_index after which this round ran
    votes: list[EvaluationVote]
    featured_turn_ids: list[int]     # turn_ids that got >= 2 best votes
    discarded_turn_ids: list[int]    # turn_ids that got >= 2 worst votes


# F17: progressive convergence voting (tournament-style narrowing)
class ConvergenceRound(BaseModel):
    round_index: int                 # 1-based round number
    at_turn: int                     # turn_index after which this round ran
    candidates: list[int]            # turn_ids entering this round's vote
    votes: list[EvaluationVote]
    survivors: list[int]             # turn_ids kept for the next round
    eliminated: list[int]            # turn_ids dropped this round


class IdeaNode(BaseModel):
    """A single candidate idea's final standing across the convergence process.
    Intended as the unit for a mind-map style visualization in the Web UI."""
    turn_id: int
    agent_id: str
    summary: str                     # short label (truncated turn text)
    status: Literal["alive", "eliminated"]
    eliminated_round: int | None = None
    best_votes: int = 0              # cumulative across rounds
    worst_votes: int = 0


class ConvergenceResult(BaseModel):
    """Full record of the progressive narrowing, for the Web UI to observe/visualize."""
    theme: str
    target: int                      # desired number of final survivors
    rounds: list[ConvergenceRound] = []
    nodes: list[IdeaNode] = []       # every candidate idea + its final status
    final_survivors: list[int] = []  # turn_ids that survived to the end

    def mindmap(self) -> dict:
        """Return a {nodes, edges} graph for mind-map rendering.

        Root node is the theme; each idea hangs off it as a branch. Eliminated
        ideas keep `status='eliminated'` + `eliminated_round` so the UI can gray
        them out or animate the round-by-round pruning.
        """
        graph_nodes = [{"id": "theme", "label": self.theme, "kind": "root"}]
        edges = []
        for n in self.nodes:
            graph_nodes.append({
                "id": n.turn_id,
                "label": n.summary,
                "kind": "idea",
                "agent_id": n.agent_id,
                "status": n.status,
                "eliminated_round": n.eliminated_round,
                "best_votes": n.best_votes,
                "worst_votes": n.worst_votes,
            })
            edges.append({"from": "theme", "to": n.turn_id})
        return {"nodes": graph_nodes, "edges": edges}


class Turn(BaseModel):
    turn_id: int = Field(ge=1)
    agent_id: str = Field(min_length=1)
    original_text: str = Field(min_length=1, description="UI表示用・常に保持")
    compressed_text: str | None = Field(default=None, description="要約完了後に格納")
    compression_state: CompressionState = "raw"
    token_count_original: int = Field(ge=0)
    token_count_compressed: int | None = None


class SessionResult(BaseModel):
    turns: list[Turn]
    termination_reason: TerminationReason
    # F9: closing sequence output (empty when session ended by turn_limit)
    closing_turns: list[Turn] = []
    facilitator_closing: str | None = None   # Step 1 declaration
    suggested_next_theme: str | None = None  # Step 3 suggestion
    # F13: phase recorded for each turn (parallel list to turns)
    phases: list[SessionPhase] = []
    # F15: evaluation rounds (empty when eval_interval == 0)
    evaluation_rounds: list[EvaluationRound] = []
    featured_turn_ids: list[int] = []   # accumulates across all rounds
    discarded_turn_ids: list[int] = []  # accumulates across all rounds
    # F17: progressive convergence record (None unless convergence mode is on)
    convergence: ConvergenceResult | None = None

    @property
    def current_phase(self) -> SessionPhase | None:
        """The phase of the final turn (F13 'current_phase'); None if no turns."""
        return self.phases[-1] if self.phases else None
