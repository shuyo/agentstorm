"""Bid / facilitator-decision data structures, per design doc sections 5-1 / 5-4."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

Stance = Literal["agree", "disagree", "extend", "question", "wildcard"]
Directive = Literal["free", "pivot_now", "challenge", "go_wild"]


class Bid(BaseModel):
    agent_id: str = Field(min_length=1)
    summary: str = Field(min_length=1, max_length=30, description="30字以内のshort reasoning anchor")
    want_to_speak: float = Field(ge=0.0, le=1.0)
    want_to_pivot: float = Field(ge=0.0, le=1.0)
    stance: Stance


class RecentTurn(BaseModel):
    """Minimal view of turn history the facilitator needs (agent + stance + bid summary)."""

    agent_id: str = Field(min_length=1)
    stance: Stance
    bid_summary: str = ""  # used by idea_exhaustion scoring (F9); empty = not recorded


class FacilitatorDecision(BaseModel):
    next_speaker: str = Field(min_length=1)
    directive: Directive
    nudge: str | None = Field(default=None, max_length=30)
    reason: str = Field(min_length=1, description="選んだ理由（ログ用・非表示）")
