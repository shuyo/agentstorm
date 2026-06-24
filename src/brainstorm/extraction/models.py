"""Idea-extraction output shape, per design doc section 8-3."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from brainstorm.facilitator.models import Stance

Level = Literal["high", "mid", "low"]


class IdeaSource(BaseModel):
    agent_id: str = Field(min_length=1)
    turn: int = Field(ge=1)
    original_text: str = Field(min_length=1)


class Idea(BaseModel):
    id: str = Field(min_length=1)
    summary: str = Field(min_length=1)
    detail: str = Field(min_length=1)
    novelty: Level
    feasibility: Level
    coverage: int = Field(ge=0, description="何人のペルソナが支持・言及したか")
    origin_stance: Stance
    sources: list[IdeaSource] = Field(min_length=1)


class Insight(BaseModel):
    summary: str = Field(min_length=1)
    implication: str = Field(min_length=1)
    source_turn: int = Field(ge=1)


class SessionMeta(BaseModel):
    total_ideas: int = Field(ge=0)
    total_seeds: int = Field(ge=0)
    most_generative_persona: str
    most_generative_stance: Stance
    suggested_next_theme: str = Field(min_length=1)


class ExtractionResult(BaseModel):
    ideas: list[Idea]
    seeds: list[str]
    insights: list[Insight]
    session_meta: SessionMeta
