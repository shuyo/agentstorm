"""F7 — Dynamic 5th-persona generation, per design doc section 3.

Run once before a session starts: given the 4 selected presets and the theme,
ask an LLM to generate a 5th persona that fills the gaps across the five
analysis axes (section 3-1) so it is orthogonal to the existing four.

Per section 3-2, the prompt forces the model to write `reasoning` FIRST
(which axes are missing + why this persona) and only THEN fill in the full
attribute set -- the same "reasoning anchor" principle as the bid summary.

The LLM returns a single JSON object:
  {"reasoning": {"missing_axes": [...], "why_this_persona": "..."},
   "persona": {"id": "...", "name": "...", ...all PersonaDefinition fields}}

The persona's `id` is always coerced to the caller-supplied `persona_id`
(default "P-dynamic-01") so it is guaranteed valid and unique regardless of
what the model emits. On any parse/validation failure a `DynamicPersonaError`
is raised so the caller can simply seat 4 personas instead of crashing.
"""
from __future__ import annotations

import json
from typing import TYPE_CHECKING

from pydantic import BaseModel

from brainstorm.personas.models import PersonaDefinition

if TYPE_CHECKING:
    from brainstorm.llm import LLMAdapter, Message

# Section 3-1 analysis axes.
ANALYSIS_AXES: tuple[str, ...] = (
    "年齢層（10代/20代/30代/40代/50代/60代以上）",
    "立場（生産者側/消費者側/第三者・監視側）",
    "テーマとの関わり方（直接当事者/間接影響者/専門的観察者）",
    "リスク感度（高/中/低）",
    "変化への態度（推進/中立/抵抗）",
)


class DynamicPersonaError(ValueError):
    """Raised when an LLM's dynamic-persona response cannot be parsed/validated."""


class PersonaReasoning(BaseModel):
    missing_axes: list[str]
    why_this_persona: str


class DynamicPersonaResult(BaseModel):
    reasoning: PersonaReasoning
    persona: PersonaDefinition


def _summarize_existing(personas: list[PersonaDefinition]) -> str:
    """Compact, deterministic summary of the existing personas across the axes."""
    lines = []
    for p in personas:
        # Include the persona summary so 立場 (producer/consumer/observer) and
        # テーマとの関わり方 -- which are NOT first-class fields -- can be inferred
        # by the model rather than analyzed blind (audit L-6).
        lines.append(
            f"- {p.id} {p.name}: 年齢={p.basic.age}, 職業={p.basic.occupation}, "
            f"リスク姿勢={p.judgment.risk_stance}, 変化への態度={p.judgment.change_attitude}, "
            f"価値観={', '.join(p.value_tags)}（人物像: {p.summary}）"
        )
    return "\n".join(lines)


def build_generation_messages(
    existing: list[PersonaDefinition],
    theme: str,
) -> list["Message"]:
    """Build the section-3-2 reasoning-then-attributes generation prompt."""
    axes_text = "\n".join(f"  - {axis}" for axis in ANALYSIS_AXES)
    system = (
        "あなたはブレインストーミングのファシリテーターです。"
        "すでに選ばれた4名のペルソナの『空白』を埋める5人目を1名だけ設計します。"
        "4名と価値観・立場・年齢層が重複しないよう、直交する人物を作ってください。"
    )
    user = (
        f"テーマ: 「{theme}」\n\n"
        f"すでに参加する4名:\n{_summarize_existing(existing)}\n\n"
        "次の5つの分析軸で、4名がカバーできていない空白を特定してください:\n"
        f"{axes_text}\n"
        "※「立場」「テーマとの関わり方」は明示フィールドが無いので、各人の職業・人物像から推定して空白を判断すること。\n\n"
        "手順1: reasoning に、4名が埋めていない軸（missing_axes）と、"
        "なぜこの5人目が必要か（why_this_persona）を書く。\n"
        "手順2: その reasoning を踏まえて、5人目の全属性を埋める。"
        "趣味は職業から連想しやすいものを避け、意外な組み合わせにすること。\n"
        "name は個人名（氏名）ではなく、役割・立場を表す短いラベルにすること"
        "（例:「地方の高校教師」「夜勤の介護士」。「佐藤花子」のような人名は不可）。\n"
        "出力は次の構造のJSONオブジェクト1つだけ（前置き・コードフェンス不要）:\n"
        '{"reasoning": {"missing_axes": ["..."], "why_this_persona": "..."}, '
        '"persona": {"id": "P-dynamic-01", "name": "...", "summary": "...", '
        '"value_tags": ["..."], '
        '"basic": {"age": "...", "gender": "...", "location": "...", "occupation": "...", '
        '"family": "...", "info_sources": "..."}, '
        '"judgment": {"priority": "...", "risk_stance": "...", "change_attitude": "..."}, '
        '"presence": {"hobby": "...", "hometown_trace": "...", "motto": "...", '
        '"biggest_failure": "...", "influence": "...", "contrasting_person": "...", '
        '"analogy_genre": "...", "weak_point_word": "...", '
        '"income_feel": "余裕あり|普通|ギリギリ のいずれか", '
        '"talk_style": "結論から話す|状況説明から話す のいずれか"}, '
        '"speech": {"tone": "...", "biases": "...", "never_says": "..."}}}'
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def _strip_fence(text: str) -> str:
    text = text.strip()
    if text.startswith("```"):
        text = text.strip("`")
        if text.lower().startswith("json"):
            text = text[4:]
        text = text.strip()
    return text


def parse_generation_response(raw: str, persona_id: str = "P-dynamic-01") -> DynamicPersonaResult:
    """Parse the reasoning-then-persona JSON; coerce the persona id; raise on failure."""
    if not raw:
        raise DynamicPersonaError("dynamic-persona response is empty")
    text = _strip_fence(raw)
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise DynamicPersonaError(f"dynamic-persona response is not valid JSON: {exc}") from exc
    if not isinstance(data, dict) or "reasoning" not in data or "persona" not in data:
        raise DynamicPersonaError(
            "dynamic-persona response must be an object with 'reasoning' and 'persona' keys"
        )
    persona_data = data["persona"]
    if not isinstance(persona_data, dict):
        raise DynamicPersonaError("'persona' must be a JSON object")
    # Force a guaranteed-valid, unique id regardless of what the model returned.
    persona_data = {**persona_data, "id": persona_id}
    try:
        return DynamicPersonaResult(
            reasoning=PersonaReasoning.model_validate(data["reasoning"]),
            persona=PersonaDefinition.model_validate(persona_data),
        )
    except Exception as exc:  # pydantic ValidationError etc.
        raise DynamicPersonaError(f"dynamic-persona response failed validation: {exc}") from exc


# The full reasoning+persona JSON (every PersonaDefinition attribute group) is
# large and easily truncated under a small default max_tokens. Request JSON mode
# (structured output) and a generous output budget so it isn't cut mid-object.
# Budget kept high because a reasoning model (e.g. gpt-oss) also spends hidden
# reasoning tokens out of this same max_tokens.
_GENERATION_COMPLETE_PARAMS = {
    "response_format": {"type": "json_object"},
    "max_tokens": 8192,
}


async def generate_dynamic_persona(
    adapter: "LLMAdapter",
    existing: list[PersonaDefinition],
    theme: str,
    persona_id: str = "P-dynamic-01",
    complete_params: dict | None = None,
) -> DynamicPersonaResult:
    """Ask `adapter` to design a 5th persona orthogonal to `existing`.

    `complete_params` overrides the request params forwarded to the adapter;
    it defaults to JSON-mode + a generous max_tokens so the structured output
    isn't truncated mid-object. Adapters that ignore unknown params (e.g.
    FakeAdapter) are unaffected.
    """
    params = _GENERATION_COMPLETE_PARAMS if complete_params is None else complete_params
    messages = build_generation_messages(existing, theme)
    raw = await adapter.complete(messages, **params)
    return parse_generation_response(raw, persona_id=persona_id)
