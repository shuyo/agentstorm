"""Post-session idea/seed/insight extraction, per design doc section 8.

IMPORTANT -- this is a deterministic PLACEHOLDER classifier, not semantic
extraction. Real classification (idea vs. seed vs. insight vs. noise, semantic
grouping, novelty/feasibility judgment -- section 8-1/8-2) inherently requires
LLM reasoning over the actual conversation content; that quality work is
tracked separately as deferred feature F10-idea-extraction-quality.

What this module *does* guarantee deterministically (and what F6-e2e-smoke
exercises): given any SessionResult, it produces output that validates against
the section 8-3 shape (ExtractionResult: ideas/seeds/insights/session_meta with
their documented sub-fields) -- i.e. the pipeline plumbing and output contract,
which is what the closing E2E gate needs to prove is wired correctly.

Classification here is a simple, fully-reproducible function of turn position
(`turn_id % 4` for the bucket, `turn_id % N` for novelty/feasibility/stance) so
that tests can assert on exact output without any LLM call.
"""
from __future__ import annotations

import json
from collections import Counter
from typing import TYPE_CHECKING

from brainstorm.extraction.models import ExtractionResult, Idea, IdeaSource, Insight, Level, SessionMeta
from brainstorm.facilitator.models import Stance
from brainstorm.session.models import SessionResult, Turn

if TYPE_CHECKING:
    from collections.abc import Callable

    from brainstorm.llm import LLMAdapter, Message

_BUCKETS = ("idea", "seed", "insight", "noise")
_LEVELS: tuple[Level, ...] = ("high", "mid", "low")
_STANCES: tuple[Stance, ...] = ("agree", "disagree", "extend", "question", "wildcard")

DEFAULT_SUGGESTED_NEXT_THEME = "今回出たアイデアをさらに深掘りするブレスト"


def _bucket_for(turn: Turn) -> str:
    return _BUCKETS[turn.turn_id % len(_BUCKETS)]


def _placeholder_stance_for(turn: Turn) -> Stance:
    return _STANCES[turn.turn_id % len(_STANCES)]


def _summary_of(text: str, limit: int = 30) -> str:
    return text if len(text) <= limit else text[:limit]


def _idea_from_turn(turn: Turn, sequence: int) -> Idea:
    stance = _placeholder_stance_for(turn)
    return Idea(
        id=f"idea-{sequence:03d}",
        summary=_summary_of(turn.original_text),
        detail=turn.original_text,
        novelty=_LEVELS[turn.turn_id % len(_LEVELS)],
        feasibility=_LEVELS[(turn.turn_id + 1) % len(_LEVELS)],
        coverage=1,
        origin_stance=stance,
        sources=[IdeaSource(agent_id=turn.agent_id, turn=turn.turn_id, original_text=turn.original_text)],
    )


def _seed_from_turn(turn: Turn) -> str:
    return f"{_summary_of(turn.original_text, 24)}…という方向性"


def _insight_from_turn(turn: Turn) -> Insight:
    return Insight(
        summary=_summary_of(turn.original_text),
        implication=f"「{_summary_of(turn.original_text, 20)}」が示す前提の揺らぎ",
        source_turn=turn.turn_id,
    )


def extract_ideas(session_result: SessionResult, suggested_next_theme: str = DEFAULT_SUGGESTED_NEXT_THEME) -> ExtractionResult:
    """Classify every turn into idea/seed/insight/noise and build the section-8-3 export shape."""
    ideas: list[Idea] = []
    seeds: list[str] = []
    insights: list[Insight] = []

    persona_counts: Counter[str] = Counter()
    stance_counts: Counter[str] = Counter()
    idea_sequence = 0

    for turn in session_result.turns:
        stance = _placeholder_stance_for(turn)
        persona_counts[turn.agent_id] += 1
        stance_counts[stance] += 1

        bucket = _bucket_for(turn)
        if bucket == "idea":
            idea_sequence += 1
            ideas.append(_idea_from_turn(turn, idea_sequence))
        elif bucket == "seed":
            seeds.append(_seed_from_turn(turn))
        elif bucket == "insight":
            insights.append(_insight_from_turn(turn))
        # bucket == "noise" -> intentionally dropped (section 8-1)

    most_generative_persona = persona_counts.most_common(1)[0][0] if persona_counts else ""
    most_generative_stance: Stance = stance_counts.most_common(1)[0][0] if stance_counts else "agree"  # type: ignore[assignment]

    return ExtractionResult(
        ideas=ideas,
        seeds=seeds,
        insights=insights,
        session_meta=SessionMeta(
            total_ideas=len(ideas),
            total_seeds=len(seeds),
            most_generative_persona=most_generative_persona,
            most_generative_stance=most_generative_stance,
            suggested_next_theme=suggested_next_theme,
        ),
    )


# ---------------------------------------------------------------------------
# F10 -- LLM-based extraction (section 8-1/8-2 quality, not just shape)
# ---------------------------------------------------------------------------

def build_extraction_messages(
    session_result: SessionResult,
    theme: str,
    suggested_next_theme: str = DEFAULT_SUGGESTED_NEXT_THEME,
) -> list["Message"]:
    """Build the section-8 extraction prompt over the full transcript."""
    transcript = "\n".join(
        f"turn{t.turn_id} [{t.agent_id}]: {t.original_text}" for t in session_result.turns
    )
    system = (
        "あなたはブレインストーミングの記録を分析し、アイデアを抽出・評価するアナリストです。"
        "発言者の肩書きではなく発言内容そのものを根拠に、冷静に分類・評価してください。"
    )
    user = (
        f"テーマ「{theme}」のブレインストーミング全記録を分析してください。\n\n"
        "手順1: 各発言を次の4種に分類する（section 8-1）:\n"
        "  idea    = 具体的な解決策・施策・製品・仕組みの提案\n"
        "  seed    = アイデアの断片・着想・問いかけ（磨けば使える）\n"
        "  insight = 問題構造の指摘・前提の崩し（アイデアではないが示唆がある）\n"
        "  noise   = 相槌・繰り返し・進行上の発言（抽出しない）\n"
        "手順2: 意味的に同じidea/seedはグループ化し、代表表現を1文で書く"
        "（元発言者・stance・ターン番号は sources に保持）。seedは「〜という方向性」と整形。\n"
        "  ※ detail は1〜2文の要約にとどめ、発言本文をそのまま転記しないこと。"
        "sources の original_text も40字以内の短い引用に収め、出力全体を簡潔にすること"
        "（長文の転記は出力が途中で切れる原因になるため厳禁）。\n"
        "手順3: 各ideaに評価軸を付与する（section 8-2）:\n"
        "  novelty     = 既存解決策との差異 (high/mid/low)\n"
        "  feasibility = 実現可能性 (high/mid/low)\n"
        "  coverage    = 何人のペルソナが支持・言及したか (整数)\n"
        "  origin_stance = 最初に出たときのstance (agree/disagree/extend/question/wildcard)\n"
        "手順4: insightは別途 summary/implication/source_turn で記録する。\n"
        "手順5: session_meta.suggested_next_theme には、今回の議論で出た未解決の論点や"
        "有望なseed/insightを踏まえ、次に深掘りすべき具体的なテーマを25字以内で1つ提案する"
        "（『今回のアイデアを深掘り』のような一般的な文言ではなく、議論内容に即した固有のテーマにすること）。\n\n"
        "出力は次の構造のJSONオブジェクト1つだけ（前置き・コードフェンス不要）:\n"
        '{"ideas": [{"id": "idea-001", "summary": "...", "detail": "...", '
        '"novelty": "high", "feasibility": "mid", "coverage": 2, "origin_stance": "extend", '
        '"sources": [{"agent_id": "...", "turn": 1, "original_text": "..."}]}], '
        '"seeds": ["...という方向性"], '
        '"insights": [{"summary": "...", "implication": "...", "source_turn": 3}], '
        '"session_meta": {"total_ideas": 1, "total_seeds": 1, '
        '"most_generative_persona": "agent-id", "most_generative_stance": "extend", '
        '"suggested_next_theme": "..."}}\n\n'
        f"全記録:\n{transcript or '(発言なし)'}"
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


class ExtractionParseError(ValueError):
    """Raised when an LLM extraction response cannot be parsed/validated into ExtractionResult."""


# Japanese -> canonical mappings so a JP-speaking model's natural output still
# validates (it tends to write "中"/"高" for levels, "2人" for coverage, and
# Japanese stance words) instead of silently falling back to the placeholder.
_LEVEL_MAP = {
    "高": "high", "中": "mid", "低": "low",
    "high": "high", "mid": "mid", "medium": "mid", "low": "low",
}
_STANCE_MAP = {
    "賛成": "agree", "同意": "agree", "反対": "disagree", "異議": "disagree",
    "発展": "extend", "拡張": "extend", "質問": "question", "疑問": "question",
    "突飛": "wildcard", "新規": "wildcard",
}


def _coerce_level(value: object) -> object:
    if isinstance(value, str):
        return _LEVEL_MAP.get(value.strip().lower(), _LEVEL_MAP.get(value.strip(), value))
    return value


def _coerce_stance(value: object) -> object:
    if isinstance(value, str):
        return _STANCE_MAP.get(value.strip(), value)
    return value


def _coerce_coverage(value: object) -> object:
    if isinstance(value, str):
        digits = "".join(ch for ch in value if ch.isdigit())
        return int(digits) if digits else 0
    return value


def _normalize_extraction_data(data: dict) -> dict:
    """Coerce common JP/loose variants in an LLM extraction dict toward the schema."""
    data = dict(data)
    ideas = []
    for idea in data.get("ideas", []) or []:
        if isinstance(idea, dict):
            idea = dict(idea)
            if "novelty" in idea:
                idea["novelty"] = _coerce_level(idea["novelty"])
            if "feasibility" in idea:
                idea["feasibility"] = _coerce_level(idea["feasibility"])
            if "coverage" in idea:
                idea["coverage"] = _coerce_coverage(idea["coverage"])
            if "origin_stance" in idea:
                idea["origin_stance"] = _coerce_stance(idea["origin_stance"])
        ideas.append(idea)
    data["ideas"] = ideas
    meta = data.get("session_meta")
    if isinstance(meta, dict) and "most_generative_stance" in meta:
        meta = dict(meta)
        meta["most_generative_stance"] = _coerce_stance(meta["most_generative_stance"])
        data["session_meta"] = meta
    return data


def parse_extraction_strict(raw: str) -> ExtractionResult:
    """Parse the section-8-3 JSON into an ExtractionResult; raise ExtractionParseError on failure.

    Applies light normalization (Japanese level/stance words, "N人" coverage) so a
    well-formed-but-loosely-typed LLM response validates instead of being rejected.
    """
    if not raw:
        raise ExtractionParseError("extraction response is empty")
    try:
        data = json.loads(_strip_fence(raw))
    except json.JSONDecodeError as exc:
        raise ExtractionParseError(f"extraction response is not valid JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise ExtractionParseError(f"extraction response JSON is not an object: {type(data).__name__}")
    try:
        return ExtractionResult.model_validate(_normalize_extraction_data(data))
    except Exception as exc:  # pydantic ValidationError etc.
        raise ExtractionParseError(f"extraction response failed schema validation: {exc}") from exc


def _synthesize_meta(ideas: list[Idea], seeds: list[str], suggested_next_theme: str) -> SessionMeta:
    """Build a valid SessionMeta from recovered ideas when the LLM's was truncated away."""
    personas = Counter(src.agent_id for idea in ideas for src in idea.sources)
    stances = Counter(idea.origin_stance for idea in ideas)
    return SessionMeta(
        total_ideas=len(ideas),
        total_seeds=len(seeds),
        most_generative_persona=(personas.most_common(1)[0][0] if personas else "(unknown)"),
        most_generative_stance=(stances.most_common(1)[0][0] if stances else "extend"),
        suggested_next_theme=suggested_next_theme or DEFAULT_SUGGESTED_NEXT_THEME,
    )


def salvage_extraction(
    raw: str,
    suggested_next_theme: str = DEFAULT_SUGGESTED_NEXT_THEME,
) -> ExtractionResult | None:
    """Recover a usable ExtractionResult from a TRUNCATED extraction response.

    A long response often gets cut mid-JSON (an unterminated string in the last
    idea's detail). Rather than discard everything, scan each top-level array
    (ideas/insights/seeds) and keep only the elements that parse completely
    (json.raw_decode stops at the truncated tail), validate each against the
    schema, and synthesize session_meta if it was cut off. Returns None when
    nothing usable can be recovered (callers then use the deterministic fallback).
    """
    text = _strip_fence(raw)
    decoder = json.JSONDecoder()

    def complete_items(key: str) -> list:
        ki = text.find(f'"{key}"')
        if ki == -1:
            return []
        bracket = text.find("[", ki)
        if bracket == -1:
            return []
        items: list = []
        i = bracket + 1
        n = len(text)
        while i < n:
            while i < n and text[i] in " \t\r\n,":
                i += 1
            if i >= n or text[i] == "]":
                break
            try:
                value, end = decoder.raw_decode(text, i)
            except json.JSONDecodeError:
                break  # the truncated trailing element -- stop here
            items.append(value)
            i = end
        return items

    raw_ideas = _normalize_extraction_data({"ideas": complete_items("ideas")})["ideas"]
    ideas: list[Idea] = []
    for d in raw_ideas:
        try:
            ideas.append(Idea.model_validate(d))
        except Exception:
            continue
    insights: list[Insight] = []
    for d in complete_items("insights"):
        try:
            insights.append(Insight.model_validate(d))
        except Exception:
            continue
    seeds = [s for s in complete_items("seeds") if isinstance(s, str) and s]

    if not ideas and not insights and not seeds:
        return None

    meta: SessionMeta | None = None
    mi = text.find('"session_meta"')
    if mi != -1:
        brace = text.find("{", mi)
        if brace != -1:
            try:
                mval, _ = decoder.raw_decode(text, brace)
                mval = _normalize_extraction_data({"ideas": [], "session_meta": mval}).get("session_meta")
                meta = SessionMeta.model_validate(mval)
            except Exception:
                meta = None
    if meta is None:
        meta = _synthesize_meta(ideas, seeds, suggested_next_theme)

    return ExtractionResult(ideas=ideas, seeds=seeds, insights=insights, session_meta=meta)


def parse_extraction_response(
    raw: str,
    session_result: SessionResult,
    suggested_next_theme: str = DEFAULT_SUGGESTED_NEXT_THEME,
) -> ExtractionResult:
    """Parse the section-8-3 JSON; fall back to the deterministic extractor on failure.

    The deterministic `extract_ideas` always yields a valid-shape ExtractionResult,
    so callers never see a crash or an invalid export even when the LLM misbehaves.
    """
    try:
        return parse_extraction_strict(raw)
    except ExtractionParseError:
        return extract_ideas(session_result, suggested_next_theme=suggested_next_theme)


# A long extraction over many turns easily exceeds a small max_tokens and gets
# truncated mid-JSON -- and with a reasoning model (e.g. gpt-oss) the hidden
# reasoning tokens eat into the SAME budget, so even 8192 leaves too little for
# the JSON body. So we START generous and, on a *truncation* failure, retry with
# a progressively larger budget before giving up (audit / live feedback).
_EXTRACTION_MAX_TOKENS_LADDER: tuple[int, ...] = (16384, 32768, 65536)


def _is_truncated_json(raw: str) -> bool:
    """True if `raw` looks cut off mid-JSON (open string or unclosed brackets).

    A bigger max_tokens can only help when the response was truncated; a balanced
    but otherwise-invalid response won't be fixed by retrying, so we don't.
    """
    text = _strip_fence(raw)
    depth = 0
    in_str = False
    escape = False
    for ch in text:
        if in_str:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch in "{[":
            depth += 1
        elif ch in "}]":
            depth -= 1
    return in_str or depth > 0


async def extract_ideas_llm(
    adapter: "LLMAdapter",
    session_result: SessionResult,
    theme: str,
    suggested_next_theme: str = DEFAULT_SUGGESTED_NEXT_THEME,
    on_fallback: "Callable[[str, str], None] | None" = None,
    complete_params: dict | None = None,
    max_tokens_ladder: tuple[int, ...] | None = None,
) -> ExtractionResult:
    """LLM-driven section-8 extraction; resilient to truncated reasoning-model output.

    Strategy: request JSON mode with a generous max_tokens; if the response is
    truncated mid-JSON, RETRY with a larger budget (the ladder) before giving up.
    If still truncated, salvage the ideas that parsed; only then fall back to the
    deterministic placeholder. `on_fallback(reason, raw)` is invoked whenever the
    strict parse fails (salvage or placeholder), so callers can surface it.

    `complete_params`, if given, fully controls the request and DISABLES the
    auto-retry ladder (a single attempt). `max_tokens_ladder` overrides the
    default budget ladder. Adapters that ignore unknown params (e.g. FakeAdapter)
    are unaffected.
    """
    messages = build_extraction_messages(session_result, theme, suggested_next_theme)
    if complete_params is not None:
        attempts: list[dict] = [complete_params]
    else:
        ladder = max_tokens_ladder or _EXTRACTION_MAX_TOKENS_LADDER
        attempts = [{"response_format": {"type": "json_object"}, "max_tokens": mt} for mt in ladder]

    last_exc: ExtractionParseError | None = None
    last_raw = ""
    for i, params in enumerate(attempts):
        raw = await adapter.complete(messages, **params)
        last_raw = raw
        try:
            return parse_extraction_strict(raw)
        except ExtractionParseError as exc:
            last_exc = exc
            # Retry with a larger budget only if truncated AND a bigger attempt
            # remains; otherwise stop and salvage.
            if i + 1 < len(attempts) and _is_truncated_json(raw):
                continue
            break

    # Truncated/invalid even at the largest budget: salvage the complete ideas.
    salvaged = salvage_extraction(last_raw, suggested_next_theme=suggested_next_theme)
    if salvaged is not None:
        if on_fallback is not None:
            on_fallback(
                f"応答が途中で切れたため部分復旧しました"
                f"（idea {len(salvaged.ideas)}件 / insight {len(salvaged.insights)}件）: {last_exc}",
                last_raw,
            )
        return salvaged
    if on_fallback is not None:
        on_fallback(str(last_exc), last_raw)
    return extract_ideas(session_result, suggested_next_theme=suggested_next_theme)
