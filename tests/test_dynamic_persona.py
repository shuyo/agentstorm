"""F7 — Dynamic 5th-persona generation tests (FakeAdapter, no live LLM)."""
import json

import pytest

from brainstorm.llm.adapters import FakeAdapter
from brainstorm.personas import load_presets
from brainstorm.personas.dynamic import (
    ANALYSIS_AXES,
    DynamicPersonaError,
    build_generation_messages,
    generate_dynamic_persona,
    parse_generation_response,
)


def _existing_four():
    return list(load_presets()[:4])


def _valid_persona_dict(pid: str = "P-99") -> dict:
    # Note: id is deliberately "wrong" (P-99) to prove coercion to the requested id.
    return {
        "id": pid,
        "name": "週末バンドマンの社労士",
        "summary": "40代・社労士・週末はバンド活動",
        "value_tags": ["制度設計", "現場の声", "意外性"],
        "basic": {
            "age": "40代", "gender": "男性", "location": "福岡",
            "occupation": "社会保険労務士", "family": "既婚・子1人",
            "info_sources": "業界紙とライブハウス仲間",
        },
        "judgment": {
            "priority": "現場の納得感", "risk_stance": "中", "change_attitude": "中立",
        },
        "presence": {
            "hobby": "アマチュアバンドのベース", "hometown_trace": "炭鉱町出身で連帯志向",
            "motto": "段取り八分", "biggest_failure": "独立直後の資金繰り",
            "influence": "祖父の労働組合活動", "contrasting_person": "投資好きの弟",
            "analogy_genre": "音楽系", "weak_point_word": "前例がない",
            "income_feel": "普通", "talk_style": "状況説明から話す",
        },
        "speech": {
            "tone": "穏やかだが筋を通す", "biases": "制度で考えすぎる",
            "never_says": "どうでもいい",
        },
    }


def _valid_response(pid: str = "P-99") -> str:
    return json.dumps({
        "reasoning": {
            "missing_axes": ["立場（第三者・監視側）", "変化への態度（中立）"],
            "why_this_persona": "4名に制度・現場視点の中立者が居ないため",
        },
        "persona": _valid_persona_dict(pid),
    }, ensure_ascii=False)


# ---------------------------------------------------------------------------
# build_generation_messages
# ---------------------------------------------------------------------------

def test_prompt_includes_all_four_existing_personas():
    existing = _existing_four()
    msgs = build_generation_messages(existing, "テスト")
    full = " ".join(m["content"] for m in msgs)
    for p in existing:
        assert p.id in full
        assert p.name in full


def test_prompt_includes_all_five_analysis_axes():
    msgs = build_generation_messages(_existing_four(), "テスト")
    full = " ".join(m["content"] for m in msgs)
    for axis in ANALYSIS_AXES:
        assert axis in full


def test_prompt_includes_theme_and_reasoning_first_instruction():
    msgs = build_generation_messages(_existing_four(), "未来の通勤")
    full = " ".join(m["content"] for m in msgs)
    assert "未来の通勤" in full
    assert "reasoning" in full
    # reasoning must be requested before the persona attributes
    assert full.index("missing_axes") < full.index('"persona"')


def test_prompt_requires_role_label_name_not_personal_name():
    """Dynamic 5th persona must use a role label (no personal name), like the presets."""
    msgs = build_generation_messages(_existing_four(), "テスト")
    full = " ".join(m["content"] for m in msgs)
    assert "個人名" in full and "役割" in full


# ---------------------------------------------------------------------------
# parse_generation_response
# ---------------------------------------------------------------------------

def test_parse_valid_response():
    result = parse_generation_response(_valid_response())
    assert result.persona.name == "週末バンドマンの社労士"
    assert result.reasoning.missing_axes
    assert result.reasoning.why_this_persona


def test_parse_coerces_persona_id_regardless_of_llm_output():
    # LLM returned id "P-99"; parser must force the requested id.
    result = parse_generation_response(_valid_response(pid="P-99"), persona_id="P-dynamic-01")
    assert result.persona.id == "P-dynamic-01"


def test_parse_honors_custom_persona_id():
    result = parse_generation_response(_valid_response(), persona_id="P-dynamic-07")
    assert result.persona.id == "P-dynamic-07"


def test_parse_strips_markdown_fence():
    fenced = f"```json\n{_valid_response()}\n```"
    result = parse_generation_response(fenced)
    assert result.persona.id == "P-dynamic-01"


def test_parse_empty_raises():
    with pytest.raises(DynamicPersonaError):
        parse_generation_response("")


def test_parse_invalid_json_raises():
    with pytest.raises(DynamicPersonaError):
        parse_generation_response("not json")


def test_parse_missing_keys_raises():
    with pytest.raises(DynamicPersonaError):
        parse_generation_response(json.dumps({"persona": _valid_persona_dict()}))


def test_parse_invalid_persona_attributes_raises():
    bad = {
        "reasoning": {"missing_axes": ["x"], "why_this_persona": "y"},
        "persona": {"id": "P-dynamic-01", "name": "incomplete"},  # missing required groups
    }
    with pytest.raises(DynamicPersonaError):
        parse_generation_response(json.dumps(bad))


# ---------------------------------------------------------------------------
# generate_dynamic_persona (async, FakeAdapter)
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_generate_drives_adapter_and_returns_result():
    adapter = FakeAdapter(_valid_response())
    result = await generate_dynamic_persona(adapter, _existing_four(), "テスト")
    assert result.persona.id == "P-dynamic-01"
    assert len(adapter.calls) == 1


@pytest.mark.asyncio
async def test_generate_propagates_parse_error_on_bad_response():
    adapter = FakeAdapter("garbage")
    with pytest.raises(DynamicPersonaError):
        await generate_dynamic_persona(adapter, _existing_four(), "テスト")
