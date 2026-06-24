"""F16 — Post-session quality evaluation (LLM-as-judge) tests."""
import json

import pytest

from brainstorm.llm.adapters import FakeAdapter
from brainstorm.session.models import Turn
from brainstorm.session.quality import (
    SessionQualityReport,
    build_judge_messages,
    evaluate_session_quality,
    parse_judge_response,
)


def _turn(tid: int, agent_id: str, text: str) -> Turn:
    return Turn(turn_id=tid, agent_id=agent_id, original_text=text, token_count_original=len(text))


_VALID_JSON = json.dumps({
    "naturalness": 3,
    "naturalness_comment": "制御文の混入が一部あった",
    "idea_generation": 4,
    "idea_generation_comment": "具体案が複数出ていた",
    "theme_relevance": 5,
    "theme_relevance_comment": "テーマに沿っていた",
    "persona_fidelity": 4,
    "persona_fidelity_comment": "概ね立場相応だが一部専門用語の逸脱あり",
    "overall_comment": "概ね良好",
    "improvement_suggestions": ["自分語りを減らす", "話題を広げる"],
})


# ---------------------------------------------------------------------------
# SessionQualityReport model
# ---------------------------------------------------------------------------

def test_report_average_score():
    # 4-axis average: (3+4+5+4)/4 = 4.0
    r = SessionQualityReport(naturalness=3, idea_generation=4, theme_relevance=5, persona_fidelity=4)
    assert r.average_score == 4.0


def test_report_parse_failed_when_all_zero():
    r = SessionQualityReport(naturalness=0, idea_generation=0, theme_relevance=0, persona_fidelity=0)
    assert r.parse_failed is True


def test_report_not_parse_failed_with_scores():
    r = SessionQualityReport(naturalness=1, idea_generation=0, theme_relevance=0, persona_fidelity=0)
    assert r.parse_failed is False


def test_report_rejects_out_of_range_score():
    with pytest.raises(Exception):
        SessionQualityReport(naturalness=6, idea_generation=3, theme_relevance=3, persona_fidelity=3)


# ---------------------------------------------------------------------------
# build_judge_messages
# ---------------------------------------------------------------------------

def test_build_judge_messages_includes_theme_and_transcript():
    turns = [_turn(1, "a1", "アイデアX"), _turn(2, "a2", "アイデアY")]
    msgs = build_judge_messages(turns, "テストテーマ")
    full = " ".join(m["content"] for m in msgs)
    assert "テストテーマ" in full
    assert "アイデアX" in full
    assert "アイデアY" in full
    assert "naturalness" in full
    assert "idea_generation" in full
    assert "theme_relevance" in full
    assert "persona_fidelity" in full


def test_build_judge_messages_empty_turns():
    msgs = build_judge_messages([], "テーマ")
    full = " ".join(m["content"] for m in msgs)
    assert "(発言なし)" in full


def test_build_judge_messages_includes_agent_roster_when_provided():
    turns = [_turn(1, "a1", "アイデアX")]
    profiles = {"a1": "高校生（17歳・Z世代）"}
    msgs = build_judge_messages(turns, "テーマ", profiles)
    full = " ".join(m["content"] for m in msgs)
    assert "高校生（17歳・Z世代）" in full
    assert "a1" in full


# ---------------------------------------------------------------------------
# parse_judge_response
# ---------------------------------------------------------------------------

def test_parse_valid_json():
    r = parse_judge_response(_VALID_JSON)
    assert r.naturalness == 3
    assert r.idea_generation == 4
    assert r.theme_relevance == 5
    assert r.persona_fidelity == 4
    assert r.improvement_suggestions == ["自分語りを減らす", "話題を広げる"]
    assert r.parse_failed is False


def test_parse_missing_persona_fidelity_defaults_to_zero():
    # Backward-compat: a judge that omits the new axis still parses (0).
    legacy = json.dumps({
        "naturalness": 4, "idea_generation": 4, "theme_relevance": 4,
        "overall_comment": "ok", "improvement_suggestions": [],
    })
    r = parse_judge_response(legacy)
    assert r.persona_fidelity == 0
    assert r.parse_failed is False  # other axes are non-zero


def test_parse_with_markdown_fence():
    r = parse_judge_response(f"```json\n{_VALID_JSON}\n```")
    assert r.naturalness == 3
    assert r.parse_failed is False


def test_parse_empty_returns_parse_failed():
    r = parse_judge_response("")
    assert r.parse_failed is True


def test_parse_invalid_json_returns_parse_failed():
    r = parse_judge_response("これはJSONではありません")
    assert r.parse_failed is True
    assert "could not be parsed" in r.overall_comment


def test_parse_non_object_json_returns_parse_failed():
    r = parse_judge_response("[1, 2, 3]")
    assert r.parse_failed is True


def test_parse_missing_fields_defaults_to_zero():
    r = parse_judge_response('{"naturalness": 2}')
    assert r.naturalness == 2
    assert r.idea_generation == 0
    assert r.theme_relevance == 0


# ---------------------------------------------------------------------------
# evaluate_session_quality (async, with FakeAdapter)
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_evaluate_session_quality_valid():
    judge = FakeAdapter(_VALID_JSON)
    turns = [_turn(1, "a1", "案1"), _turn(2, "a2", "案2")]
    report = await evaluate_session_quality(judge, turns, "テーマ")
    assert report.naturalness == 3
    assert report.average_score == 4.0
    # judge was actually called with the transcript
    assert len(judge.calls) == 1


@pytest.mark.asyncio
async def test_evaluate_session_quality_handles_bad_judge():
    judge = FakeAdapter("garbage not json")
    turns = [_turn(1, "a1", "案1")]
    report = await evaluate_session_quality(judge, turns, "テーマ")
    assert report.parse_failed is True
