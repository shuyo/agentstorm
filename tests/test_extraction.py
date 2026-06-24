import json

import pytest

from brainstorm.extraction import (
    ExtractionParseError,
    build_extraction_messages,
    extract_ideas,
    extract_ideas_llm,
    parse_extraction_response,
    parse_extraction_strict,
)
from brainstorm.llm.adapters import FakeAdapter
from brainstorm.session.models import SessionResult, Turn


def _turn(turn_id, agent_id="agent-A", text=None):
    return Turn(
        turn_id=turn_id,
        agent_id=agent_id,
        original_text=text or f"これはターン{turn_id}の発言内容です。具体例を交えて話しています。",
        token_count_original=10,
    )


_TRUNCATED_TWO_IDEAS = (
    '{"ideas": ['
    '{"id":"idea-001","summary":"地域辞書で限定語のみ使用","detail":"D1","novelty":"high",'
    '"feasibility":"mid","coverage":2,"origin_stance":"extend",'
    '"sources":[{"agent_id":"agent-P-08","turn":2,"original_text":"地域限定の辞書"}]},'
    '{"id":"idea-002","summary":"逆転発想ジェネレータ","detail":"D2","novelty":"mid",'
    '"feasibility":"low","coverage":1,"origin_stance":"wildcard",'
    '"sources":[{"agent_id":"agent-P-03","turn":4,"original_text":"逆から考える"}]},'
    '{"id":"idea-003","summary":"S3","detail":"これは途中で切れた長い説明で'  # unterminated
)


async def test_extract_ideas_llm_salvages_complete_ideas_from_truncated_json():
    """A response cut mid-JSON should still yield the ideas that DID parse, not the
    deterministic placeholder."""
    from brainstorm.extraction.extractor import salvage_extraction

    # Direct salvage: 2 complete ideas recovered, session_meta synthesized.
    salvaged = salvage_extraction(_TRUNCATED_TWO_IDEAS)
    assert salvaged is not None
    assert [i.id for i in salvaged.ideas] == ["idea-001", "idea-002"]
    assert salvaged.session_meta.total_ideas == 2

    # End to end through extract_ideas_llm: on_fallback fires with the salvage note.
    notes = []
    result = await extract_ideas_llm(
        FakeAdapter(canned_text=_TRUNCATED_TWO_IDEAS),
        SessionResult(turns=[_turn(i) for i in range(1, 5)], termination_reason="turn_limit"),
        theme="テスト",
        on_fallback=lambda reason, raw: notes.append(reason),
    )
    assert len(result.ideas) == 2
    assert notes and "部分復旧" in notes[0]


_FULL_VALID = json.dumps(
    {
        "ideas": [{
            "id": "idea-001", "summary": "S", "detail": "D", "novelty": "high",
            "feasibility": "mid", "coverage": 1, "origin_stance": "extend",
            "sources": [{"agent_id": "agent-A", "turn": 1, "original_text": "x"}],
        }],
        "seeds": ["...という方向性"],
        "insights": [{"summary": "S", "implication": "I", "source_turn": 1}],
        "session_meta": {
            "total_ideas": 1, "total_seeds": 1, "most_generative_persona": "agent-A",
            "most_generative_stance": "extend", "suggested_next_theme": "次のテーマ",
        },
    },
    ensure_ascii=False,
)


async def test_extract_ideas_llm_retries_with_larger_budget_on_truncation():
    """A reasoning model that truncates at a small budget should succeed once the
    ladder escalates max_tokens."""
    class _GrowingAdapter:
        def __init__(self):
            self.calls = []

        async def complete(self, messages, **params):
            mt = params.get("max_tokens", 0)
            self.calls.append(mt)
            return _FULL_VALID if mt >= 32768 else _TRUNCATED_TWO_IDEAS

        async def stream(self, messages, **params):
            yield _FULL_VALID

    adapter = _GrowingAdapter()
    result = await extract_ideas_llm(
        adapter,
        SessionResult(turns=[_turn(i) for i in range(1, 5)], termination_reason="turn_limit"),
        theme="テスト",
    )
    # Got the FULL result (1 idea + 1 insight), not the 2-idea salvage of the truncated body.
    assert len(result.ideas) == 1 and len(result.insights) == 1
    assert result.session_meta.suggested_next_theme == "次のテーマ"
    assert adapter.calls == [16384, 32768]  # escalated once after truncation


async def test_extract_ideas_llm_falls_back_when_nothing_salvageable():
    """If even the first idea is incomplete, salvage returns None -> deterministic."""
    from brainstorm.extraction.extractor import salvage_extraction

    truncated_first = '{"ideas": [{"id":"idea-001","summary":"切れた'
    assert salvage_extraction(truncated_first) is None
    notes = []
    result = await extract_ideas_llm(
        FakeAdapter(canned_text=truncated_first),
        SessionResult(turns=[_turn(i) for i in range(1, 5)], termination_reason="turn_limit"),
        theme="テスト",
        on_fallback=lambda reason, raw: notes.append(reason),
    )
    # deterministic placeholder still yields a valid-shape result
    assert result.session_meta is not None
    assert notes  # fallback was surfaced


def test_extract_ideas_buckets_turns_deterministically_by_position():
    # turn_id % 4 -> 0:idea(turn4,8), 1:seed(turn1,5), 2:insight(turn2,6), 3:noise(turn3,7)
    turns = [_turn(i) for i in range(1, 9)]
    result = extract_ideas(SessionResult(turns=turns, termination_reason="turn_limit"))

    assert len(result.ideas) == 2  # turn_id 4, 8
    assert {idea.sources[0].turn for idea in result.ideas} == {4, 8}
    assert len(result.seeds) == 2  # turn_id 1, 5
    assert len(result.insights) == 2  # turn_id 2, 6
    # turn_id 3, 7 -> noise, dropped
    assert result.session_meta.total_ideas == 2
    assert result.session_meta.total_seeds == 2


def test_extract_ideas_is_deterministic_for_the_same_input():
    turns = [_turn(i) for i in range(1, 7)]
    session_result = SessionResult(turns=turns, termination_reason="turn_limit")

    first = extract_ideas(session_result)
    second = extract_ideas(session_result)

    assert first.model_dump() == second.model_dump()


def test_extract_ideas_session_meta_reports_most_generative_persona():
    turns = [_turn(1, "agent-A"), _turn(2, "agent-A"), _turn(3, "agent-B"), _turn(4, "agent-A")]
    result = extract_ideas(SessionResult(turns=turns, termination_reason="turn_limit"))

    assert result.session_meta.most_generative_persona == "agent-A"


def test_extract_ideas_uses_supplied_suggested_next_theme():
    turns = [_turn(1)]
    result = extract_ideas(
        SessionResult(turns=turns, termination_reason="turn_limit"),
        suggested_next_theme="次は深掘りブレスト",
    )

    assert result.session_meta.suggested_next_theme == "次は深掘りブレスト"


def test_extract_ideas_idea_sources_carry_original_text_and_agent():
    turns = [_turn(4, agent_id="agent-X", text="これは具体的な新サービスの提案です")]
    result = extract_ideas(SessionResult(turns=turns, termination_reason="turn_limit"))

    assert len(result.ideas) == 1
    source = result.ideas[0].sources[0]
    assert source.agent_id == "agent-X"
    assert source.turn == 4
    assert source.original_text == "これは具体的な新サービスの提案です"


# --- F10: LLM-based extraction ----------------------------------------------

_VALID_EXTRACTION_JSON = json.dumps({
    "ideas": [{
        "id": "idea-001",
        "summary": "結果保証型サブスク",
        "detail": "KPI達成で追加報酬を払う成果連動課金",
        "novelty": "high",
        "feasibility": "mid",
        "coverage": 2,
        "origin_stance": "extend",
        "sources": [{"agent_id": "agent-A", "turn": 2, "original_text": "成果連動課金にしよう"}],
    }],
    "seeds": ["解約時の利用残高を返金するという方向性"],
    "insights": [{
        "summary": "顧客はツールより結果を求める",
        "implication": "価値実感の設計が継続課金の前提になる",
        "source_turn": 1,
    }],
    "session_meta": {
        "total_ideas": 1,
        "total_seeds": 1,
        "most_generative_persona": "agent-A",
        "most_generative_stance": "extend",
        "suggested_next_theme": "成果連動課金の設計を深掘りする",
    },
}, ensure_ascii=False)


def _session():
    turns = [
        _turn(1, "agent-A", "顧客はツールより結果を求める"),
        _turn(2, "agent-A", "成果連動課金にしよう"),
    ]
    return SessionResult(turns=turns, termination_reason="turn_limit")


def test_build_extraction_messages_includes_transcript_rubric_and_axes():
    msgs = build_extraction_messages(_session(), "SaaSの課金")
    full = " ".join(m["content"] for m in msgs)
    assert "SaaSの課金" in full
    assert "成果連動課金にしよう" in full          # transcript
    for label in ("idea", "seed", "insight", "noise"):  # 8-1 rubric
        assert label in full
    for axis in ("novelty", "feasibility", "coverage", "origin_stance"):  # 8-2 axes
        assert axis in full


def test_parse_extraction_response_valid_json():
    result = parse_extraction_response(_VALID_EXTRACTION_JSON, _session())
    assert len(result.ideas) == 1
    assert result.ideas[0].summary == "結果保証型サブスク"
    assert result.ideas[0].novelty == "high"
    assert result.session_meta.suggested_next_theme == "成果連動課金の設計を深掘りする"


def test_parse_extraction_response_strips_markdown_fence():
    result = parse_extraction_response(f"```json\n{_VALID_EXTRACTION_JSON}\n```", _session())
    assert result.ideas[0].id == "idea-001"


def test_parse_extraction_response_falls_back_on_invalid_json():
    # Garbage -> deterministic fallback (always valid shape, never crashes)
    result = parse_extraction_response("not json at all", _session(),
                                       suggested_next_theme="フォールバックテーマ")
    assert isinstance(result.ideas, list)
    assert result.session_meta.suggested_next_theme == "フォールバックテーマ"


def test_parse_extraction_response_falls_back_on_empty():
    result = parse_extraction_response("", _session(), suggested_next_theme="空応答テーマ")
    assert result.session_meta.suggested_next_theme == "空応答テーマ"


def test_parse_extraction_response_falls_back_on_schema_mismatch():
    # Valid JSON but wrong shape (missing session_meta etc.) -> fallback
    result = parse_extraction_response('{"ideas": "not a list"}', _session())
    assert isinstance(result.ideas, list)  # came from deterministic fallback


@pytest.mark.asyncio
async def test_extract_ideas_llm_drives_adapter_and_returns_parsed_result():
    adapter = FakeAdapter(_VALID_EXTRACTION_JSON)
    result = await extract_ideas_llm(adapter, _session(), "SaaSの課金")
    assert result.ideas[0].summary == "結果保証型サブスク"
    assert len(adapter.calls) == 1


@pytest.mark.asyncio
async def test_extract_ideas_llm_falls_back_on_bad_adapter_output():
    adapter = FakeAdapter("garbage")
    result = await extract_ideas_llm(adapter, _session(), "SaaSの課金")
    # Deterministic fallback still yields a valid ExtractionResult
    assert result.session_meta.total_ideas == len(result.ideas)


# --- strict parse + fallback visibility -------------------------------------

def test_parse_extraction_strict_raises_on_invalid_json():
    with pytest.raises(ExtractionParseError):
        parse_extraction_strict("not json")


def test_parse_extraction_strict_raises_on_empty():
    with pytest.raises(ExtractionParseError):
        parse_extraction_strict("")


def test_parse_extraction_strict_raises_on_schema_mismatch():
    with pytest.raises(ExtractionParseError):
        parse_extraction_strict('{"ideas": "not a list"}')


def test_parse_extraction_strict_normalizes_japanese_levels_and_stance():
    # A JP-speaking model writes 高/中/低 and Japanese stance / "2人" coverage;
    # strict parse should normalize these instead of rejecting them.
    jp = json.dumps({
        "ideas": [{
            "id": "idea-001", "summary": "案", "detail": "詳細",
            "novelty": "高", "feasibility": "中", "coverage": "2人", "origin_stance": "発展",
            "sources": [{"agent_id": "a", "turn": 1, "original_text": "x"}],
        }],
        "seeds": [], "insights": [],
        "session_meta": {
            "total_ideas": 1, "total_seeds": 0,
            "most_generative_persona": "a", "most_generative_stance": "賛成",
            "suggested_next_theme": "次",
        },
    }, ensure_ascii=False)
    result = parse_extraction_strict(jp)
    assert result.ideas[0].novelty == "high"
    assert result.ideas[0].feasibility == "mid"
    assert result.ideas[0].coverage == 2
    assert result.ideas[0].origin_stance == "extend"
    assert result.session_meta.most_generative_stance == "agree"


@pytest.mark.asyncio
async def test_extract_ideas_llm_invokes_on_fallback_with_reason():
    seen = {}

    def cb(reason: str, raw: str) -> None:
        seen["reason"] = reason
        seen["raw"] = raw

    adapter = FakeAdapter("not valid json")
    await extract_ideas_llm(adapter, _session(), "テーマ", on_fallback=cb)
    assert "reason" in seen
    assert "not valid json" in seen["raw"]
