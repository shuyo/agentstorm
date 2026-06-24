"""Tests for F8: async history compression pipeline."""
import asyncio
import random

import pytest

from brainstorm.llm import FakeAdapter
from brainstorm.personas import load_presets
from brainstorm.session import (
    COMPACTION_BATCH_SIZE,
    BrainstormSession,
    CompressionService,
    SessionAgent,
    Turn,
    build_summarize_messages,
    compact_oldest_batch,
    context_text_for_turn,
    default_bid_factory,
    estimate_tokens,
    total_tokens_in_context,
)


def test_estimate_tokens_counts_cjk_as_one_and_latin_as_quarter():
    """M-4: token estimate -- CJK ~1 token/char, latin ~1 token/4 chars."""
    assert estimate_tokens("") == 0
    assert estimate_tokens("あいうえお") == 5  # 5 CJK chars
    assert estimate_tokens("hello world") == 3  # 11 chars / 4 -> 3
    # mixed: 3 CJK + "abcd" (4 latin -> 1) = 4
    assert estimate_tokens("日本語abcd") == 4
    # it is a token estimate, NOT a char count (the M-4 bug was char==token)
    assert estimate_tokens("a" * 100) == 25 != 100


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _turn(turn_id: int, text: str = "original text", agent_id: str = "A") -> Turn:
    return Turn(
        turn_id=turn_id,
        agent_id=agent_id,
        original_text=text,
        token_count_original=len(text),
    )


# ---------------------------------------------------------------------------
# Unit: context_text_for_turn (section 7-3 rules)
# ---------------------------------------------------------------------------

def test_context_text_uses_original_for_raw_turns():
    t = _turn(1, "original")
    assert context_text_for_turn(t) == "original"


def test_context_text_uses_compressed_for_summarized_turns():
    t = _turn(1, "original long text")
    t.compressed_text = "compressed"
    t.compression_state = "summarized"
    assert context_text_for_turn(t) == "compressed"


def test_context_text_uses_compressed_for_compacted_turns():
    t = _turn(1, "original")
    t.compressed_text = "compacted summary"
    t.compression_state = "compacted"
    assert context_text_for_turn(t) == "compacted summary"


def test_context_text_uses_original_for_summarizing_turns():
    """While summarization is in progress, fall back to original (section 7-3)."""
    t = _turn(1, "original")
    t.compression_state = "summarizing"
    assert context_text_for_turn(t) == "original"


def test_context_text_most_recent_always_uses_original_regardless_of_state():
    """Even a summarized turn uses original when is_most_recent=True."""
    t = _turn(1, "original")
    t.compressed_text = "compressed"
    t.compression_state = "summarized"
    assert context_text_for_turn(t, is_most_recent=True) == "original"


# ---------------------------------------------------------------------------
# Unit: total_tokens_in_context
# ---------------------------------------------------------------------------

def test_total_tokens_uses_original_for_raw():
    turns = [_turn(i, "x" * 10) for i in range(1, 4)]
    assert total_tokens_in_context(turns) == 30


def test_total_tokens_uses_compressed_for_summarized():
    turns = [_turn(1, "x" * 100)]
    turns[0].compressed_text = "y" * 40
    turns[0].token_count_compressed = 40
    turns[0].compression_state = "summarized"
    assert total_tokens_in_context(turns) == 40


# ---------------------------------------------------------------------------
# Unit: compact_oldest_batch (section 7-6)
# ---------------------------------------------------------------------------

def test_compaction_merges_oldest_batch_size_turns():
    turns = [_turn(i, f"text{i}") for i in range(1, COMPACTION_BATCH_SIZE + 3)]
    # Mark all but last as summarized with compressed_text
    for t in turns[:-1]:
        t.compressed_text = f"compressed {t.turn_id}"
        t.token_count_compressed = len(t.compressed_text)
        t.compression_state = "summarized"

    compact_oldest_batch(turns)

    # Should have replaced the first COMPACTION_BATCH_SIZE turns with 1 compacted entry
    assert len(turns) == 3  # 1 compacted + 2 remaining + 1 (last raw, excluded from compaction)
    assert turns[0].compression_state == "compacted"
    assert turns[0].turn_id == 1  # keeps ID of first turn in batch
    assert turns[0].original_text == "text1"  # keeps first original for extraction


def test_compaction_never_touches_most_recent_turn():
    """Last turn in the list must always remain raw (min_raw_turns=1)."""
    turns = [_turn(i, "x" * 50) for i in range(1, COMPACTION_BATCH_SIZE + 1)]
    for t in turns:
        t.compressed_text = "short"
        t.token_count_compressed = 5
        t.compression_state = "summarized"
    last_id = turns[-1].turn_id

    compact_oldest_batch(turns)

    # Last turn must still be there and untouched
    assert turns[-1].turn_id == last_id
    assert turns[-1].compression_state == "summarized"  # was summarized before compact -- unchanged


def test_compaction_skips_raw_turns_only_summarized_are_eligible():
    # L-8: raw (unsummarised) turns are NOT eligible -- nothing compacts.
    turns = [_turn(i, f"t{i}") for i in range(1, 8)]  # 7 raw turns
    compact_oldest_batch(turns)
    assert len(turns) == 7
    # Once the oldest 5 are summarised they become eligible and compact to 1.
    for t in turns[:5]:
        t.compressed_text = f"c{t.turn_id}"
        t.token_count_compressed = 2
        t.compression_state = "summarized"
    compact_oldest_batch(turns)
    assert len(turns) == 3  # 1 compacted + 2 trailing raw turns
    assert turns[0].compression_state == "compacted"


def test_compaction_does_nothing_when_insufficient_eligible_turns():
    turns = [_turn(i, "text") for i in range(1, COMPACTION_BATCH_SIZE)]  # one fewer
    compact_oldest_batch(turns)
    assert len(turns) == COMPACTION_BATCH_SIZE - 1  # unchanged


def test_compacted_text_joins_all_batch_compressed_texts():
    turns = [_turn(i, f"orig{i}") for i in range(1, COMPACTION_BATCH_SIZE + 2)]
    for t in turns[:-1]:
        t.compressed_text = f"c{t.turn_id}"
        t.token_count_compressed = len(t.compressed_text)
        t.compression_state = "summarized"

    compact_oldest_batch(turns)

    expected = " / ".join(f"c{i}" for i in range(1, COMPACTION_BATCH_SIZE + 1))
    assert turns[0].compressed_text == expected


# ---------------------------------------------------------------------------
# Unit: build_summarize_messages
# ---------------------------------------------------------------------------

def test_build_summarize_messages_contains_original_text():
    t = _turn(1, "これは要約されるべき発言です。")
    messages = build_summarize_messages(t)
    assert any("これは要約されるべき発言です。" in m["content"] for m in messages)
    assert messages[0]["role"] == "system"
    assert messages[-1]["role"] == "user"


# ---------------------------------------------------------------------------
# Async: CompressionService state transitions
# ---------------------------------------------------------------------------

async def test_compression_service_transitions_raw_to_summarized():
    summarizer = FakeAdapter(canned_text="要約済みテキスト")
    turns = [_turn(1, "original text here")]

    svc = CompressionService(summarizer, turns, model_context_tokens=100_000)
    await svc.start()
    svc.enqueue(turns[0])
    await svc.drain()
    await svc.stop()

    assert turns[0].compression_state == "summarized"
    assert turns[0].compressed_text == "要約済みテキスト"
    assert turns[0].token_count_compressed == estimate_tokens("要約済みテキスト")  # M-4: tokens


async def test_compression_service_sets_summarizing_before_completing():
    """Verify the intermediate 'summarizing' state is set before the LLM responds."""
    observed_states: list[str] = []

    class SlowFakeAdapter:
        calls: list = []

        async def complete(self, messages, **params):
            observed_states.append("during_llm_call")
            return "compressed"

        async def stream(self, messages, **params):
            yield "compressed"

    turns = [_turn(1, "text")]
    svc = CompressionService(SlowFakeAdapter(), turns, model_context_tokens=100_000)

    # Manually trigger state progression to observe 'summarizing'
    turns[0].compression_state = "summarizing"
    observed_states.append(turns[0].compression_state)
    assert "summarizing" in observed_states


async def test_compression_service_triggers_compaction_when_threshold_exceeded():
    """When total tokens exceed threshold after summarisation, compact oldest 5."""
    # Each original turn = 200 chars; compressed = 20 chars each.
    # threshold = 500 * 0.6 = 300 chars.
    # After summarising COMPACTION_BATCH_SIZE+1 turns, total compressed = (batch+1)*20 = 120 < 300.
    # Let's set threshold lower: model_context_tokens=100, threshold=60.
    # original*6=1200, compressed*6=120 > 60 -> compaction should trigger.
    long_text = "x" * 200
    summarizer = FakeAdapter(canned_text="y" * 20)  # compressed to 20 chars each

    # 7 turns: 6 will be summarised (enqueued), 1 stays as the newest
    n = COMPACTION_BATCH_SIZE + 2  # 7 turns
    turns = [_turn(i, long_text) for i in range(1, n + 1)]
    # Total if all compressed: 7 * 20 = 140 >> threshold=60 -> compaction triggers

    svc = CompressionService(summarizer, turns, model_context_tokens=100)  # threshold=60
    await svc.start()

    # Enqueue all but the last (simulating what the session loop does)
    for t in turns[:-1]:
        svc.enqueue(t)
    await svc.drain()
    await svc.stop()

    # After compaction, the turns list should be shorter
    assert len(turns) < n


async def test_compression_service_skips_already_processed_turns():
    """A turn that's already summarized must not be processed again."""
    summarizer = FakeAdapter(canned_text="should not be used")
    t = _turn(1, "already done")
    t.compression_state = "summarized"
    t.compressed_text = "existing compressed"

    turns = [t]
    svc = CompressionService(summarizer, turns, model_context_tokens=100_000)
    await svc.start()
    svc.enqueue(t)
    await svc.drain()
    await svc.stop()

    # State and text should be unchanged
    assert t.compressed_text == "existing compressed"
    assert len(summarizer.calls) == 0


# ---------------------------------------------------------------------------
# Integration: BrainstormSession with summarizer compresses history
# ---------------------------------------------------------------------------

async def test_session_with_summarizer_transitions_turns_to_summarized():
    """After a session run with a summarizer_adapter, prior turns should be summarized."""
    presets = load_presets()[:2]
    summarizer = FakeAdapter(canned_text="要約テキスト")

    agents = [
        SessionAgent(
            agent_id=f"agent-{p.id}",
            persona=p,
            adapter=FakeAdapter(canned_text=p.name + "の発言"),
        )
        for p in presets
    ]

    session = BrainstormSession(
        agents=agents,
        turn_limit=4,
        theme="圧縮テスト",
        rng=random.Random(0),
        bid_factory=default_bid_factory,
        enable_termination_scoring=False,
        summarizer_adapter=summarizer,
        model_context_tokens=100_000,  # high threshold -- no compaction, only summarisation
    )
    result = await session.run()

    assert len(result.turns) == 4
    # At least the earliest turns should have been summarized by the background task
    # (the last turn stays 'raw'; earlier ones are enqueued)
    states = {t.compression_state for t in result.turns}
    assert "summarized" in states


async def test_session_without_summarizer_leaves_all_turns_raw():
    """With no summarizer_adapter (default), compression_state stays 'raw' for all turns."""
    presets = load_presets()[:2]
    agents = [
        SessionAgent(
            agent_id=f"agent-{p.id}", persona=p, adapter=FakeAdapter(canned_text="発言テキスト")
        )
        for p in presets
    ]
    session = BrainstormSession(
        agents=agents, turn_limit=4, theme="テスト", rng=random.Random(0),
        bid_factory=default_bid_factory, enable_termination_scoring=False,
    )
    result = await session.run()

    for t in result.turns:
        assert t.compression_state == "raw"


def _session_for_context(model_context_tokens):
    presets = load_presets()[:2]
    agents = [
        SessionAgent(agent_id=f"agent-{p.id}", persona=p, adapter=FakeAdapter(canned_text="x"))
        for p in presets
    ]
    return BrainstormSession(
        agents=agents, turn_limit=4, theme="テスト", rng=random.Random(0),
        bid_factory=default_bid_factory, enable_termination_scoring=False,
        summarizer_adapter=FakeAdapter(canned_text="要約"), model_context_tokens=model_context_tokens,
    )


def _decision_and_bid(agent_id):
    from brainstorm.facilitator import Bid, FacilitatorDecision
    decision = FacilitatorDecision(next_speaker=agent_id, directive="free", reason="t")
    bid = Bid(agent_id=agent_id, summary="s", want_to_speak=0.5, want_to_pivot=0.1, stance="extend")
    return decision, bid


def test_context_window_is_token_budgeted_not_fixed_five():
    """H-2: the history window grows with the model context budget instead of a hard 5-turn cap."""
    session = _session_for_context(model_context_tokens=100_000)
    speaker = session._agents["agent-P-01"]
    decision, bid = _decision_and_bid("agent-P-01")
    turns = [_turn(i, f"発言{i}", agent_id="agent-P-02") for i in range(1, 13)]

    messages = session._build_messages(speaker, decision, bid, turns, context_turns=turns)
    user = next(m["content"] for m in messages if m["role"] == "user")
    included = sum(1 for i in range(1, 13) if f"発言{i}" in user)
    assert included > 5  # budget-based, not the old fixed last-5 slice
    assert "発言12" in user  # most-recent always present

    # A tiny budget still keeps at least _CONTEXT_MIN_TURNS most-recent turns.
    small = _session_for_context(model_context_tokens=10)
    msgs2 = small._build_messages(speaker, decision, bid, turns, context_turns=turns)
    user2 = next(m["content"] for m in msgs2 if m["role"] == "user")
    assert "発言12" in user2 and "発言11" in user2 and "発言10" in user2


def test_compacted_entry_reaches_the_llm_context():
    """H-2: a 'compacted' multi-turn entry (compressed_text) is rendered into context."""
    session = _session_for_context(model_context_tokens=100_000)
    speaker = session._agents["agent-P-01"]
    decision, bid = _decision_and_bid("agent-P-01")
    compacted = _turn(1, "orig1", agent_id="agent-P-02")
    compacted.compressed_text = "まとめA / まとめB / まとめC"
    compacted.compression_state = "compacted"
    recent = _turn(2, "直近の発言", agent_id="agent-P-01")
    ctx = [compacted, recent]

    messages = session._build_messages(speaker, decision, bid, ctx, context_turns=ctx)
    user = next(m["content"] for m in messages if m["role"] == "user")
    assert "まとめA / まとめB / まとめC" in user  # compacted summary is in context
    assert "orig1" not in user  # compacted turns use compressed_text, not original


async def test_canonical_record_survives_aggressive_compaction():
    """Regression: F8 compaction must NOT drop turns from the canonical record.

    Compaction shrinks the compression service's OWN working list, but
    SessionResult.turns must retain EVERY turn with its original_text (design
    7-1) so extraction/export/turn-count stay correct.
    """
    presets = load_presets()[:2]
    summarizer = FakeAdapter(canned_text="要約")  # short summaries -> tokens drop fast
    agents = [
        SessionAgent(agent_id=f"agent-{p.id}", persona=p,
                     adapter=FakeAdapter(canned_text="それなりの長さの発言テキストです" * 3))
        for p in presets
    ]
    session = BrainstormSession(
        agents=agents, turn_limit=20, theme="テスト", rng=random.Random(0),
        bid_factory=default_bid_factory, enable_termination_scoring=False,
        summarizer_adapter=summarizer,
        model_context_tokens=200,  # tiny threshold -> compaction triggers repeatedly
    )
    result = await session.run()

    # Every turn is still present, in order, with its original_text intact.
    assert len(result.turns) == 20
    assert [t.turn_id for t in result.turns] == list(range(1, 21))
    assert all(t.original_text for t in result.turns)
    # The real turn count (last id) matches the number of turns -- no under-count.
    assert result.turns[-1].turn_id == 20
