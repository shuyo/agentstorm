"""Async history compression pipeline, per design doc sections 7-2/7-3/7-4/7-5/7-6.

Architecture
------------
CompressionService wraps an asyncio.Queue and runs as a background task
(started via `start()`, stopped via `stop()`).  The main session loop calls
`enqueue(turn)` after each completed turn to hand off the *previous* turn for
summarisation; the most-recent turn always stays 'raw' until superseded.

State machine (section 7-2):
  raw          → [enqueue] → summarizing → [LLM done] → summarized
  5 summarized turns (oldest-first, excluding newest raw) → compacted

Context assembly (section 7-3):
  use `context_text_for_turn(turn)` instead of turn.original_text directly:
  - most-recent turn:  always original_text (caller's responsibility)
  - summarized/compacted: compressed_text
  - raw/summarizing:   original_text

Compaction (section 7-6):
  Oldest COMPACTION_BATCH_SIZE (5) 'summarized' turns (NOT the most-recent
  turn) are merged into a single 'compacted' entry.  The
  compacted entry's original_text preserves only the first turn's original
  (for post-session idea extraction); its compressed_text is the summaries
  joined with ' / '.
"""
from __future__ import annotations

import asyncio
import re
from typing import TYPE_CHECKING

from brainstorm.llm import LLMAdapter, Message
from brainstorm.session.models import Turn

if TYPE_CHECKING:
    pass

COMPACTION_BATCH_SIZE: int = 5

# --- token estimation --------------------------------------------------------
# CJK ranges: hiragana/katakana, CJK unified ideographs (+ ext A), full/half-width
# forms, CJK symbols & punctuation.
_CJK_RE = re.compile(r"[぀-ヿ㐀-䶿一-鿿＀-￯　-〿]")


def estimate_tokens(text: str) -> int:
    """Rough token count for mixed Japanese/English text (no tokenizer dependency).

    CJK characters are counted ~1 token each; remaining characters (latin,
    digits, spaces, punctuation) ~1 token per 4 chars. This is an approximation,
    but a far more faithful proxy than raw len(): the §7-6 compression threshold
    is `model_context * 0.6` measured in TOKENS, so the per-turn counts compared
    against it must be in tokens too (audit M-4). Deterministic and offline, so
    it stays unit-testable with no LLM/tokenizer call.
    """
    if not text:
        return 0
    cjk = len(_CJK_RE.findall(text))
    other = len(text) - cjk
    return cjk + (other + 3) // 4

# --- section 7-5 summarisation prompt ----------------------------------------

def build_summarize_messages(turn: Turn) -> list[Message]:
    """Per section 7-5: compress a single utterance to 40-60 % of its length."""
    system = (
        "あなたは会話記録の要約専門AIです。"
        "次のルールで発言を要約してください：\n"
        "- ですます調 → である調\n"
        "- フィラー・繰り返し・言い直しを除去\n"
        "- 具体例は最も鮮明な1つだけ残す\n"
        "- 感情・語気のトーンは保持する\n"
        "- 固有名詞・数字は削らない\n"
        "- 目標：元の40〜60%の文字数\n"
        "要約した文のみ出力し、前置きや説明は不要です。"
    )
    user = f"次の発言を要約してください：\n\n{turn.original_text}"
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


# --- context assembly helper (section 7-3) -----------------------------------

def context_text_for_turn(turn: Turn, is_most_recent: bool = False) -> str:
    """Return the text to use for this turn when building LLM context.

    Most-recent turn always uses original_text (section 7-3 'min_raw_turns=1').
    Summarized/compacted turns use compressed_text.
    Raw or still-summarizing turns fall back to original_text.
    """
    if is_most_recent:
        return turn.original_text
    if turn.compression_state in ("summarized", "compacted") and turn.compressed_text:
        return turn.compressed_text
    return turn.original_text


# --- token counting ----------------------------------------------------------

def total_tokens_in_context(turns: list[Turn]) -> int:
    """Sum of effective token counts for all turns (compressed when available)."""
    total = 0
    for t in turns:
        if t.compression_state in ("summarized", "compacted") and t.token_count_compressed is not None:
            total += t.token_count_compressed
        else:
            total += t.token_count_original
    return total


# --- compaction (section 7-6) ------------------------------------------------

def compact_oldest_batch(turns: list[Turn]) -> None:
    """Merge the oldest COMPACTION_BATCH_SIZE compactable turns in-place.

    'Compactable' = summarized, and NOT the last element (which must stay raw
    per min_raw_turns=1).  Does nothing if fewer than COMPACTION_BATCH_SIZE
    eligible turns exist.
    """
    # Exclude the very last turn (must always be kept raw). Only 'summarized'
    # turns are eligible: compaction follows summarisation in the pipeline
    # (§7-4/7-6), so merging still-raw (full-length) turns would bloat the
    # compacted entry. Raw turns wait until the async summariser processes them
    # (audit L-8).
    eligible_indices = [
        i for i, t in enumerate(turns[:-1])
        if t.compression_state == "summarized"
    ]
    if len(eligible_indices) < COMPACTION_BATCH_SIZE:
        return

    batch_indices = eligible_indices[:COMPACTION_BATCH_SIZE]
    batch = [turns[i] for i in batch_indices]

    compact_text = " / ".join(
        t.compressed_text if t.compressed_text else t.original_text
        for t in batch
    )
    compacted = Turn(
        turn_id=batch[0].turn_id,
        agent_id=batch[0].agent_id,
        original_text=batch[0].original_text,  # kept for post-session extraction
        compressed_text=compact_text,
        compression_state="compacted",
        token_count_original=sum(t.token_count_original for t in batch),
        token_count_compressed=estimate_tokens(compact_text),
    )
    # Replace the batch with the single compacted entry (list mutation)
    first = batch_indices[0]
    last = batch_indices[-1]
    turns[first : last + 1] = [compacted]


# --- async service -----------------------------------------------------------

class CompressionService:
    """Background asyncio task that summarises turns and triggers compaction.

    Usage::

        svc = CompressionService(summarizer, turns, model_context_tokens=8000)
        await svc.start()
        # ... after each new turn N:
        svc.enqueue(turns[-2])   # enqueue turn N-1; turn N stays raw
        # ... at session end:
        await svc.stop()
    """

    def __init__(
        self,
        summarizer: LLMAdapter,
        turns: list[Turn],  # shared reference; mutated in place
        model_context_tokens: int = 8000,
    ) -> None:
        self._summarizer = summarizer
        self._turns = turns
        self._threshold = model_context_tokens * 0.6
        self._queue: asyncio.Queue[Turn] = asyncio.Queue()
        self._task: asyncio.Task | None = None  # type: ignore[type-arg]

    def enqueue(self, turn: Turn) -> None:
        """Non-blocking: add turn to the summarisation queue."""
        self._queue.put_nowait(turn)

    async def start(self) -> None:
        """Launch the background worker task."""
        self._task = asyncio.create_task(self._run())

    async def stop(self) -> None:
        """Cancel the worker task and wait for it to finish."""
        if self._task is not None:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            self._task = None

    async def drain(self) -> None:
        """Process all currently-queued items before returning."""
        await self._queue.join()

    async def _run(self) -> None:
        while True:
            turn = await self._queue.get()
            try:
                await self._process(turn)
            finally:
                self._queue.task_done()

    async def _process(self, turn: Turn) -> None:
        if turn.compression_state != "raw":
            return  # already processed or compacted; skip

        turn.compression_state = "summarizing"
        messages = build_summarize_messages(turn)
        compressed = await self._summarizer.complete(messages)
        turn.compressed_text = compressed
        turn.token_count_compressed = estimate_tokens(compressed)
        turn.compression_state = "summarized"

        # Check whether compaction is needed after this summarisation
        if total_tokens_in_context(self._turns) >= self._threshold:
            compact_oldest_batch(self._turns)
